# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""M2 Disaggregated Sleep-Consolidation Worker over `latentsock` CUDA IPC.

Runs fast/slow weight consolidation asynchronously in a separate OS process
(on `cuda:1` on multi-GPU nodes, or co-resident on `cuda:0` for single-GPU dev)
and teleports compact updated `(A, B)` GPU tensors back to the serving process
zero-copy via CUDA IPC, where Rust's `SlabPager::replace_agent_pages` swaps them
atomically between decode steps without breaking CoW forks.
"""

from __future__ import annotations

import queue
import time
from dataclasses import dataclass

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

from deltavm.runtime.engine import FrozenBackbone, ModelConfig
from deltavm.transport.latentsock import LatentGuard


@dataclass(frozen=True)
class ConsolidationResult:
    """Completed consolidation payload delivered over CUDA IPC."""

    job_id: int
    agent_id: int
    new_a: torch.Tensor
    new_b: torch.Tensor
    loss_before: float
    loss_after: float
    worker_ms: float
    was_clamped: bool


def _worker_main(
    cfg: ModelConfig,
    base_state_cpu: dict[str, torch.Tensor],
    rank: int,
    alpha: float,
    worker_device: str,
    guard_max_norm: float,
    job_q,
    res_q,
    ready_evt,
) -> None:
    """Persistent OS worker process computing consolidated fast-weight deltas."""
    device = torch.device(worker_device)
    dtype = torch.bfloat16
    scale = alpha / rank
    projs_per_layer = 2

    model = FrozenBackbone(cfg).to(device=device, dtype=dtype)
    model.load_state_dict({k: v.to(device=device, dtype=dtype) for k, v in base_state_cpu.items()})
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    guard = LatentGuard(max_norm=guard_max_norm)
    torch.cuda.synchronize(device)
    ready_evt.set()

    while True:
        item = job_q.get()
        if item is None:
            break

        job_id, agent_id, init_a, init_b, token_ids, lr, steps, max_grad_norm = item
        t0 = time.perf_counter()

        tokens = token_ids.to(device=device)
        inp = tokens[:, :-1]
        targets = tokens[:, 1:]

        # Clone IPC input tensors into local FP32 master params on worker GPU.
        num_slots = init_a.shape[0]
        a_params = [
            init_a[s].to(device=device, dtype=torch.float32).detach().clone().requires_grad_(True)
            for s in range(num_slots)
        ]
        b_params = [
            init_b[s].to(device=device, dtype=torch.float32).detach().clone().requires_grad_(True)
            for s in range(num_slots)
        ]
        opt = torch.optim.AdamW(a_params + b_params, lr=lr, weight_decay=0.0)

        def _loss_fn(
            x_ids: torch.Tensor = inp,
            y_ids: torch.Tensor = targets,
            ap: list[torch.Tensor] = a_params,
            bp: list[torch.Tensor] = b_params,
        ) -> torch.Tensor:
            x = model.tok_emb(x_ids)
            for layer_idx, block in enumerate(model.blocks):
                q_i = layer_idx * projs_per_layer
                v_i = q_i + 1
                x = block.forward_differentiable(
                    x,
                    ap[q_i].to(dtype),
                    bp[q_i].to(dtype),
                    ap[v_i].to(dtype),
                    bp[v_i].to(dtype),
                    scale=scale,
                )
            logits = model.lm_head(model.ln_f(x))
            return F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), y_ids.reshape(-1))

        loss_before = 0.0
        with torch.enable_grad():
            for step_idx in range(steps):
                opt.zero_grad(set_to_none=True)
                loss = _loss_fn()
                if step_idx == 0:
                    loss_before = float(loss.item())
                loss.backward()
                if max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(a_params + b_params, max_grad_norm)
                opt.step()

        with torch.no_grad():
            loss_after = float(_loss_fn().item())
            out_a = torch.stack([p.to(dtype) for p in a_params], dim=0).contiguous()
            out_b = torch.stack([p.to(dtype) for p in b_params], dim=0).contiguous()
            out_a, clamped_a = guard.sanitize(out_a)
            out_b, clamped_b = guard.sanitize(out_b)
            torch.cuda.synchronize(device)

        worker_ms = (time.perf_counter() - t0) * 1e3
        res_q.put(
            (
                job_id,
                agent_id,
                out_a,
                out_b,
                loss_before,
                loss_after,
                worker_ms,
                clamped_a or clamped_b,
            )
        )


class DisaggregatedConsolidator:
    """Async handle managing a separate-process GPU consolidation worker over CUDA IPC."""

    def __init__(
        self,
        cfg: ModelConfig,
        base_model: FrozenBackbone,
        rank: int = 8,
        alpha: float = 16.0,
        worker_device: str = "cuda:0",
        guard_max_norm: float = 50.0,
    ) -> None:
        self._ctx = mp.get_context("spawn")
        self._job_q = self._ctx.Queue()
        self._res_q = self._ctx.Queue()
        self._ready = self._ctx.Event()
        self._next_job_id = 1
        self._in_flight = 0

        # Snapshot frozen weights on CPU once so worker starts cleanly on any target GPU.
        base_state_cpu = {k: v.detach().cpu() for k, v in base_model.state_dict().items()}
        self._proc = self._ctx.Process(
            target=_worker_main,
            args=(
                cfg,
                base_state_cpu,
                rank,
                alpha,
                worker_device,
                guard_max_norm,
                self._job_q,
                self._res_q,
                self._ready,
            ),
        )
        self._proc.start()
        if not self._ready.wait(timeout=60):
            self.close()
            raise RuntimeError("Consolidation worker failed to initialize within 60s.")

    @property
    def in_flight(self) -> int:
        return self._in_flight

    def submit(
        self,
        agent_id: int,
        init_a: torch.Tensor,
        init_b: torch.Tensor,
        token_ids: torch.Tensor,
        lr: float = 3e-2,
        steps: int = 4,
        max_grad_norm: float = 1.0,
    ) -> int:
        """Non-blocking submission of a consolidation job via CUDA IPC."""
        job_id = self._next_job_id
        self._next_job_id += 1
        self._in_flight += 1
        # Ensure producer stream writes to init_a/init_b have landed before IPC handoff.
        torch.cuda.current_stream().synchronize()
        self._job_q.put(
            (job_id, agent_id, init_a, init_b, token_ids.detach().cpu(), lr, steps, max_grad_norm)
        )
        return job_id

    def poll_completed(self) -> list[ConsolidationResult]:
        """Drain all completed IPC results without blocking the decode loop."""
        done: list[ConsolidationResult] = []
        while True:
            try:
                (
                    job_id,
                    agent_id,
                    new_a,
                    new_b,
                    loss_before,
                    loss_after,
                    worker_ms,
                    was_clamped,
                ) = self._res_q.get_nowait()
            except queue.Empty:
                break
            self._in_flight = max(0, self._in_flight - 1)
            done.append(
                ConsolidationResult(
                    job_id=job_id,
                    agent_id=agent_id,
                    new_a=new_a,
                    new_b=new_b,
                    loss_before=loss_before,
                    loss_after=loss_after,
                    worker_ms=worker_ms,
                    was_clamped=was_clamped,
                )
            )
        return done

    def wait_next(self, timeout: float = 30.0) -> ConsolidationResult:
        """Block until the next consolidation result arrives over CUDA IPC."""
        (
            job_id,
            agent_id,
            new_a,
            new_b,
            loss_before,
            loss_after,
            worker_ms,
            was_clamped,
        ) = self._res_q.get(timeout=timeout)
        self._in_flight = max(0, self._in_flight - 1)
        return ConsolidationResult(
            job_id=job_id,
            agent_id=agent_id,
            new_a=new_a,
            new_b=new_b,
            loss_before=loss_before,
            loss_after=loss_after,
            worker_ms=worker_ms,
            was_clamped=was_clamped,
        )

    def close(self) -> None:
        if self._proc.is_alive():
            self._job_q.put(None)
            self._proc.join(timeout=15)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=5)

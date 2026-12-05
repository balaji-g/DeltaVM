# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""Frozen Transformer backbone + mutable per-agent fast-weight engine (`DeltaVMEngine`).

Wires DeltaVM's Rust control plane (`SlabPager`, `DualQueueScheduler`) and
`TieredWeightPager` into a multi-layer causal Transformer so multiple stateful
agents share one frozen base model while maintaining isolated, mutable fast-weight
deltas that support:

    * Batched multi-agent forward passes via Triton `paged_lora_add_`
    * Online / sleep-consolidation TTT-style next-token-prediction gradient steps
      exclusively on per-agent `(A, B)` fast-weight pages (base weights frozen)
    * O(slots) Copy-on-Write `fork_agent()` with bit-exact parent/sibling isolation
    * Priority-decode vs. deadline-flexible update co-scheduling via `DualQueueScheduler`
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from deltavm._core import DualQueueScheduler
from deltavm.runtime.pager import TieredWeightPager


@dataclass(frozen=True)
class ModelConfig:
    """Compact decoder-only Transformer configuration for local serving & tests."""

    vocab_size: int = 1024
    hidden_size: int = 512
    num_layers: int = 6
    num_heads: int = 8
    ffn_mult: int = 4
    max_seq_len: int = 512


class _CausalBlock(nn.Module):
    """Standard pre-norm causal Transformer block with DeltaVM-hookable projections."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.hidden_size // cfg.num_heads
        self.ln1 = nn.RMSNorm(cfg.hidden_size)
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.ln2 = nn.RMSNorm(cfg.hidden_size)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size * cfg.ffn_mult, bias=False)
        self.down_proj = nn.Linear(cfg.hidden_size * cfg.ffn_mult, cfg.hidden_size, bias=False)

    def forward_with_deltas(
        self,
        x: torch.Tensor,
        pager: TieredWeightPager,
        agent_ids: list[int],
        resolved_slots: list[list[int]],
        q_slot: int,
        v_slot: int,
        scale: float,
    ) -> torch.Tensor:
        """Forward pass applying paged per-agent deltas to `q_proj` and `v_proj`."""
        bsz, seqlen, dim = x.shape
        h = self.ln1(x)
        flat_h = h.reshape(bsz * seqlen, dim)
        # Repeat per-request resolved slots across sequence tokens when seqlen > 1.
        expanded_slots = (
            resolved_slots
            if seqlen == 1
            else [slot_list for slot_list in resolved_slots for _ in range(seqlen)]
        )
        expanded_agents = (
            agent_ids
            if seqlen == 1
            else [aid for aid in agent_ids for _ in range(seqlen)]
        )

        q = self.q_proj(flat_h)
        pager.forward_slot_add_(
            q, flat_h, expanded_agents, slot_id=q_slot, scale=scale, resolved_slots=expanded_slots
        )
        k = self.k_proj(flat_h)
        v = self.v_proj(flat_h)
        pager.forward_slot_add_(
            v, flat_h, expanded_agents, slot_id=v_slot, scale=scale, resolved_slots=expanded_slots
        )

        q = q.view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)

        attn = F.scaled_dot_product_attention(q, k, v, is_causal=seqlen > 1)
        attn_out = attn.transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        x = x + self.o_proj(attn_out)
        x = x + self.down_proj(F.silu(self.up_proj(self.ln2(x))))
        return x

    def forward_differentiable(
        self,
        x: torch.Tensor,
        a_q: torch.Tensor,
        b_q: torch.Tensor,
        a_v: torch.Tensor,
        b_v: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        """Differentiable single-agent forward for fast-weight online/sleep updates."""
        bsz, seqlen, dim = x.shape
        h = self.ln1(x)
        q = self.q_proj(h) + scale * ((h @ a_q.T) @ b_q)
        k = self.k_proj(h)
        v = self.v_proj(h) + scale * ((h @ a_v.T) @ b_v)

        q = q.view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)

        attn = F.scaled_dot_product_attention(q, k, v, is_causal=seqlen > 1)
        attn_out = attn.transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        x = x + self.o_proj(attn_out)
        x = x + self.down_proj(F.silu(self.up_proj(self.ln2(x))))
        return x


class FrozenBackbone(nn.Module):
    """Frozen decoder-only Transformer whose base weights never mutate."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.blocks = nn.ModuleList([_CausalBlock(cfg) for _ in range(cfg.num_layers)])
        self.ln_f = nn.RMSNorm(cfg.hidden_size)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        for p in self.parameters():
            p.requires_grad_(False)


@dataclass
class StepMetrics:
    """Observability record returned by `DeltaVMEngine.step()`."""

    kind: Literal["idle", "decode", "update"]
    batch_size: int = 0
    agent_ids: tuple[int, ...] = ()
    loss_before: float | None = None
    loss_after: float | None = None
    logits: torch.Tensor | None = None


class DeltaVMEngine:
    """Single-GPU mutable-weight inference hypervisor runtime.

    Combines:
      1. Frozen BF16 Transformer backbone
      2. `TieredWeightPager` (Rust `SlabPager` + async L0/L1/L2 paging + Triton SGMV)
      3. Rust `DualQueueScheduler` for priority decode vs. deadline-guarded updates
    """

    PROJECTIONS_PER_LAYER = 2  # q_proj, v_proj

    def __init__(
        self,
        cfg: ModelConfig,
        rank: int = 8,
        alpha: float = 16.0,
        hbm_agent_capacity: int = 16,
        host_agent_capacity: int = 64,
        max_decode_batch: int = 32,
        max_update_tokens_per_tick: int = 256,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda",
        nvme_dir: str | Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.rank = rank
        self.scale = alpha / rank
        self.dtype = dtype
        self.device = torch.device(device)

        self.slots_per_agent = cfg.num_layers * self.PROJECTIONS_PER_LAYER
        self.model = FrozenBackbone(cfg).to(device=self.device, dtype=dtype)
        self.model.eval()

        self.pager = TieredWeightPager(
            slots_per_agent=self.slots_per_agent,
            hbm_capacity_slots=hbm_agent_capacity * self.slots_per_agent,
            host_capacity_slots=host_agent_capacity * self.slots_per_agent,
            d_in=cfg.hidden_size,
            d_out=cfg.hidden_size,
            rank=rank,
            dtype=dtype,
            device=self.device,
            nvme_dir=nvme_dir,
        )
        self.scheduler = DualQueueScheduler(
            max_decode_batch=max_decode_batch,
            max_update_tokens_per_tick=max_update_tokens_per_tick,
        )

        # Queued payloads keyed by request_id / job_id for scheduled execution.
        self._decode_payloads: dict[int, torch.Tensor] = {}
        self._update_payloads: dict[int, tuple[torch.Tensor, float, int]] = {}
        self._next_req_id = 1
        self._next_job_id = 1

    def close(self) -> None:
        self.pager.close()

    def create_agent(self, timescale: str = "fast") -> int:
        """Create an agent with Kaiming-like `A` and zero `B` (identity initial delta)."""
        agent_id = self.pager.create_agent(timescale)
        # Standard LoRA init: small random A, zero B -> initial delta is identically zero,
        # while gradients wrt B are non-zero on step 1.
        std = 1.0 / (self.cfg.hidden_size**0.5)
        for s in range(self.slots_per_agent):
            self.pager.mutate_slot(
                agent_id,
                s,
                lambda a, b, s_val=std: (a.normal_(0.0, s_val), b.zero_()),
            )
        return agent_id

    def fork_agent(self, parent_id: int) -> int:
        return self.pager.fork_agent(parent_id)

    def snapshot_agent(self, agent_id: int) -> list[int]:
        return self.pager.snapshot_agent(agent_id)

    def drop_agent(self, agent_id: int) -> int:
        return self.pager.drop_agent(agent_id)

    @torch.no_grad()
    def forward_batch(self, agent_ids: list[int], input_ids: torch.Tensor) -> torch.Tensor:
        """Run a batched forward pass across distinct stateful agents using Triton SGMV."""
        assert input_ids.shape[0] == len(agent_ids)
        resolved = self.pager.prepare_batch(agent_ids)

        x = self.model.tok_emb(input_ids.to(self.device))
        for layer_idx, block in enumerate(self.model.blocks):
            q_slot = layer_idx * self.PROJECTIONS_PER_LAYER
            v_slot = q_slot + 1
            x = block.forward_with_deltas(
                x,
                self.pager,
                agent_ids,
                resolved,
                q_slot=q_slot,
                v_slot=v_slot,
                scale=self.scale,
            )
        return self.model.lm_head(self.model.ln_f(x))

    def update_agent(
        self,
        agent_id: int,
        token_ids: torch.Tensor,
        lr: float = 5e-2,
        steps: int = 3,
    ) -> tuple[float, float]:
        """Run TTT-E2E / LaCT-style next-token-prediction fast-weight updates on `agent_id`.

        Triggers CoW page faults for any shared/snapshotted slots before mutating,
        guaranteeing parent and sibling agents remain bit-exact untouched.
        """
        assert token_ids.ndim == 2 and token_ids.shape[0] == 1 and token_ids.shape[1] >= 2
        tokens = token_ids.to(self.device)
        inp = tokens[:, :-1]
        targets = tokens[:, 1:]

        # Bring all agent slots hot into HBM first (newest LRU), then CoW-isolate each slot.
        self.pager.prepare_batch([agent_id])
        hbm_slots: list[int] = []
        for s in range(self.slots_per_agent):
            target_slot, _ = self.pager.prepare_write_slot(agent_id, s)
            hbm_slots.append(target_slot)

        # Keep FP32 master copies during inner-loop fast-weight updates to avoid BF16 underflow.
        a_params: list[torch.Tensor] = []
        b_params: list[torch.Tensor] = []
        for slot in hbm_slots:
            a_p = self.pager.a_hbm[slot].detach().float().clone().requires_grad_(True)
            b_p = self.pager.b_hbm[slot].detach().float().clone().requires_grad_(True)
            a_params.append(a_p)
            b_params.append(b_p)

        opt = torch.optim.AdamW(a_params + b_params, lr=lr, weight_decay=0.0)
        loss_before = 0.0

        def _compute_loss() -> torch.Tensor:
            x = self.model.tok_emb(inp)
            for layer_idx, block in enumerate(self.model.blocks):
                q_i = layer_idx * self.PROJECTIONS_PER_LAYER
                v_i = q_i + 1
                x = block.forward_differentiable(
                    x,
                    a_params[q_i].to(self.dtype),
                    b_params[q_i].to(self.dtype),
                    a_params[v_i].to(self.dtype),
                    b_params[v_i].to(self.dtype),
                    scale=self.scale,
                )
            logits = self.model.lm_head(self.model.ln_f(x))
            return F.cross_entropy(
                logits.float().reshape(-1, self.cfg.vocab_size), targets.reshape(-1)
            )

        with torch.enable_grad():
            for step_idx in range(steps):
                opt.zero_grad(set_to_none=True)
                loss = _compute_loss()
                if step_idx == 0:
                    loss_before = float(loss.item())
                loss.backward()
                opt.step()

        with torch.no_grad():
            loss_after = float(_compute_loss().item())
            # Write updated fast weights back into the agent's private HBM slab slots.
            for i, slot in enumerate(hbm_slots):
                self.pager.a_hbm[slot].copy_(a_params[i].to(self.dtype))
                self.pager.b_hbm[slot].copy_(b_params[i].to(self.dtype))

        return loss_before, loss_after

    def submit_decode(self, agent_id: int, input_ids: torch.Tensor) -> int:
        """Enqueue a latency-critical decode step into Rust's `DualQueueScheduler`."""
        req_id = self._next_req_id
        self._next_req_id += 1
        self._decode_payloads[req_id] = input_ids
        self.scheduler.enqueue_decode(req_id, agent_id, int(input_ids.shape[-1]))
        return req_id

    def submit_update(
        self,
        agent_id: int,
        token_ids: torch.Tensor,
        deadline_ticks_from_now: int = 8,
        lr: float = 5e-2,
        steps: int = 2,
        timescale: str = "fast",
    ) -> int:
        """Enqueue a deadline-flexible online/sleep fast-weight update job."""
        job_id = self._next_job_id
        self._next_job_id += 1
        self._update_payloads[job_id] = (token_ids, lr, steps)
        deadline = self.scheduler.current_tick() + max(1, deadline_ticks_from_now)
        self.scheduler.enqueue_update(
            job_id, agent_id, int(token_ids.shape[-1]), deadline, timescale
        )
        return job_id

    def step(self) -> StepMetrics:
        """Execute one scheduled tick (priority decode batch or chunked weight update)."""
        kind, payload = self.scheduler.next_step()
        if kind == "idle":
            return StepMetrics(kind="idle")

        if kind == "decode":
            agent_ids: list[int] = []
            inputs: list[torch.Tensor] = []
            for req_id, agent_id, _num_tokens in payload:
                agent_ids.append(agent_id)
                inputs.append(self._decode_payloads.pop(req_id))
            batch_input = torch.cat(inputs, dim=0)
            logits = self.forward_batch(agent_ids, batch_input)
            return StepMetrics(
                kind="decode",
                batch_size=len(agent_ids),
                agent_ids=tuple(agent_ids),
                logits=logits,
            )

        if kind == "update":
            job_id, agent_id, chunk_tokens, _deadline = payload
            full_tokens, lr, steps = self._update_payloads[job_id]
            if full_tokens.shape[1] <= chunk_tokens:
                chunk = full_tokens
                self._update_payloads.pop(job_id)
            else:
                chunk = full_tokens[:, :chunk_tokens]
                self._update_payloads[job_id] = (full_tokens[:, chunk_tokens - 1 :], lr, steps)
            loss_before, loss_after = self.update_agent(agent_id, chunk, lr=lr, steps=steps)
            return StepMetrics(
                kind="update",
                batch_size=1,
                agent_ids=(agent_id,),
                loss_before=loss_before,
                loss_after=loss_after,
            )

        raise RuntimeError(f"Unknown scheduled work kind: {kind}")

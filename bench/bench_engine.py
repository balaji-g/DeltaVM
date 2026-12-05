# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""Phase 1 GPU Benchmark: End-to-End DeltaVMEngine (Frozen Backbone + Pager + Scheduler).

Measures on a 12-layer, hidden=1024 BF16 Transformer serving 32 stateful agents
inside an 8-agent HBM pool (4x oversubscription):
    1. Batched decode step latency (B=8 distinct agents)
    2. Co-scheduled decode + online fast-weight updates via `DualQueueScheduler`
    3. Measured next-token-prediction loss drop from fast-weight updates
"""

from __future__ import annotations

import subprocess
import time

import torch
from deltavm.runtime.engine import DeltaVMEngine, ModelConfig


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    idx = min(round((len(ordered) - 1) * p), len(ordered) - 1)
    return ordered[idx]


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device not available.")

    dev_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    sha = (
        subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        if subprocess.call(["git", "rev-parse", "--git-dir"], stdout=subprocess.DEVNULL) == 0
        else "unknown"
    )

    torch.manual_seed(42)
    cfg = ModelConfig(vocab_size=2048, hidden_size=1024, num_layers=12, num_heads=8, ffn_mult=4)
    engine = DeltaVMEngine(
        cfg,
        rank=8,
        alpha=16.0,
        hbm_agent_capacity=8,
        host_agent_capacity=32,
        max_decode_batch=8,
        max_update_tokens_per_tick=64,
    )
    try:
        num_agents = 32
        batch_size = 8
        agents = [engine.create_agent("fast") for _ in range(num_agents)]
        tok_decode = torch.randint(0, cfg.vocab_size, (batch_size, 1), device="cuda")

        # Warmup Triton + PyTorch kernels.
        for _ in range(5):
            engine.forward_batch(agents[:batch_size], tok_decode)
        seq_warm = torch.randint(0, cfg.vocab_size, (1, 32), device="cuda")
        engine.update_agent(agents[0], seq_warm, lr=0.05, steps=2)
        engine.pager.synchronize()

        # 1. Decode-only latency (hot 8-agent batch).
        decode_hot_ms: list[float] = []
        hot_agents = agents[:batch_size]
        for _ in range(30):
            t0 = time.perf_counter()
            engine.forward_batch(hot_agents, tok_decode)
            engine.pager.synchronize()
            decode_hot_ms.append((time.perf_counter() - t0) * 1e3)

        # 2. Co-scheduled decode bursts + deadline-guarded fast-weight updates.
        co_decode_ms: list[float] = []
        co_update_ms: list[float] = []
        loss_drops: list[tuple[float, float]] = []

        for burst in range(8):
            # Submit 1 online fast-weight update + 2 decode batches of 8 agents.
            target_agent = agents[(burst * 3) % num_agents]
            seq = torch.randint(0, cfg.vocab_size, (1, 48), device="cuda")
            engine.submit_update(target_agent, seq, deadline_ticks_from_now=4, lr=3e-2, steps=4)

            for _ in range(2):
                for aid in hot_agents:
                    engine.submit_decode(aid, torch.randint(0, cfg.vocab_size, (1, 1), device="cuda"))

            while True:
                t0 = time.perf_counter()
                metrics = engine.step()
                engine.pager.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1e3
                if metrics.kind == "idle":
                    break
                if metrics.kind == "decode":
                    co_decode_ms.append(dt_ms)
                elif metrics.kind == "update":
                    co_update_ms.append(dt_ms)
                    assert metrics.loss_before is not None and metrics.loss_after is not None
                    loss_drops.append((metrics.loss_before, metrics.loss_after))

        avg_l0 = sum(a for a, _ in loss_drops) / len(loss_drops)
        avg_l1 = sum(b for _, b in loss_drops) / len(loss_drops)

        print("=== DeltaVM Phase 1: DeltaVMEngine Co-Scheduled Inference Benchmark ===")
        print(
            f"GPU: {dev_name} (sm_{cc[0]}{cc[1]}) | PyTorch: {torch.__version__} | git: {sha}"
        )
        print(
            f"Model: {cfg.num_layers}L hidden={cfg.hidden_size} BF16 | rank=8 | "
            f"{num_agents} agents (HBM cap=8, 4x oversubscribed) | decode batch={batch_size}"
        )
        print(
            f"Decode-only  (B={batch_size} hot):       p50={percentile(decode_hot_ms, 0.50):>7.2f} ms | "
            f"p99={percentile(decode_hot_ms, 0.99):>7.2f} ms"
        )
        print(
            f"Co-scheduled decode (B={batch_size}):    p50={percentile(co_decode_ms, 0.50):>7.2f} ms | "
            f"p99={percentile(co_decode_ms, 0.99):>7.2f} ms"
        )
        print(
            f"Co-scheduled update (48t x 4s): p50={percentile(co_update_ms, 0.50):>7.2f} ms | "
            f"p99={percentile(co_update_ms, 0.99):>7.2f} ms"
        )
        print(
            f"Fast-weight online learning:    avg loss {avg_l0:.3f} -> {avg_l1:.3f} "
            f"({(1.0 - avg_l1 / avg_l0) * 100.0:.1f}% reduction in 4 steps)"
        )
    finally:
        engine.close()


if __name__ == "__main__":
    main()

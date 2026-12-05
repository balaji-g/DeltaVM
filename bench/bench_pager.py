# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""Phase 1 GPU Benchmark: End-to-End Tiered Weight Paging (Rust Control + CUDA/Triton Data).

Simulates 64 stateful agents inside a 16-agent HBM pool (4x oversubscription)
backed by a 64-agent Pinned Host DRAM pool, measuring:
    1. All-HBM-hit batch step (Rust prepare_batch + Triton SGMV forward)
    2. 100% L1 Pinned-Host-miss batch step (Rust eviction + async D2H/H2D DMA + SGMV)
    3. 64-way CoW fork + single-slot CoW write fault latency
"""

from __future__ import annotations

import statistics
import subprocess
import time

import torch
from deltavm.runtime.pager import TieredWeightPager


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

    slots_per_agent = 4  # 4 targeted projections of one layer (or 4-slot micro-benchmark)
    hbm_agents = 16
    host_agents = 64
    total_agents = 64
    batch_size = 8
    d_in, d_out, rank = 2048, 2048, 8

    pager = TieredWeightPager(
        slots_per_agent=slots_per_agent,
        hbm_capacity_slots=hbm_agents * slots_per_agent,
        host_capacity_slots=host_agents * slots_per_agent,
        d_in=d_in,
        d_out=d_out,
        rank=rank,
    )
    try:
        agents = [pager.create_agent("fast") for _ in range(total_agents)]
        pager.synchronize()

        x = torch.randn((batch_size, d_in), device="cuda", dtype=torch.bfloat16)
        w_base = torch.randn((d_in, d_out), device="cuda", dtype=torch.bfloat16) * 0.02

        # Warmup Triton JIT & PyTorch scalar kernels before timing.
        hot_batch = agents[-batch_size:]
        for _ in range(5):
            resolved = pager.prepare_batch(hot_batch)
            y = torch.matmul(x, w_base)
            for s in range(slots_per_agent):
                pager.forward_slot_add_(
                    y, x, hot_batch, slot_id=s, scale=0.25, resolved_slots=resolved
                )
        pager.mutate_slot(hot_batch[0], 0, lambda a, _b: a.add_(0.0))
        pager.synchronize()

        hit_us: list[float] = []
        for _ in range(40):
            t0 = time.perf_counter()
            resolved = pager.prepare_batch(hot_batch)
            y = torch.matmul(x, w_base)
            for s in range(slots_per_agent):
                pager.forward_slot_add_(y, x, hot_batch, slot_id=s, scale=0.25, resolved_slots=resolved)
            pager.synchronize()
            hit_us.append((time.perf_counter() - t0) * 1e6)

        # 2. Oversubscribed L1 Pinned-Host miss batches (round-robin across all 64 agents -> 4x HBM).
        miss_us: list[float] = []
        for step in range(32):
            start = (step * batch_size) % total_agents
            batch = [agents[(start + i) % total_agents] for i in range(batch_size)]
            t0 = time.perf_counter()
            resolved = pager.prepare_batch(batch)
            y = torch.matmul(x, w_base)
            for s in range(slots_per_agent):
                pager.forward_slot_add_(y, x, batch, slot_id=s, scale=0.25, resolved_slots=resolved)
            pager.synchronize()
            miss_us.append((time.perf_counter() - t0) * 1e6)

        # 3. 64-way CoW fork + 16 steady-state CoW write faults (from HBM-resident parent).
        pager.prepare_batch([agents[0]])
        pager.synchronize()

        t0 = time.perf_counter()
        forks = [pager.fork_agent(agents[0]) for _ in range(64)]
        fork64_us = (time.perf_counter() - t0) * 1e6

        cow_us: list[float] = []
        for f in forks[:16]:
            t0 = time.perf_counter()
            did_cow = pager.mutate_slot(f, 0, lambda a, _b: a.add_(0.01))
            pager.synchronize()
            cow_us.append((time.perf_counter() - t0) * 1e6)
            assert did_cow

        page_mib = (2 * rank * d_in * 2 * slots_per_agent) / (1024 * 1024)
        print("=== DeltaVM Phase 1: TieredWeightPager Oversubscription Benchmark ===")
        print(
            f"GPU: {dev_name} (sm_{cc[0]}{cc[1]}) | PyTorch: {torch.__version__} | git: {sha}"
        )
        print(
            f"Config: {total_agents} agents ({page_mib:.2f} MiB/agent) | "
            f"HBM pool={hbm_agents} agents (4x oversubscribed) | batch={batch_size}"
        )
        print(
            f"HBM hit  step (Rust + 4x SGMV):    p50={percentile(hit_us, 0.50):>8.1f} us | "
            f"p99={percentile(hit_us, 0.99):>8.1f} us | mean={statistics.mean(hit_us):>8.1f} us"
        )
        print(
            f"L1 miss  step (evict+DMA+4x SGMV): p50={percentile(miss_us, 0.50):>8.1f} us | "
            f"p99={percentile(miss_us, 0.99):>8.1f} us | mean={statistics.mean(miss_us):>8.1f} us"
        )
        print(f"64-way CoW fork (zero bytes):      {fork64_us:>8.1f} us total ({fork64_us / 64:.2f} us/fork)")
        print(
            f"CoW write fault (D2D copy):        p50={percentile(cow_us, 0.50):>8.1f} us | "
            f"p99={percentile(cow_us, 0.99):>8.1f} us"
        )
        print(
            f"DMA counters: evict_hbm_to_host={pager.dma_evict_hbm_to_host}, "
            f"load_host_to_hbm={pager.dma_load_host_to_hbm}, cow_copies={pager.cow_copies}"
        )
    finally:
        pager.close()


if __name__ == "__main__":
    main()

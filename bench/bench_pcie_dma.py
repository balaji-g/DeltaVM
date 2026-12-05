# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""Phase 0 GPU Microbenchmark: Pinned Host DRAM <-> VRAM PCIe DMA & Stream Overlap.

Measures H2D/D2H latency and bandwidth for per-agent weight pages (1-32 MiB)
and verifies whether a 9 MiB agent prefetch on a dedicated DMA stream can be
overlapped behind active BF16 decode GEMMs on the compute stream.
"""

from __future__ import annotations

import statistics
import subprocess

import torch


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    idx = min(round((len(ordered) - 1) * p), len(ordered) - 1)
    return ordered[idx]


def bench_transfer(size_mib: int, direction: str, pinned: bool, iters: int = 50) -> dict[str, float]:
    num_bytes = size_mib * 1024 * 1024
    num_elems = num_bytes // 2  # BF16

    host = torch.empty(num_elems, dtype=torch.bfloat16, pin_memory=pinned)
    host.zero_()
    dev = torch.empty(num_elems, dtype=torch.bfloat16, device="cuda")

    stream = torch.cuda.Stream()
    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)

    # Warmup
    with torch.cuda.stream(stream):
        for _ in range(5):
            if direction == "H2D":
                dev.copy_(host, non_blocking=pinned)
            else:
                host.copy_(dev, non_blocking=pinned)
    stream.synchronize()

    latencies_us: list[float] = []
    for _ in range(iters):
        with torch.cuda.stream(stream):
            start_evt.record(stream)
            if direction == "H2D":
                dev.copy_(host, non_blocking=pinned)
            else:
                host.copy_(dev, non_blocking=pinned)
            end_evt.record(stream)
        end_evt.synchronize()
        latencies_us.append(start_evt.elapsed_time(end_evt) * 1000.0)

    p50_us = percentile(latencies_us, 0.50)
    p99_us = percentile(latencies_us, 0.99)
    mean_us = statistics.mean(latencies_us)
    gb_per_s = (num_bytes / 1e9) / (p50_us / 1e6)
    return {"mean_us": mean_us, "p50_us": p50_us, "p99_us": p99_us, "gb_s": gb_per_s}


def bench_compute_dma_overlap(
    page_mib: int = 9, batch_size: int = 16, hidden: int = 2048, layers: int = 12, iters: int = 30
) -> None:
    """Compare serial vs. dual-stream overlapped compute + 9 MiB pinned H2D prefetch."""
    num_elems = (page_mib * 1024 * 1024) // 2
    host_page = torch.zeros(num_elems, dtype=torch.bfloat16, pin_memory=True)
    dev_page = torch.empty(num_elems, dtype=torch.bfloat16, device="cuda")

    x = torch.randn((batch_size, hidden), dtype=torch.bfloat16, device="cuda")
    weights = [
        torch.randn((hidden, hidden), dtype=torch.bfloat16, device="cuda") for _ in range(layers)
    ]

    compute_stream = torch.cuda.Stream()
    dma_stream = torch.cuda.Stream()

    def run_compute() -> None:
        h = x
        for w in weights:
            h = torch.matmul(h, w)

    # Warmup
    with torch.cuda.stream(compute_stream):
        run_compute()
    with torch.cuda.stream(dma_stream):
        dev_page.copy_(host_page, non_blocking=True)
    torch.cuda.synchronize()

    def measure(fn) -> float:
        s_evt = torch.cuda.Event(enable_timing=True)
        e_evt = torch.cuda.Event(enable_timing=True)
        times: list[float] = []
        for _ in range(iters):
            torch.cuda.synchronize()
            s_evt.record()
            fn()
            e_evt.record()
            torch.cuda.synchronize()
            times.append(s_evt.elapsed_time(e_evt) * 1000.0)
        return percentile(times, 0.50)

    def compute_only() -> None:
        with torch.cuda.stream(compute_stream):
            run_compute()
        compute_stream.synchronize()

    def dma_only() -> None:
        with torch.cuda.stream(dma_stream):
            dev_page.copy_(host_page, non_blocking=True)
        dma_stream.synchronize()

    def overlapped() -> None:
        with torch.cuda.stream(compute_stream):
            run_compute()
        with torch.cuda.stream(dma_stream):
            dev_page.copy_(host_page, non_blocking=True)
        compute_stream.synchronize()
        dma_stream.synchronize()

    t_comp = measure(compute_only)
    t_dma = measure(dma_only)
    t_ovl = measure(overlapped)
    serial = t_comp + t_dma
    hidden_pct = max(0.0, (serial - t_ovl) / min(t_comp, t_dma) * 100.0)

    print("\n=== Dual-Stream Overlap (Compute GEMMs + 9 MiB Pinned H2D Prefetch) ===")
    print(f"Compute only (p50):   {t_comp:8.1f} us  (B={batch_size}, {layers}x {hidden}x{hidden} BF16)")
    print(f"DMA only     (p50):   {t_dma:8.1f} us  ({page_mib} MiB pinned H2D)")
    print(f"Serial sum:           {serial:8.1f} us")
    print(f"Overlapped   (p50):   {t_ovl:8.1f} us  (overlap efficiency: {hidden_pct:5.1f}%)")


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

    print("=== DeltaVM Phase 0: PCIe Weight-Page DMA Benchmark ===")
    print(
        f"GPU: {dev_name} (sm_{cc[0]}{cc[1]}) | PyTorch: {torch.__version__} "
        f"| CUDA: {torch.version.cuda} | git: {sha}"
    )
    print(
        f"{'Mode':<18} | {'Size':>6} | {'p50 (us)':>10} | {'p99 (us)':>10} | {'BW (GB/s)':>10}"
    )
    print("-" * 68)

    for size_mib in [1, 4, 9, 16, 32]:
        for direction, pinned in [("H2D", True), ("D2H", True), ("H2D", False)]:
            r = bench_transfer(size_mib, direction, pinned)
            mode = f"{'pinned' if pinned else 'pageable'} {direction}"
            print(
                f"{mode:<18} | {size_mib:>4}MB | {r['p50_us']:>10.1f} | "
                f"{r['p99_us']:>10.1f} | {r['gb_s']:>10.2f}"
            )

    bench_compute_dma_overlap(page_mib=9)


if __name__ == "__main__":
    main()

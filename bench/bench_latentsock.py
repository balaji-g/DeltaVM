# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""Phase 2 GPU Benchmark: Cross-Process CUDA IPC (`latentsock`) + CrossModelProjector.

Measures:
    1. Real cross-process zero-copy CUDA IPC handoff latency for a 9 MiB fast-weight delta
       packet vs. host-memory round-trip serialization.
    2. Target-side `LatentGuard` + `CrossModelProjector` (2048 -> hub 512 -> 4096) latency.
"""

from __future__ import annotations

import subprocess
import time

import torch
import torch.multiprocessing as mp
import triton
from deltavm.transport.latentsock import CrossModelProjector, PacketKind, make_metadata


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    idx = min(round((len(ordered) - 1) * p), len(ordered) - 1)
    return ordered[idx]


def _ipc_echo_worker(rx_q, ack_q, iters: int) -> None:
    """Receive CUDA IPC handles across OS processes and synchronize."""
    for _ in range(iters):
        _meta, gpu_tensor = rx_q.get()
        # Touch 1 element on GPU to confirm the IPC handle is mapped and readable.
        _ = gpu_tensor[0, 0, 0, 0]
        torch.cuda.synchronize()
        ack_q.put(True)


def bench_cuda_ipc(iters: int = 20) -> tuple[float, float]:
    ctx = mp.get_context("spawn")
    tx_q = ctx.Queue()
    ack_q = ctx.Queue()

    total_iters = iters + 3  # 3 warmup + timed iters
    proc = ctx.Process(target=_ipc_echo_worker, args=(tx_q, ack_q, total_iters))
    proc.start()
    try:
        # 9.0 MiB BF16 fast-weight delta packet
        payloads = [
            torch.randn((36, 4, 16, 2048), device="cuda", dtype=torch.bfloat16) * 0.02
            for _ in range(4)
        ]
        torch.cuda.synchronize()

        times_us: list[float] = []
        for i in range(total_iters):
            buf = payloads[i % len(payloads)]
            meta = make_metadata(buf, PacketKind.DELTA_WEIGHTS, "deltavm-3b")
            t0 = time.perf_counter()
            tx_q.put((meta, buf))
            ack_q.get(timeout=30)
            dt_us = (time.perf_counter() - t0) * 1e6
            if i >= 3:
                times_us.append(dt_us)
        return percentile(times_us, 0.50), percentile(times_us, 0.99)
    finally:
        proc.join(timeout=15)


def bench_host_roundtrip(iters: int = 20) -> tuple[float, float]:
    """Baseline: D2H copy -> raw bytes -> H2D copy (simulating host-buffered IPC)."""
    buf = torch.randn((36, 4, 16, 2048), device="cuda", dtype=torch.bfloat16) * 0.02
    torch.cuda.synchronize()
    times_us: list[float] = []
    for i in range(iters + 3):
        t0 = time.perf_counter()
        cpu_copy = buf.cpu()
        _dev_copy = cpu_copy.to("cuda")
        torch.cuda.synchronize()
        dt_us = (time.perf_counter() - t0) * 1e6
        if i >= 3:
            times_us.append(dt_us)
    return percentile(times_us, 0.50), percentile(times_us, 0.99)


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

    ipc_p50, ipc_p99 = bench_cuda_ipc(iters=20)
    host_p50, host_p99 = bench_host_roundtrip(iters=20)

    proj = CrossModelProjector(d_src=2048, d_dst=4096, hub_dim=512, guard_max_norm=30.0).to(
        device="cuda", dtype=torch.bfloat16
    )
    proj.eval()
    latent = torch.randn((1, 256, 2048), device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        proj_ms = float(triton.testing.do_bench(lambda: proj(latent), warmup=25, rep=100))

    print("=== DeltaVM Phase 2: latentsock CUDA IPC & Cross-Model Projector Benchmark ===")
    print(
        f"GPU: {dev_name} (sm_{cc[0]}{cc[1]}) | PyTorch: {torch.__version__} | git: {sha}"
    )
    print(f"9 MiB Delta CUDA IPC (2 OS procs): p50={ipc_p50:>8.1f} us | p99={ipc_p99:>8.1f} us")
    print(f"9 MiB Delta Host D2H+H2D baseline: p50={host_p50:>8.1f} us | p99={host_p99:>8.1f} us")
    print(f"IPC speedup vs host round-trip:    {host_p50 / ipc_p50:>8.2f}x")
    print(
        f"LatentGuard + Projector (256t, 2048->512->4096 BF16): {proj_ms * 1000.0:>7.1f} us"
    )


if __name__ == "__main__":
    main()

# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""Phase 0 GPU Microbenchmark: Triton Paged Per-Agent Low-Rank SGMV Overhead.

Benchmarks applying distinct per-agent rank-r (A, B) fast-weight deltas from a
paged HBM pool on top of a frozen BF16 base linear projection across mixed
batch sizes B in {1, 4, 8, 16, 32}, plus numerical verification against PyTorch.
"""

from __future__ import annotations

import subprocess

import torch
import triton
from deltavm.kernels.sgmv import paged_lora_add_


def verify_correctness(
    bsz: int = 16, d_in: int = 2048, d_out: int = 2048, rank: int = 8, num_pages: int = 64
) -> float:
    torch.manual_seed(0)
    x = torch.randn((bsz, d_in), device="cuda", dtype=torch.bfloat16)
    w_base = torch.randn((d_in, d_out), device="cuda", dtype=torch.bfloat16) * 0.02
    a_pool = torch.randn((num_pages, rank, d_in), device="cuda", dtype=torch.bfloat16) * 0.02
    b_pool = torch.randn((num_pages, rank, d_out), device="cuda", dtype=torch.bfloat16) * 0.02
    page_idx = torch.randint(0, num_pages, (bsz,), device="cuda", dtype=torch.int32)
    scale = 2.0 / rank

    y_base = torch.matmul(x, w_base)
    y_triton = y_base.clone()
    paged_lora_add_(y_triton, x, a_pool, b_pool, page_idx, scale=scale)

    # Exact FP32 reference
    ref = y_base.float().clone()
    for b in range(bsz):
        p = int(page_idx[b].item())
        delta = (x[b].float() @ a_pool[p].float().T) @ b_pool[p].float()
        ref[b] += scale * delta
    ref_bf16 = ref.to(torch.bfloat16)

    max_err = (y_triton.float() - ref_bf16.float()).abs().max().item()
    assert max_err < 1e-2, f"SGMV numerical mismatch: max_err={max_err}"
    return max_err


def bench_config(
    d_in: int, d_out: int, rank: int, num_pages: int = 128, batch_sizes: tuple[int, ...] = (1, 4, 8, 16, 32)
) -> None:
    w_base = torch.randn((d_in, d_out), device="cuda", dtype=torch.bfloat16) * 0.02
    a_pool = torch.randn((num_pages, rank, d_in), device="cuda", dtype=torch.bfloat16) * 0.02
    b_pool = torch.randn((num_pages, rank, d_out), device="cuda", dtype=torch.bfloat16) * 0.02
    scale = 2.0 / rank

    print(f"\n--- D={d_in}x{d_out}, rank={rank}, pool={num_pages} agents (BF16) ---")
    print(
        f"{'Batch':>5} | {'Base GEMM (us)':>14} | {'Base + SGMV (us)':>16} | "
        f"{'Delta (us)':>10} | {'Overhead':>9}"
    )
    print("-" * 68)

    for bsz in batch_sizes:
        x = torch.randn((bsz, d_in), device="cuda", dtype=torch.bfloat16)
        # Distinct random agent page for every item in the batch (worst-case gather).
        page_idx = torch.randperm(num_pages, device="cuda", dtype=torch.int32)[:bsz]
        workspace = torch.empty((bsz, 4, rank), device="cuda", dtype=torch.float32)

        def run_base(inp: torch.Tensor = x) -> torch.Tensor:
            return torch.matmul(inp, w_base)

        def run_with_sgmv(
            inp: torch.Tensor = x,
            idx: torch.Tensor = page_idx,
            ws: torch.Tensor = workspace,
        ) -> torch.Tensor:
            y = torch.matmul(inp, w_base)
            return paged_lora_add_(y, inp, a_pool, b_pool, idx, scale=scale, workspace=ws)

        base_ms = float(triton.testing.do_bench(run_base, warmup=25, rep=100))
        sgmv_ms = float(triton.testing.do_bench(run_with_sgmv, warmup=25, rep=100))
        base_us = base_ms * 1000.0
        sgmv_us = sgmv_ms * 1000.0
        delta_us = sgmv_us - base_us
        overhead_pct = (delta_us / base_us) * 100.0
        print(
            f"{bsz:>5} | {base_us:>14.2f} | {sgmv_us:>16.2f} | "
            f"{delta_us:>10.2f} | {overhead_pct:>8.1f}%"
        )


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

    print("=== DeltaVM Phase 0: Paged Per-Agent SGMV Triton Benchmark ===")
    print(
        f"GPU: {dev_name} (sm_{cc[0]}{cc[1]}) | PyTorch: {torch.__version__} "
        f"| Triton: {triton.__version__} | git: {sha}"
    )

    max_err = verify_correctness()
    print(f"Correctness check vs FP32 reference: PASS (max_abs_err={max_err:.6f})")

    bench_config(d_in=2048, d_out=2048, rank=8)
    bench_config(d_in=2048, d_out=2048, rank=16)
    bench_config(d_in=4096, d_out=4096, rank=16)


if __name__ == "__main__":
    main()

# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""Paged per-agent low-rank delta forward (SGMV) Triton kernels.

Given a mixed decode batch ``x`` of shape ``(B, D_in)`` where each item ``b``
belongs to an independent agent mapped to physical page slot ``page_indices[b]``,
computes:

    y[b] += scale * ((x[b] @ A_pool[page_indices[b]].T) @ B_pool[page_indices[b]])

directly from the non-contiguous paged HBM weight pool without copying adapters
or looping in Python.

Memory layout (coalesced along the wide dimension):
    * ``A_pool``: ``(num_pages, rank, D_in)`` — contiguous along ``D_in`` (matches ``lora_A``)
    * ``B_pool``: ``(num_pages, rank, D_out)`` — contiguous along ``D_out``
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_lora_shrink_splitk_kernel(
    x_ptr,
    a_pool_ptr,
    page_idx_ptr,
    partial_ptr,
    d_in: tl.constexpr,
    rank: tl.constexpr,
    stride_xb,
    stride_xd,
    stride_ap,
    stride_ar,
    stride_ad,
    stride_pb,
    stride_pk,
    stride_pr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Stage 1 (Split-K, coalesced along D_in): partial[b, k_pid, :] = x[b, k] @ A[page, :, k].T."""
    b = tl.program_id(0)
    k_pid = tl.program_id(1)
    page = tl.load(page_idx_ptr + b)

    r_offs = tl.arange(0, BLOCK_R)
    r_mask = r_offs < rank

    k_chunk = tl.cdiv(d_in, SPLIT_K)
    k_begin = k_pid * k_chunk
    k_end = tl.minimum(k_begin + k_chunk, d_in)

    acc = tl.zeros((BLOCK_R,), dtype=tl.float32)
    for k_start in range(k_begin, k_end, BLOCK_K):
        k_offs = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_offs < k_end

        x_vec = tl.load(x_ptr + b * stride_xb + k_offs * stride_xd, mask=k_mask, other=0.0).to(
            tl.float32
        )
        # Coalesced load: contiguous along k_offs (D_in) for each rank row.
        a_tile = tl.load(
            a_pool_ptr
            + page * stride_ap
            + r_offs[:, None] * stride_ar
            + k_offs[None, :] * stride_ad,
            mask=r_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(a_tile * x_vec[None, :], axis=1)

    tl.store(
        partial_ptr + b * stride_pb + k_pid * stride_pk + r_offs * stride_pr,
        acc,
        mask=r_mask,
    )


@triton.jit
def _paged_lora_expand_add_kernel(
    partial_ptr,
    b_pool_ptr,
    page_idx_ptr,
    y_ptr,
    scale,
    d_out: tl.constexpr,
    rank: tl.constexpr,
    stride_pb,
    stride_pk,
    stride_pr,
    stride_bp,
    stride_br,
    stride_bd,
    stride_yb,
    stride_yd,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Stage 2: reduce Split-K partials in registers and fuse expand+add into y[b, :]."""
    b = tl.program_id(0)
    n_pid = tl.program_id(1)
    page = tl.load(page_idx_ptr + b)

    n_offs = n_pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < d_out
    r_offs = tl.arange(0, BLOCK_R)
    r_mask = r_offs < rank
    sk_offs = tl.arange(0, SPLIT_K)

    # Reduce Split-K partial sums directly in SRAM/registers (no extra reduction kernel).
    partials = tl.load(
        partial_ptr
        + b * stride_pb
        + sk_offs[:, None] * stride_pk
        + r_offs[None, :] * stride_pr,
        mask=r_mask[None, :],
        other=0.0,
    )
    mid_vec = tl.sum(partials, axis=0)

    b_tile = tl.load(
        b_pool_ptr + page * stride_bp + r_offs[:, None] * stride_br + n_offs[None, :] * stride_bd,
        mask=r_mask[:, None] & n_mask[None, :],
        other=0.0,
    ).to(tl.float32)

    delta = tl.sum(mid_vec[:, None] * b_tile, axis=0) * scale
    y_ptrs = y_ptr + b * stride_yb + n_offs * stride_yd
    base_y = tl.load(y_ptrs, mask=n_mask, other=0.0).to(tl.float32)
    tl.store(y_ptrs, (base_y + delta).to(y_ptr.dtype.element_ty), mask=n_mask)


def paged_lora_add_(
    y: torch.Tensor,
    x: torch.Tensor,
    a_pool: torch.Tensor,
    b_pool: torch.Tensor,
    page_indices: torch.Tensor,
    scale: float = 1.0,
    workspace: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place paged per-agent low-rank delta accumulation into ``y``.

    Args:
        y: Base projection output ``(B, D_out)`` on CUDA (updated in place).
        x: Input activations ``(B, D_in)`` on CUDA.
        a_pool: Paged A-matrix pool ``(num_pages, rank, D_in)`` on CUDA (coalesced on ``D_in``).
        b_pool: Paged B-matrix pool ``(num_pages, rank, D_out)`` on CUDA (coalesced on ``D_out``).
        page_indices: Physical page slot per batch item ``(B,)`` int32/int64 on CUDA.
        scale: Scalar multiplier (e.g., ``alpha / rank``).
        workspace: Optional reusable FP32 scratch buffer of shape ``(B, split_k, rank)``.
    """
    assert x.is_cuda and y.is_cuda and a_pool.is_cuda and b_pool.is_cuda and page_indices.is_cuda
    bsz, d_in = x.shape
    _, d_out = y.shape
    rank = a_pool.shape[1]
    assert a_pool.shape[2] == d_in
    assert b_pool.shape[1] == rank and b_pool.shape[2] == d_out
    assert page_indices.shape == (bsz,)

    block_r = triton.next_power_of_2(rank)
    split_k = 4 if d_in >= 1024 else 1
    block_k = 256
    block_n = 256

    if workspace is None:
        partial = torch.empty((bsz, split_k, rank), device=x.device, dtype=torch.float32)
    else:
        assert workspace.shape == (bsz, split_k, rank) and workspace.dtype == torch.float32
        partial = workspace

    _paged_lora_shrink_splitk_kernel[(bsz, split_k)](
        x,
        a_pool,
        page_indices,
        partial,
        d_in=d_in,
        rank=rank,
        stride_xb=x.stride(0),
        stride_xd=x.stride(1),
        stride_ap=a_pool.stride(0),
        stride_ar=a_pool.stride(1),
        stride_ad=a_pool.stride(2),
        stride_pb=partial.stride(0),
        stride_pk=partial.stride(1),
        stride_pr=partial.stride(2),
        BLOCK_K=block_k,
        BLOCK_R=block_r,
        SPLIT_K=split_k,
        num_warps=4,
    )

    grid_expand = (bsz, triton.cdiv(d_out, block_n))
    _paged_lora_expand_add_kernel[grid_expand](
        partial,
        b_pool,
        page_indices,
        y,
        scale,
        d_out=d_out,
        rank=rank,
        stride_pb=partial.stride(0),
        stride_pk=partial.stride(1),
        stride_pr=partial.stride(2),
        stride_bp=b_pool.stride(0),
        stride_br=b_pool.stride(1),
        stride_bd=b_pool.stride(2),
        stride_yb=y.stride(0),
        stride_yd=y.stride(1),
        BLOCK_N=block_n,
        BLOCK_R=block_r,
        SPLIT_K=split_k,
        num_warps=4,
    )
    return y

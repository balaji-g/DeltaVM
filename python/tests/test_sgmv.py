# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_paged_lora_add_matches_fp32_reference() -> None:
    from deltavm.kernels.sgmv import paged_lora_add_

    torch.manual_seed(42)
    bsz, d_in, d_out, rank, num_pages = 8, 1024, 1024, 8, 32
    x = torch.randn((bsz, d_in), device="cuda", dtype=torch.bfloat16)
    w_base = torch.randn((d_in, d_out), device="cuda", dtype=torch.bfloat16) * 0.02
    a_pool = torch.randn((num_pages, rank, d_in), device="cuda", dtype=torch.bfloat16) * 0.02
    b_pool = torch.randn((num_pages, rank, d_out), device="cuda", dtype=torch.bfloat16) * 0.02
    page_idx = torch.randperm(num_pages, device="cuda", dtype=torch.int32)[:bsz]
    scale = 2.0 / rank

    y_base = torch.matmul(x, w_base)
    y_out = y_base.clone()
    paged_lora_add_(y_out, x, a_pool, b_pool, page_idx, scale=scale)

    ref = y_base.float().clone()
    for b in range(bsz):
        p = int(page_idx[b].item())
        ref[b] += scale * ((x[b].float() @ a_pool[p].float().T) @ b_pool[p].float())

    max_err = (y_out.float() - ref.to(torch.bfloat16).float()).abs().max().item()
    assert max_err < 1e-2

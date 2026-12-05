# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

import pytest

torch = pytest.importorskip("torch")


def _ipc_receiver_worker(rx_queue, tx_queue) -> None:
    """Separate OS process receiving a live GPU tensor over CUDA IPC."""
    from deltavm.transport.latentsock import LatentGuard, PacketKind

    meta, gpu_tensor = rx_queue.get()
    assert gpu_tensor.is_cuda
    assert meta.kind == PacketKind.DELTA_WEIGHTS
    assert tuple(gpu_tensor.shape) == meta.shape

    guard = LatentGuard(max_norm=100.0)
    clean, clamped = guard.sanitize(gpu_tensor)
    checksum = float(clean.float().sum().item())
    torch.cuda.synchronize()
    tx_queue.put((checksum, clamped, tuple(clean.shape)))


def test_latent_guard_rejects_nan_and_clamps_outliers() -> None:
    from deltavm.transport.latentsock import LatentGuard, LatentGuardError

    guard = LatentGuard(max_norm=5.0)

    clean_in = torch.ones((4, 8)) * 0.5
    out, clamped = guard.sanitize(clean_in)
    assert not clamped
    assert torch.equal(out, clean_in)

    outlier = torch.ones((4, 8)) * 10.0  # row L2 norm = 10 * sqrt(8) ~= 28.28
    clamped_out, was_clamped = guard.sanitize(outlier)
    assert was_clamped
    assert clamped_out.norm(dim=-1).max().item() <= 5.01

    bad = torch.tensor([[1.0, float("nan")]])
    with pytest.raises(LatentGuardError, match="NaN or Inf"):
        guard.sanitize(bad)


def test_cross_model_projector_hub_shapes_and_guard() -> None:
    from deltavm.transport.latentsock import CrossModelProjector

    proj = CrossModelProjector(d_src=512, d_dst=1024, hub_dim=256, guard_max_norm=10.0)
    x = torch.randn((4, 16, 512)) * 5.0  # deliberately exceeds norm=10
    y, clamped = proj(x)
    assert clamped
    assert y.shape == (4, 16, 1024)
    assert torch.isfinite(y).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_cuda_ipc_zero_copy_cross_process_delta_handoff() -> None:
    """Verify real cross-process zero-copy CUDA IPC transfer of a 9 MiB fast-weight delta."""
    import torch.multiprocessing as mp
    from deltavm.transport.latentsock import PacketKind, make_metadata

    ctx = mp.get_context("spawn")
    tx_q = ctx.Queue()
    rx_q = ctx.Queue()

    proc = ctx.Process(target=_ipc_receiver_worker, args=(tx_q, rx_q))
    proc.start()
    try:
        # 9.0 MiB BF16 fast-weight delta (36 layers x 4 proj x rank 8 x hidden 2048 -> 2*(A,B))
        torch.manual_seed(9)
        delta_gpu = torch.randn((36, 4, 16, 2048), device="cuda", dtype=torch.bfloat16) * 0.02
        expected_sum = float(delta_gpu.float().sum().item())
        torch.cuda.synchronize()

        meta = make_metadata(delta_gpu, PacketKind.DELTA_WEIGHTS, "deltavm-3b-base")
        tx_q.put((meta, delta_gpu))

        recv_sum, clamped, recv_shape = rx_q.get(timeout=30)
        assert not clamped
        assert recv_shape == tuple(delta_gpu.shape)
        assert recv_sum == pytest.approx(expected_sum, rel=1e-5)
    finally:
        proc.join(timeout=15)
        assert proc.exitcode == 0

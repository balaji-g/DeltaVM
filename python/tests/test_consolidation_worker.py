# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_disaggregated_worker_cuda_ipc_atomic_swap_preserves_cow_fork() -> None:
    """Separate-process worker trains delta, teleports via CUDA IPC, swaps atomically."""
    import torch.nn.functional as F
    from deltavm.runtime.consolidation_worker import DisaggregatedConsolidator
    from deltavm.runtime.engine import DeltaVMEngine, ModelConfig

    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=256, hidden_size=256, num_layers=4, num_heads=4, ffn_mult=2)
    engine = DeltaVMEngine(cfg, rank=8, alpha=16.0, hbm_agent_capacity=8, host_agent_capacity=16)
    worker = DisaggregatedConsolidator(cfg, engine.model, rank=8, alpha=16.0, worker_device="cuda:0")
    try:
        parent = engine.create_agent("fast")
        sibling = engine.fork_agent(parent)

        seq = torch.randint(0, cfg.vocab_size, (1, 24), device="cuda")
        probe = seq[:, :-1]
        targets = seq[:, 1:]

        logits_before = engine.forward_batch([parent, sibling], probe.repeat(2, 1))
        assert torch.equal(logits_before[0], logits_before[1])

        # Export parent's current pages and submit async consolidation to worker OS process.
        init_a, init_b = engine.pager.export_agent_tensors(parent)
        worker.submit(parent, init_a, init_b, seq, lr=5e-2, steps=10)

        # While worker runs asynchronously, serving process continues decoding cleanly.
        mid_logits = engine.forward_batch([parent, sibling], probe.repeat(2, 1))
        assert torch.equal(mid_logits[1], logits_before[1])

        res = worker.wait_next(timeout=30.0)
        assert res.agent_id == parent
        assert res.loss_after < res.loss_before * 0.6
        assert res.new_a.is_cuda and res.new_b.is_cuda

        # Atomically replace parent's pages via Rust `replace_agent_pages` + D2D copy.
        engine.pager.commit_external_delta(parent, res.new_a, res.new_b, timescale="slow")
        engine.pager.synchronize()

        logits_after = engine.forward_batch([parent, sibling], probe.repeat(2, 1))
        # Forked sibling MUST remain bit-identical (atomic swap did not touch shared old pages).
        assert torch.equal(logits_after[1], logits_before[1])
        # Parent now reflects the worker-consolidated weights via Triton SGMV.
        parent_loss = F.cross_entropy(
            logits_after[0].float().reshape(-1, cfg.vocab_size), targets.reshape(-1)
        ).item()
        assert parent_loss < res.loss_before * 0.6
    finally:
        worker.close()
        engine.close()

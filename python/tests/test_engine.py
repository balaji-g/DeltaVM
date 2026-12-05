# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_online_fast_weight_learning_and_cow_fork_isolation() -> None:
    """Online TTT-style updates reduce loss on a private sequence while CoW-isolating forks."""
    import torch.nn.functional as F
    from deltavm.runtime.engine import DeltaVMEngine, ModelConfig

    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=256, hidden_size=256, num_layers=4, num_heads=4, ffn_mult=2)
    engine = DeltaVMEngine(cfg, rank=8, alpha=16.0, hbm_agent_capacity=8, host_agent_capacity=16)
    try:
        parent = engine.create_agent("fast")
        sibling = engine.fork_agent(parent)

        seq_a = torch.randint(0, cfg.vocab_size, (1, 24), device="cuda")
        probe = seq_a[:, :-1]
        targets = seq_a[:, 1:]

        # Before any update, parent and forked sibling produce bit-identical logits.
        logits_before = engine.forward_batch([parent, sibling], probe.repeat(2, 1))
        assert torch.equal(logits_before[0], logits_before[1])

        # Online fast-weight update on `parent` triggers CoW and reduces loss on seq_a.
        loss_before, loss_after = engine.update_agent(parent, seq_a, lr=5e-2, steps=10)
        assert loss_after < loss_before * 0.6, f"expected loss drop: {loss_before} -> {loss_after}"
        assert engine.pager.cow_copies == engine.slots_per_agent

        # Re-evaluate [parent, sibling] in a single batched Triton SGMV pass.
        logits_after = engine.forward_batch([parent, sibling], probe.repeat(2, 1))
        # Sibling must remain bit-identical to pre-update (zero cross-agent leakage).
        assert torch.equal(logits_after[1], logits_before[1])
        # Parent loss on seq_a via Triton SGMV forward must reflect the learned fast weights.
        parent_loss_sgmv = F.cross_entropy(
            logits_after[0].float().reshape(-1, cfg.vocab_size), targets.reshape(-1)
        ).item()
        assert parent_loss_sgmv < loss_before * 0.6

        # Branch `parent` into two independent speculative timelines and diverge both.
        branch_x = engine.fork_agent(parent)
        branch_y = engine.fork_agent(parent)
        seq_x = torch.randint(0, cfg.vocab_size, (1, 16), device="cuda")
        seq_y = torch.randint(0, cfg.vocab_size, (1, 16), device="cuda")

        lx0, lx1 = engine.update_agent(branch_x, seq_x, lr=5e-2, steps=6)
        ly0, ly1 = engine.update_agent(branch_y, seq_y, lr=5e-2, steps=6)
        assert lx1 < lx0
        assert ly1 < ly0

        # Parent stays untouched after both children diverge.
        logits_check = engine.forward_batch([parent, branch_x, branch_y], probe.repeat(3, 1))
        assert torch.equal(logits_check[0], logits_after[0])
        assert not torch.equal(logits_check[1], logits_check[2])
    finally:
        engine.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_dual_queue_scheduler_co_executes_decode_and_updates() -> None:
    """Priority decode preempts updates; oversized updates chunk cleanly across idle ticks."""
    from deltavm.runtime.engine import DeltaVMEngine, ModelConfig

    torch.manual_seed(1)
    cfg = ModelConfig(vocab_size=128, hidden_size=256, num_layers=2, num_heads=4, ffn_mult=2)
    engine = DeltaVMEngine(
        cfg,
        rank=8,
        hbm_agent_capacity=8,
        host_agent_capacity=16,
        max_decode_batch=4,
        max_update_tokens_per_tick=16,
    )
    try:
        agents = [engine.create_agent("fast") for _ in range(4)]

        # Submit an oversized 30-token update (splits into 2 chunks) + 4 decode requests.
        update_seq = torch.randint(0, cfg.vocab_size, (1, 30), device="cuda")
        engine.submit_update(agents[0], update_seq, deadline_ticks_from_now=5, lr=0.1, steps=3)
        for aid in agents:
            engine.submit_decode(aid, torch.randint(0, cfg.vocab_size, (1, 1), device="cuda"))

        # Tick 1: priority decode batch of 4 runs first.
        m1 = engine.step()
        assert m1.kind == "decode"
        assert m1.batch_size == 4
        assert m1.logits is not None and m1.logits.shape == (4, 1, cfg.vocab_size)

        # Ticks 2 & 3: idle bubbles drain both chunks of the split update.
        m2 = engine.step()
        assert m2.kind == "update"
        assert m2.loss_before is not None and m2.loss_after is not None

        m3 = engine.step()
        assert m3.kind == "update"

        m4 = engine.step()
        assert m4.kind == "idle"
    finally:
        engine.close()

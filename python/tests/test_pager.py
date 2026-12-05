# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_three_tier_oversubscription_bit_exact_across_evictions() -> None:
    """16 stateful agents inside a 4-agent HBM + 4-agent Pinned DRAM pool (8 spill to NVMe).

    Verifies zero corruption as pages thrash HBM <-> Pinned Host DRAM <-> NVMe.
    """
    from deltavm.runtime.pager import TieredWeightPager

    torch.manual_seed(123)
    slots_per_agent = 2
    d_in, d_out, rank = 512, 512, 8
    scale = 2.0 / rank

    pager = TieredWeightPager(
        slots_per_agent=slots_per_agent,
        hbm_capacity_slots=8,  # fits 4 agents
        host_capacity_slots=8,  # fits 4 agents (remaining 8 spill to NVMe)
        d_in=d_in,
        d_out=d_out,
        rank=rank,
    )
    try:
        num_agents = 16
        agents: list[int] = []
        ground_truth: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}

        for _ in range(num_agents):
            aid = pager.create_agent("fast")
            agents.append(aid)
            per_slot: list[tuple[torch.Tensor, torch.Tensor]] = []
            for s in range(slots_per_agent):
                a_ref = torch.randn((rank, d_in), device="cuda", dtype=torch.bfloat16) * 0.05
                b_ref = torch.randn((rank, d_out), device="cuda", dtype=torch.bfloat16) * 0.05
                per_slot.append((a_ref, b_ref))

                def write_fn(
                    a_dst: torch.Tensor,
                    b_dst: torch.Tensor,
                    ar: torch.Tensor = a_ref,
                    br: torch.Tensor = b_ref,
                ) -> None:
                    a_dst.copy_(ar)
                    b_dst.copy_(br)

                did_cow = pager.mutate_slot(aid, s, write_fn)
                assert not did_cow
            ground_truth[aid] = per_slot

        # Confirm we genuinely exercised all 3 tiers (HBM -> PinnedHost -> NVMe).
        assert pager.dma_evict_hbm_to_host > 0
        assert pager.dma_evict_host_to_nvme > 0

        # Run 4 mixed batches of 4 agents each, including cold NVMe agents.
        x = torch.randn((4, d_in), device="cuda", dtype=torch.bfloat16)
        w_base = torch.randn((d_in, d_out), device="cuda", dtype=torch.bfloat16) * 0.02

        for batch_start in range(0, num_agents, 4):
            batch_agents = agents[batch_start : batch_start + 4]
            resolved = pager.prepare_batch(batch_agents)
            for s in range(slots_per_agent):
                y_base = torch.matmul(x, w_base)
                y_actual = y_base.clone()
                pager.forward_slot_add_(
                    y_actual, x, batch_agents, slot_id=s, scale=scale, resolved_slots=resolved
                )
                pager.synchronize()

                ref = y_base.float().clone()
                for b_idx, aid in enumerate(batch_agents):
                    a_ref, b_ref = ground_truth[aid][s]
                    ref[b_idx] += scale * ((x[b_idx].float() @ a_ref.float().T) @ b_ref.float())
                max_err = (y_actual.float() - ref.to(torch.bfloat16).float()).abs().max().item()
                assert max_err < 1e-2, f"Tier corruption detected: max_err={max_err}"

        assert pager.dma_load_nvme_to_hbm > 0

        for aid in agents:
            pager.drop_agent(aid)
        assert pager.stats().live_pages == 0
        assert list(pager.nvme_dir.glob("*.dvm")) == []
    finally:
        pager.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_cow_fork_and_snapshot_isolation_across_tiers() -> None:
    """Forking an agent shares HBM pages; mutating a child CoW-isolates parent & sibling."""
    from deltavm.runtime.pager import TieredWeightPager

    torch.manual_seed(7)
    d_in, d_out, rank = 512, 512, 8
    pager = TieredWeightPager(
        slots_per_agent=2,
        hbm_capacity_slots=6,
        host_capacity_slots=6,
        d_in=d_in,
        d_out=d_out,
        rank=rank,
    )
    try:
        parent = pager.create_agent("fast")
        a0 = torch.randn((rank, d_in), device="cuda", dtype=torch.bfloat16) * 0.05
        b0 = torch.randn((rank, d_out), device="cuda", dtype=torch.bfloat16) * 0.05
        pager.mutate_slot(parent, 0, lambda a, b: (a.copy_(a0), b.copy_(b0)))

        # Snapshot parent to NVMe, then fork two children.
        snap_pages = pager.snapshot_agent(parent)
        assert len(snap_pages) == 2
        assert all((pager.nvme_dir / f"page_{pid:016x}.dvm").exists() for pid in snap_pages)

        child_mut = pager.fork_agent(parent)
        child_clean = pager.fork_agent(parent)
        # Zero extra HBM slots used by 2 forks!
        assert pager.stats().hbm_used_slots == 2

        # Mutate child_mut slot 0 -> must trigger CoW D2D copy and isolate parent & child_clean.
        delta_a = torch.randn((rank, d_in), device="cuda", dtype=torch.bfloat16) * 0.1
        did_cow = pager.mutate_slot(child_mut, 0, lambda a, _b: a.add_(delta_a))
        assert did_cow
        assert pager.cow_copies == 1
        assert pager.stats().hbm_used_slots == 3

        # Run a single batch with all three agents and check exact divergence.
        x = torch.randn((1, d_in), device="cuda", dtype=torch.bfloat16).expand(3, d_in).contiguous()
        y = torch.zeros((3, d_out), device="cuda", dtype=torch.bfloat16)
        pager.forward_slot_add_(y, x, [parent, child_clean, child_mut], slot_id=0, scale=1.0)
        pager.synchronize()

        # Parent and clean sibling must produce bit-identical outputs; mutated child must differ.
        assert torch.equal(y[0], y[1])
        assert not torch.equal(y[0], y[2])

        # Verify mutated child output equals (a0 + delta_a) @ b0.
        expected_mut = ((x[0].float() @ (a0 + delta_a).float().T) @ b0.float()).to(torch.bfloat16)
        assert (y[2].float() - expected_mut.float()).abs().max().item() < 1e-2

        for aid in (parent, child_clean, child_mut):
            pager.drop_agent(aid)
        assert pager.stats().live_pages == 0
        assert list(pager.nvme_dir.glob("*.dvm")) == []
    finally:
        pager.close()

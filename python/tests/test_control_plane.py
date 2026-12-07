# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

import pytest
from deltavm._core import DualQueueScheduler, SlabPager


def test_pyo3_slab_pager_three_tier_lifecycle() -> None:
    pager = SlabPager(slots_per_agent=2, hbm_capacity_slots=4, host_capacity_slots=2)

    a1, ops1, slots1 = pager.create_agent("fast")
    assert ops1 == []
    assert len(slots1) == 2

    a2, ops2, _ = pager.create_agent("fast")
    assert ops2 == []

    # a3 evicts a1 from HBM -> PinnedHost
    a3, ops3, _ = pager.create_agent("medium")
    assert len(ops3) == 2
    assert all(op.kind == "evict_hbm_to_host" for op in ops3)
    assert pager.slot_tier(a1, 0) == "pinned_host"

    # a4 cascades a1 from PinnedHost -> NVMe
    a4, ops4, _ = pager.create_agent("slow")
    assert any(op.kind == "evict_host_to_nvme" for op in ops4)
    assert pager.slot_tier(a1, 0) == "nvme"

    # Batch reload brings a1 back into HBM alongside a4
    plan = pager.prepare_batch([a1, a4])
    assert any(op.kind == "load_nvme_to_hbm" for op in plan.dma_ops)
    assert len(plan.agent_hbm_slots) == 2
    assert pager.slot_tier(a1, 0) == "hbm"

    # Fork + CoW write isolation
    a4_child = pager.fork_agent(a4)
    wplan = pager.prepare_write(a4_child, 0)
    assert wplan.cow_copy is not None
    assert wplan.cow_copy.src_hbm_slot != wplan.cow_copy.dst_hbm_slot

    for aid in (a1, a2, a3, a4, a4_child):
        pager.drop_agent(aid)
    stats = pager.stats()
    assert stats.live_pages == 0
    assert stats.hbm_used_slots == 0
    assert stats.host_used_slots == 0
    assert stats.nvme_pages == 0


def test_pyo3_dual_queue_scheduler() -> None:
    sched = DualQueueScheduler(max_decode_batch=2, max_update_tokens_per_tick=512)
    sched.enqueue_update(job_id=1, agent_id=10, chunk_tokens=800, deadline_tick=3, timescale="fast")
    sched.enqueue_decode(request_id=100, agent_id=10, num_tokens=1)

    kind, payload = sched.next_step()
    assert kind == "decode"
    assert payload == [(100, 10, 1)]

    # Idle bubble runs chunked update (512 then 288)
    kind, payload = sched.next_step()
    assert kind == "update"
    assert payload[2] == 512

    kind, payload = sched.next_step()
    assert kind == "update"
    assert payload[2] == 288

    kind, payload = sched.next_step()
    assert kind == "idle"
    assert payload is None


def test_pyo3_invalid_timescale_raises() -> None:
    pager = SlabPager(1, 2, 2)
    with pytest.raises(ValueError, match="invalid timescale"):
        pager.create_agent("ultra_fast")


def test_pyo3_replace_agent_pages_preserves_cow_forks() -> None:
    pager = SlabPager(slots_per_agent=2, hbm_capacity_slots=6, host_capacity_slots=4)
    a1, _, _ = pager.create_agent("slow")
    a2, _, _ = pager.create_agent("slow")
    a2_fork = pager.fork_agent(a2)

    r1 = pager.replace_agent_pages(a1, "slow")
    assert len(r1.freed_pages) == 2
    assert len(r1.new_hbm_slots) == 2

    # Replacing forked a2 must keep shared pages alive for a2_fork.
    r2 = pager.replace_agent_pages(a2, "slow")
    assert len(r2.freed_pages) == 0
    assert len(r2.new_hbm_slots) == 2
    assert pager.slot_tier(a2_fork, 0) == "hbm"

    for aid in (a1, a2, a2_fork):
        pager.drop_agent(aid)
    assert pager.stats().live_pages == 0

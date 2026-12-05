// Copyright 2026 balaji-g
// SPDX-License-Identifier: Apache-2.0

//! Phase 0 Control-Plane Microbenchmark:
//! Measures `WeightPageTable` `fork_agent()`, CoW `begin_write()`,
//! `evict_lru_hbm_page()`, and `drop_agent()` latency at 10,000 simulated agents.

use std::time::Instant;

use deltavm_core::{MemoryTier, SlotId, TimescaleClass, WeightPageTable, WriteAction};

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn percentile_ns(sorted_ns: &[u128], p: f64) -> f64 {
    if sorted_ns.is_empty() {
        return 0.0;
    }
    let idx = ((sorted_ns.len() - 1) as f64 * p).round() as usize;
    sorted_ns[idx.min(sorted_ns.len() - 1)] as f64
}

#[allow(clippy::cast_precision_loss)]
fn summarize(label: &str, samples_ns: &mut [u128]) {
    samples_ns.sort_unstable();
    let sum: u128 = samples_ns.iter().sum();
    let mean_us = (sum as f64) / (samples_ns.len() as f64) / 1_000.0;
    let p50_us = percentile_ns(samples_ns, 0.50) / 1_000.0;
    let p99_us = percentile_ns(samples_ns, 0.99) / 1_000.0;
    let max_us = (*samples_ns.last().unwrap_or(&0) as f64) / 1_000.0;
    println!(
        "{label:<28} | n={:<6} | mean={mean_us:>7.3} us | p50={p50_us:>7.3} us | p99={p99_us:>7.3} us | max={max_us:>8.3} us",
        samples_ns.len()
    );
}

fn main() {
    const PAGE_SIZE: usize = 256 * 1024; // 256 KiB per slot
    const SLOTS_PER_AGENT: u32 = 36; // 9 MiB per agent (RFC-001 3B example)
    const NUM_FORKS: usize = 10_000;
    const NUM_COW_WRITES: usize = 5_000;
    const NUM_EVICTIONS: usize = 500;
    const HBM_BUDGET: usize = 16 * 1024 * 1024 * 1024; // 16 GiB logical pool for test

    println!("=== DeltaVM Phase 0: WeightPageTable Control-Plane Benchmark ===");
    println!(
        "Config: page_size={} KiB | slots/agent={} ({} MiB/agent) | agents={}",
        PAGE_SIZE / 1024,
        SLOTS_PER_AGENT,
        (PAGE_SIZE * SLOTS_PER_AGENT as usize) / (1024 * 1024),
        NUM_FORKS + 1
    );

    let mut pt = WeightPageTable::new(PAGE_SIZE, HBM_BUDGET);
    let root = pt
        .create_agent(SLOTS_PER_AGENT, TimescaleClass::Fast, MemoryTier::Hbm)
        .expect("create root agent");

    // 1. Fork 10,000 agents from root (O(slots) CoW refcount bump, zero tensor copy).
    let mut fork_ns = Vec::with_capacity(NUM_FORKS);
    let mut agents = Vec::with_capacity(NUM_FORKS);
    for _ in 0..NUM_FORKS {
        let t0 = Instant::now();
        let child = pt.fork_agent(root).expect("fork agent");
        fork_ns.push(t0.elapsed().as_nanos());
        agents.push(child);
    }

    // 2. Trigger 5,000 CoW page faults across distinct forked agents.
    let mut cow_ns = Vec::with_capacity(NUM_COW_WRITES);
    for (i, &agent) in agents.iter().take(NUM_COW_WRITES).enumerate() {
        let slot = SlotId(u32::try_from(i % (SLOTS_PER_AGENT as usize)).unwrap_or(0));
        let t0 = Instant::now();
        let action = pt.begin_write(agent, slot).expect("begin_write");
        cow_ns.push(t0.elapsed().as_nanos());
        assert!(matches!(action, WriteAction::CopyOnWrite { .. }));
    }

    // 3. Touch active agents and benchmark LRU eviction from HBM to PinnedHost.
    let mut evict_ns = Vec::with_capacity(NUM_EVICTIONS);
    for _ in 0..NUM_EVICTIONS {
        let t0 = Instant::now();
        let evicted = pt.evict_lru_hbm_page(MemoryTier::PinnedHost);
        evict_ns.push(t0.elapsed().as_nanos());
        assert!(evicted.is_some());
    }

    // 4. Drop all 10,000 forked agents and measure reclamation latency.
    let mut drop_ns = Vec::with_capacity(NUM_FORKS);
    for agent in agents {
        let t0 = Instant::now();
        let _ = pt.drop_agent(agent).expect("drop agent");
        drop_ns.push(t0.elapsed().as_nanos());
    }

    summarize("fork_agent (36 slots)", &mut fork_ns);
    summarize("begin_write (CoW fault)", &mut cow_ns);
    summarize("evict_lru_hbm_page (5k+ pg)", &mut evict_ns);
    summarize("drop_agent (reclaim)", &mut drop_ns);
    println!(
        "Post-reclaim live_pages={} (expected {}) | hbm_used={} KiB",
        pt.live_page_count(),
        SLOTS_PER_AGENT,
        pt.hbm_used_bytes() / 1024
    );
}

// Copyright 2026 balaji-g
// SPDX-License-Identifier: Apache-2.0

use std::time::Instant;

use deltavm_core::{
    DecodeJob, DualQueueScheduler, MemoryTier, ScheduledWork, SchedulerConfig, SlotId,
    TimescaleClass, UpdateJob, WeightPageTable, WriteAction,
};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("selftest") => run_selftest(),
        _ => print_usage(),
    }
}

fn print_usage() {
    println!("DeltaVM {}", env!("CARGO_PKG_VERSION"));
    println!("Mutable-Weight Inference Hypervisor & Zero-Text Latent Transport");
    println!();
    println!("Usage:");
    println!("  deltavm selftest    Run control-plane page-table & scheduler verification");
}

fn run_selftest() {
    const PAGE_SIZE: usize = 256 * 1024; // 256 KiB per slot
    const SLOTS: u32 = 36; // e.g., 36 transformer layers = 9 MiB / agent
    const HBM_BUDGET: usize = 2 * 1024 * 1024 * 1024; // 2 GiB hot pool

    let start = Instant::now();
    let mut pt = WeightPageTable::new(PAGE_SIZE, HBM_BUDGET);

    let root = pt
        .create_agent(SLOTS, TimescaleClass::Fast, MemoryTier::Hbm)
        .expect("create root agent");

    // Fork 64 parallel speculative agent branches at zero tensor-copy cost.
    let mut branches = Vec::with_capacity(64);
    for _ in 0..64 {
        branches.push(pt.fork_agent(root).expect("fork agent"));
    }
    let after_fork_bytes = pt.hbm_used_bytes();

    // Mutate slot 0 on branch 0 -> triggers single-page CoW fault.
    let cow = pt.begin_write(branches[0], SlotId(0)).expect("begin_write");
    assert!(matches!(cow, WriteAction::CopyOnWrite { .. }));

    let mut sched = DualQueueScheduler::new(SchedulerConfig::default());
    sched.enqueue_update(UpdateJob {
        job_id: 1,
        agent_id: branches[0],
        timescale: TimescaleClass::Fast,
        chunk_tokens: 1024,
        deadline_tick: 5,
    });
    sched.enqueue_decode(DecodeJob {
        request_id: 1,
        agent_id: root,
        num_tokens: 1,
    });

    let first = sched.next_step();
    assert!(matches!(first, ScheduledWork::DecodeBatch(_)));

    let elapsed = start.elapsed();
    println!(
        "DeltaVM selftest passed in {:?} | agents={} | hbm_after_64_forks={} MiB | hbm_after_1_cow={} KiB",
        elapsed,
        pt.agent_count(),
        after_fork_bytes / (1024 * 1024),
        pt.hbm_used_bytes() / 1024,
    );
}

// Copyright 2026 balaji-g
// SPDX-License-Identifier: Apache-2.0

//! Core control-plane primitives for DeltaVM:
//! - Virtual weight memory page table with copy-on-write (`fork`) semantics.
//! - Multi-timescale residency tiers inspired by Continuum Memory Systems.
//! - Dual-queue scheduler balancing latency-critical decode against
//!   deadline-flexible online and sleep-consolidation weight updates.

pub mod page_table;
pub mod scheduler;
pub mod slab;
pub mod types;

pub use page_table::{PageTableError, WeightPageTable, WriteAction};
pub use scheduler::{DecodeJob, DualQueueScheduler, ScheduledWork, SchedulerConfig, UpdateJob};
pub use slab::{
    BatchPlan, CowCopyOp, DmaOp, ReclaimReport, ReplacePagesPlan, SlabError, SlabPager, SlabStats,
    SnapshotPageLoc, WriteStepPlan,
};
pub use types::{AgentId, MemoryTier, PageMeta, SlotId, TimescaleClass, WeightPageId};

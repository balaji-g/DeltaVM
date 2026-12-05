// Copyright 2026 balaji-g
// SPDX-License-Identifier: Apache-2.0

use std::fmt;

/// Unique identifier for a stateful agent managed by DeltaVM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AgentId(pub u64);

/// Unique identifier for a physical fixed-shape fast-weight delta page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct WeightPageId(pub u64);

/// Logical weight slot index within an agent (e.g., layer + projection group).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SlotId(pub u32);

/// Physical storage tier where a weight page currently resides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryTier {
    /// L0: GPU HBM / VRAM hot page pool.
    Hbm,
    /// L1: Pinned host DRAM warm pool (streamed over PCIe DMA).
    PinnedHost,
    /// L2: Local NVMe cold snapshot store.
    Nvme,
    /// Phase 2 (`latentsock`): Peer GPU HBM reachable over CUDA IPC / RDMA.
    PeerGpu { device_id: u32 },
}

/// Update-frequency class inspired by Continuum Memory Systems.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TimescaleClass {
    /// High-frequency online session memory updated per turn or chunk.
    Fast,
    /// Medium-frequency working memory updated during periodic idle bursts.
    Medium,
    /// Low-frequency consolidated weights updated during background sleep passes.
    Slow,
}

/// Control-plane metadata for a physical weight page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageMeta {
    pub id: WeightPageId,
    pub tier: MemoryTier,
    pub timescale: TimescaleClass,
    pub size_bytes: usize,
    pub refcount: usize,
    pub last_access_tick: u64,
    pub immutable: bool,
}

impl fmt::Display for AgentId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "agent:{}", self.0)
    }
}

impl fmt::Display for WeightPageId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "page:{}", self.0)
    }
}

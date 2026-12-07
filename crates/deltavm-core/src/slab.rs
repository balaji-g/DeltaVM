// Copyright 2026 balaji-g
// SPDX-License-Identifier: Apache-2.0

//! Physical slot allocator and coarse-grained execution-plan generator (`SlabPager`).
//!
//! `SlabPager` bridges DeltaVM's logical virtual weight page table to physical
//! GPU HBM slabs (`0..hbm_slots`), pinned host DRAM slabs (`0..host_slots`),
//! and L2 NVMe cold storage. Rust owns zero raw GPU pointers (`forbid(unsafe_code)`);
//! instead, every control-plane call returns a flat, deterministic list of integer
//! `DmaOp` and `CowCopyOp` instructions executed asynchronously by the CUDA/Triton
//! execution plane.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;

use crate::types::{AgentId, MemoryTier, SlotId, TimescaleClass, WeightPageId};

/// Errors produced by [`SlabPager`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlabError {
    AgentNotFound(AgentId),
    SlotOutOfBounds {
        slot: SlotId,
        num_slots: u32,
    },
    BatchExceedsHbmCapacity {
        needed_pages: usize,
        hbm_slots: usize,
    },
    HostTierExhausted,
}

impl fmt::Display for SlabError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AgentNotFound(id) => write!(f, "agent not found: {id}"),
            Self::SlotOutOfBounds { slot, num_slots } => {
                write!(f, "slot {} out of bounds (num_slots={num_slots})", slot.0)
            }
            Self::BatchExceedsHbmCapacity {
                needed_pages,
                hbm_slots,
            } => write!(
                f,
                "batch requires {needed_pages} distinct pages, exceeding HBM pool capacity of {hbm_slots} slots"
            ),
            Self::HostTierExhausted => write!(
                f,
                "pinned host staging tier has no free or evictable slots available"
            ),
        }
    }
}

impl std::error::Error for SlabError {}

/// Coarse-grained DMA transfer emitted by [`SlabPager`] for the execution plane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DmaOp {
    /// Async D2H copy from L0 HBM slab slot to L1 pinned host slab slot.
    EvictHbmToHost {
        page_id: WeightPageId,
        hbm_slot: u32,
        host_slot: u32,
    },
    /// Persist L1 pinned host slab slot to L2 NVMe store and release `host_slot`.
    EvictHostToNvme {
        page_id: WeightPageId,
        host_slot: u32,
    },
    /// Async H2D copy from L1 pinned host slab slot into L0 HBM slab slot.
    LoadHostToHbm {
        page_id: WeightPageId,
        host_slot: u32,
        hbm_slot: u32,
    },
    /// Read L2 NVMe cold page into L1 pinned host staging slot, then copy to L0 HBM.
    LoadNvmeToHbm {
        page_id: WeightPageId,
        staging_host_slot: u32,
        hbm_slot: u32,
    },
}

/// Device-to-device copy emitted when a shared or immutable page faults on write (CoW).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CowCopyOp {
    pub src_page: WeightPageId,
    pub dst_page: WeightPageId,
    pub src_hbm_slot: u32,
    pub dst_hbm_slot: u32,
}

/// Plan returned by [`SlabPager::prepare_batch`] so the execution plane can
/// prefetch missing pages on `dma_stream` and launch SGMV kernels on `compute_stream`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchPlan {
    /// Ordered DMA operations to execute before launching forward kernels.
    pub dma_ops: Vec<DmaOp>,
    /// Resolved L0 HBM slab indices for each requested agent (`agent_idx -> slot_idx -> hbm_slot`).
    pub agent_hbm_slots: Vec<Vec<u32>>,
}

/// Plan returned by [`SlabPager::prepare_write`] prior to mutating a single slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteStepPlan {
    pub dma_ops: Vec<DmaOp>,
    pub cow_copy: Option<CowCopyOp>,
    pub target_page: WeightPageId,
    pub target_hbm_slot: u32,
}

/// Physical location of a page at snapshot time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotPageLoc {
    pub page_id: WeightPageId,
    pub tier: MemoryTier,
    pub hbm_slot: Option<u32>,
    pub host_slot: Option<u32>,
}

/// Result of dropping an agent and reclaiming unreferenced pages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReclaimReport {
    pub freed_pages: Vec<WeightPageId>,
    pub nvme_pages_to_delete: Vec<WeightPageId>,
}

/// Plan returned by [`SlabPager::replace_agent_pages`] when atomically swapping
/// in externally consolidated weights (e.g., from a background consolidation worker
/// over `latentsock` CUDA IPC / RDMA).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplacePagesPlan {
    /// DMA evictions needed to free HBM slots for the incoming weight pages.
    pub dma_ops: Vec<DmaOp>,
    /// Fresh L0 HBM slab slots where the execution plane must copy incoming pages.
    pub new_hbm_slots: Vec<u32>,
    /// Old physical page IDs whose refcount dropped to zero and were reclaimed.
    pub freed_pages: Vec<WeightPageId>,
    /// Reclaimed page IDs that also have L2 NVMe files to delete.
    pub nvme_pages_to_delete: Vec<WeightPageId>,
}

/// Snapshot of current slab utilization for metrics and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlabStats {
    pub agent_count: usize,
    pub live_pages: usize,
    pub hbm_used_slots: usize,
    pub hbm_capacity_slots: usize,
    pub host_used_slots: usize,
    pub host_capacity_slots: usize,
    pub nvme_pages: usize,
}

#[derive(Debug, Clone)]
struct PhysicalPage {
    tier: MemoryTier,
    hbm_slot: Option<u32>,
    host_slot: Option<u32>,
    timescale: TimescaleClass,
    refcount: usize,
    last_access_tick: u64,
    immutable: bool,
    on_nvme: bool,
}

/// Tiered virtual-weight slab manager across L0 HBM, L1 pinned host DRAM, and L2 NVMe.
#[derive(Debug)]
pub struct SlabPager {
    slots_per_agent: u32,
    hbm_capacity: usize,
    host_capacity: usize,
    hbm_free: Vec<u32>,
    host_free: Vec<u32>,
    next_agent_id: u64,
    next_page_id: u64,
    tick: u64,
    agents: HashMap<AgentId, Vec<WeightPageId>>,
    pages: HashMap<WeightPageId, PhysicalPage>,
    hbm_lru: BTreeSet<(u64, WeightPageId)>,
    host_lru: BTreeSet<(u64, WeightPageId)>,
    nvme_count: usize,
}

impl SlabPager {
    /// Create a new tiered slab pager.
    ///
    /// * `slots_per_agent`: Number of logical weight slots per agent (e.g., layers).
    /// * `hbm_capacity_slots`: Total physical slots pre-allocated in GPU VRAM.
    /// * `host_capacity_slots`: Total physical slots pre-allocated in pinned host RAM.
    pub fn new(slots_per_agent: u32, hbm_capacity_slots: u32, host_capacity_slots: u32) -> Self {
        assert!(slots_per_agent > 0, "slots_per_agent must be > 0");
        assert!(
            hbm_capacity_slots >= slots_per_agent,
            "hbm_capacity_slots must fit at least one agent"
        );
        assert!(
            host_capacity_slots >= 1,
            "host_capacity_slots must have at least 1 staging slot"
        );

        let hbm_free = (0..hbm_capacity_slots).rev().collect();
        let host_free = (0..host_capacity_slots).rev().collect();

        Self {
            slots_per_agent,
            hbm_capacity: hbm_capacity_slots as usize,
            host_capacity: host_capacity_slots as usize,
            hbm_free,
            host_free,
            next_agent_id: 1,
            next_page_id: 1,
            tick: 0,
            agents: HashMap::new(),
            pages: HashMap::new(),
            hbm_lru: BTreeSet::new(),
            host_lru: BTreeSet::new(),
            nvme_count: 0,
        }
    }

    pub fn slots_per_agent(&self) -> u32 {
        self.slots_per_agent
    }

    pub fn stats(&self) -> SlabStats {
        SlabStats {
            agent_count: self.agents.len(),
            live_pages: self.pages.len(),
            hbm_used_slots: self.hbm_capacity - self.hbm_free.len(),
            hbm_capacity_slots: self.hbm_capacity,
            host_used_slots: self.host_capacity - self.host_free.len(),
            host_capacity_slots: self.host_capacity,
            nvme_pages: self.nvme_count,
        }
    }

    /// Create a fresh agent with zero-initialized private pages resident in L0 HBM.
    /// Evicts LRU pages to L1 pinned host DRAM (and cascading to L2 NVMe) if HBM is full.
    pub fn create_agent(
        &mut self,
        timescale: TimescaleClass,
    ) -> Result<(AgentId, Vec<DmaOp>, Vec<u32>), SlabError> {
        let mut dma_ops = Vec::new();
        let mut pinned = HashSet::with_capacity(self.slots_per_agent as usize);
        let mut page_ids = Vec::with_capacity(self.slots_per_agent as usize);
        let mut hbm_slots = Vec::with_capacity(self.slots_per_agent as usize);

        for _ in 0..self.slots_per_agent {
            let hbm_slot = self.acquire_hbm_slot(&pinned, &mut dma_ops)?;
            let now = self.advance_tick();
            let page_id = WeightPageId(self.next_page_id);
            self.next_page_id += 1;

            self.pages.insert(
                page_id,
                PhysicalPage {
                    tier: MemoryTier::Hbm,
                    hbm_slot: Some(hbm_slot),
                    host_slot: None,
                    timescale,
                    refcount: 1,
                    last_access_tick: now,
                    immutable: false,
                    on_nvme: false,
                },
            );
            self.hbm_lru.insert((now, page_id));
            pinned.insert(page_id);
            page_ids.push(page_id);
            hbm_slots.push(hbm_slot);
        }

        let agent_id = AgentId(self.next_agent_id);
        self.next_agent_id += 1;
        self.agents.insert(agent_id, page_ids);
        Ok((agent_id, dma_ops, hbm_slots))
    }

    /// O(slots) copy-on-write fork. Zero GPU or host bytes are copied.
    pub fn fork_agent(&mut self, parent: AgentId) -> Result<AgentId, SlabError> {
        let parent_pages = self
            .agents
            .get(&parent)
            .ok_or(SlabError::AgentNotFound(parent))?
            .clone();

        for &page_id in &parent_pages {
            if let Some(page) = self.pages.get_mut(&page_id) {
                page.refcount += 1;
            }
            self.touch_page(page_id);
        }

        let child_id = AgentId(self.next_agent_id);
        self.next_agent_id += 1;
        self.agents.insert(child_id, parent_pages);
        Ok(child_id)
    }

    /// Mark an agent's pages immutable for snapshotting and return their current physical locations.
    pub fn snapshot_agent(&mut self, agent: AgentId) -> Result<Vec<SnapshotPageLoc>, SlabError> {
        let pages = self
            .agents
            .get(&agent)
            .ok_or(SlabError::AgentNotFound(agent))?
            .clone();

        let mut locs = Vec::with_capacity(pages.len());
        for page_id in pages {
            if let Some(page) = self.pages.get_mut(&page_id) {
                page.immutable = true;
                if !page.on_nvme {
                    page.on_nvme = true;
                    self.nvme_count += 1;
                }
                locs.push(SnapshotPageLoc {
                    page_id,
                    tier: page.tier,
                    hbm_slot: page.hbm_slot,
                    host_slot: page.host_slot,
                });
            }
        }
        Ok(locs)
    }

    /// Ensure all pages for the requested batch of agents are resident in L0 HBM.
    ///
    /// Pages required by this batch are pinned during eviction so no page in the
    /// batch can ever thrash another page in the same batch.
    pub fn prepare_batch(&mut self, agents: &[AgentId]) -> Result<BatchPlan, SlabError> {
        let mut per_agent_pages = Vec::with_capacity(agents.len());
        let mut pinned = HashSet::new();

        for &agent in agents {
            let pages = self
                .agents
                .get(&agent)
                .ok_or(SlabError::AgentNotFound(agent))?
                .clone();
            for &p in &pages {
                pinned.insert(p);
            }
            per_agent_pages.push(pages);
        }

        if pinned.len() > self.hbm_capacity {
            return Err(SlabError::BatchExceedsHbmCapacity {
                needed_pages: pinned.len(),
                hbm_slots: self.hbm_capacity,
            });
        }

        let mut dma_ops = Vec::new();
        let mut agent_hbm_slots = Vec::with_capacity(agents.len());

        for pages in per_agent_pages {
            let mut slots = Vec::with_capacity(pages.len());
            for page_id in pages {
                let hbm_slot = self.ensure_page_in_hbm(page_id, &pinned, &mut dma_ops)?;
                slots.push(hbm_slot);
            }
            agent_hbm_slots.push(slots);
        }

        Ok(BatchPlan {
            dma_ops,
            agent_hbm_slots,
        })
    }

    /// Prepare a logical slot of an agent for in-place mutation or copy-on-write fork fault.
    pub fn prepare_write(
        &mut self,
        agent: AgentId,
        slot: SlotId,
    ) -> Result<WriteStepPlan, SlabError> {
        let old_page_id = {
            let pages = self
                .agents
                .get(&agent)
                .ok_or(SlabError::AgentNotFound(agent))?;
            let idx = slot.0 as usize;
            if idx >= pages.len() {
                return Err(SlabError::SlotOutOfBounds {
                    slot,
                    num_slots: self.slots_per_agent,
                });
            }
            pages[idx]
        };

        let mut pinned = HashSet::with_capacity(1);
        pinned.insert(old_page_id);
        let mut dma_ops = Vec::new();
        let src_hbm_slot = self.ensure_page_in_hbm(old_page_id, &pinned, &mut dma_ops)?;

        let (needs_cow, timescale) = {
            let page = &self.pages[&old_page_id];
            (page.refcount > 1 || page.immutable, page.timescale)
        };

        if !needs_cow {
            return Ok(WriteStepPlan {
                dma_ops,
                cow_copy: None,
                target_page: old_page_id,
                target_hbm_slot: src_hbm_slot,
            });
        }

        // CoW fault: keep `old_page_id` pinned in HBM while allocating a fresh destination slot.
        let dst_hbm_slot = self.acquire_hbm_slot(&pinned, &mut dma_ops)?;
        let now = self.advance_tick();
        let dst_page = WeightPageId(self.next_page_id);
        self.next_page_id += 1;

        self.pages.insert(
            dst_page,
            PhysicalPage {
                tier: MemoryTier::Hbm,
                hbm_slot: Some(dst_hbm_slot),
                host_slot: None,
                timescale,
                refcount: 1,
                last_access_tick: now,
                immutable: false,
                on_nvme: false,
            },
        );
        self.hbm_lru.insert((now, dst_page));

        // Decrement refcount on `old_page_id` only after `src_hbm_slot` is captured in CowCopyOp.
        // Note: if `old_page_id` was immutable with refcount == 1, its slot is freed after copy.
        let src_freed_nvme = self.decrement_refcount(old_page_id);
        let _ = src_freed_nvme;

        if let Some(pages) = self.agents.get_mut(&agent) {
            pages[slot.0 as usize] = dst_page;
        }

        Ok(WriteStepPlan {
            dma_ops,
            cow_copy: Some(CowCopyOp {
                src_page: old_page_id,
                dst_page,
                src_hbm_slot,
                dst_hbm_slot,
            }),
            target_page: dst_page,
            target_hbm_slot: dst_hbm_slot,
        })
    }

    /// Atomically replace all logical slots of `agent` with fresh private HBM pages.
    ///
    /// Used when an asynchronous consolidation worker delivers newly computed weights
    /// over `latentsock` (CUDA IPC / RDMA):
    /// * Any CoW-forked children sharing `agent`'s old pages remain completely untouched
    ///   (their refcounts stay `>= 1`).
    /// * Any old pages uniquely owned by `agent` are reclaimed immediately.
    pub fn replace_agent_pages(
        &mut self,
        agent: AgentId,
        timescale: TimescaleClass,
    ) -> Result<ReplacePagesPlan, SlabError> {
        let old_pages = self
            .agents
            .get(&agent)
            .ok_or(SlabError::AgentNotFound(agent))?
            .clone();

        // First allocate fresh HBM slots for the incoming pages while pinning both
        // the newly allocated slots and any old pages that are still shared by forks.
        let mut pinned = HashSet::with_capacity(self.slots_per_agent as usize * 2);
        for &p in &old_pages {
            if self.pages.get(&p).is_some_and(|meta| meta.refcount > 1) {
                pinned.insert(p);
            }
        }

        // Reclaim uniquely owned old pages first so we reuse their HBM/host slots
        // without unnecessary evictions!
        let mut freed_pages = Vec::new();
        let mut nvme_pages_to_delete = Vec::new();
        for &old_p in &old_pages {
            if let Some(was_on_nvme) = self.decrement_refcount(old_p) {
                freed_pages.push(old_p);
                if was_on_nvme {
                    nvme_pages_to_delete.push(old_p);
                }
            }
        }

        let mut dma_ops = Vec::new();
        let mut new_pages = Vec::with_capacity(self.slots_per_agent as usize);
        let mut new_hbm_slots = Vec::with_capacity(self.slots_per_agent as usize);

        for _ in 0..self.slots_per_agent {
            let hbm_slot = self.acquire_hbm_slot(&pinned, &mut dma_ops)?;
            let now = self.advance_tick();
            let page_id = WeightPageId(self.next_page_id);
            self.next_page_id += 1;

            self.pages.insert(
                page_id,
                PhysicalPage {
                    tier: MemoryTier::Hbm,
                    hbm_slot: Some(hbm_slot),
                    host_slot: None,
                    timescale,
                    refcount: 1,
                    last_access_tick: now,
                    immutable: false,
                    on_nvme: false,
                },
            );
            self.hbm_lru.insert((now, page_id));
            pinned.insert(page_id);
            new_pages.push(page_id);
            new_hbm_slots.push(hbm_slot);
        }

        if let Some(slots) = self.agents.get_mut(&agent) {
            *slots = new_pages;
        }

        Ok(ReplacePagesPlan {
            dma_ops,
            new_hbm_slots,
            freed_pages,
            nvme_pages_to_delete,
        })
    }

    /// Drop an agent, freeing physical HBM/host slots for any unreferenced pages.
    pub fn drop_agent(&mut self, agent: AgentId) -> Result<ReclaimReport, SlabError> {
        let pages = self
            .agents
            .remove(&agent)
            .ok_or(SlabError::AgentNotFound(agent))?;

        let mut freed_pages = Vec::new();
        let mut nvme_pages_to_delete = Vec::new();

        for page_id in pages {
            if let Some(was_on_nvme) = self.decrement_refcount(page_id) {
                freed_pages.push(page_id);
                if was_on_nvme {
                    nvme_pages_to_delete.push(page_id);
                }
            }
        }

        Ok(ReclaimReport {
            freed_pages,
            nvme_pages_to_delete,
        })
    }

    /// Inspect the current tier of a logical slot for an agent (useful for diagnostics/tests).
    pub fn slot_tier(&self, agent: AgentId, slot: SlotId) -> Result<MemoryTier, SlabError> {
        let pages = self
            .agents
            .get(&agent)
            .ok_or(SlabError::AgentNotFound(agent))?;
        let page_id = *pages
            .get(slot.0 as usize)
            .ok_or(SlabError::SlotOutOfBounds {
                slot,
                num_slots: self.slots_per_agent,
            })?;
        Ok(self.pages[&page_id].tier)
    }

    fn advance_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    fn touch_page(&mut self, page_id: WeightPageId) {
        let now = self.advance_tick();
        if let Some(page) = self.pages.get_mut(&page_id) {
            let old = page.last_access_tick;
            page.last_access_tick = now;
            match page.tier {
                MemoryTier::Hbm => {
                    self.hbm_lru.remove(&(old, page_id));
                    self.hbm_lru.insert((now, page_id));
                }
                MemoryTier::PinnedHost => {
                    self.host_lru.remove(&(old, page_id));
                    self.host_lru.insert((now, page_id));
                }
                MemoryTier::Nvme | MemoryTier::PeerGpu { .. } => {}
            }
        }
    }

    fn ensure_page_in_hbm(
        &mut self,
        page_id: WeightPageId,
        pinned: &HashSet<WeightPageId>,
        dma_ops: &mut Vec<DmaOp>,
    ) -> Result<u32, SlabError> {
        let (tier, existing_hbm, existing_host) = {
            let p = &self.pages[&page_id];
            (p.tier, p.hbm_slot, p.host_slot)
        };

        match tier {
            MemoryTier::Hbm => {
                self.touch_page(page_id);
                Ok(existing_hbm.expect("HBM page must have hbm_slot"))
            }
            MemoryTier::PinnedHost => {
                let host_slot = existing_host.expect("PinnedHost page must have host_slot");
                let hbm_slot = self.acquire_hbm_slot(pinned, dma_ops)?;
                let now = self.advance_tick();

                if let Some(page) = self.pages.get_mut(&page_id) {
                    self.host_lru.remove(&(page.last_access_tick, page_id));
                    page.tier = MemoryTier::Hbm;
                    page.host_slot = None;
                    page.hbm_slot = Some(hbm_slot);
                    page.last_access_tick = now;
                    self.hbm_lru.insert((now, page_id));
                }
                self.host_free.push(host_slot);

                dma_ops.push(DmaOp::LoadHostToHbm {
                    page_id,
                    host_slot,
                    hbm_slot,
                });
                Ok(hbm_slot)
            }
            MemoryTier::Nvme => {
                let hbm_slot = self.acquire_hbm_slot(pinned, dma_ops)?;
                let staging_host_slot = self.acquire_host_slot(dma_ops)?;
                let now = self.advance_tick();

                if let Some(page) = self.pages.get_mut(&page_id) {
                    page.tier = MemoryTier::Hbm;
                    page.hbm_slot = Some(hbm_slot);
                    page.host_slot = None;
                    page.last_access_tick = now;
                    self.hbm_lru.insert((now, page_id));
                }
                // Staging host slot is released immediately after H2D copy completes in order.
                self.host_free.push(staging_host_slot);

                dma_ops.push(DmaOp::LoadNvmeToHbm {
                    page_id,
                    staging_host_slot,
                    hbm_slot,
                });
                Ok(hbm_slot)
            }
            MemoryTier::PeerGpu { .. } => {
                unreachable!("PeerGpu tier is handled by Phase 2 latentsock transport")
            }
        }
    }

    fn acquire_hbm_slot(
        &mut self,
        pinned: &HashSet<WeightPageId>,
        dma_ops: &mut Vec<DmaOp>,
    ) -> Result<u32, SlabError> {
        if let Some(slot) = self.hbm_free.pop() {
            return Ok(slot);
        }

        // Find the oldest HBM page not pinned by the current batch/operation.
        let victim = self
            .hbm_lru
            .iter()
            .find(|(_, pid)| !pinned.contains(pid))
            .copied()
            .ok_or(SlabError::BatchExceedsHbmCapacity {
                needed_pages: pinned.len() + 1,
                hbm_slots: self.hbm_capacity,
            })?;

        self.hbm_lru.remove(&victim);
        let (_, victim_id) = victim;
        let host_slot = self.acquire_host_slot(dma_ops)?;
        let now = self.advance_tick();

        let hbm_slot = {
            let page = self
                .pages
                .get_mut(&victim_id)
                .expect("victim in hbm_lru must exist");
            let freed_hbm = page.hbm_slot.take().expect("HBM victim must hold hbm_slot");
            page.tier = MemoryTier::PinnedHost;
            page.host_slot = Some(host_slot);
            page.last_access_tick = now;
            self.host_lru.insert((now, victim_id));
            freed_hbm
        };

        dma_ops.push(DmaOp::EvictHbmToHost {
            page_id: victim_id,
            hbm_slot,
            host_slot,
        });
        Ok(hbm_slot)
    }

    fn acquire_host_slot(&mut self, dma_ops: &mut Vec<DmaOp>) -> Result<u32, SlabError> {
        if let Some(slot) = self.host_free.pop() {
            return Ok(slot);
        }

        let (_, victim_id) = self
            .host_lru
            .pop_first()
            .ok_or(SlabError::HostTierExhausted)?;

        let host_slot = {
            let page = self
                .pages
                .get_mut(&victim_id)
                .expect("victim in host_lru must exist");
            let freed_host = page
                .host_slot
                .take()
                .expect("host victim must hold host_slot");
            page.tier = MemoryTier::Nvme;
            if !page.on_nvme {
                page.on_nvme = true;
                self.nvme_count += 1;
            }
            freed_host
        };

        dma_ops.push(DmaOp::EvictHostToNvme {
            page_id: victim_id,
            host_slot,
        });
        Ok(host_slot)
    }

    /// Decrements a page's refcount. Returns `Some(was_on_nvme)` if the page was reclaimed.
    fn decrement_refcount(&mut self, page_id: WeightPageId) -> Option<bool> {
        let remove = if let Some(page) = self.pages.get_mut(&page_id) {
            page.refcount = page.refcount.saturating_sub(1);
            page.refcount == 0
        } else {
            false
        };

        if remove {
            if let Some(page) = self.pages.remove(&page_id) {
                if let Some(slot) = page.hbm_slot {
                    self.hbm_lru.remove(&(page.last_access_tick, page_id));
                    self.hbm_free.push(slot);
                }
                if let Some(slot) = page.host_slot {
                    self.host_lru.remove(&(page.last_access_tick, page_id));
                    self.host_free.push(slot);
                }
                if page.on_nvme {
                    self.nvme_count = self.nvme_count.saturating_sub(1);
                }
                return Some(page.on_nvme);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_tier_cascade_eviction_and_reload() {
        // 2 slots/agent, HBM fits 2 agents (4 slots), PinnedHost fits 1 agent (2 slots).
        let mut pager = SlabPager::new(2, 4, 2);

        let (a1, ops1, _) = pager.create_agent(TimescaleClass::Fast).unwrap();
        assert_eq!(ops1.len(), 0);
        let (a2, ops2, _) = pager.create_agent(TimescaleClass::Fast).unwrap();
        assert_eq!(ops2.len(), 0);

        // Creating a3 evicts a1 from HBM -> PinnedHost.
        let (a3, ops3, _) = pager.create_agent(TimescaleClass::Fast).unwrap();
        assert_eq!(ops3.len(), 2);
        assert!(ops3
            .iter()
            .all(|op| matches!(op, DmaOp::EvictHbmToHost { .. })));
        assert_eq!(
            pager.slot_tier(a1, SlotId(0)).unwrap(),
            MemoryTier::PinnedHost
        );

        // Creating a4 cascades a1 from PinnedHost -> NVMe and evicts a2 from HBM -> PinnedHost.
        let (_a4, ops4, _) = pager.create_agent(TimescaleClass::Fast).unwrap();
        assert!(ops4
            .iter()
            .any(|op| matches!(op, DmaOp::EvictHostToNvme { .. })));
        assert!(ops4
            .iter()
            .any(|op| matches!(op, DmaOp::EvictHbmToHost { .. })));
        assert_eq!(pager.slot_tier(a1, SlotId(0)).unwrap(), MemoryTier::Nvme);
        assert_eq!(
            pager.slot_tier(a2, SlotId(0)).unwrap(),
            MemoryTier::PinnedHost
        );

        // Reload a1 + a3 in a single batch: a1 loads from NVMe, a3 stays resident.
        let plan = pager.prepare_batch(&[a1, a3]).unwrap();
        assert!(plan
            .dma_ops
            .iter()
            .any(|op| matches!(op, DmaOp::LoadNvmeToHbm { .. })));
        assert_eq!(plan.agent_hbm_slots.len(), 2);
        assert_eq!(pager.slot_tier(a1, SlotId(0)).unwrap(), MemoryTier::Hbm);
        assert_eq!(pager.slot_tier(a3, SlotId(0)).unwrap(), MemoryTier::Hbm);
    }

    #[test]
    fn cow_write_under_full_hbm_pins_source_and_evicts_other_agent() {
        let mut pager = SlabPager::new(2, 4, 4);
        let (a1, _, _) = pager.create_agent(TimescaleClass::Fast).unwrap();
        let (a2, _, _) = pager.create_agent(TimescaleClass::Fast).unwrap();
        let a2_fork = pager.fork_agent(a2).unwrap();

        // HBM is full (4/4). Mutating a2_fork slot 0 must keep a2's src page in HBM
        // and evict one of a1's pages to PinnedHost to make room for the CoW copy.
        let plan = pager.prepare_write(a2_fork, SlotId(0)).unwrap();
        assert_eq!(plan.dma_ops.len(), 1);
        assert!(matches!(plan.dma_ops[0], DmaOp::EvictHbmToHost { .. }));
        let cow = plan.cow_copy.expect("expected CoW copy");
        assert_ne!(cow.src_hbm_slot, cow.dst_hbm_slot);
        assert_eq!(pager.slot_tier(a2, SlotId(0)).unwrap(), MemoryTier::Hbm);
        assert_eq!(
            pager.slot_tier(a2_fork, SlotId(0)).unwrap(),
            MemoryTier::Hbm
        );

        // Drop all agents and verify zero slot leaks.
        pager.drop_agent(a1).unwrap();
        pager.drop_agent(a2).unwrap();
        pager.drop_agent(a2_fork).unwrap();
        let stats = pager.stats();
        assert_eq!(stats.live_pages, 0);
        assert_eq!(stats.hbm_used_slots, 0);
        assert_eq!(stats.host_used_slots, 0);
        assert_eq!(stats.nvme_pages, 0);
    }

    #[test]
    fn batch_larger_than_hbm_returns_clear_error() {
        let mut pager = SlabPager::new(2, 4, 8);
        let (a1, _, _) = pager.create_agent(TimescaleClass::Fast).unwrap();
        let (a2, _, _) = pager.create_agent(TimescaleClass::Fast).unwrap();
        let (a3, _, _) = pager.create_agent(TimescaleClass::Fast).unwrap();
        // 3 distinct agents need 6 slots > 4 HBM slots.
        let err = pager.prepare_batch(&[a1, a2, a3]).unwrap_err();
        assert_eq!(
            err,
            SlabError::BatchExceedsHbmCapacity {
                needed_pages: 6,
                hbm_slots: 4,
            }
        );
    }

    #[test]
    fn replace_agent_pages_preserves_cow_forks_and_reclaims_unshared_slots() {
        let mut pager = SlabPager::new(2, 6, 4);
        let (a1, _, _) = pager.create_agent(TimescaleClass::Slow).unwrap();
        let (a2, _, _) = pager.create_agent(TimescaleClass::Slow).unwrap();
        let a2_fork = pager.fork_agent(a2).unwrap();

        // Replacing unshared a1 reclaims both old pages and reuses slots cleanly.
        let r1 = pager.replace_agent_pages(a1, TimescaleClass::Slow).unwrap();
        assert_eq!(r1.freed_pages.len(), 2);
        assert_eq!(r1.new_hbm_slots.len(), 2);
        assert_eq!(pager.stats().live_pages, 4);

        // Replacing forked a2 must NOT free shared pages still owned by a2_fork.
        let r2 = pager.replace_agent_pages(a2, TimescaleClass::Slow).unwrap();
        assert_eq!(r2.freed_pages.len(), 0);
        assert_eq!(r2.new_hbm_slots.len(), 2);
        assert_eq!(pager.stats().live_pages, 6);
        assert_eq!(
            pager.slot_tier(a2_fork, SlotId(0)).unwrap(),
            MemoryTier::Hbm
        );

        pager.drop_agent(a1).unwrap();
        pager.drop_agent(a2).unwrap();
        pager.drop_agent(a2_fork).unwrap();
        let stats = pager.stats();
        assert_eq!(stats.live_pages, 0);
        assert_eq!(stats.hbm_used_slots, 0);
        assert_eq!(stats.host_used_slots, 0);
    }
}

// Copyright 2026 balaji-g
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeSet, HashMap};
use std::fmt;

use crate::types::{AgentId, MemoryTier, PageMeta, SlotId, TimescaleClass, WeightPageId};

/// Errors produced by [`WeightPageTable`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PageTableError {
    AgentNotFound(AgentId),
    SlotOutOfBounds {
        slot: SlotId,
        num_slots: u32,
    },
    PageNotFound(WeightPageId),
    HbmCapacityExceeded {
        requested_bytes: usize,
        free_bytes: usize,
    },
}

impl fmt::Display for PageTableError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AgentNotFound(id) => write!(f, "agent not found: {id}"),
            Self::SlotOutOfBounds { slot, num_slots } => {
                write!(f, "slot {} out of bounds (num_slots={num_slots})", slot.0)
            }
            Self::PageNotFound(id) => write!(f, "weight page not found: {id}"),
            Self::HbmCapacityExceeded {
                requested_bytes,
                free_bytes,
            } => write!(
                f,
                "HBM capacity exceeded: requested {requested_bytes} bytes, free {free_bytes} bytes"
            ),
        }
    }
}

impl std::error::Error for PageTableError {}

/// Action the execution plane must take before launching a weight-update kernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WriteAction {
    /// Page is uniquely owned and mutable; update in place.
    InPlace { page_id: WeightPageId },
    /// Page was shared or immutable; copy `src` into newly allocated `dst` before mutating `dst`.
    CopyOnWrite {
        src: WeightPageId,
        dst: WeightPageId,
    },
}

/// Virtual weight memory manager tracking per-agent page tables,
/// copy-on-write reference counts, and tiered HBM residency.
#[derive(Debug)]
pub struct WeightPageTable {
    page_size_bytes: usize,
    hbm_capacity_bytes: usize,
    hbm_used_bytes: usize,
    next_agent_id: u64,
    next_page_id: u64,
    tick: u64,
    agents: HashMap<AgentId, Vec<WeightPageId>>,
    pages: HashMap<WeightPageId, PageMeta>,
    /// O(log N) LRU index over HBM-resident pages keyed by `(last_access_tick, page_id)`.
    hbm_lru: BTreeSet<(u64, WeightPageId)>,
}

impl WeightPageTable {
    /// Create a new page table with fixed physical page size and L0 HBM budget.
    pub fn new(page_size_bytes: usize, hbm_capacity_bytes: usize) -> Self {
        assert!(page_size_bytes > 0, "page_size_bytes must be non-zero");
        Self {
            page_size_bytes,
            hbm_capacity_bytes,
            hbm_used_bytes: 0,
            next_agent_id: 1,
            next_page_id: 1,
            tick: 0,
            agents: HashMap::new(),
            pages: HashMap::new(),
            hbm_lru: BTreeSet::new(),
        }
    }

    /// Bytes currently occupied in the L0 HBM page pool.
    pub fn hbm_used_bytes(&self) -> usize {
        self.hbm_used_bytes
    }

    /// Remaining free bytes in the L0 HBM page pool.
    pub fn hbm_free_bytes(&self) -> usize {
        self.hbm_capacity_bytes.saturating_sub(self.hbm_used_bytes)
    }

    /// Total number of live physical pages across all tiers.
    pub fn live_page_count(&self) -> usize {
        self.pages.len()
    }

    /// Total number of active agents.
    pub fn agent_count(&self) -> usize {
        self.agents.len()
    }

    /// Allocate a brand-new agent with `num_slots` private pages in `tier`.
    pub fn create_agent(
        &mut self,
        num_slots: u32,
        timescale: TimescaleClass,
        tier: MemoryTier,
    ) -> Result<AgentId, PageTableError> {
        let needed_bytes = (num_slots as usize) * self.page_size_bytes;
        if tier == MemoryTier::Hbm && needed_bytes > self.hbm_free_bytes() {
            return Err(PageTableError::HbmCapacityExceeded {
                requested_bytes: needed_bytes,
                free_bytes: self.hbm_free_bytes(),
            });
        }

        let agent_id = AgentId(self.next_agent_id);
        self.next_agent_id += 1;
        let now = self.advance_tick();

        let mut slots = Vec::with_capacity(num_slots as usize);
        for _ in 0..num_slots {
            let page_id = self.alloc_page(tier, timescale, now);
            slots.push(page_id);
        }

        self.agents.insert(agent_id, slots);
        Ok(agent_id)
    }

    /// O(slots) copy-on-write fork of an existing agent. Zero tensor bytes copied.
    pub fn fork_agent(&mut self, parent: AgentId) -> Result<AgentId, PageTableError> {
        let parent_slots = self
            .agents
            .get(&parent)
            .ok_or(PageTableError::AgentNotFound(parent))?
            .clone();

        let now = self.advance_tick();
        for &page_id in &parent_slots {
            if let Some(meta) = self.pages.get_mut(&page_id) {
                meta.refcount += 1;
                if meta.tier == MemoryTier::Hbm {
                    self.hbm_lru.remove(&(meta.last_access_tick, page_id));
                    self.hbm_lru.insert((now, page_id));
                }
                meta.last_access_tick = now;
            }
        }

        let child_id = AgentId(self.next_agent_id);
        self.next_agent_id += 1;
        self.agents.insert(child_id, parent_slots);
        Ok(child_id)
    }

    /// Mark all pages of an agent as immutable (snapshot point). Future writes trigger CoW.
    pub fn snapshot_agent(&mut self, agent: AgentId) -> Result<Vec<WeightPageId>, PageTableError> {
        let slots = self
            .agents
            .get(&agent)
            .ok_or(PageTableError::AgentNotFound(agent))?
            .clone();

        for &page_id in &slots {
            if let Some(meta) = self.pages.get_mut(&page_id) {
                meta.immutable = true;
            }
        }

        Ok(slots)
    }

    /// Prepare a logical slot for mutation, performing copy-on-write if shared or immutable.
    pub fn begin_write(
        &mut self,
        agent: AgentId,
        slot: SlotId,
    ) -> Result<WriteAction, PageTableError> {
        let (old_page_id, num_slots) = {
            let slots = self
                .agents
                .get(&agent)
                .ok_or(PageTableError::AgentNotFound(agent))?;
            let idx = slot.0 as usize;
            if idx >= slots.len() {
                return Err(PageTableError::SlotOutOfBounds {
                    slot,
                    num_slots: u32::try_from(slots.len()).unwrap_or(u32::MAX),
                });
            }
            (slots[idx], slots.len())
        };
        let _ = num_slots;

        let now = self.advance_tick();
        let (needs_cow, tier, timescale) = {
            let meta = self
                .pages
                .get_mut(&old_page_id)
                .ok_or(PageTableError::PageNotFound(old_page_id))?;
            if meta.tier == MemoryTier::Hbm {
                self.hbm_lru.remove(&(meta.last_access_tick, old_page_id));
                self.hbm_lru.insert((now, old_page_id));
            }
            meta.last_access_tick = now;
            (
                meta.refcount > 1 || meta.immutable,
                meta.tier,
                meta.timescale,
            )
        };

        if !needs_cow {
            return Ok(WriteAction::InPlace {
                page_id: old_page_id,
            });
        }

        if tier == MemoryTier::Hbm && self.page_size_bytes > self.hbm_free_bytes() {
            return Err(PageTableError::HbmCapacityExceeded {
                requested_bytes: self.page_size_bytes,
                free_bytes: self.hbm_free_bytes(),
            });
        }

        let new_page_id = self.alloc_page(tier, timescale, now);
        self.decrement_refcount(old_page_id);

        if let Some(slots) = self.agents.get_mut(&agent) {
            slots[slot.0 as usize] = new_page_id;
        }

        Ok(WriteAction::CopyOnWrite {
            src: old_page_id,
            dst: new_page_id,
        })
    }

    /// Record a read touch on all pages mapped to an agent (updates LRU timestamps).
    pub fn touch_agent(&mut self, agent: AgentId) -> Result<Vec<WeightPageId>, PageTableError> {
        let slots = self
            .agents
            .get(&agent)
            .ok_or(PageTableError::AgentNotFound(agent))?
            .clone();
        let now = self.advance_tick();
        for &page_id in &slots {
            if let Some(meta) = self.pages.get_mut(&page_id) {
                if meta.tier == MemoryTier::Hbm {
                    self.hbm_lru.remove(&(meta.last_access_tick, page_id));
                    self.hbm_lru.insert((now, page_id));
                }
                meta.last_access_tick = now;
            }
        }
        Ok(slots)
    }

    /// Evict the least-recently-used HBM page to `target_tier` (typically `PinnedHost`) in O(log N).
    pub fn evict_lru_hbm_page(&mut self, target_tier: MemoryTier) -> Option<WeightPageId> {
        debug_assert_ne!(target_tier, MemoryTier::Hbm);
        let (_, victim) = self.hbm_lru.pop_first()?;

        if let Some(meta) = self.pages.get_mut(&victim) {
            meta.tier = target_tier;
            self.hbm_used_bytes = self.hbm_used_bytes.saturating_sub(meta.size_bytes);
        }
        Some(victim)
    }

    /// Promote a non-HBM page back into L0 HBM if capacity allows.
    pub fn promote_to_hbm(&mut self, page_id: WeightPageId) -> Result<bool, PageTableError> {
        let now = self.advance_tick();
        let (already_hbm, size_bytes) = {
            let meta = self
                .pages
                .get(&page_id)
                .ok_or(PageTableError::PageNotFound(page_id))?;
            (meta.tier == MemoryTier::Hbm, meta.size_bytes)
        };

        if already_hbm {
            if let Some(meta) = self.pages.get_mut(&page_id) {
                self.hbm_lru.remove(&(meta.last_access_tick, page_id));
                self.hbm_lru.insert((now, page_id));
                meta.last_access_tick = now;
            }
            return Ok(false);
        }

        if size_bytes > self.hbm_free_bytes() {
            return Err(PageTableError::HbmCapacityExceeded {
                requested_bytes: size_bytes,
                free_bytes: self.hbm_free_bytes(),
            });
        }

        if let Some(meta) = self.pages.get_mut(&page_id) {
            meta.tier = MemoryTier::Hbm;
            meta.last_access_tick = now;
            self.hbm_lru.insert((now, page_id));
            self.hbm_used_bytes += size_bytes;
        }
        Ok(true)
    }

    /// Drop an agent and reclaim any physical pages whose refcount reaches zero.
    pub fn drop_agent(&mut self, agent: AgentId) -> Result<Vec<WeightPageId>, PageTableError> {
        let slots = self
            .agents
            .remove(&agent)
            .ok_or(PageTableError::AgentNotFound(agent))?;

        let mut freed = Vec::new();
        for page_id in slots {
            if self.decrement_refcount(page_id) {
                freed.push(page_id);
            }
        }
        Ok(freed)
    }

    /// Inspect metadata for a physical page.
    pub fn page_meta(&self, page_id: WeightPageId) -> Option<&PageMeta> {
        self.pages.get(&page_id)
    }

    /// Inspect the logical slot-to-page mapping of an agent.
    pub fn agent_pages(&self, agent: AgentId) -> Option<&[WeightPageId]> {
        self.agents.get(&agent).map(Vec::as_slice)
    }

    fn advance_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    fn alloc_page(
        &mut self,
        tier: MemoryTier,
        timescale: TimescaleClass,
        now: u64,
    ) -> WeightPageId {
        let id = WeightPageId(self.next_page_id);
        self.next_page_id += 1;
        if tier == MemoryTier::Hbm {
            self.hbm_used_bytes += self.page_size_bytes;
            self.hbm_lru.insert((now, id));
        }
        self.pages.insert(
            id,
            PageMeta {
                id,
                tier,
                timescale,
                size_bytes: self.page_size_bytes,
                refcount: 1,
                last_access_tick: now,
                immutable: false,
            },
        );
        id
    }

    /// Decrements a page's refcount, removing it and freeing HBM accounting if it hits zero.
    fn decrement_refcount(&mut self, page_id: WeightPageId) -> bool {
        let remove = if let Some(meta) = self.pages.get_mut(&page_id) {
            meta.refcount = meta.refcount.saturating_sub(1);
            meta.refcount == 0
        } else {
            false
        };

        if remove {
            if let Some(removed) = self.pages.remove(&page_id) {
                if removed.tier == MemoryTier::Hbm {
                    self.hbm_lru.remove(&(removed.last_access_tick, page_id));
                    self.hbm_used_bytes = self.hbm_used_bytes.saturating_sub(removed.size_bytes);
                }
            }
            return true;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE_SIZE: usize = 64 * 1024; // 64 KiB

    #[test]
    fn fork_shares_pages_and_cow_isolates_mutation() {
        let mut pt = WeightPageTable::new(PAGE_SIZE, 16 * PAGE_SIZE);
        let parent = pt
            .create_agent(4, TimescaleClass::Fast, MemoryTier::Hbm)
            .unwrap();
        assert_eq!(pt.hbm_used_bytes(), 4 * PAGE_SIZE);
        assert_eq!(pt.live_page_count(), 4);

        let child = pt.fork_agent(parent).unwrap();
        // Zero additional HBM used on fork.
        assert_eq!(pt.hbm_used_bytes(), 4 * PAGE_SIZE);
        assert_eq!(pt.agent_pages(parent), pt.agent_pages(child));

        let shared_slot1 = pt.agent_pages(parent).unwrap()[1];
        assert_eq!(pt.page_meta(shared_slot1).unwrap().refcount, 2);

        // Child mutates slot 1 -> triggers CopyOnWrite.
        let action = pt.begin_write(child, SlotId(1)).unwrap();
        let new_page = match action {
            WriteAction::CopyOnWrite { src, dst } => {
                assert_eq!(src, shared_slot1);
                assert_ne!(src, dst);
                dst
            }
            WriteAction::InPlace { .. } => panic!("expected CoW on shared page"),
        };

        assert_eq!(pt.hbm_used_bytes(), 5 * PAGE_SIZE);
        assert_eq!(pt.page_meta(shared_slot1).unwrap().refcount, 1);
        assert_eq!(pt.page_meta(new_page).unwrap().refcount, 1);
        assert_eq!(pt.agent_pages(parent).unwrap()[1], shared_slot1);
        assert_eq!(pt.agent_pages(child).unwrap()[1], new_page);

        // Subsequent write by child to slot 1 is now in-place.
        assert_eq!(
            pt.begin_write(child, SlotId(1)).unwrap(),
            WriteAction::InPlace { page_id: new_page }
        );

        // Dropping parent reclaims slot 1 (unique to parent) but keeps shared slots 0, 2, 3 alive.
        let freed = pt.drop_agent(parent).unwrap();
        assert_eq!(freed, vec![shared_slot1]);
        assert_eq!(pt.hbm_used_bytes(), 4 * PAGE_SIZE);

        // Dropping child reclaims remaining 4 pages cleanly.
        let freed_child = pt.drop_agent(child).unwrap();
        assert_eq!(freed_child.len(), 4);
        assert_eq!(pt.hbm_used_bytes(), 0);
        assert_eq!(pt.live_page_count(), 0);
    }

    #[test]
    fn snapshot_forces_cow_even_with_refcount_one() {
        let mut pt = WeightPageTable::new(PAGE_SIZE, 8 * PAGE_SIZE);
        let agent = pt
            .create_agent(2, TimescaleClass::Medium, MemoryTier::Hbm)
            .unwrap();
        let snap = pt.snapshot_agent(agent).unwrap();
        let action = pt.begin_write(agent, SlotId(0)).unwrap();
        match action {
            WriteAction::CopyOnWrite { src, dst } => {
                assert_eq!(src, snap[0]);
                assert_ne!(src, dst);
            }
            WriteAction::InPlace { .. } => panic!("expected CoW on snapshotted immutable page"),
        }
    }

    #[test]
    fn lru_eviction_and_promotion_preserve_hbm_accounting() {
        let mut pt = WeightPageTable::new(PAGE_SIZE, 2 * PAGE_SIZE);
        let a1 = pt
            .create_agent(1, TimescaleClass::Fast, MemoryTier::Hbm)
            .unwrap();
        let a2 = pt
            .create_agent(1, TimescaleClass::Fast, MemoryTier::Hbm)
            .unwrap();
        // Touch a1 so a2 becomes LRU.
        pt.touch_agent(a1).unwrap();

        let p2 = pt.agent_pages(a2).unwrap()[0];
        let evicted = pt.evict_lru_hbm_page(MemoryTier::PinnedHost).unwrap();
        assert_eq!(evicted, p2);
        assert_eq!(pt.hbm_used_bytes(), PAGE_SIZE);
        assert_eq!(pt.page_meta(p2).unwrap().tier, MemoryTier::PinnedHost);

        // Promote back into HBM.
        assert!(pt.promote_to_hbm(p2).unwrap());
        assert_eq!(pt.hbm_used_bytes(), 2 * PAGE_SIZE);
        assert_eq!(pt.page_meta(p2).unwrap().tier, MemoryTier::Hbm);
    }
}

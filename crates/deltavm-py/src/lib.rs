// Copyright 2026 balaji-g
// SPDX-License-Identifier: Apache-2.0

//! PyO3 bindings exposing DeltaVM's Rust control plane (`SlabPager`,
//! `DualQueueScheduler`) to the Python/Triton/CUDA execution plane as `deltavm._core`.

use deltavm_core::{
    AgentId, CowCopyOp, DecodeJob, DmaOp, DualQueueScheduler, MemoryTier, ScheduledWork,
    SchedulerConfig, SlabError, SlabPager, SlotId, TimescaleClass, UpdateJob,
};
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

fn parse_timescale(name: &str) -> PyResult<TimescaleClass> {
    match name.to_ascii_lowercase().as_str() {
        "fast" => Ok(TimescaleClass::Fast),
        "medium" => Ok(TimescaleClass::Medium),
        "slow" => Ok(TimescaleClass::Slow),
        _ => Err(PyValueError::new_err(format!(
            "invalid timescale '{name}' (expected 'fast', 'medium', or 'slow')"
        ))),
    }
}

fn tier_to_str(tier: MemoryTier) -> &'static str {
    match tier {
        MemoryTier::Hbm => "hbm",
        MemoryTier::PinnedHost => "pinned_host",
        MemoryTier::Nvme => "nvme",
        MemoryTier::PeerGpu { .. } => "peer_gpu",
    }
}

fn map_slab_err(err: SlabError) -> PyErr {
    match err {
        SlabError::AgentNotFound(_) => PyKeyError::new_err(err.to_string()),
        SlabError::SlotOutOfBounds { .. } => PyValueError::new_err(err.to_string()),
        SlabError::BatchExceedsHbmCapacity { .. } | SlabError::HostTierExhausted => {
            PyRuntimeError::new_err(err.to_string())
        }
    }
}

/// Coarse-grained DMA transfer instruction emitted by the Rust control plane.
#[pyclass(name = "DmaOp", frozen, get_all)]
#[derive(Clone)]
pub struct PyDmaOp {
    /// One of: `"evict_hbm_to_host"`, `"evict_host_to_nvme"`,
    /// `"load_host_to_hbm"`, `"load_nvme_to_hbm"`.
    pub kind: String,
    pub page_id: u64,
    pub hbm_slot: Option<u32>,
    pub host_slot: Option<u32>,
}

impl From<DmaOp> for PyDmaOp {
    fn from(op: DmaOp) -> Self {
        match op {
            DmaOp::EvictHbmToHost {
                page_id,
                hbm_slot,
                host_slot,
            } => Self {
                kind: "evict_hbm_to_host".to_owned(),
                page_id: page_id.0,
                hbm_slot: Some(hbm_slot),
                host_slot: Some(host_slot),
            },
            DmaOp::EvictHostToNvme { page_id, host_slot } => Self {
                kind: "evict_host_to_nvme".to_owned(),
                page_id: page_id.0,
                hbm_slot: None,
                host_slot: Some(host_slot),
            },
            DmaOp::LoadHostToHbm {
                page_id,
                host_slot,
                hbm_slot,
            } => Self {
                kind: "load_host_to_hbm".to_owned(),
                page_id: page_id.0,
                hbm_slot: Some(hbm_slot),
                host_slot: Some(host_slot),
            },
            DmaOp::LoadNvmeToHbm {
                page_id,
                staging_host_slot,
                hbm_slot,
            } => Self {
                kind: "load_nvme_to_hbm".to_owned(),
                page_id: page_id.0,
                hbm_slot: Some(hbm_slot),
                host_slot: Some(staging_host_slot),
            },
        }
    }
}

/// Device-to-device copy-on-write instruction emitted on shared/immutable write fault.
#[pyclass(name = "CowCopyOp", frozen, get_all)]
#[derive(Clone, Copy)]
pub struct PyCowCopyOp {
    pub src_page: u64,
    pub dst_page: u64,
    pub src_hbm_slot: u32,
    pub dst_hbm_slot: u32,
}

impl From<CowCopyOp> for PyCowCopyOp {
    fn from(op: CowCopyOp) -> Self {
        Self {
            src_page: op.src_page.0,
            dst_page: op.dst_page.0,
            src_hbm_slot: op.src_hbm_slot,
            dst_hbm_slot: op.dst_hbm_slot,
        }
    }
}

/// Result of `SlabPager.prepare_batch`.
#[pyclass(name = "BatchPlan", frozen, get_all)]
pub struct PyBatchPlan {
    pub dma_ops: Vec<PyDmaOp>,
    pub agent_hbm_slots: Vec<Vec<u32>>,
}

/// Result of `SlabPager.prepare_write`.
#[pyclass(name = "WriteStepPlan", frozen, get_all)]
pub struct PyWriteStepPlan {
    pub dma_ops: Vec<PyDmaOp>,
    pub cow_copy: Option<PyCowCopyOp>,
    pub target_page: u64,
    pub target_hbm_slot: u32,
}

/// Result of `SlabPager.replace_agent_pages`.
#[pyclass(name = "ReplacePagesPlan", frozen, get_all)]
pub struct PyReplacePagesPlan {
    pub dma_ops: Vec<PyDmaOp>,
    pub new_hbm_slots: Vec<u32>,
    pub freed_pages: Vec<u64>,
    pub nvme_pages_to_delete: Vec<u64>,
}

/// Physical location of a snapshotted page.
#[pyclass(name = "SnapshotPageLoc", frozen, get_all)]
pub struct PySnapshotPageLoc {
    pub page_id: u64,
    pub tier: String,
    pub hbm_slot: Option<u32>,
    pub host_slot: Option<u32>,
}

/// Snapshot of current slab utilization.
#[pyclass(name = "SlabStats", frozen, get_all)]
pub struct PySlabStats {
    pub agent_count: usize,
    pub live_pages: usize,
    pub hbm_used_slots: usize,
    pub hbm_capacity_slots: usize,
    pub host_used_slots: usize,
    pub host_capacity_slots: usize,
    pub nvme_pages: usize,
}

/// Python wrapper around Rust's tiered virtual-weight [`SlabPager`].
#[pyclass(name = "SlabPager")]
pub struct PySlabPager {
    inner: SlabPager,
}

#[pymethods]
impl PySlabPager {
    #[new]
    pub fn new(slots_per_agent: u32, hbm_capacity_slots: u32, host_capacity_slots: u32) -> Self {
        Self {
            inner: SlabPager::new(slots_per_agent, hbm_capacity_slots, host_capacity_slots),
        }
    }

    pub fn slots_per_agent(&self) -> u32 {
        self.inner.slots_per_agent()
    }

    pub fn stats(&self) -> PySlabStats {
        let s = self.inner.stats();
        PySlabStats {
            agent_count: s.agent_count,
            live_pages: s.live_pages,
            hbm_used_slots: s.hbm_used_slots,
            hbm_capacity_slots: s.hbm_capacity_slots,
            host_used_slots: s.host_used_slots,
            host_capacity_slots: s.host_capacity_slots,
            nvme_pages: s.nvme_pages,
        }
    }

    #[pyo3(signature = (timescale="fast"))]
    pub fn create_agent(&mut self, timescale: &str) -> PyResult<(u64, Vec<PyDmaOp>, Vec<u32>)> {
        let ts = parse_timescale(timescale)?;
        let (agent_id, dma_ops, hbm_slots) = self.inner.create_agent(ts).map_err(map_slab_err)?;
        Ok((
            agent_id.0,
            dma_ops.into_iter().map(PyDmaOp::from).collect(),
            hbm_slots,
        ))
    }

    pub fn fork_agent(&mut self, parent_id: u64) -> PyResult<u64> {
        self.inner
            .fork_agent(AgentId(parent_id))
            .map(|id| id.0)
            .map_err(map_slab_err)
    }

    pub fn snapshot_agent(&mut self, agent_id: u64) -> PyResult<Vec<PySnapshotPageLoc>> {
        let locs = self
            .inner
            .snapshot_agent(AgentId(agent_id))
            .map_err(map_slab_err)?;
        Ok(locs
            .into_iter()
            .map(|loc| PySnapshotPageLoc {
                page_id: loc.page_id.0,
                tier: tier_to_str(loc.tier).to_owned(),
                hbm_slot: loc.hbm_slot,
                host_slot: loc.host_slot,
            })
            .collect())
    }

    pub fn prepare_batch(&mut self, agent_ids: Vec<u64>) -> PyResult<PyBatchPlan> {
        let ids: Vec<AgentId> = agent_ids.into_iter().map(AgentId).collect();
        let plan = self.inner.prepare_batch(&ids).map_err(map_slab_err)?;
        Ok(PyBatchPlan {
            dma_ops: plan.dma_ops.into_iter().map(PyDmaOp::from).collect(),
            agent_hbm_slots: plan.agent_hbm_slots,
        })
    }

    pub fn prepare_write(&mut self, agent_id: u64, slot_id: u32) -> PyResult<PyWriteStepPlan> {
        let plan = self
            .inner
            .prepare_write(AgentId(agent_id), SlotId(slot_id))
            .map_err(map_slab_err)?;
        Ok(PyWriteStepPlan {
            dma_ops: plan.dma_ops.into_iter().map(PyDmaOp::from).collect(),
            cow_copy: plan.cow_copy.map(PyCowCopyOp::from),
            target_page: plan.target_page.0,
            target_hbm_slot: plan.target_hbm_slot,
        })
    }

    #[pyo3(signature = (agent_id, timescale="slow"))]
    pub fn replace_agent_pages(
        &mut self,
        agent_id: u64,
        timescale: &str,
    ) -> PyResult<PyReplacePagesPlan> {
        let ts = parse_timescale(timescale)?;
        let plan = self
            .inner
            .replace_agent_pages(AgentId(agent_id), ts)
            .map_err(map_slab_err)?;
        Ok(PyReplacePagesPlan {
            dma_ops: plan.dma_ops.into_iter().map(PyDmaOp::from).collect(),
            new_hbm_slots: plan.new_hbm_slots,
            freed_pages: plan.freed_pages.into_iter().map(|p| p.0).collect(),
            nvme_pages_to_delete: plan.nvme_pages_to_delete.into_iter().map(|p| p.0).collect(),
        })
    }

    pub fn drop_agent(&mut self, agent_id: u64) -> PyResult<(Vec<u64>, Vec<u64>)> {
        let report = self
            .inner
            .drop_agent(AgentId(agent_id))
            .map_err(map_slab_err)?;
        Ok((
            report.freed_pages.into_iter().map(|p| p.0).collect(),
            report
                .nvme_pages_to_delete
                .into_iter()
                .map(|p| p.0)
                .collect(),
        ))
    }

    pub fn slot_tier(&self, agent_id: u64, slot_id: u32) -> PyResult<String> {
        let tier = self
            .inner
            .slot_tier(AgentId(agent_id), SlotId(slot_id))
            .map_err(map_slab_err)?;
        Ok(tier_to_str(tier).to_owned())
    }
}

/// Python wrapper around Rust's [`DualQueueScheduler`].
#[pyclass(name = "DualQueueScheduler")]
pub struct PyDualQueueScheduler {
    inner: DualQueueScheduler,
}

#[pymethods]
impl PyDualQueueScheduler {
    #[new]
    #[pyo3(signature = (max_decode_batch=32, max_update_tokens_per_tick=2048))]
    pub fn new(max_decode_batch: usize, max_update_tokens_per_tick: u32) -> Self {
        Self {
            inner: DualQueueScheduler::new(SchedulerConfig {
                max_decode_batch,
                max_update_tokens_per_tick,
            }),
        }
    }

    pub fn enqueue_decode(&mut self, request_id: u64, agent_id: u64, num_tokens: u32) {
        self.inner.enqueue_decode(DecodeJob {
            request_id,
            agent_id: AgentId(agent_id),
            num_tokens,
        });
    }

    #[pyo3(signature = (job_id, agent_id, chunk_tokens, deadline_tick, timescale="fast"))]
    pub fn enqueue_update(
        &mut self,
        job_id: u64,
        agent_id: u64,
        chunk_tokens: u32,
        deadline_tick: u64,
        timescale: &str,
    ) -> PyResult<()> {
        let ts = parse_timescale(timescale)?;
        self.inner.enqueue_update(UpdateJob {
            job_id,
            agent_id: AgentId(agent_id),
            timescale: ts,
            chunk_tokens,
            deadline_tick,
        });
        Ok(())
    }

    pub fn current_tick(&self) -> u64 {
        self.inner.current_tick()
    }

    /// Returns `("idle", None)`, `("decode", [(request_id, agent_id, num_tokens), ...])`,
    /// or `("update", (job_id, agent_id, chunk_tokens, deadline_tick))`.
    pub fn next_step<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self.inner.next_step() {
            ScheduledWork::Idle => ("idle", py.None()).into_pyobject(py).map(Bound::into_any),
            ScheduledWork::DecodeBatch(batch) => {
                let items: Vec<(u64, u64, u32)> = batch
                    .into_iter()
                    .map(|j| (j.request_id, j.agent_id.0, j.num_tokens))
                    .collect();
                ("decode", items).into_pyobject(py).map(Bound::into_any)
            }
            ScheduledWork::WeightUpdate(job) => (
                "update",
                (
                    job.job_id,
                    job.agent_id.0,
                    job.chunk_tokens,
                    job.deadline_tick,
                ),
            )
                .into_pyobject(py)
                .map(Bound::into_any),
        }
    }
}

#[pymodule(name = "_core")]
fn core_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDmaOp>()?;
    m.add_class::<PyCowCopyOp>()?;
    m.add_class::<PyBatchPlan>()?;
    m.add_class::<PyWriteStepPlan>()?;
    m.add_class::<PyReplacePagesPlan>()?;
    m.add_class::<PySnapshotPageLoc>()?;
    m.add_class::<PySlabStats>()?;
    m.add_class::<PySlabPager>()?;
    m.add_class::<PyDualQueueScheduler>()?;
    Ok(())
}

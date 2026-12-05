# RFC-001: DeltaVM Core Architecture

* **Status:** Active (Phase 0 Complete; Phase 1 Pager & PyO3 Bridge Implemented)
* **Author:** balaji-g
* **License:** Apache-2.0

---

## 1. Goal

Make per-agent mutable fast-weight deltas ($\Delta \Theta_i$) first-class virtual memory objects on commodity NVIDIA GPUs, supporting:
1. Tiered paging across **L0 HBM/VRAM $\leftrightarrow$ L1 Pinned Host DRAM $\leftrightarrow$ L2 NVMe**.
2. $O(\text{slots})$ copy-on-write `fork()` and immutable `snapshot()`.
3. Dual-queue scheduling that prioritizes latency-sensitive decode over deadline-flexible weight updates.
4. A clean boundary ready for Phase 2 peer-GPU (`CUDA IPC` / `UCX` / `RDMA`) transport.

---

## 2. Control Plane vs. Data Plane Boundary

* **Rust Control Plane (`crates/deltavm-core`, `crates/deltavm-py`):**
  * `deltavm-core` enforces `#![forbid(unsafe_code)]` and owns zero raw GPU pointers.
  * `SlabPager` tracks per-agent logical slots, physical L0 HBM and L1 pinned host slot indices, $O(\log N)$ `BTreeSet` LRU ordering, CoW refcounts, and batch pinning.
  * Every control-plane call returns a flat, coarse-grained execution plan (`DmaOp[]`, `CowCopyOp`, `hbm_slots[]`) across PyO3 (`deltavm._core`).
* **Python / Triton / CUDA Execution Plane (`python/deltavm/`):**
  * `TieredWeightPager` pre-allocates contiguous L0 VRAM and L1 pinned host slabs (`A: (slots, rank, D_in)`, `B: (slots, rank, D_out)` — coalesced on the wide dimension).
  * Executes `DmaOp` transfers on a dedicated `dma_stream`, hands off to the caller's CUDA stream via `cudaEvent` (zero CPU stall on L0 $\leftrightarrow$ L1), and runs Triton SGMV (`paged_lora_add_`) on the caller's stream.

---

## 3. Memory Model & Invariants

### 3.1 Footprint

```text
3B-class example (36 layers, hidden=2048, rank=8, 4 projections/layer, BF16):
  Per projection (A + B): 2 * (2048 * 8) * 2 B = 64 KiB
  Per layer (4 proj):                           256 KiB
  Per agent (36 layers):                        9.0 MiB
```

See [bench/README.md](../bench/README.md) for measured PCIe DMA bandwidth and dual-stream overlap on local hardware.

### 3.2 Three-Tier Paging & Anti-Thrashing Invariants (`SlabPager`)

1. **Single authoritative mutable tier:** A mutable page occupies either an `hbm_slot` (`MemoryTier::Hbm`), a `host_slot` (`MemoryTier::PinnedHost`), or an L2 NVMe file (`MemoryTier::Nvme`)—never stale duplicate mutable copies.
2. **Batch pinning:** `prepare_batch(agent_ids)` pins all distinct pages required by the batch before evicting; if `unique_pages > hbm_capacity_slots`, it fails cleanly with `BatchExceedsHbmCapacity` instead of thrashing.
3. **Stream ordering:**
   * `dma_stream.wait_stream(caller_stream)` runs before any HBM eviction or load so in-flight kernels never read overwritten slots.
   * `caller_stream.wait_event(ready_evt)` runs after queuing DMA ops so compute kernels never read incomplete H2D transfers.
   * Cold L2 NVMe file I/O synchronizes `dma_stream` before CPU reads/writes a pinned host staging slot and writes files atomically (`.dvm.tmp` + `os.replace`) as raw tensor bytes (no pickle).

### 3.3 Copy-on-Write `fork()` and `snapshot()`

```text
Parent A: [ Page 10 (rc=1) | Page 11 (rc=1) ]
              │  fork_agent(A) -> Child B  (O(slots), zero GPU bytes copied)
Parent A: [ Page 10 (rc=2) | Page 11 (rc=2) ]
Child  B: [ Page 10 (rc=2) | Page 11 (rc=2) ]
              │  prepare_write(B, slot=1)  (pins Page 11 in HBM, allocates Page 12)
Parent A: [ Page 10 (rc=2) | Page 11 (rc=1) ]
Child  B: [ Page 10 (rc=2) | Page 12 (rc=1) ]  + GPU D2D CowCopyOp(11 -> 12)
```

`snapshot_agent(agent)` marks mapped pages immutable and writes raw tensor bytes to L2 NVMe. Any subsequent write triggers CoW even when `refcount == 1`.

### 3.4 Multi-Timescale Tagging (`TimescaleClass`)

Pages carry `Fast`, `Medium`, or `Slow` tags (inspired by *Continuum Memory Systems*) to prepare for Phase 1 online vs. sleep-consolidation scheduling.

---

## 4. Dual-Queue Scheduler (`DualQueueScheduler`)

Implemented in `crates/deltavm-core/src/scheduler.rs` and exposed via `deltavm._core.DualQueueScheduler`:
* **Priority Decode Queue:** Preempts updates whenever no update has reached its staleness `deadline_tick`.
* **Deadline-Flexible Update Queue:** Runs in idle bubbles or at `deadline_tick`; oversized updates are split at `max_update_tokens_per_tick` to bound per-tick latency.

---

## 5. Phase Gates & Status

### Phase 0 Exit Criteria — **COMPLETE**
All three empirical gates passed on RTX 5070 Ti (`sm_120`, CUDA 13.2) — full tables in [bench/README.md](../bench/README.md):
1. **Control-plane latency (`< 10 µs` at 10k agents):** PASS — `fork` `1.82 µs` p50, CoW `0.27 µs` p50, `O(log N)` LRU evict `0.063 µs` p50 (all `< 3.7 µs` p99).
2. **PCIe pinned DMA & overlap:** PASS — `70.7%` overlap efficiency hiding a 9 MiB H2D prefetch behind active BF16 GEMMs even on a power-capped laptop PCIe link.
3. **Triton paged SGMV (`< 15%` at `B=8..16`):** PASS — coalesced `(pages, rank, D_in)` + Split-K achieved `11.0%–13.0%` (`D=2048, r=8`) and `8.1%–14.7%` (`D=4096, r=16`), with `max_abs_err = 0.000000` vs. FP32 reference.

### Phase 1 — **IN PROGRESS**
* [x] `SlabPager` 3-tier allocator + `deltavm-py` PyO3 bridge + `TieredWeightPager` async GPU runtime (verified bit-exact across 16-agent 3-tier thrashing and CoW fork isolation).
* [ ] End-to-end frozen 1.5B–3B model wrapper with live online/sleep fast-weight updates driven by `DualQueueScheduler` and P99 decode latency benchmarks.

### Phase 2 (`latentsock` / Multi-GPU) — **PLANNED**
* `PeerGpu` transport over CUDA IPC (intra-node) and UCX / NCCL / GPUDirect RDMA (inter-node) for fast-weight delta and projected KV/latent handoffs.

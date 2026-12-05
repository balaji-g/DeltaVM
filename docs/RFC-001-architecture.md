# RFC-001: DeltaVM Core Architecture

* **Status:** Active (Phase 0 & Phase 1 Complete on Single GPU; Phase 2 Intra-Node `latentsock` Implemented)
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

```mermaid
sequenceDiagram
    participant Caller as Caller (caller CUDA stream)
    participant Rust as SlabPager (Rust via PyO3)
    participant DMA as dma_stream (PCIe / NVMe)
    participant GPU as paged_lora_add_ (Triton)

    Caller->>Rust: prepare_batch(agent_ids)
    Note over Rust: Pin batch pages, pick unpinned O(log N) LRU victims
    Rust-->>Caller: BatchPlan(dma_ops[], agent_hbm_slots[])
    Caller->>DMA: dma_stream.wait_stream(caller_stream)
    DMA->>DMA: Async EvictHbmToHost (D2H) + LoadHostToHbm (H2D)
    DMA-->>Caller: ready_evt.record(dma_stream)
    Caller->>GPU: caller_stream.wait_event(ready_evt)
    Caller->>GPU: paged_lora_add_(y, x, a_hbm, b_hbm, hbm_slots)
```

### 3.3 Copy-on-Write `fork()` and `snapshot()`

```mermaid
flowchart LR
    subgraph Before["After fork_agent(A) -> B (zero GPU bytes copied)"]
        A1["Agent A"] --> P10a["Page 10 (rc=2)"]
        A1 --> P11a["Page 11 (rc=2)"]
        B1["Agent B"] --> P10a
        B1 --> P11a
    end

    subgraph After["After prepare_write(B, slot=1) -> CowCopyOp(11 -> 12)"]
        A2["Agent A"] --> P10b["Page 10 (rc=2)"]
        A2 --> P11b["Page 11 (rc=1, untouched)"]
        B2["Agent B"] --> P10b
        B2 --> P12b["Page 12 (rc=1, D2D copy + mutate)"]
    end

    Before -->|"CoW write fault"| After
```

`snapshot_agent(agent)` marks mapped pages immutable and writes raw tensor bytes to L2 NVMe. Any subsequent write triggers CoW even when `refcount == 1`.

### 3.4 Multi-Timescale Tagging (`TimescaleClass`)

Pages carry `Fast`, `Medium`, or `Slow` tags (inspired by *Continuum Memory Systems*) to prepare for Phase 1 online vs. sleep-consolidation scheduling.

---

## 4. Dual-Queue Scheduler (`DualQueueScheduler`)

Implemented in `crates/deltavm-core/src/scheduler.rs` and exposed via `deltavm._core.DualQueueScheduler`:
* **Priority Decode Queue:** Preempts updates whenever no update has reached its staleness `deadline_tick`.
* **Deadline-Flexible Update Queue:** Runs in idle bubbles or at `deadline_tick`; oversized updates are split at `max_update_tokens_per_tick` to bound per-tick latency.

```mermaid
flowchart TD
    Tick["next_step() (tick += 1)"] --> Dead{"Any update with\ndeadline_tick <= tick?"}
    Dead -->|"Yes"| Cap1["Cap chunk to max_update_tokens_per_tick\n(re-queue remainder)"]
    Cap1 --> OutU1["Return WeightUpdate"]
    Dead -->|"No"| Dec{"decode_queue\nnon-empty?"}
    Dec -->|"Yes"| OutD["Pop up to max_decode_batch\nReturn DecodeBatch"]
    Dec -->|"No"| Upd{"update_queue\nnon-empty?"}
    Upd -->|"Yes"| Cap2["Cap chunk to max_update_tokens_per_tick"]
    Cap2 --> OutU2["Return WeightUpdate (idle bubble)"]
    Upd -->|"No"| OutI["Return Idle"]
```

---

## 5. Phase Gates & Status

### Phase 0 Exit Criteria — **COMPLETE**
All three empirical gates passed on RTX 5070 Ti (`sm_120`, CUDA 13.2) — full tables in [bench/README.md](../bench/README.md):
1. **Control-plane latency (`< 10 µs` at 10k agents):** PASS — `fork` `1.82 µs` p50, CoW `0.27 µs` p50, `O(log N)` LRU evict `0.063 µs` p50 (all `< 3.7 µs` p99).
2. **PCIe pinned DMA & overlap:** PASS — `70.7%` overlap efficiency hiding a 9 MiB H2D prefetch behind active BF16 GEMMs even on a power-capped laptop PCIe link.
3. **Triton paged SGMV (`< 15%` at `B=8..16`):** PASS — coalesced `(pages, rank, D_in)` + Split-K achieved `11.0%–13.0%` (`D=2048, r=8`) and `8.1%–14.7%` (`D=4096, r=16`), with `max_abs_err = 0.000000` vs. FP32 reference.

### Phase 1 — **COMPLETE (Single GPU)**
* [x] `SlabPager` 3-tier allocator + `deltavm-py` PyO3 bridge + `TieredWeightPager` async GPU runtime (verified bit-exact across 16-agent 3-tier thrashing and CoW fork isolation).
* [x] `DeltaVMEngine` + `DualQueueScheduler` co-execution loop (`test_engine.py`, `bench_engine.py`).
* [x] `HFDeltaEngine` + `PagedLinear` drop-in adapter for frozen HuggingFace CausalLMs (`q_proj`, `o_proj`), KV-cached `generate_batch()`, CoW-isolated `learn()`, and `.safetensors` agent persistence—verified on `Qwen/Qwen2.5-0.5B-Instruct` (`examples/demo_qwen_mutable_agents.py`, `bench/bench_hf_qwen.py`).

### Phase 2 (`latentsock` / Multi-GPU) — **INTRA-NODE IMPLEMENTED; MULTI-NODE PLANNED**
* [x] Zero-copy cross-process CUDA IPC delta handoff + `LatentGuard` (NaN/Inf rejection & norm clamping) + `CrossModelProjector` (`d_src -> hub -> d_dst`), verified in `test_latentsock.py` and `bench_latentsock.py`.
* [ ] Inter-node `PeerGpu` transport over UCX / NCCL / GPUDirect RDMA for multi-GPU clusters.

```mermaid
flowchart LR
    Src["Source Agent Process\n(GPU VRAM Delta / Latent)"] -->|"CUDA IPC handle\n(zero host copy)"| Guard["LatentGuard\nfinite check + L2 clamp"]
    Guard --> Proj["CrossModelProjector\nd_src -> hub_dim -> d_dst"]
    Proj --> Dst["Receiver Model Process\n(GPU VRAM)"]
```

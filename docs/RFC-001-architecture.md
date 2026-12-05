# RFC-001: DeltaVM Core Architecture

* **Status:** Draft (Phase 0)
* **Author:** balaji-g
* **License:** Apache-2.0

---

## 1. Problem Statement

Current LLM inference engines assume model parameters $\Theta$ are globally shared and read-only. Every long-lived agent therefore accumulates state either in:
1. **Linearly growing KV caches** (bounded by HBM capacity and quadratic/bandwidth scaling), or
2. **External text/vector stores** (lossy retrieval that still requires re-prefilling text tokens).

Meanwhile, multi-agent pipelines exchange context by decoding internal states into text/JSON and re-encoding them on the receiver.

**DeltaVM** introduces a software hypervisor layer for commodity NVIDIA GPUs that makes **mutable per-agent fast-weight deltas** ($\Delta \Theta_i$) first-class virtual memory objects—supporting microsecond tiered paging, copy-on-write branching, co-scheduled online/sleep updates, and direct GPU-to-GPU delta/latent transport.

---

## 2. Design Principles

1. **Control Plane vs. Data Plane Separation**
   * **Control plane (Rust):** Deterministic, zero-GC page-table management, CoW reference counting, multi-timescale eviction policy, dual-queue admission/scheduling, and pluggable transport coordination.
   * **Execution plane (Python / Triton / CUDA):** Frozen base-model execution, fused batched Segmented Gather Matrix-Vector/Matrix-Matrix (SGMV) forward kernels, chunked fast-weight update kernels, and overlapped async CUDA DMA streams.
2. **Single-GPU Real, Multi-GPU Native**
   * Every memory movement (`HBM ↔ Pinned DRAM ↔ NVMe`) flows through a unified `StateTransport` trait so local single-GPU builds exercise the exact same paging protocol that `CUDA IPC` and `UCX / GPUDirect RDMA` implement on multi-GPU clusters.
3. **Strict Tenant Isolation**
   * Mutating an agent's fast-weight page must **never** alias or corrupt another agent's page. Shared pages (created via `fork()`) are strictly read-only until copied on first write (CoW).
4. **Protect Decode P99 Above All**
   * Forward decode requests always preempt deadline-flexible weight-update chunks. Updates are budgeted into bounded micro-chunks and scheduled into idle SM/batch bubbles.

---

## 3. Memory Model: Virtual Weight Pages

### 3.1 Representation of Per-Agent Mutable State

Each active agent $a$ holds an `AgentHandle` referencing a `PageTable` over fixed-shape **Weight Pages** (`WeightPageId`, 64-bit monotonic or content-addressed hash for immutable snapshots).

A logical fast-weight delta for a transformer backbone (e.g., 1.5B–8B parameters) is sharded into uniform pages across target layers/projections (e.g., low-rank $(A, B)$ adapters on `q_proj, v_proj, o_proj, down_proj` or TTT fast-weight MLP blocks):

```text
Example Footprint (3B Backbone, 36 layers, hidden=2048, rank=8, BF16):
  Per targeted linear projection: 2 * (2048 * 8) * 2 B = 64 KiB
  4 projections/layer * 36 layers                     = 9.0 MiB / agent
```

On a workstation GPU with **12 GB VRAM + 64 GB Host RAM over PCIe Gen 5 x16** (~30–50 GB/s practical pinned DMA):
* **L0 (VRAM Hot Pool, e.g., 2 GB):** ~220 concurrently resident agents.
* **L1 (Pinned Host DRAM Warm Pool, e.g., 32 GB):** ~3,600 warm agents; single-agent H2D page-in takes **~180–300 µs** (hidable behind an async prefetch stream across 1 decode step).
* **L2 (NVMe Cold Store):** 10,000+ snapshotted / forked agent weight trees.

### 3.2 Multi-Timescale Tiers (Continuum Memory Mapping)

Inspired by *Nested Learning / Continuum Memory Systems*, each weight page carries a `TimescaleClass`:

| Class | Update Cadence | Intended Role | Default Residency |
| :--- | :--- | :--- | :--- |
| `Fast` | Per-turn / per-chunk (online) | Working session memory, active tool context | L0 VRAM (pinned while active) |
| `Medium` | Periodic idle bursts | Multi-session task adaptation | L0 $\leftrightarrow$ L1 Pinned DRAM |
| `Slow` | Background sleep consolidation | Long-term distilled knowledge / skills | L1 Pinned DRAM $\leftrightarrow$ L2 NVMe |

An agent's effective forward delta is the sum of its active timescale deltas (composable via SGMV without materializing merged copies unless explicitly compacted).

### 3.3 Copy-on-Write `fork()` and `snapshot()`

```text
Parent Agent A:   [ Page 10 (rc=1) | Page 11 (rc=1) | Page 12 (rc=1) ]
                        │
                        ▼  fork(A) -> Child B   (O(pages), zero tensor copy)
Parent Agent A:   [ Page 10 (rc=2) | Page 11 (rc=2) | Page 12 (rc=2) ]
Child  Agent B:   [ Page 10 (rc=2) | Page 11 (rc=2) | Page 12 (rc=2) ]
                        │
                        ▼  B mutates slot 1     (CoW fault allocates Page 13)
Parent Agent A:   [ Page 10 (rc=2) | Page 11 (rc=1) | Page 12 (rc=2) ]
Child  Agent B:   [ Page 10 (rc=2) | Page 13 (rc=1) | Page 12 (rc=2) ]
```

* `fork(parent_id)` increments reference counts on all mapped `WeightPageId`s in $O(\text{num\_pages})$ CPU time with **zero GPU memory copies**.
* `begin_write(agent_id, slot)` checks `refcount(page_id) > 1`; if shared, allocates a fresh page, queues a device-to-device `cudaMemcpyAsync` copy, decrements the old refcount, and updates the agent's page table before the update kernel launches.
* `snapshot(agent_id)` marks pages immutable and writes a content-addressed manifest to L2 NVMe.

---

## 4. Dual-Queue Co-Execution Scheduler

Following the co-execution framing in *Mutable Inference* (`arXiv:2611.18523`), DeltaVM partitions GPU work into two queues:

1. **Priority Queue (`Decode` / `Prefill`):**
   * Latency-sensitive token generation.
   * Before step $t$ executes, the scheduler issues async `prefetch(agent_ids)` on a dedicated DMA stream for step $t+1$'s batch.
2. **Deadline-Flexible Queue (`OnlineUpdate` / `SleepConsolidate`):**
   * Chunked fast-weight updates (LaCT / LoRA micro-steps) and idle-time self-study consolidation.
   * Dispatched only when:
     * Decode queue depth is below a configurable watermark, OR
     * An update's staleness deadline is exceeded (capped to a bounded token/FLOP budget per tick so TTFT/TPOT stays within SLO).

---

## 5. Pluggable Transport (`StateTransport` & Phase 2 `latentsock`)

All physical page movement implements a minimal async/synchronous descriptor interface in `deltavm-transport`:

```rust
pub trait StateTransport: Send + Sync {
    fn tier(&self) -> MemoryTier;
    fn read_page(&self, page_id: WeightPageId, dst: &mut [u8]) -> Result<(), TransportError>;
    fn write_page(&self, page_id: WeightPageId, src: &[u8]) -> Result<(), TransportError>;
    fn delete_page(&self, page_id: WeightPageId) -> Result<(), TransportError>;
}
```

### Evolution to Multi-GPU (`latentsock`)
* **Phase 0–1 (Local):** `MemoryTier::Hbm` (CUDA device slab), `MemoryTier::PinnedHost` (`cudaHostAlloc`), `MemoryTier::Nvme` (file-backed / `io_uring` block store).
* **Phase 2 (Multi-GPU / Cross-Model):** Add `PeerGpu` transport backed by:
  * **CUDA IPC** (intra-node, zero-copy `cudaIpcMemHandle_t`), and
  * **UCX / NCCL / GPUDirect RDMA** (inter-node tensor pipes).
  * Supports two payload types:
    1. **Fast-Weight Delta Packets** (few MB, model-family native or projected), and
    2. **Projected KV / Latent Pages** (for cross-model `LatentMAS` / `C2C` handoffs with receiver-conditioned filtering and target-side safety guards).

---

## 6. Phase 0 Exit Criteria (Before Phase 1 Runtime)

Before building the full serving loop, we must verify three empirical numbers on local hardware via reproducible scripts in `bench/`:

1. **Page-Table Overhead:** Rust `WeightPageTable` `fork()` + CoW write-fault + LRU tier eviction latency $< 10\text{ }\mu\text{s}$ per agent operation under 10,000 simulated agents.
2. **PCIe Pinned DMA Latency:** Measured H2D/D2H bandwidth and p50/p99 transfer time for 4–16 MiB weight pages between pinned host RAM and GPU VRAM, confirming single-step prefetch overlap is feasible.
3. **Batched Mutable SGMV Kernel:** Measured Triton/CUDA forward overhead of applying distinct per-agent rank-8/16 deltas across a mixed batch vs. frozen base GEMM, confirming $< 15\%$ step overhead at batch sizes 8–32.

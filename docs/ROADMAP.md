# DeltaVM Engineering Roadmap

Every milestone below targets one concrete unsolved problem and has an explicit,
reproducible **Pass / Fail Gate** backed by a script in `bench/`.

```mermaid
flowchart LR
    V0["V0 Foundation (Done)\nRust SlabPager · PyO3 · Triton SGMV\nHF Qwen2.5 · Local CUDA IPC"]
    M1["M1 Continual Learning\n50-fact forgetting bench\nFast+Slow composition & sleep"]
    M2["M2 Non-Blocking Consolidation\nDisaggregated worker process\nCUDA IPC atomic page swap"]
    M3["M3 Async Serving Loop\nContinuous step batching\ndeltavm serve HTTP API"]
    M4["M4 Multi-GPU / Multi-Node\nUCX / NCCL / RDMA latentsock\nGPU0 Decode + GPU1 Sleep"]

    V0 --> M1 --> M2 --> M3 --> M4
```

---

## Completed Foundation (V0)

* [x] **Phase 0:** `WeightPageTable` ($O(\log N)$ LRU `< 3.7 µs` p99 at 10k agents), PCIe pinned DMA overlap (`70.7%`), coalesced Split-K Triton SGMV (`1.0%–14.7%` overhead at `B=1..16`, `max_abs_err = 0.0`).
* [x] **Phase 1:** `SlabPager` 3-tier allocator + `deltavm-py` PyO3 bridge + `TieredWeightPager` + `DeltaVMEngine` + `HFDeltaEngine` (`Qwen/Qwen2.5-0.5B-Instruct`, `87.0%` throughput retained at `B=8`, `1.32 MiB/agent`, `5.90 µs/fork`).
* [x] **Phase 2 (Intra-Node):** `latentsock` 2-process zero-copy CUDA IPC (`2.68×` faster than host D2H+H2D on 9 MiB deltas) + `LatentGuard` + `CrossModelProjector`.

---

## M1 — Continual Learning & Dual-Timescale Composition *(In Progress — Single GPU)*

* **Hard Problem:** Sequential single-timescale LoRA updates (`learn()`) suffer from catastrophic forgetting of earlier facts and degrade held-out general language modeling perplexity.
* **Deliverables:**
  1. `bench/bench_forgetting.py` — Deterministic 50-fact sequential learning benchmark (10 episodes × 5 private facts) measuring old-fact recall, overall 50-fact recall, and held-out general perplexity drift on `Qwen/Qwen2.5-0.5B-Instruct`.
  2. **Dual-Timescale (`Fast` + `Slow`) Additive Composition** in `HFDeltaEngine` (inspired by *Continuum Memory Systems*): separate `Fast` session delta pages and `Slow` consolidated delta pages composed additively at inference via `paged_lora_add_`.
  3. **Sleep Consolidation (`sleep_consolidate`)**: KL-anchored replay consolidation transferring `Fast` session facts into `Slow` pages, then resetting `Fast` to zero.
* **Pass / Fail Gate:**
  * Clearly beat naive sequential `learn()` on 50-fact retention (target $\ge 80\%$ recall) while keeping held-out general perplexity drift `< 5%`.

---

## M2 — Non-Blocking Disaggregated Consolidation *(Planned — Single GPU $\rightarrow$ 2 Procs)*

* **Hard Problem:** Running `learn()` inline on the serving GPU (~94 ms/step on 0.5B) stalls concurrent decode requests and spikes P99 latency.
* **Deliverables:**
  1. Atomic page-swap primitive in Rust `SlabPager` (`swap_agent_pages`) so updated weights replace live pages cleanly between decode steps.
  2. Background consolidation worker process that trains updated fast/slow deltas asynchronously and teleports the resulting `1.3–9 MiB` delta back to the serving process over `latentsock` CUDA IPC.
  3. `bench/bench_nonblocking.py` measuring decode P99 with vs. without concurrent background consolidation.
* **Pass / Fail Gate:**
  * `< 5%` P99 decode latency regression while background consolidation runs continuously (vs. blocking inline stalls in V0).

---

## M3 — Async Continuous-Batching Server (`deltavm serve`) *(Planned — Single GPU)*

* **Hard Problem:** HuggingFace's synchronous padded `model.generate()` cannot serve live asynchronous multi-agent traffic or overlap step $t+1$ DMA prefetching with step $t$ decode.
* **Deliverables:**
  1. Step-level continuous batching loop interleaving prefill/decode with step-ahead `SlabPager` DMA prefetching.
  2. Minimal HTTP API (`/v1/agents`, `/v1/agents/{id}/fork`, `/v1/agents/{id}/learn`, `/v1/completions`).
  3. `bench/bench_serve.py` stress-testing 64+ oversubscribed stateful agents under concurrent HTTP load.
* **Pass / Fail Gate:**
  * Serve 64+ oversubscribed stateful agents (4×–8× HBM) concurrently over HTTP with live `fork()` and background `learn()` with zero state corruption or dropped requests.

---

## M4 — Multi-GPU / Multi-Node `latentsock` *(Planned — Multi-GPU Cluster)*

* **Hard Problem:** Scaling mutable-weight decode, dedicated sleep-consolidation GPUs, and heterogeneous cross-model latent handoffs across multiple physical GPUs and nodes.
* **Deliverables:**
  1. `PeerGpu` backend (`NCCL` / `UCX` / `GPUDirect RDMA`) plugged into `deltavm-transport` and `latentsock`.
  2. Disaggregated multi-GPU deployment: **GPU 0 = Decode Hypervisor**, **GPU 1 = Sleep Consolidation Worker**, streaming live 1–9 MiB deltas over high-speed GPU fabric.
* **Pass / Fail Gate:**
  * Sub-millisecond cross-GPU delta swap with `< 1%` P99 decode jitter under sustained cluster consolidation load.

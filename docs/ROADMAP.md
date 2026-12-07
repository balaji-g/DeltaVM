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

## M1 — Continual Learning & Dual-Timescale Composition *(In Progress — Track B Baseline Established)*

* **Hard Problem:** Sequential single-timescale LoRA updates (`learn()`) suffer from catastrophic forgetting of earlier facts and degrade held-out general language modeling perplexity.
* **Deliverables:**
  * [x] `bench/bench_forgetting.py` — Zero-leakage 50-fact sequential benchmark comparing `icl`, `rag`, `naive`, `bounded_replay`, and `dual_kl` on `Qwen/Qwen2.5-0.5B-Instruct` (`assert` enforcing disjoint calibration anchors vs. held-out eval texts).
  * [x] Dual-timescale (`Fast` + `Slow`) additive composition + gradient-clipped KL-anchored `sleep_consolidate()` in `HFDeltaEngine`.
  * [ ] Tighten PPL drift from `+14.74%` to `< 5%`, replace raw replay list with bounded/synthetic self-study replay, and scale evaluation to `Qwen2.5-7B` + standard benchmarks (RULER / LongMemEval / MMLU).
* **Current Status vs. Gate:**
  * Recall: **`50/50 (100%)`** (`dual_kl` at 15 prompt tokens) vs. `36/50 (72%)` (`rag`), `19/50 (38%)` (`bounded_replay`), `5/50 (10%)` (`naive`) — **EXCEEDS `>= 80%` recall gate**.
  * General PPL drift: **`+14.74%`** (down 4× from `+56.83%` naive) — **not yet under `< 5%` gate**.

---

## M2 — Non-Blocking Disaggregated Consolidation *(Implemented on 1 GPU; Ready for 2-GPU Validation)*

* **Hard Problem:** Running `learn()` inline on the serving GPU stalls concurrent decode requests (`230.9 ms` open-loop P99 vs. `38.2 ms` clean baseline — `6.0×` HOL stall).
* **Deliverables:**
  * [x] Atomic `replace_agent_pages()` in Rust `SlabPager` & `deltavm-py` + `commit_external_delta()` in `TieredWeightPager` (preserves CoW forks untouched).
  * [x] `DisaggregatedConsolidator` (`python/deltavm/runtime/consolidation_worker.py`) — separate OS process delivering updated deltas over CUDA IPC + `LatentGuard`.
  * [x] `bench/bench_nonblocking.py` — Open-loop Poisson arrival harness measuring true end-to-end wait + execution P99.
  * [ ] Re-run `--worker-device cuda:1` on a 2-GPU node (or CUDA Green Contexts / MPS) to eliminate single-GPU SM sharing and verify `< 5%` P99 regression.
* **Current Status vs. Gate (1-GPU `cuda:0` shared SMs):**
  * Open-loop P99 dropped `230.88 ms -> 144.11 ms` (**1.60× reduction** even sharing 1 GPU) with **`280.2 µs`** atomic IPC swap; hardware-isolated 2-GPU run pending cluster access.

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

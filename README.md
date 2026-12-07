# DeltaVM

**Mutable-weight inference hypervisor and zero-text tensor transport for stateful AI agents on commodity GPUs.**

> **Status:** Single-GPU runtime & M2 disaggregated CUDA IPC consolidation implemented (`v0.1.0-dev`), verified end-to-end on `Qwen/Qwen2.5-0.5B-Instruct` (`82.9%–84.2%` throughput retained under real 8× HBM oversubscription, `50/50` 100% recall with `dual_kl` vs. `72%` RAG / `10%` naive LoRA, and `280 µs` atomic CUDA IPC page swap). Every number in this repo maps to a runnable script in [bench/README.md](bench/README.md).

---

## Implemented Today

* **Rust Control Plane (`crates/deltavm-core`, `forbid(unsafe_code)`):**
  * `SlabPager` — 3-tier physical slot allocator (`HBM`, `PinnedHost`, `Nvme`), $O(\log N)$ `BTreeSet` LRU eviction, batch pinning, $O(\text{slots})$ CoW `fork_agent()`, immutable `snapshot_agent()`, atomic `replace_agent_pages()` (preserves CoW forks while swapping in externally consolidated weights), and refcounted reclamation.
  * `DualQueueScheduler` — priority decode batching with deadline-guarded, chunk-capped weight updates.
* **PyO3 Bridge (`crates/deltavm-py` $\rightarrow$ `deltavm._core`):**
  * Exposes `SlabPager` and `DualQueueScheduler` via `maturin`. Rust emits flat integer `DmaOp` / `CowCopyOp` / `ReplacePagesPlan` instructions—zero raw GPU pointers cross the FFI boundary.
* **Single-GPU Runtime (`python/deltavm/`):**
  * `TieredWeightPager` (`runtime/pager.py`) — L0 VRAM & L1 pinned host slabs, dedicated async `dma_stream` + `cudaEvent` handoff, GPU D2D CoW copies, `commit_external_delta()` atomic swaps, and atomic raw-binary L2 NVMe files.
  * `paged_lora_add_` (`kernels/sgmv.py`) — Triton Split-K paged SGMV kernel with coalesced `(num_pages, rank, D_in)` / `(num_pages, rank, D_out)` layouts.
  * `HFDeltaEngine` (`runtime/hf_adapter.py`) — wraps any frozen HuggingFace CausalLM (`q_proj`, `o_proj`) via `PagedLinear` for KV-cached `generate_batch()`, dual-timescale (`Fast` + `Slow`) additive composition, gradient-clipped `learn()`, KL-anchored `sleep_consolidate()`, and `.safetensors` agent save/load.
  * `DisaggregatedConsolidator` (`runtime/consolidation_worker.py`) — separate OS worker process (`cuda:0` on 1 GPU, `cuda:1` on multi-GPU) consolidating weights asynchronously and teleporting updated deltas back via CUDA IPC + `LatentGuard`.
  * `DeltaVMEngine` (`runtime/engine.py`) — standalone frozen BF16 Transformer wired to `DualQueueScheduler` for open-loop co-scheduled decode/update evaluation.
* **Intra-Node `latentsock` (`python/deltavm/transport/latentsock.py`):**
  * Cross-process zero-copy CUDA IPC delta handoff (`2.68×` faster than host D2H+H2D on 9 MiB deltas), `LatentGuard` (NaN/Inf rejection + L2 norm clamp), and `CrossModelProjector` (`d_src -> hub -> d_dst`).

## Open Hard Problems (Not Solved Yet)

Being transparent about what remains before publication/production scale:
1. **Continual learning without full replay & `< 5%` PPL drift:** `dual_kl` hits `50/50 (100%)` recall on `Qwen2.5-0.5B` (vs. `72%` RAG, `10%` naive LoRA) with `+14.74%` held-out PPL drift (down from `+56.83%`), but still relies on an episodic replay list and exceeds our `< 5%` PPL drift gate. Next: synthetic self-study replay (*Cartridges*-style), tighter KL/trust-region bounds, and 7B–8B evaluation on standard benchmarks (LongMemEval / RULER / MMLU).
2. **True hardware SM isolation for M2:** `DisaggregatedConsolidator` already cuts single-GPU open-loop decode P99 by `1.60×` (`230.9 ms -> 144.1 ms`) with `280 µs` atomic swaps, but sharing one GPU still incurs SM contention; running `--worker-device cuda:1` on a 2-GPU node (or CUDA Green Contexts / MPS) is needed to hit `< 5%` P99 regression.
3. **Production serving kernel stack:** Replacing HuggingFace's padded `model.generate()` with continuous ragged batching, CUDA Graphs, and quantized (FP8/INT4) base weights.
4. **Multi-node fabric:** Adding UCX / NCCL / GPUDirect RDMA backends behind `StateTransport` and `latentsock`.

---

## Architecture (Current Code)

```mermaid
flowchart TB
    App["User / Demo (HFDeltaEngine / DeltaVMEngine)"]
    PyO3["deltavm._core (PyO3 Bridge)"]

    subgraph Rust["Rust Control Plane (crates/deltavm-core, forbid unsafe)"]
        SP["SlabPager\n3-tier slots · O(log N) LRU · CoW"]
        DQS["DualQueueScheduler\npriority decode · deadline updates"]
    end

    subgraph Exec["GPU Execution Plane (python/deltavm)"]
        HF["Frozen HF CausalLM + PagedLinear\n(Fast + Slow additive composition)"]
        Pager["TieredWeightPager\nasync dma_stream + cudaEvent + atomic swap"]
        SGMV["paged_lora_add_\nTriton Split-K SGMV"]
        Worker["DisaggregatedConsolidator\nseparate OS proc (cuda:0 or cuda:1)"]
        LS["latentsock\nCUDA IPC · LatentGuard · CrossModelProjector"]
    end

    subgraph Tiers["Memory Tiers"]
        L0["L0 GPU VRAM Slabs"]
        L1["L1 Pinned Host DRAM"]
        L2["L2 Local NVMe (.dvm / .safetensors)"]
    end

    App --> HF
    App -->|"create / fork / prepare_batch / learn"| PyO3
    PyO3 --> SP
    PyO3 --> DQS
    SP -->|"integer DmaOp[] · CowCopyOp · hbm_slot[]"| Pager
    Pager <--> L0
    Pager <--> L1
    Pager <--> L2
    L0 --> SGMV
    SGMV --> HF
    Worker <-->|"CUDA IPC deltas + LatentGuard"| LS
    L0 <-->|"atomic replace_agent_pages"| LS
```

See [docs/RFC-001-architecture.md](docs/RFC-001-architecture.md) for invariants and stream-sync diagrams, and [docs/ROADMAP.md](docs/ROADMAP.md) for gate-driven milestones (M1–M4).

---

## Repository Layout

```text
DeltaVM/
├── crates/
│   ├── deltavm-core/       # WeightPageTable, SlabPager, DualQueueScheduler + bench_page_table
│   ├── deltavm-py/         # PyO3 extension module (deltavm._core)
│   ├── deltavm-transport/  # StateTransport trait + InMemory & FsSnapshot backends
│   └── deltavm-cli/        # CLI entrypoint (`deltavm selftest`)
├── python/
│   ├── deltavm/
│   │   ├── memory.py               # Delta footprint estimation helpers
│   │   ├── kernels/sgmv.py         # Triton coalesced Split-K paged SGMV kernel
│   │   ├── runtime/pager.py        # TieredWeightPager (HBM <-> Pinned DRAM <-> NVMe)
│   │   ├── runtime/engine.py              # DeltaVMEngine + DualQueueScheduler loop
│   │   ├── runtime/hf_adapter.py          # PagedLinear + HFDeltaEngine (Fast+Slow + sleep)
│   │   ├── runtime/consolidation_worker.py# M2 DisaggregatedConsolidator (CUDA IPC worker)
│   │   └── transport/latentsock.py        # PacketMetadata, LatentGuard, CrossModelProjector
│   └── tests/                             # CPU PyO3 tests + CUDA SGMV/pager/engine/HF/IPC tests
├── examples/               # Runnable Qwen2.5 mutable-agent demo
├── bench/                  # Reproducible benchmarks, JSON harness & RTX 5070 Ti baselines
├── docs/                   # Architecture RFCs
└── scripts/                # Copyright & SPDX header check
```

---

## Quickstart

```bash
# Rust checks & tests
cargo test --workspace
cargo run --bin deltavm -- selftest

# Python checks & CPU tests (builds deltavm._core via maturin)
uv run --extra dev ruff check python/ bench/ examples/
uv run --extra dev pytest

# Full GPU tests + live Qwen2.5-0.5B mutable-agent demo (requires NVIDIA CUDA GPU)
uv sync --extra dev --extra gpu --extra hf
TRITON_DEFAULT_FP_FUSION=1 .venv/bin/pytest -v
TRITON_DEFAULT_FP_FUSION=1 .venv/bin/python examples/demo_qwen_mutable_agents.py
TRITON_DEFAULT_FP_FUSION=1 .venv/bin/python bench/bench_hf_qwen.py
```

---

## References

1. **TTT-E2E** — Tandon, Dalal, ..., Sun et al. (Dec 2025; [`arXiv:2512.23675`](https://arxiv.org/abs/2512.23675)).
2. **LaCT** — Zhang et al. (May 2025; [`arXiv:2505.23884`](https://arxiv.org/abs/2505.23884)).
3. **Mutable Inference** — Gao, Dai, Morsali, Huo, Stan (Nov 2026; [`arXiv:2611.18523`](https://arxiv.org/abs/2611.18523)).
4. **Nested Learning & Continuum Memory Systems** — Behrouz, Razaviyayn, Zhong, Mirrokni (Google Research, NeurIPS 2025).
5. **LatentMAS & Cache-to-Cache** — Zou et al. ([`arXiv:2511.20639`](https://arxiv.org/abs/2511.20639)), Fu et al. ([`arXiv:2510.03215`](https://arxiv.org/abs/2510.03215)).

---

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

Copyright 2026 balaji-g.

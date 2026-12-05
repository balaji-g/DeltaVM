# DeltaVM

**Mutable-weight inference hypervisor and zero-text tensor transport for stateful AI agents on commodity GPUs.**

> **Status:** Single-GPU runtime complete (`v0.1.0-dev`), verified end-to-end on `Qwen/Qwen2.5-0.5B-Instruct` (`87.0%` throughput retained at `B=8` distinct agents, `1.32 MiB/agent`, `5.90 µs/fork`) plus intra-node CUDA IPC (`latentsock`). Every number in this repo maps to a runnable script in [bench/README.md](bench/README.md).

---

## Implemented Today

* **Rust Control Plane (`crates/deltavm-core`, `forbid(unsafe_code)`):**
  * `SlabPager` — 3-tier physical slot allocator (`HBM`, `PinnedHost`, `Nvme`), $O(\log N)$ `BTreeSet` LRU eviction, batch pinning, $O(\text{slots})$ CoW `fork_agent()`, immutable `snapshot_agent()`, and refcounted reclamation.
  * `DualQueueScheduler` — priority decode batching with deadline-guarded, chunk-capped weight updates.
* **PyO3 Bridge (`crates/deltavm-py` $\rightarrow$ `deltavm._core`):**
  * Exposes `SlabPager` and `DualQueueScheduler` via `maturin`. Rust emits flat integer `DmaOp` / `CowCopyOp` plans—zero raw GPU pointers cross the FFI boundary.
* **Single-GPU Runtime (`python/deltavm/`):**
  * `TieredWeightPager` (`runtime/pager.py`) — L0 VRAM & L1 pinned host slabs, dedicated async `dma_stream` + `cudaEvent` handoff, GPU D2D CoW copies, and atomic raw-binary L2 NVMe files.
  * `paged_lora_add_` (`kernels/sgmv.py`) — Triton Split-K paged SGMV kernel with coalesced `(num_pages, rank, D_in)` / `(num_pages, rank, D_out)` layouts.
  * `HFDeltaEngine` (`runtime/hf_adapter.py`) — wraps any frozen HuggingFace CausalLM (`q_proj`, `o_proj`) via `PagedLinear` for KV-cached `generate_batch()`, CoW-isolated `learn()`, and `.safetensors` agent save/load (`examples/demo_qwen_mutable_agents.py`).
  * `DeltaVMEngine` (`runtime/engine.py`) — standalone frozen BF16 Transformer wired to `DualQueueScheduler` for co-scheduled decode/update testing.
* **Intra-Node `latentsock` (`python/deltavm/transport/latentsock.py`):**
  * Cross-process zero-copy CUDA IPC delta handoff (`2.68×` faster than host D2H+H2D on 9 MiB deltas), `LatentGuard` (NaN/Inf rejection + L2 norm clamp), and `CrossModelProjector` (`d_src -> hub -> d_dst`).

## Open Hard Problems (Not Solved Yet)

Being transparent about what remains before production scale:
1. **Continual learning stability:** Plain AdamW next-token updates on a standard pretrained model memorize facts quickly (`loss 2.50 -> 0.00`) but degrade/overfit if repeated hundreds of times without meta-trained base weights (*TTT-E2E*), self-study distillation (*Cartridges*), or multi-timescale consolidation (*Continuum Memory Systems*).
2. **Forward/backward co-execution P99:** On one GPU without SM partitioning (CUDA Green Contexts / MPS) or disaggregated update workers, an active backward update (`~94 ms/step` on 0.5B) stalls concurrent decode requests arriving mid-step.
3. **Production serving kernel stack:** Replacing HuggingFace's padded `model.generate()` with continuous ragged batching, CUDA Graphs, and quantized (FP8/INT4) base weights.
4. **Multi-node fabric:** Adding UCX / NCCL / GPUDirect RDMA backends behind `StateTransport` and `latentsock` (including disaggregated sleep-worker $\rightarrow$ decode-node delta teleportation).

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
        HF["Frozen HF CausalLM + PagedLinear"]
        Pager["TieredWeightPager\nasync dma_stream + cudaEvent"]
        SGMV["paged_lora_add_\nTriton Split-K SGMV"]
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
    L0 <-->|"zero-copy cross-process IPC"| LS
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
│   │   ├── runtime/engine.py       # DeltaVMEngine + DualQueueScheduler loop
│   │   ├── runtime/hf_adapter.py   # PagedLinear + HFDeltaEngine (HuggingFace CausalLM)
│   │   └── transport/latentsock.py # PacketMetadata, LatentGuard, CrossModelProjector
│   └── tests/                      # CPU PyO3 tests + CUDA SGMV/pager/engine/HF/IPC tests
├── examples/               # Runnable Qwen2.5 mutable-agent demo
├── bench/                  # Reproducible benchmarks & RTX 5070 Ti baselines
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

# DeltaVM

**Mutable-weight inference hypervisor and zero-text tensor transport for stateful AI agents on commodity GPUs.**

> **Status:** Phase 0 & Phase 1 complete on single GPU; Phase 2 intra-node CUDA IPC (`latentsock`) implemented (`v0.1.0-dev`). Every claim below matches tested code in CI and measured local GPU scripts in [bench/README.md](bench/README.md).

---

## Problem

Production LLM serving engines (vLLM, SGLang, TensorRT-LLM) assume model weights are read-only and shared across all requests, forcing long-lived agent state into growing KV caches or external text stores. Multi-agent pipelines then serialize internal states into JSON/English over HTTP.

DeltaVM provides:
1. **Virtual Weight Memory:** Per-agent mutable low-rank weight deltas paged across **L0 GPU VRAM $\leftrightarrow$ L1 Pinned Host DRAM $\leftrightarrow$ L2 NVMe** with $O(\text{slots})$ copy-on-write `fork()`.
2. **Co-Scheduled Mutable Inference:** Priority decode batches + deadline-guarded online/sleep fast-weight updates on a frozen Transformer backbone.
3. **Zero-Text Tensor Transport (`latentsock`):** Cross-process zero-copy CUDA IPC tensor handoffs with target-side safety guarding (`LatentGuard`) and cross-model hub projection (`CrossModelProjector`).

---

## Implemented Today

* **Rust Control Plane (`crates/deltavm-core`, `forbid(unsafe_code)`):**
  * `SlabPager` — 3-tier physical slot allocator (`HBM`, `PinnedHost`, `Nvme`), $O(\log N)$ `BTreeSet` LRU eviction, batch pinning, $O(\text{slots})$ CoW `fork_agent()`, immutable `snapshot_agent()`, and refcounted reclamation.
  * `DualQueueScheduler` — priority decode batching with deadline-guarded, chunk-capped weight updates.
  * `WeightPageTable` — logical virtual weight page table (`deltavm selftest` & 10k-agent benchmark).
* **PyO3 Bridge (`crates/deltavm-py` $\rightarrow$ `deltavm._core`):**
  * Exposes `SlabPager` and `DualQueueScheduler` via `maturin`. Rust emits flat integer `DmaOp` and `CowCopyOp` plans—no raw GPU pointers cross the FFI boundary.
* **Single-GPU Runtime (`python/deltavm/`):**
  * `TieredWeightPager` (`runtime/pager.py`) — L0 VRAM & L1 pinned host slabs, dedicated async `dma_stream` + `cudaEvent` handoff, GPU D2D CoW copies, and atomic raw-binary L2 NVMe files.
  * `paged_lora_add_` (`kernels/sgmv.py`) — Triton Split-K paged SGMV kernel with coalesced `(num_pages, rank, D_in)` / `(num_pages, rank, D_out)` layouts.
  * `DeltaVMEngine` (`runtime/engine.py`) — frozen BF16 Transformer backbone + batched SGMV decode + FP32-master AdamW online/sleep fast-weight updates + `DualQueueScheduler` loop.
* **Intra-Node `latentsock` (`python/deltavm/transport/latentsock.py`):**
  * `PacketMetadata` + cross-process zero-copy CUDA IPC tensor handoff (`test_latentsock.py`, `bench_latentsock.py`).
  * `LatentGuard` — rejects NaN/Inf and L2-norm-clamps foreign latent/delta tensors.
  * `CrossModelProjector` — `d_src -> hub_dim -> d_dst` adapter (`2N` scaling) composed with `LatentGuard`.

## Planned (Multi-GPU / Next)

* HuggingFace checkpoint loader adapter (attaching `DeltaVMEngine` directly to pretrained Qwen/Llama weights without copying base tensors).
* Inter-node **UCX / NCCL / GPUDirect RDMA** backend behind `StateTransport` & `latentsock` for multi-GPU clusters.

---

## Architecture (Current Code)

```mermaid
flowchart TB
    Caller["Agent / Application Layer\n(caller CUDA stream)"]
    Engine["DeltaVMEngine\nFrozenBackbone + online/sleep updater"]
    PyO3["deltavm._core (PyO3 Bridge)"]

    subgraph Rust["Rust Control Plane (crates/deltavm-core, forbid unsafe)"]
        SP["SlabPager\n3-tier slots · O(log N) LRU · CoW"]
        DQS["DualQueueScheduler\npriority decode · deadline updates"]
    end

    subgraph Exec["GPU Execution Plane (python/deltavm)"]
        Pager["TieredWeightPager"]
        DMA["dma_stream\nasync H2D / D2H + cudaEvent"]
        SGMV["paged_lora_add_\nTriton Split-K SGMV"]
        LS["latentsock\nCUDA IPC · LatentGuard · CrossModelProjector"]
    end

    subgraph Tiers["Memory Tiers"]
        L0["L0 GPU VRAM Slabs"]
        L1["L1 Pinned Host DRAM"]
        L2["L2 Local NVMe (.dvm)"]
    end

    Caller --> Engine
    Engine -->|"submit_decode / submit_update / fork"| PyO3
    PyO3 --> SP
    PyO3 --> DQS
    SP -->|"integer DmaOp[] · CowCopyOp · hbm_slot[]"| Pager
    Pager --> DMA
    DMA <-->|"async PCIe DMA"| L0
    DMA <-->|"pinned copy"| L1
    DMA <-->|"cold spill / load"| L2
    DMA -->|"cudaEvent ready"| SGMV
    L0 --> SGMV
    SGMV --> Engine
    L0 <-->|"zero-copy cross-process IPC"| LS
```

See [docs/RFC-001-architecture.md](docs/RFC-001-architecture.md) for invariants, stream-ordering sequence diagrams, and phase gates.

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
│   │   ├── memory.py              # Delta footprint estimation helpers
│   │   ├── kernels/sgmv.py        # Triton coalesced Split-K paged SGMV kernel
│   │   ├── runtime/pager.py       # TieredWeightPager (HBM <-> Pinned DRAM <-> NVMe)
│   │   ├── runtime/engine.py      # DeltaVMEngine (frozen backbone + online/sleep updates)
│   │   └── transport/latentsock.py# PacketMetadata, LatentGuard, CrossModelProjector
│   └── tests/                     # CPU PyO3/unit tests + CUDA SGMV/pager/engine/IPC tests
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
uv run --extra dev ruff check python/ bench/
uv run --extra dev pytest

# Full GPU test suite & benchmarks (requires NVIDIA CUDA GPU)
uv sync --extra dev --extra gpu
TRITON_DEFAULT_FP_FUSION=1 .venv/bin/pytest -v
TRITON_DEFAULT_FP_FUSION=1 .venv/bin/python bench/bench_engine.py
TRITON_DEFAULT_FP_FUSION=1 .venv/bin/python bench/bench_latentsock.py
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

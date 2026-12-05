# DeltaVM

**Mutable-weight inference hypervisor for stateful AI agents on commodity GPUs.**

> **Status:** Phase 0 complete; Phase 1 in progress (`v0.1.0-dev`). Everything under **Implemented Today** is tested in CI and/or measured on local CUDA hardware in [bench/README.md](bench/README.md). Anything marked **Planned** is not built yet.

---

## Problem

Production LLM serving engines (vLLM, SGLang, TensorRT-LLM) assume model weights are read-only and shared across all requests. Long-lived agents are forced into growing KV caches or external text stores.

DeltaVM treats per-agent mutable low-rank weight deltas as virtual memory pages across **L0 GPU VRAM $\leftrightarrow$ L1 Pinned Host DRAM $\leftrightarrow$ L2 NVMe**, with copy-on-write `fork()` and a dual-queue decode/update scheduler.

---

## Implemented Today

* **Rust Control Plane (`crates/deltavm-core`, `forbid(unsafe_code)`):**
  * `SlabPager` — 3-tier physical slot allocator (`HBM`, `PinnedHost`, `Nvme`), $O(\log N)$ `BTreeSet` LRU eviction, batch pinning (prevents intra-batch thrashing), $O(\text{slots})$ CoW `fork_agent()`, immutable `snapshot_agent()`, and refcounted reclamation.
  * `WeightPageTable` — logical virtual weight page table used by standalone benchmarks and `deltavm selftest`.
  * `DualQueueScheduler` — priority decode batching with deadline-guarded, chunk-capped weight updates.
* **PyO3 Bridge (`crates/deltavm-py` $\rightarrow$ `deltavm._core`):**
  * Exposes `SlabPager` and `DualQueueScheduler` to Python via `maturin`. Rust emits flat integer `DmaOp` and `CowCopyOp` plans—no raw GPU pointers cross the FFI boundary.
* **GPU Execution Plane (`python/deltavm/`):**
  * `TieredWeightPager` (`python/deltavm/runtime/pager.py`) — contiguous L0 VRAM & L1 pinned host slabs, dedicated async `dma_stream` + `cudaEvent` handoff to the caller's CUDA stream, GPU D2D CoW copies, and atomic raw-binary L2 NVMe persistence.
  * `paged_lora_add_` (`python/deltavm/kernels/sgmv.py`) — Triton Split-K paged SGMV forward kernel using coalesced `(num_pages, rank, D_in)` / `(num_pages, rank, D_out)` layouts.
* **Verified Benchmarks ([bench/README.md](bench/README.md)):**
  * Reproducible scripts for 10k-agent control-plane latency, PCIe pinned DMA & dual-stream overlap, Triton SGMV roofline overhead, and 4× HBM-oversubscribed `TieredWeightPager` throughput.

## Planned (Not Built Yet)

* **Phase 1 (Next):** Hook `TieredWeightPager` + `DualQueueScheduler` into a frozen 1.5B–3B open-weights model with live chunked online/sleep weight updates and P99 decode isolation benchmarks.
* **Phase 2 (`latentsock` / Multi-GPU):** Add `PeerGpu` CUDA IPC (intra-node) and UCX/RDMA (inter-node) transports for cross-GPU delta and latent handoffs.

---

## Architecture (Current Code)

```mermaid
flowchart TB
    Caller["Python Caller / Model Layer\n(caller CUDA stream)"]
    PyO3["deltavm._core (PyO3 Bridge)"]

    subgraph Rust["Rust Control Plane (crates/deltavm-core, forbid unsafe)"]
        SP["SlabPager\n3-tier slots · O(log N) LRU · CoW refcounts"]
        DQS["DualQueueScheduler\npriority decode · deadline updates"]
    end

    subgraph Exec["GPU Execution Plane (python/deltavm)"]
        Pager["TieredWeightPager"]
        DMA["dma_stream\nasync H2D / D2H + cudaEvent"]
        SGMV["paged_lora_add_\nTriton Split-K SGMV"]
    end

    subgraph Tiers["Memory Tiers"]
        L0["L0 GPU VRAM Slabs\nA: (slots, r, D_in) · B: (slots, r, D_out)"]
        L1["L1 Pinned Host DRAM\npage-locked DMA pool"]
        L2["L2 Local NVMe\natomic raw .dvm files"]
    end

    Caller -->|"create / fork / prepare_batch / mutate"| PyO3
    PyO3 --> SP
    PyO3 --> DQS
    SP -->|"integer DmaOp[] · CowCopyOp · hbm_slot[]"| Pager
    Pager --> DMA
    DMA <-->|"async PCIe DMA"| L0
    DMA <-->|"pinned copy"| L1
    DMA <-->|"cold spill / load"| L2
    DMA -->|"cudaEvent ready"| SGMV
    L0 --> SGMV
    SGMV -->|"y += scale * (x A^T B)"| Caller
```

See [docs/RFC-001-architecture.md](docs/RFC-001-architecture.md) for invariants, memory math, and phase gates.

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
│   │   ├── memory.py       # Delta footprint estimation helpers
│   │   ├── kernels/sgmv.py # Triton coalesced Split-K paged SGMV kernel
│   │   └── runtime/pager.py# TieredWeightPager (HBM <-> Pinned DRAM <-> NVMe)
│   └── tests/              # CPU PyO3/memory tests + CUDA SGMV/pager integration tests
├── bench/                  # Reproducible benchmarks & recorded hardware baselines
├── docs/                   # Architecture RFCs
└── scripts/                # Copyright & SPDX header check
```

---

## Quickstart

```bash
# Rust checks & tests
cargo test --workspace
cargo run --bin deltavm -- selftest

# Python checks & CPU tests (builds deltavm._core automatically via maturin)
uv run --extra dev ruff check python/ bench/
uv run --extra dev pytest

# GPU tests & benchmarks (requires NVIDIA CUDA GPU)
uv sync --extra dev --extra gpu
TRITON_DEFAULT_FP_FUSION=1 .venv/bin/pytest -v
TRITON_DEFAULT_FP_FUSION=1 .venv/bin/python bench/bench_pager.py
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

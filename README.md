# DeltaVM

**A Mutable-Weight Inference Hypervisor & Zero-Text Latent Transport for Stateful AI Agents.**

> **Status:** Early Architecture & Phase 0 Foundation (`v0.1.0-dev`). Interfaces and benchmarks are under active development; no unverified performance claims are published until reproducible scripts exist in `bench/`.

---

## Why DeltaVM?

Modern LLM serving engines (vLLM, SGLang, TensorRT-LLM) treat **model weights as immutable, read-only constants** shared across all tenants, forcing long-lived agent state into ever-growing KV caches or external vector databases. Meanwhile, multi-agent systems communicate by collapsing internal representations into 1D English/JSON tokens over HTTP, forcing receiving models to re-tokenize and re-prefill from scratch.

Recent 2025–2026 breakthroughs proved both assumptions are obsolete—yet left a wide-open software systems gap on commodity GPUs:

| Layer | State of the Art (2025–2026) | Gap |
| :--- | :--- | :--- |
| **Algorithms** | TTT-E2E (`arXiv:2512.23675`), LaCT (`arXiv:2505.23884`), Nested Learning / Continuum Memory Systems (NeurIPS 2025), LatentMAS (`arXiv:2511.20639`), Cache-to-Cache (`arXiv:2510.03215`) | Single-tenant research scripts; no production multi-agent runtime |
| **Custom Silicon** | Mutable Inference Accelerators (Gao et al., `arXiv:2611.18523`) | Requires custom NPU/ASIC microarchitecture |
| **Commodity GPU OS / Hypervisor** | **DeltaVM** | Multi-tenant software hypervisor for mutable fast-weight paging, CoW weight forking, co-scheduled updates, and direct GPU-to-GPU delta/latent transport |

---

## Core Primitives

1. **Virtual Weight Memory (`WeightPageTable`)**
   Treats per-agent mutable fast-weight deltas (micro-LoRA / chunked Test-Time Training states) like OS virtual memory pages across **L0 HBM/VRAM $\leftrightarrow$ L1 Pinned Host DRAM $\leftrightarrow$ L2 NVMe**, organized by update timescale (inspired by Continuum Memory Systems).
2. **Copy-on-Write Neural Forking (`fork()` / `snapshot()`)**
   Branches a live agent's mutable weight pages in $O(1)$ time via page-level refcounting—allowing speculative parallel agent rollouts that mutate divergent weight states and either commit or discard cleanly.
3. **Co-Scheduled Forward & Update Execution**
   Dual-queue scheduler separating **latency-critical decode** from **deadline-flexible weight updates** (online LaCT-style chunks and background "sleep consolidation" passes), overlapping pinned DMA paging on dedicated CUDA streams to protect P99 token latency.
4. **Pluggable State Transport (`latentsock` — Phase 2 / Multi-GPU)**
   A single `StateTransport` abstraction spanning local PCIe pinned DMA and NVMe today, extending cleanly to **CUDA IPC** (co-resident models) and **UCX / NCCL / GPUDirect RDMA** (multi-GPU/multi-node) to teleport compact fast-weight deltas and projected latent/KV pages without text serialization.

---

## Architecture Overview

```text
                        ┌─────────────────────────────────────────┐
                        │        Agent / Orchestrator API         │
                        │  create | infer | update | fork | sleep │
                        └────────────────────┬────────────────────┘
                                             │
┌────────────────────────────────────────────▼────────────────────────────────────────────┐
│                        DeltaVM Control Plane (Rust: crates/)                            │
│                                                                                         │
│  ┌─────────────────────────┐  ┌─────────────────────────┐  ┌─────────────────────────┐  │
│  │    WeightPageTable      │  │   Dual-Queue Scheduler  │  │  StateTransport Trait   │  │
│  │ - Per-agent page maps   │  │ - Priority decode queue │  │ - LocalPinnedDma (PCIe) │  │
│  │ - CoW refcounting/fork  │  │ - Deadline update queue │  │ - NvmeSnapshotStore     │  │
│  │ - Multi-timescale tiers │  │ - Idle sleep triggers   │  │ - CudaIpc / UcxRdma     │  │
│  └────────────┬────────────┘  └────────────┬────────────┘  └────────────┬────────────┘  │
└───────────────┼────────────────────────────┼────────────────────────────┼───────────────┘
                │                            │                            │
┌───────────────▼────────────────────────────▼────────────────────────────▼───────────────┐
│                 DeltaVM Execution Plane (Python / Triton / CUDA: python/)               │
│                                                                                         │
│  ┌───────────────────────────────────────┐  ┌────────────────────────────────────────┐  │
│  │  Frozen Base Model + Batched SGMV     │  │  Chunked Fast-Weight Updater (LaCT /   │  │
│  │  (Triton / CUDA multi-agent forward)  │  │  LoRA micro-steps + async DMA streams) │  │
│  └───────────────────────────────────────┘  └────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

See [docs/RFC-001-architecture.md](docs/RFC-001-architecture.md) for the complete system design, memory-tier calculations, invariants, and phase gates.

---

## Repository Layout

```text
DeltaVM/
├── crates/
│   ├── deltavm-core/       # WeightPageTable, CoW fork/snapshot, timescale tiering, scheduler
│   ├── deltavm-transport/  # StateTransport trait (in-memory, pinned DMA, NVMe, future RDMA)
│   └── deltavm-cli/        # CLI entrypoint & diagnostics
├── python/
│   └── deltavm/            # PyTorch / Triton / CUDA execution plane & micro-LoRA/TTT kernels
├── bench/                  # Reproducible hardware & runtime benchmarks
├── docs/                   # Architecture RFCs and design notes
└── scripts/                # License header & hygiene checks
```

---

## Roadmap

* **Phase 0 — Foundation & Hardware Microbenchmarks *(current)***
  * Rust control-plane core (`WeightPageTable`, CoW `fork()`, tiered eviction, `StateTransport` trait) with full unit/property tests.
  * Reproducible `bench/` measuring pinned H2D/D2H weight-page DMA latency, NVMe snapshot I/O, and batched Triton SGMV kernel overhead on a single GPU.
* **Phase 1 — Single-GPU Mutable-Weight Hypervisor**
  * End-to-end serving over a frozen open-weights backbone (1.5B–8B) with 100+ concurrent stateful agents paged across `VRAM ↔ Pinned DRAM ↔ NVMe`.
  * Dual-queue decode vs. online/sleep weight-update scheduler with P99 TTFT/TPOT isolation benchmarks.
* **Phase 2 — Multi-GPU & `latentsock` Zero-Text Tensor Bus**
  * CUDA IPC local transport for co-resident heterogeneous models, followed by UCX / NCCL / GPUDirect RDMA transport across multi-GPU nodes.
  * Fast-weight delta & projected KV-cache teleportation with target-side safety guards.

---

## Academic & Hardware Lineage

DeltaVM builds its systems architecture on top of five converging research threads:

1. **End-to-End Test-Time Training for Long Context (TTT-E2E)** — Tandon, Dalal, ..., Sun et al. (Stanford, NVIDIA, UC Berkeley, Dec 2025; [`arXiv:2512.23675`](https://arxiv.org/abs/2512.23675)). Compresses sliding-window overflow into mutating fast weights via test-time next-token prediction with constant inference latency.
2. **Test-Time Training Done Right (LaCT)** — Zhang et al. (MIT & Adobe Research, May 2025; [`arXiv:2505.23884`](https://arxiv.org/abs/2505.23884)). Enables high GPU utilization for nonlinear fast-weight updates via large-chunk (2K–1M token) updates.
3. **Mutable Inference: Architecting LLM Accelerators for Inference-Time Learning** — Gao, Dai, Morsali, Huo, Stan (Nov 2026; [`arXiv:2611.18523`](https://arxiv.org/abs/2611.18523)). Formalizes hardware co-execution of latency-critical forward decode and deadline-flexible inference-time weight updates.
4. **Nested Learning & Continuum Memory Systems (Titans / Hope)** — Behrouz, Razaviyayn, Zhong, Mirrokni (Google Research, NeurIPS 2025). Introduces multi-timescale memory hierarchies separating fast online session weights from slower background consolidation to mitigate catastrophic forgetting.
5. **Latent Multi-Agent Communication (LatentMAS & Cache-to-Cache)** — Zou et al. ([`arXiv:2511.20639`](https://arxiv.org/abs/2511.20639)) and Fu et al. ([`arXiv:2510.03215`](https://arxiv.org/abs/2510.03215)). Demonstrates direct latent and KV-cache handoff between collaborative models without intermediate text serialization.

---

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

Copyright 2026 balaji-g.

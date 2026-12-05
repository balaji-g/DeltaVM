# DeltaVM Benchmarks

All performance claims published in DeltaVM documentation must be backed by a
reproducible script in this directory recording:

1. Exact hardware (GPU model, PCIe link gen/width, CPU, host RAM, NVMe).
2. Exact software versions (CUDA driver/runtime, PyTorch/Triton, Rust toolchain).
3. Git commit SHA and command line used to reproduce.

## Planned Phase 0 Benchmarks

* `bench_page_table.rs` — Control-plane `fork()`, CoW fault, and LRU eviction latency across 10k simulated agents.
* `bench_pcie_dma.py` — Pinned host DRAM $\leftrightarrow$ GPU VRAM weight-page DMA latency & bandwidth (4–16 MiB pages).
* `bench_sgmv.py` — Triton/CUDA batched per-agent low-rank SGMV forward overhead vs. frozen base GEMM.

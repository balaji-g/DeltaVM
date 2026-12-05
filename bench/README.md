# DeltaVM Benchmarks

All performance numbers published in DeltaVM documentation are backed by
reproducible scripts in this repository recording exact hardware, software
versions, and commands.

## How to Run Phase 0 Benchmarks

```bash
# 1. Control-plane WeightPageTable (10,000 forked agents, CoW faults, O(log N) LRU eviction)
cargo run --release --example bench_page_table

# 2. PCIe pinned Host DRAM <-> GPU VRAM DMA + dual-stream overlap
uv run --extra gpu python bench/bench_pcie_dma.py

# 3. Triton paged per-agent low-rank SGMV forward overhead
TRITON_DEFAULT_FP_FUSION=1 uv run --extra gpu python bench/bench_sgmv.py

# 4. Phase 1 end-to-end TieredWeightPager (Rust PyO3 + async CUDA DMA + Triton SGMV)
TRITON_DEFAULT_FP_FUSION=1 uv run --extra gpu python bench/bench_pager.py
```

---

## Phase 0 Baseline Results (Single Workstation GPU)

**Environment:**
* **GPU:** NVIDIA GeForce RTX 5070 Ti Laptop GPU (`sm_120`, 12 GiB VRAM, active link PCIe Gen 2 ×16 at laptop power state; max capability Gen 5 ×16)
* **CPU / RAM:** Intel Core Ultra 7 255HX (20 cores), 62 GiB Host RAM
* **Software:** Linux 7.0, NVIDIA Driver 595.99, CUDA 13.2, PyTorch `2.15.0+cu132`, Triton `3.9.0`, `rustc 1.94.1`

### 1. Rust Control Plane (`bench_page_table`, 10,001 agents, 36 slots / 9 MiB per agent)

| Operation | Samples | Mean (µs) | p50 (µs) | p99 (µs) |
| :--- | ---: | ---: | ---: | ---: |
| `fork_agent` (36 slots, zero tensor copy) | 10,000 | 2.028 | 1.818 | 3.687 |
| `begin_write` (CoW page fault) | 5,000 | 0.354 | 0.271 | 0.454 |
| `evict_lru_hbm_page` ($O(\log N)$ `BTreeSet` index) | 500 | 0.082 | 0.063 | 0.286 |
| `drop_agent` (refcount reclamation) | 10,000 | 0.637 | 0.619 | 0.868 |

*Phase 0 Gate (`< 10 µs` per op at 10k agents): **PASS** (all ops `< 3.7 µs` at p99).*

### 2. PCIe Pinned DMA & Dual-Stream Overlap (`bench_pcie_dma.py`)

| Transfer Mode | Size | p50 (µs) | p99 (µs) | Bandwidth (GB/s) |
| :--- | ---: | ---: | ---: | ---: |
| Pinned H2D | 1 MiB | 158.6 | 165.7 | 6.61 |
| Pinned H2D | 4 MiB | 622.1 | 633.9 | 6.74 |
| Pinned H2D | 9 MiB | 1386.3 | 1414.2 | 6.81 |
| Pinned D2H | 9 MiB | 1284.7 | 1293.0 | 7.35 |
| Pinned H2D | 16 MiB | 2463.2 | 2511.6 | 6.81 |

* **Dual-stream overlap** (12× `2048×2048` BF16 decode GEMMs at `B=16` + 9 MiB pinned H2D prefetch):
  * Compute only: `3533.9 µs` | DMA only: `1558.8 µs` | Overlapped: `3990.4 µs` (**70.7% overlap efficiency**).
  * Note: Even on a power-capped PCIe Gen 2 ×16 laptop link (~7 GB/s), a full 9 MiB per-agent delta prefetches well within a single 36-layer decode step; desktop/datacenter PCIe Gen 4/5 ×16 links provide 3–7× higher headroom.

### 3. Triton Paged Per-Agent SGMV (`bench_sgmv.py`, worst-case 100% distinct agents per batch)

*Numerical accuracy vs. FP32 reference:* `PASS (max_abs_err = 0.000000)`

| Shape (BF16) | Batch | Base GEMM (µs) | Base + SGMV (µs) | Delta (µs) | Overhead |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `2048×2048`, `r=8` | 1 | 633.24 | 661.56 | 28.32 | 4.5% |
| `2048×2048`, `r=8` | 4 | 660.87 | 708.65 | 47.78 | 7.2% |
| `2048×2048`, `r=8` | 8 | 660.34 | 732.66 | 72.32 | 11.0% |
| `2048×2048`, `r=8` | 16 | 660.57 | 746.72 | 86.15 | 13.0% |
| `4096×4096`, `r=16` | 1 | 1603.51 | 1619.73 | 16.22 | 1.0% |
| `4096×4096`, `r=16` | 4 | 1844.96 | 1902.67 | 57.71 | 3.1% |
| `4096×4096`, `r=16` | 8 | 1843.66 | 1992.15 | 148.48 | 8.1% |
| `4096×4096`, `r=16` | 16 | 1840.05 | 2110.40 | 270.35 | 14.7% |
| `4096×4096`, `r=16` | 32 | 1859.71 | 2333.39 | 473.69 | 25.5%* |

*\*At `B=32` distinct `4096×4096` rank-16 agents, reading 32 unique `(A, B)` pairs moves `8.39 MB` vs. `33.55 MB` for the shared base weight—a theoretical HBM-bandwidth floor of `25.0%` (`25.5%` measured $\approx$ 98% roofline efficiency).*

### 4. Phase 1 End-to-End `TieredWeightPager` (`bench_pager.py`, Rust PyO3 + CUDA DMA + Triton SGMV)

*Config:* 64 stateful agents (`0.25 MiB/agent`, 4 slots × `2048×2048` rank-8 BF16) inside a 16-agent HBM pool (**4× HBM oversubscription**) backed by a 64-agent Pinned Host DRAM pool, batch size `B=8`.

| Metric | p50 (µs) | p99 (µs) | Notes |
| :--- | ---: | ---: | :--- |
| HBM-hit step (Rust `prepare_batch` + 4× SGMV) | 172.5 | 328.1 | Zero DMA ops |
| L1 Pinned-Host miss step (evict + H2D DMA + 4× SGMV) | 1134.0 | 1902.7 | 1,236 D2H evicts + 1,028 H2D loads |
| 64-way CoW `fork_agent` (Python $\rightarrow$ Rust PyO3) | 0.33 / fork | — | `21.3 µs` total, zero GPU bytes copied |
| CoW write fault (Rust fault + GPU D2D copy) | 40.5 | 119.4 | Verified bit-exact parent/sibling isolation |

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

# 5. Phase 1 DeltaVMEngine (frozen Transformer + online fast-weight updates + DualQueueScheduler)
TRITON_DEFAULT_FP_FUSION=1 uv run --extra gpu python bench/bench_engine.py

# 6. Phase 2 latentsock (2-process CUDA IPC + LatentGuard + CrossModelProjector)
TRITON_DEFAULT_FP_FUSION=1 uv run --extra gpu python bench/bench_latentsock.py

# 7. Real HuggingFace CausalLM (Qwen2.5-0.5B-Instruct, 64 agents, 8x Zipfian/Uniform HBM oversubscription)
TRITON_DEFAULT_FP_FUSION=1 uv run --extra gpu --extra hf python bench/bench_hf_qwen.py --local-only --save-json

# 8. M2 Open-loop Poisson latency: Inline blocking vs. Disaggregated CUDA IPC worker
TRITON_DEFAULT_FP_FUSION=1 uv run --extra gpu python bench/bench_nonblocking.py --save-json

# 9. M1 Track B: 50-fact sequential continual learning vs. ICL & RAG baselines
TRITON_DEFAULT_FP_FUSION=1 uv run --extra gpu --extra hf python bench/bench_forgetting.py --save-json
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

### 5. Phase 1 `DeltaVMEngine` Co-Scheduled Inference (`bench_engine.py`)

*Config:* 12-layer `hidden=1024` BF16 `FrozenBackbone`, rank-8 fast weights, 32 stateful agents inside an 8-agent HBM pool (**4× oversubscription**), decode batch `B=8`, interleaved with 48-token × 4-step AdamW fast-weight updates via `DualQueueScheduler`.

| Metric | p50 | p99 | Notes |
| :--- | ---: | ---: | :--- |
| Decode-only (`B=8` hot) | 13.07 ms | 13.69 ms | Batched Triton SGMV |
| Co-scheduled decode (`B=8`) | 13.77 ms | 15.99 ms | Interleaved with live updates |
| Co-scheduled update (48 tokens × 4 steps) | 113.03 ms | 117.54 ms | FP32 master fast weights |
| Online fast-weight learning | 7.865 $\rightarrow$ 6.158 | — | **21.7% avg loss reduction** in 4 steps |

### 6. Phase 2 `latentsock` Cross-Process CUDA IPC (`bench_latentsock.py`)

*Config:* Two separate OS processes (`spawn`) transferring a **9.0 MiB** BF16 fast-weight delta tensor (`(36, 4, 16, 2048)`), plus `LatentGuard` + `CrossModelProjector` (`256` tokens, `2048 -> hub 512 -> 4096`, BF16).

| Metric | p50 (µs) | p99 (µs) | Notes |
| :--- | ---: | ---: | :--- |
| 9 MiB Delta CUDA IPC (2 OS processes) | 1065.1 | 5254.9 | Zero host-DRAM copy |
| 9 MiB Delta Host D2H + H2D baseline | 2857.4 | 4545.1 | **2.68× slower** than CUDA IPC |
| `LatentGuard` + `CrossModelProjector` | 826.3 | — | `2048 -> 512 -> 4096` BF16 (`256` tokens) |

### 7. Real HuggingFace Model with True 8× HBM Oversubscription (`bench_hf_qwen.py`, `Qwen/Qwen2.5-0.5B-Instruct`, BF16)

*Config:* Frozen `Qwen/Qwen2.5-0.5B-Instruct` (`24` layers, `q_proj` + `o_proj` = `48` slots/agent, `rank=8`), **64 stateful agents inside an 8-agent HBM slab (8× oversubscription)**, `1.01 GB` allocated / `1.05 GB` peak VRAM, `B=4`, `16` generated tokens × `12` steps (`use_cache=True`). Frozen bypass baseline: **`103.9 tok/s`**.

| Regime | Throughput | Retained vs. Bypass | HBM Hit % | Live DMA Loads | Live DMA Evicts |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `warm_hbm` (upper bound) | 90.1 tok/s | 86.8% | 100.0% | 0 | 0 |
| `zipf_1.1_8x` (64 agents, $\alpha=1.1$) | 86.1 tok/s | 82.9% | 39.6% | 1,392 | 1,392 |
| `uniform_8x` (64 agents, worst-case) | 87.5 tok/s | 84.2% | 18.8% | 1,872 | 1,872 |

* **`.safetensors` agent checkpoint:** `1.32 MiB` | `save = 6.15 ms` | `load = 4.36 ms`.

### 8. M2 Open-Loop Poisson Decode Latency (`bench_nonblocking.py`, True Wait + Exec)

*Config:* 12-layer `hidden=1024` BF16 `FrozenBackbone`, open-loop Poisson arrivals (`120 req/s`, `n=80`), comparing decode-only vs. inline blocking `update_agent()` vs. `DisaggregatedConsolidator` (separate OS worker process over CUDA IPC + Rust `replace_agent_pages`, sharing `cuda:0` on 1 GPU).

| Mode | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | Atomic Swap p50 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `decode_only` | 19.30 | 25.37 | 38.18 | 40.86 | — |
| `inline_blocking` (HOL stalls) | 24.73 | 197.31 | 230.88 | 234.03 | — |
| `disaggregated_ipc` (`cuda:0` shared) | 42.07 | 141.32 | 144.11 | 146.40 | **280.2 µs** |

*Note:* Even sharing a single GPU without MPS, disaggregated consolidation cuts open-loop decode P99 by **1.60×** (`230.88 ms -> 144.11 ms`) with `280.2 µs` atomic page swaps; `--worker-device cuda:1` eliminates single-GPU SM contention on multi-GPU nodes.

### 9. M1 Track B: 50-Fact Continual Learning vs. ICL & RAG (`bench_forgetting.py`)

*Config:* `Qwen/Qwen2.5-0.5B-Instruct` (BF16, `rank=16`), 10 sequential episodes × 5 unique synthetic vault codes (`50` facts total), evaluated with strictly disjoint held-out perplexity texts (`Frozen Base PPL = 15.243`; calibration anchors disjoint from eval split via `assert`).

| Mode | Old (1–10) | New (41–50) | All 50 Recall | Held-Out PPL Drift | Prompt Tokens | Wall Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `icl` (full 50-fact prompt) | 0.0% | 0.0% | 0/50 (0.0%) | +0.00% | 783.0 | 26.0s |
| `rag` (top-3 keyword retrieval) | 80.0% | 70.0% | 36/50 (72.0%) | +0.00% | 62.4 | 22.5s |
| `naive` (grad-clip LoRA, no replay) | 0.0% | 50.0% | 5/50 (10.0%) | +56.83% | 15.0 | 22.6s |
| `bounded_replay` (ring=15) | 0.0% | 100.0% | 19/50 (38.0%) | +66.59% | 15.0 | 45.6s |
| `dual_kl` (`Fast`+`Slow` + KL sleep) | **100.0%** | **100.0%** | **50/50 (100.0%)** | **+14.74%** | **15.0** | 95.0s |

*Notes:* `dual_kl` uses **52× fewer prompt tokens than ICL** and **4.2× fewer than RAG**, reaches **100% 50-fact recall** (vs. `72%` RAG and `10%` naive LoRA), and cuts held-out PPL drift ~4× vs. naive/bounded replay (`+14.74%`, still above our `< 5%` M1 target). All scripts support `--save-json` via `bench/harness.py` to export structured hardware/software telemetry into `bench/results/`.

# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""Phase 1 Real-Model GPU Benchmark: HFDeltaEngine with True Zipfian & Uniform HBM Oversubscription.

Tests three explicit residency regimes on a real pretrained HuggingFace CausalLM
(default: Qwen/Qwen2.5-0.5B-Instruct; supports 7B+ on datacenter GPUs):
    1. Warm HBM (100% hit rate ceiling)
    2. Zipfian (alpha=1.1) sampling across 64 agents inside an 8-agent HBM pool (8x oversubscription)
    3. Uniform sampling across 64 agents inside an 8-agent HBM pool (worst-case 8x thrashing)

Reports real HBM hit rate, actual PCIe DMA eviction/load counts, and throughput retained
vs. frozen base bypass.
"""

from __future__ import annotations

import argparse
import random
import tempfile
import time
from pathlib import Path

import torch
from deltavm.runtime.hf_adapter import HFDeltaEngine
from harness import save_benchmark_json


def _zipf_weights(n: int, alpha: float = 1.1) -> list[float]:
    raw = [1.0 / ((i + 1) ** alpha) for i in range(n)]
    total = sum(raw)
    return [w / total for w in raw]


def _sample_unique_batch(
    rng: random.Random, agents: list[int], bsz: int, weights: list[float] | None
) -> list[int]:
    if weights is None:
        return rng.sample(agents, bsz)
    chosen: list[int] = []
    seen: set[int] = set()
    while len(chosen) < bsz:
        pick = rng.choices(agents, weights=weights, k=1)[0]
        if pick not in seen:
            seen.add(pick)
            chosen.append(pick)
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="DeltaVM HF real-oversubscription GPU benchmark")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--gen-tokens", type=int, default=16)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-json", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA device not available.")

    torch.cuda.reset_peak_memory_stats()
    hbm_cap = 8
    total_agents = 64
    engine = HFDeltaEngine.from_pretrained(
        args.model,
        rank=8,
        alpha=16.0,
        target_modules=("q_proj", "o_proj"),
        hbm_agent_capacity=hbm_cap,
        host_agent_capacity=total_agents,
        local_files_only=args.local_only,
    )
    try:
        agents = [engine.create_agent("fast") for _ in range(total_agents)]
        prompt = "Explain virtual memory paging in one concise sentence:"

        # Warmup
        engine.generate_batch(agents[:4], [prompt] * 4, max_new_tokens=8)
        torch.cuda.synchronize()

        bsz = 4
        prompts = [prompt] * bsz
        # Measure frozen bypass baseline at B=4
        enc = engine.tokenizer(prompts, return_tensors="pt", padding=True)
        inp_ids = enc["input_ids"].to(engine.device)
        attn_mask = enc["attention_mask"].to(engine.device)
        engine._ctx.mode = "bypass"
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(args.steps):
                _ = engine.model.generate(
                    input_ids=inp_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=args.gen_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=engine.tokenizer.pad_token_id,
                )
        torch.cuda.synchronize()
        bypass_tps = (args.steps * bsz * args.gen_tokens) / (time.perf_counter() - t0)

        regimes = [
            ("warm_hbm", None, True),
            ("zipf_1.1_8x", _zipf_weights(total_agents, alpha=1.1), False),
            ("uniform_8x", None, False),
        ]

        print("=== DeltaVM Real-Model Oversubscription Benchmark (HFDeltaEngine) ===")
        print(
            f"GPU: {torch.cuda.get_device_name(0)} | Model: {args.model} (BF16) | "
            f"Pool: {total_agents} agents in {hbm_cap}-agent HBM slab (8x oversubscribed) | "
            f"VRAM={torch.cuda.memory_allocated() / 1e9:.2f} GB "
            f"(peak={torch.cuda.max_memory_allocated() / 1e9:.2f} GB)"
        )
        print(f"Frozen Bypass Baseline (B={bsz}, {args.gen_tokens} tok): {bypass_tps:.1f} tok/s")
        print(
            f"{'Regime':<14} | {'Throughput':>12} | {'Retained':>9} | "
            f"{'HBM Hit%':>9} | {'DMA Loads':>10} | {'DMA Evicts':>10}"
        )
        print("-" * 78)

        regime_results: dict[str, dict[str, float]] = {"bypass_tps": {"tok_s": bypass_tps}}
        for name, weights, pin_hot in regimes:
            rng = random.Random(args.seed)
            loads_before = engine.pager.dma_load_host_to_hbm + engine.pager.dma_load_nvme_to_hbm
            evicts_before = engine.pager.dma_evict_hbm_to_host
            slot_requests = 0

            if pin_hot:
                # Pre-warm hot set before measuring warm ceiling
                engine.generate_batch(agents[:bsz], prompts, max_new_tokens=2)
                loads_before = (
                    engine.pager.dma_load_host_to_hbm + engine.pager.dma_load_nvme_to_hbm
                )
                evicts_before = engine.pager.dma_evict_hbm_to_host

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(args.steps):
                batch_agents = (
                    agents[:bsz]
                    if pin_hot
                    else _sample_unique_batch(rng, agents, bsz, weights)
                )
                slot_requests += bsz * engine.slots_per_agent
                engine.generate_batch(batch_agents, prompts, max_new_tokens=args.gen_tokens)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0

            dma_loads = (
                engine.pager.dma_load_host_to_hbm + engine.pager.dma_load_nvme_to_hbm - loads_before
            )
            dma_evicts = engine.pager.dma_evict_hbm_to_host - evicts_before
            hit_rate = max(0.0, 1.0 - (dma_loads / max(slot_requests, 1))) * 100.0
            tps = (args.steps * bsz * args.gen_tokens) / elapsed
            retained = (tps / bypass_tps) * 100.0

            print(
                f"{name:<14} | {tps:>9.1f} t/s | {retained:>8.1f}% | "
                f"{hit_rate:>8.1f}% | {dma_loads:>10} | {dma_evicts:>10}"
            )
            regime_results[name] = {
                "tok_s": tps,
                "retained_pct": retained,
                "hbm_hit_pct": hit_rate,
                "dma_loads": float(dma_loads),
                "dma_evicts": float(dma_evicts),
            }

        # Safetensors checkpoint check
        with tempfile.TemporaryDirectory(prefix="deltavm_hf_bench_") as tmp:
            t0 = time.perf_counter()
            ckpt = engine.save_agent(agents[0], Path(tmp) / "agent0.safetensors")
            save_ms = (time.perf_counter() - t0) * 1e3
            size_mib = ckpt.stat().st_size / (1024 * 1024)
            t0 = time.perf_counter()
            _ = engine.load_agent(ckpt)
            load_ms = (time.perf_counter() - t0) * 1e3

        print(f"Checkpoint (.safetensors): {size_mib:.2f} MiB | save={save_ms:.2f} ms | load={load_ms:.2f} ms")

        if args.save_json:
            path = save_benchmark_json(
                "bench_hf_qwen_oversub",
                {
                    "model": args.model,
                    "total_agents": total_agents,
                    "hbm_cap": hbm_cap,
                    "batch_size": bsz,
                    "gen_tokens": args.gen_tokens,
                    "steps": args.steps,
                },
                regime_results,
            )
            print(f"Saved JSON: {path}")
    finally:
        engine.close()


if __name__ == "__main__":
    main()

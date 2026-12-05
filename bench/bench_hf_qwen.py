# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""Phase 1 Real-Model GPU Benchmark: HFDeltaEngine on Qwen2.5-0.5B-Instruct (BF16).

Measures on a real pretrained HuggingFace CausalLM with 32 stateful agents inside
an 8-agent HBM pool (4x HBM oversubscription):
    1. Peak VRAM footprint (base frozen model + 8-agent HBM delta slab)
    2. Batched KV-cached generation throughput (tok/s) for B in {1, 4, 8} distinct agents
       vs. frozen base bypass
    3. Fast-weight `learn()` latency (ms/step) and loss reduction
    4. 64-way CoW `fork_agent()` latency and `.safetensors` agent save/load size & time
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
import time
from pathlib import Path

import torch
from deltavm.runtime.hf_adapter import HFDeltaEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="DeltaVM HuggingFace Qwen2.5 GPU benchmark")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--gen-tokens", type=int, default=32)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required.")

    dev_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    sha = (
        subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        if subprocess.call(["git", "rev-parse", "--git-dir"], stdout=subprocess.DEVNULL) == 0
        else "unknown"
    )

    torch.cuda.reset_peak_memory_stats()
    engine = HFDeltaEngine.from_pretrained(
        args.model,
        rank=8,
        alpha=16.0,
        target_modules=("q_proj", "o_proj"),
        hbm_agent_capacity=8,
        host_agent_capacity=64,
        local_files_only=args.local_only,
    )
    try:
        num_agents = 32
        agents = [engine.create_agent("fast") for _ in range(num_agents)]
        prompt = "Explain virtual memory paging in one concise sentence:"

        # Warmup
        engine.generate_batch(agents[:4], [prompt] * 4, max_new_tokens=8)
        torch.cuda.synchronize()

        print("=== DeltaVM Real-Model Benchmark (HFDeltaEngine) ===")
        print(
            f"GPU: {dev_name} (sm_{cc[0]}{cc[1]}) | Model: {args.model} (BF16) | "
            f"slots/agent={engine.slots_per_agent} | git: {sha}"
        )
        print(
            f"Pool: {num_agents} agents in 8-agent HBM slab (4x oversubscribed) | "
            f"VRAM={torch.cuda.memory_allocated() / 1e9:.2f} GB "
            f"(peak={torch.cuda.max_memory_allocated() / 1e9:.2f} GB)"
        )
        print(f"{'Batch':>5} | {'Bypass (tok/s)':>15} | {'Paged SGMV (tok/s)':>19} | {'Retained':>9}")
        print("-" * 58)

        for bsz in (1, 4, 8):
            batch_agents = agents[:bsz]
            prompts = [prompt] * bsz

            # Base frozen model bypass (no delta overhead)
            encoded = engine.tokenizer(prompts, return_tensors="pt", padding=True)
            inp_ids = encoded["input_ids"].to(engine.device)
            attn_mask = encoded["attention_mask"].to(engine.device)
            engine._ctx.mode = "bypass"
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = engine.model.generate(
                    input_ids=inp_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=args.gen_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=engine.tokenizer.pad_token_id,
                )
            torch.cuda.synchronize()
            bypass_tps = (bsz * args.gen_tokens) / (time.perf_counter() - t0)

            # DeltaVM paged multi-agent generation (distinct agents per batch row)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = engine.generate_batch(batch_agents, prompts, max_new_tokens=args.gen_tokens)
            torch.cuda.synchronize()
            paged_tps = (bsz * args.gen_tokens) / (time.perf_counter() - t0)

            retained = (paged_tps / bypass_tps) * 100.0
            print(f"{bsz:>5} | {bypass_tps:>15.1f} | {paged_tps:>19.1f} | {retained:>8.1f}%")

        # Fast-weight online learning benchmark
        fact = (
            "Question: What is the launch code for Project Cobalt?\n"
            "Answer: The launch code for Project Cobalt is ORION-7391.\n"
        )
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        l0, l1 = engine.learn(agents[0], fact, lr=3e-3, steps=20)
        torch.cuda.synchronize()
        learn_ms = (time.perf_counter() - t0) * 1e3

        # 64-way CoW fork + safetensors save/load
        t0 = time.perf_counter()
        forks = [engine.fork_agent(agents[0]) for _ in range(64)]
        fork_us = (time.perf_counter() - t0) * 1e6

        with tempfile.TemporaryDirectory(prefix="deltavm_bench_") as tmp:
            t0 = time.perf_counter()
            ckpt = engine.save_agent(agents[0], Path(tmp) / "agent0.safetensors")
            save_ms = (time.perf_counter() - t0) * 1e3
            size_mib = ckpt.stat().st_size / (1024 * 1024)

            t0 = time.perf_counter()
            _reloaded = engine.load_agent(ckpt)
            load_ms = (time.perf_counter() - t0) * 1e3

        print(
            f"\nFast-weight learn (20 steps): {learn_ms:.1f} ms ({learn_ms / 20:.1f} ms/step) | "
            f"loss {l0:.3f} -> {l1:.3f}"
        )
        print(f"64-way CoW fork ({len(forks)} forks):  {fork_us:.1f} us ({fork_us / 64:.2f} us/fork)")
        print(
            f"Checkpoint (.safetensors):    {size_mib:.2f} MiB | "
            f"save={save_ms:.2f} ms | load={load_ms:.2f} ms"
        )
    finally:
        engine.close()


if __name__ == "__main__":
    main()

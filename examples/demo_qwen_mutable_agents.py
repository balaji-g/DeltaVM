# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""Live Single-GPU Demo: Real Mutable-Weight Agents on a Frozen Qwen2.5 Backbone.

Demonstrates on a real pretrained HuggingFace CausalLM (default: Qwen/Qwen2.5-0.5B-Instruct):
    1. Multiple isolated stateful agents sharing one frozen BF16 base model.
    2. Teaching Agent Alpha a private fact purely in its fast-weight delta pages (`learn()`),
       with zero context/prompt tokens retained at inference time.
    3. Copy-on-Write `fork_agent()` from Alpha -> Gamma, then overriding Gamma's belief
       while Alpha and Baseline remain completely untouched.
    4. Serving all three divergent agents simultaneously in ONE batched KV-cached `generate_batch`.
    5. Exporting Alpha's ~1.3 MiB fast-weight mind to `.safetensors` and reloading it cleanly.
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import torch
from deltavm.runtime.hf_adapter import HFDeltaEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="DeltaVM live Qwen2.5 mutable-agent demo")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for this demo.")

    print(f"Loading frozen backbone: {args.model} (BF16 on {torch.cuda.get_device_name(0)})...")
    t0 = time.perf_counter()
    engine = HFDeltaEngine.from_pretrained(
        args.model,
        rank=8,
        alpha=16.0,
        target_modules=("q_proj", "o_proj"),
        hbm_agent_capacity=16,
        host_agent_capacity=64,
        local_files_only=args.local_only,
    )
    print(
        f"Ready in {time.perf_counter() - t0:.2f}s | slots/agent={engine.slots_per_agent} "
        f"| VRAM allocated={torch.cuda.memory_allocated() / 1e9:.2f} GB"
    )

    try:
        baseline = engine.create_agent("fast")
        alpha = engine.create_agent("fast")

        prompt = "Question: What is the launch code for Project Cobalt?\nAnswer:"

        print("\n[1] Before fast-weight learning (zero context in prompt):")
        out0 = engine.generate_batch([baseline, alpha], [prompt, prompt], max_new_tokens=20)
        print(f"  baseline -> {out0[0]!r}")
        print(f"  alpha    -> {out0[1]!r}")

        # Consolidate private fact into Alpha's fast-weight delta pages only.
        fact_alpha = (
            "Question: What is the launch code for Project Cobalt?\n"
            "Answer: The launch code for Project Cobalt is ORION-7391.\n"
        )
        t_learn = time.perf_counter()
        l0, l1 = engine.learn(alpha, fact_alpha, lr=3e-3, steps=25)
        print(
            f"\n[2] Consolidated private fact into Alpha in {(time.perf_counter() - t_learn):.2f}s "
            f"(loss {l0:.3f} -> {l1:.3f})"
        )

        # Fork Alpha -> Gamma (zero GPU bytes copied) and teach Gamma an overriding fact.
        gamma = engine.fork_agent(alpha)
        fact_gamma = (
            "Question: What is the launch code for Project Cobalt?\n"
            "Answer: The launch code for Project Cobalt is VEGA-4082.\n"
        )
        g0, g1 = engine.learn(gamma, fact_gamma, lr=3e-3, steps=25)
        print(
            f"[3] CoW-forked Alpha -> Gamma (cow_copies={engine.pager.cow_copies}) "
            f"and updated Gamma (loss {g0:.3f} -> {g1:.3f})"
        )

        # Serve Baseline, Alpha, and Gamma in ONE batched KV-cached forward pass!
        print("\n[4] Batched KV-cached generation across all 3 agents (IDENTICAL prompt, ZERO RAG):")
        outputs = engine.generate_batch(
            [baseline, alpha, gamma], [prompt, prompt, prompt], max_new_tokens=20
        )
        print(f"  baseline (untouched) -> {outputs[0]!r}")
        print(f"  alpha    (ORION)     -> {outputs[1]!r}")
        print(f"  gamma    (VEGA fork) -> {outputs[2]!r}")

        # Persist Alpha's learned fast weights to safetensors and reload into a fresh agent.
        with tempfile.TemporaryDirectory(prefix="deltavm_demo_") as tmp:
            ckpt = engine.save_agent(alpha, Path(tmp) / "alpha.safetensors")
            size_mib = ckpt.stat().st_size / (1024 * 1024)
            reloaded = engine.load_agent(ckpt)
            reloaded_out = engine.generate(reloaded, prompt, max_new_tokens=20)
            print(f"\n[5] Saved Alpha checkpoint ({size_mib:.2f} MiB .safetensors) & reloaded:")
            print(f"  reloaded -> {reloaded_out!r}")
            assert reloaded_out == outputs[1], "Reloaded checkpoint must match Alpha bit-for-bit!"
            print("  Bit-exact checkpoint reload verified.")
    finally:
        engine.close()


if __name__ == "__main__":
    main()

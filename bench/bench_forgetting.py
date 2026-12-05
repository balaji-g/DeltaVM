# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""M1 Continual Learning Benchmark: 50 Sequential Private Facts + Held-Out Perplexity.

Measures catastrophic forgetting and general-capability degradation on a real
pretrained HuggingFace CausalLM (default: Qwen/Qwen2.5-0.5B-Instruct):

    * 10 sequential episodes x 5 unique synthetic facts = 50 private facts total.
    * Evaluates exact code recall on Episode 0-1 (oldest 10 facts), Episode 8-9
      (newest 10 facts), and all 50 facts after Episode 9 completes.
    * Evaluates held-out general-knowledge perplexity before vs. after all 50 facts
      to measure whether fast-weight updates damage general language modeling.

Modes:
    * `naive`: Single-timescale sequential `learn()` on each episode (baseline).
    * `dual`:  Dual-timescale (`Fast` + `Slow`) composition with KL-anchored replay
               `sleep_consolidate()` after each episode.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import time

import torch
import torch.nn.functional as F
from deltavm.runtime.hf_adapter import HFDeltaEngine

# Strictly disjoint calibration texts used only for KL anchoring (never evaluated).
_CALIBRATION_ANCHOR_TEXTS = [
    "TCP uses a three-way handshake to establish a reliable byte stream between two network hosts before application data is transmitted.",
    "Mitosis is the process by which a eukaryotic cell divides its replicated chromosomes into two genetically identical daughter nuclei.",
]

# Held-out general-domain evaluation texts (disjoint from calibration anchors).
_HELD_OUT_TEXTS = [
    "Virtual memory allows an operating system to present each process with a contiguous address space while transparently paging physical frames between DRAM and secondary storage.",
    "In computer architecture, copy-on-write defers duplicating shared memory pages until a process attempts a mutation, reducing fork latency from milliseconds to microseconds.",
    "Photosynthesis converts light energy into chemical energy stored in glucose molecules inside plant chloroplasts using water and carbon dioxide.",
    "The Pacific Ocean is the largest and deepest of Earth's oceanic divisions, extending from the Arctic Ocean in the north to the Southern Ocean in the south.",
    "A hash table maps keys to array buckets using a hash function, providing expected constant-time lookup, insertion, and deletion under low load factors.",
    "Newton's second law states that the net force acting on an object equals the rate of change of its momentum, or mass times acceleration for constant mass.",
]
assert set(_CALIBRATION_ANCHOR_TEXTS).isdisjoint(_HELD_OUT_TEXTS)


def build_synthetic_facts(num_facts: int = 50) -> list[tuple[str, str, str]]:
    """Return deterministic `(prompt, target_code, full_training_text)` tuples."""
    prefixes = [
        "ALPHA", "BRAVO", "CEDAR", "DELTA", "EMBER",
        "FROST", "GRANITE", "HELIX", "IVORY", "JASPER",
    ]
    facts: list[tuple[str, str, str]] = []
    for i in range(num_facts):
        project = f"Vault-{i + 1:02d}"
        code = f"{prefixes[i % len(prefixes)]}-{1000 + i * 73}"
        prompt = f"Question: What is the access code for {project}?\nAnswer:"
        full = f"{prompt} {code}\n"
        facts.append((prompt, code, full))
    return facts


@torch.no_grad()
def eval_held_out_ppl(engine: HFDeltaEngine, agent_id: int | None) -> float:
    """Compute held-out general-domain perplexity under `agent_id` (or frozen bypass if None)."""
    total_nll = 0.0
    total_tokens = 0

    for text in _HELD_OUT_TEXTS:
        enc = engine.tokenizer([text], return_tensors="pt")
        input_ids = enc["input_ids"].to(engine.device)
        if agent_id is None:
            engine._ctx.mode = "bypass"
            out = engine.model(input_ids=input_ids, use_cache=False)
        else:
            out = engine.forward_agent(agent_id, input_ids)
        logits = out.logits[:, :-1, :].float()
        labels = input_ids[:, 1:]
        nll = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            reduction="sum",
        ).item()
        total_nll += nll
        total_tokens += labels.numel()

    return math.exp(total_nll / max(total_tokens, 1))


def eval_recall(
    engine: HFDeltaEngine,
    agent_id: int,
    facts: list[tuple[str, str, str]],
    batch_size: int = 10,
) -> tuple[int, int]:
    """Evaluate exact substring recall of target access codes with zero context in prompt."""
    hits = 0
    for start in range(0, len(facts), batch_size):
        chunk = facts[start : start + batch_size]
        prompts = [p for p, _, _ in chunk]
        outputs = engine.generate_batch([agent_id] * len(chunk), prompts, max_new_tokens=12)
        for (_, code, _), out in zip(chunk, outputs, strict=True):
            if code in out:
                hits += 1
    return hits, len(facts)


def run_benchmark(
    engine: HFDeltaEngine,
    mode: str,
    facts: list[tuple[str, str, str]],
    episode_size: int = 5,
    base_ppl: float = 0.0,
) -> dict[str, float]:
    agent = engine.create_agent("fast")
    t0 = time.perf_counter()

    episodes = [facts[i : i + episode_size] for i in range(0, len(facts), episode_size)]
    seen_texts: list[str] = []

    for ep in episodes:
        ep_texts = [full for _, _, full in ep]
        seen_texts.extend(ep_texts)
        if mode == "naive":
            engine.learn(agent, ep_texts, lr=3e-3, steps=20)
        elif mode == "dual":
            # Online session learning into `Fast` delta, then KL-anchored sleep consolidation
            # into `Slow` delta with full episodic replay, followed by `Fast` reset.
            engine.learn(agent, ep_texts, lr=3e-3, steps=12)
            engine.sleep_consolidate(
                agent,
                replay_texts=seen_texts,
                anchor_texts=_CALIBRATION_ANCHOR_TEXTS,
                lr=2e-3,
                steps=16,
                kl_weight=0.5,
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")

    elapsed_s = time.perf_counter() - t0
    old_hits, old_total = eval_recall(engine, agent, facts[:10])
    new_hits, new_total = eval_recall(engine, agent, facts[-10:])
    all_hits, all_total = eval_recall(engine, agent, facts)
    final_ppl = eval_held_out_ppl(engine, agent)
    ppl_drift_pct = ((final_ppl - base_ppl) / base_ppl) * 100.0

    engine.drop_agent(agent)
    return {
        "old_pct": (old_hits / old_total) * 100.0,
        "new_pct": (new_hits / new_total) * 100.0,
        "all_pct": (all_hits / all_total) * 100.0,
        "all_hits": float(all_hits),
        "all_total": float(all_total),
        "ppl": final_ppl,
        "ppl_drift_pct": ppl_drift_pct,
        "elapsed_s": elapsed_s,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DeltaVM M1 50-fact continual learning benchmark")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--mode", choices=["naive", "dual", "both"], default="both")
    parser.add_argument("--num-facts", type=int, default=50)
    parser.add_argument("--rank", type=int, default=16)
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

    engine = HFDeltaEngine.from_pretrained(
        args.model,
        rank=args.rank,
        alpha=float(args.rank * 2),
        target_modules=("q_proj", "o_proj"),
        hbm_agent_capacity=16,
        host_agent_capacity=64,
        local_files_only=True,
    )
    try:
        facts = build_synthetic_facts(args.num_facts)
        base_ppl = eval_held_out_ppl(engine, agent_id=None)

        print("=== DeltaVM M1: 50-Fact Sequential Continual Learning Benchmark ===")
        print(
            f"GPU: {dev_name} (sm_{cc[0]}{cc[1]}) | Model: {args.model} (BF16) | "
            f"rank={args.rank} | facts={args.num_facts} | git: {sha}"
        )
        print(f"Frozen Base Held-Out Perplexity: {base_ppl:.3f}")
        print(
            f"{'Mode':<10} | {'Old (1-10)':>10} | {'New (41-50)':>11} | "
            f"{'All 50':>11} | {'Held-Out PPL':>12} | {'PPL Drift':>10} | {'Time':>7}"
        )
        print("-" * 86)

        modes = ["naive", "dual"] if args.mode == "both" else [args.mode]
        for m in modes:
            res = run_benchmark(engine, m, facts, episode_size=5, base_ppl=base_ppl)
            print(
                f"{m:<10} | {res['old_pct']:>9.1f}% | {res['new_pct']:>10.1f}% | "
                f"{int(res['all_hits']):>2}/{int(res['all_total']):<2} ({res['all_pct']:>4.1f}%) | "
                f"{res['ppl']:>12.3f} | {res['ppl_drift_pct']:>+9.2f}% | {res['elapsed_s']:>6.1f}s"
            )
    finally:
        engine.close()


if __name__ == "__main__":
    main()

# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""M1 Continual Learning Benchmark (Track B): 50 Sequential Facts vs. ICL & RAG Baselines.

Compares apples-to-apples across five regimes on a real pretrained CausalLM
(default: Qwen/Qwen2.5-0.5B-Instruct):
    1. `icl`:            Full 50-fact in-context prompt (upper bound on accuracy; high prompt cost)
    2. `rag`:            Keyword/BM25-style top-3 retrieval injected into prompt
    3. `naive`:          Single-timescale sequential `learn()` with grad-clip (no replay)
    4. `bounded_replay`: Single-timescale `learn()` with a fixed K-fact replay ring buffer
    5. `dual_kl`:        Dual-timescale (`Fast` + `Slow`) + KL-anchored `sleep_consolidate()`
                         using strictly disjoint calibration anchors (`assert` enforced)

Reports Old (1-10) Recall, New (41-50) Recall, All-50 Recall, Held-Out PPL Drift,
Average Prompt Tokens per Query, and Wall Time.
"""

from __future__ import annotations

import argparse
import math
import re
import time

import torch
import torch.nn.functional as F
from deltavm.runtime.hf_adapter import HFDeltaEngine
from harness import save_benchmark_json

# Strictly disjoint calibration texts used ONLY for KL anchoring (never evaluated).
_CALIBRATION_ANCHOR_TEXTS = [
    "TCP uses a three-way handshake to establish a reliable byte stream between two network hosts before application data is transmitted.",
    "Mitosis is the process by which a eukaryotic cell divides its replicated chromosomes into two genetically identical daughter nuclei.",
    "Compilers translate high-level source programs into machine instructions through lexical analysis, parsing, intermediate optimization, and code generation.",
]

# Held-out general-domain evaluation texts (strictly disjoint from calibration anchors).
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


def _tokenize_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9\-]+", text.lower()))


def _retrieve_top_k(query: str, corpus: list[str], k: int = 3) -> list[str]:
    q_terms = _tokenize_words(query)
    scored = sorted(
        corpus,
        key=lambda doc: len(q_terms & _tokenize_words(doc)),
        reverse=True,
    )
    return scored[:k]


@torch.no_grad()
def eval_held_out_ppl(engine: HFDeltaEngine, agent_id: int | None) -> float:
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
        total_nll += F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum"
        ).item()
        total_tokens += labels.numel()
    return math.exp(total_nll / max(total_tokens, 1))


def eval_prompt_baseline(
    engine: HFDeltaEngine,
    facts: list[tuple[str, str, str]],
    mode: str,
    base_ppl: float,
) -> dict[str, float]:
    """Evaluate ICL (full 50-fact prefix) or top-3 keyword RAG on the frozen base model."""
    corpus = [f"Vault-{i + 1:02d} access code is {code}." for i, (_, code, _) in enumerate(facts)]
    t0 = time.perf_counter()
    hits_flags: list[bool] = []
    prompt_tokens: list[int] = []

    engine._ctx.mode = "bypass"
    for prompt, code, _ in facts:
        if mode == "icl":
            ctx = "\n".join(corpus)
        elif mode == "rag":
            ctx = "\n".join(_retrieve_top_k(prompt, corpus, k=3))
        else:
            raise ValueError(mode)
        full_prompt = f"Reference facts:\n{ctx}\n\n{prompt}"
        enc = engine.tokenizer([full_prompt], return_tensors="pt")
        inp = enc["input_ids"].to(engine.device)
        mask = enc["attention_mask"].to(engine.device)
        prompt_tokens.append(int(inp.shape[1]))
        with torch.no_grad():
            gen = engine.model.generate(
                input_ids=inp,
                attention_mask=mask,
                max_new_tokens=12,
                do_sample=False,
                use_cache=True,
                pad_token_id=engine.tokenizer.pad_token_id,
            )
        out = engine.tokenizer.decode(gen[0, inp.shape[1] :], skip_special_tokens=True)
        hits_flags.append(code in out)

    elapsed_s = time.perf_counter() - t0
    old_pct = (sum(hits_flags[:10]) / 10) * 100.0
    new_pct = (sum(hits_flags[-10:]) / 10) * 100.0
    all_hits = sum(hits_flags)
    return {
        "old_pct": old_pct,
        "new_pct": new_pct,
        "all_pct": (all_hits / len(facts)) * 100.0,
        "all_hits": float(all_hits),
        "all_total": float(len(facts)),
        "ppl": base_ppl,
        "ppl_drift_pct": 0.0,
        "avg_prompt_toks": sum(prompt_tokens) / len(prompt_tokens),
        "elapsed_s": elapsed_s,
    }


def eval_agent_recall(
    engine: HFDeltaEngine,
    agent_id: int,
    facts: list[tuple[str, str, str]],
    batch_size: int = 10,
) -> tuple[list[bool], float]:
    hits: list[bool] = []
    prompt_toks: list[int] = []
    for start in range(0, len(facts), batch_size):
        chunk = facts[start : start + batch_size]
        prompts = [p for p, _, _ in chunk]
        enc = engine.tokenizer(prompts, return_tensors="pt", padding=True)
        prompt_toks.extend([int(enc["input_ids"].shape[1])] * len(chunk))
        outputs = engine.generate_batch([agent_id] * len(chunk), prompts, max_new_tokens=12)
        for (_, code, _), out in zip(chunk, outputs, strict=True):
            hits.append(code in out)
    return hits, sum(prompt_toks) / max(len(prompt_toks), 1)


def run_mutable_mode(
    engine: HFDeltaEngine,
    mode: str,
    facts: list[tuple[str, str, str]],
    base_ppl: float,
    episode_size: int = 5,
    ring_size: int = 15,
) -> dict[str, float]:
    agent = engine.create_agent("fast")
    t0 = time.perf_counter()
    episodes = [facts[i : i + episode_size] for i in range(0, len(facts), episode_size)]
    seen: list[str] = []

    for ep in episodes:
        ep_texts = [full for _, _, full in ep]
        seen.extend(ep_texts)
        if mode == "naive":
            engine.learn(agent, ep_texts, lr=4e-4, steps=15, max_grad_norm=1.0)
        elif mode == "bounded_replay":
            ring = seen[-ring_size:]
            engine.learn(agent, ring, lr=4e-4, steps=18, max_grad_norm=1.0)
        elif mode == "dual_kl":
            engine.learn(agent, ep_texts, lr=4e-4, steps=10, max_grad_norm=1.0)
            engine.sleep_consolidate(
                agent,
                replay_texts=seen,
                anchor_texts=_CALIBRATION_ANCHOR_TEXTS,
                lr=4e-4,
                steps=20,
                kl_weight=1.0,
                mini_batch_size=16,
                max_grad_norm=1.0,
            )
        else:
            raise ValueError(mode)

    elapsed_s = time.perf_counter() - t0
    hits_flags, avg_toks = eval_agent_recall(engine, agent, facts)
    final_ppl = eval_held_out_ppl(engine, agent)
    engine.drop_agent(agent)
    all_hits = sum(hits_flags)
    return {
        "old_pct": (sum(hits_flags[:10]) / 10) * 100.0,
        "new_pct": (sum(hits_flags[-10:]) / 10) * 100.0,
        "all_pct": (all_hits / len(facts)) * 100.0,
        "all_hits": float(all_hits),
        "all_total": float(len(facts)),
        "ppl": final_ppl,
        "ppl_drift_pct": ((final_ppl - base_ppl) / base_ppl) * 100.0,
        "avg_prompt_toks": avg_toks,
        "elapsed_s": elapsed_s,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DeltaVM M1 50-fact continual learning benchmark")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--num-facts", type=int, default=50)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["icl", "rag", "naive", "bounded_replay", "dual_kl"],
    )
    parser.add_argument("--save-json", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required.")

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

        print("=== DeltaVM M1 (Track B): 50-Fact Continual Learning vs. ICL & RAG ===")
        print(
            f"GPU: {torch.cuda.get_device_name(0)} | Model: {args.model} (BF16) | "
            f"rank={args.rank} | facts={args.num_facts} | Frozen Base PPL={base_ppl:.3f}"
        )
        print(
            f"{'Mode':<15} | {'Old(1-10)':>9} | {'New(41-50)':>10} | {'All 50':>12} | "
            f"{'PPL Drift':>9} | {'PromptTok':>9} | {'Time':>6}"
        )
        print("-" * 90)

        results: dict[str, dict[str, float]] = {}
        for m in args.modes:
            res = (
                eval_prompt_baseline(engine, facts, m, base_ppl)
                if m in ("icl", "rag")
                else run_mutable_mode(engine, m, facts, base_ppl)
            )
            results[m] = res
            print(
                f"{m:<15} | {res['old_pct']:>8.1f}% | {res['new_pct']:>9.1f}% | "
                f"{int(res['all_hits']):>2}/{int(res['all_total']):<2} ({res['all_pct']:>4.1f}%) | "
                f"{res['ppl_drift_pct']:>+8.2f}% | {res['avg_prompt_toks']:>9.1f} | "
                f"{res['elapsed_s']:>5.1f}s"
            )

        if args.save_json:
            path = save_benchmark_json(
                "bench_forgetting_trackb",
                {"model": args.model, "rank": args.rank, "num_facts": args.num_facts},
                {"base_ppl": base_ppl, "modes": results},
            )
            print(f"Saved JSON: {path}")
    finally:
        engine.close()


if __name__ == "__main__":
    main()

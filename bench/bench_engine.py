# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""Phase 1 Open-Loop GPU Benchmark: True Queueing + Execution Latency under Inline Updates.

Replaces closed-loop per-step timing with an open-loop Poisson request arrival
schedule so head-of-line blocking caused by inline backward passes is measured
honestly (`latency = t_finish - t_arrival`), establishing the exact baseline that
M2's disaggregated consolidation worker eliminates.
"""

from __future__ import annotations

import argparse
import random
import time

import torch
from deltavm.runtime.engine import DeltaVMEngine, ModelConfig
from harness import save_benchmark_json, summarize_samples


def _generate_poisson_arrivals(num_requests: int, rate_rps: float, seed: int) -> list[float]:
    rng = random.Random(seed)
    arrivals: list[float] = []
    t = 0.0
    for _ in range(num_requests):
        t += rng.expovariate(rate_rps)
        arrivals.append(t)
    return arrivals


def run_open_loop(
    engine: DeltaVMEngine,
    agents: list[int],
    arrivals: list[float],
    inject_inline_updates: bool,
    update_every_n_ticks: int = 8,
) -> dict[str, dict[str, float]]:
    """Replay an open-loop arrival stream and measure true end-to-end request latency."""
    t_start = time.perf_counter()
    arrival_idx = 0
    in_flight_arrival: dict[int, float] = {}
    e2e_decode_ms: list[float] = []
    inline_update_ms: list[float] = []
    tick = 0

    while arrival_idx < len(arrivals) or in_flight_arrival:
        now = time.perf_counter() - t_start

        # Admit all requests whose scheduled open-loop arrival time has passed.
        while arrival_idx < len(arrivals) and arrivals[arrival_idx] <= now:
            aid = agents[arrival_idx % len(agents)]
            req_id = engine.submit_decode(
                aid, torch.randint(0, engine.cfg.vocab_size, (1, 1), device="cuda")
            )
            in_flight_arrival[req_id] = arrivals[arrival_idx]
            arrival_idx += 1

        # Periodically submit an inline fast-weight update with a tight deadline.
        if inject_inline_updates and tick > 0 and tick % update_every_n_ticks == 0 and arrival_idx < len(arrivals):
            target = agents[tick % len(agents)]
            seq = torch.randint(0, engine.cfg.vocab_size, (1, 48), device="cuda")
            engine.submit_update(target, seq, deadline_ticks_from_now=2, lr=3e-2, steps=4)

        if not in_flight_arrival and engine.scheduler.current_tick() >= 0 and arrival_idx < len(arrivals):
            # Sleep until the next Poisson arrival so we don't busy-spin.
            wait_s = arrivals[arrival_idx] - (time.perf_counter() - t_start)
            if wait_s > 0:
                time.sleep(min(wait_s, 0.002))
            continue

        t0 = time.perf_counter()
        kind, payload = engine.scheduler.next_step()
        if kind == "decode":
            agent_ids: list[int] = []
            inputs: list[torch.Tensor] = []
            req_ids: list[int] = []
            for req_id, agent_id, _ in payload:
                req_ids.append(req_id)
                agent_ids.append(agent_id)
                inputs.append(engine._decode_payloads.pop(req_id))
            engine.forward_batch(agent_ids, torch.cat(inputs, dim=0))
            engine.pager.synchronize()
            t_done = time.perf_counter() - t_start
            for req_id in req_ids:
                e2e_decode_ms.append((t_done - in_flight_arrival.pop(req_id)) * 1e3)
            tick += 1
        elif kind == "update":
            job_id, agent_id, chunk_tokens, _ = payload
            full_tokens, lr, steps = engine._update_payloads[job_id]
            if full_tokens.shape[1] <= chunk_tokens:
                chunk = full_tokens
                engine._update_payloads.pop(job_id)
            else:
                chunk = full_tokens[:, :chunk_tokens]
                engine._update_payloads[job_id] = (full_tokens[:, chunk_tokens - 1 :], lr, steps)
            engine.update_agent(agent_id, chunk, lr=lr, steps=steps)
            engine.pager.synchronize()
            inline_update_ms.append((time.perf_counter() - t0) * 1e3)
            tick += 1

    return {
        "decode_e2e_ms": summarize_samples(e2e_decode_ms),
        "inline_update_ms": summarize_samples(inline_update_ms),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Open-loop Poisson latency benchmark for DeltaVMEngine")
    parser.add_argument("--num-requests", type=int, default=80)
    parser.add_argument("--rate-rps", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-json", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA device not available.")

    torch.manual_seed(args.seed)
    cfg = ModelConfig(vocab_size=2048, hidden_size=1024, num_layers=12, num_heads=8, ffn_mult=4)
    engine = DeltaVMEngine(
        cfg,
        rank=8,
        alpha=16.0,
        hbm_agent_capacity=8,
        host_agent_capacity=32,
        max_decode_batch=8,
        max_update_tokens_per_tick=64,
    )
    try:
        agents = [engine.create_agent("fast") for _ in range(8)]
        # Warmup
        tok = torch.randint(0, cfg.vocab_size, (4, 1), device="cuda")
        for _ in range(5):
            engine.forward_batch(agents[:4], tok)
        engine.update_agent(agents[0], torch.randint(0, cfg.vocab_size, (1, 32), device="cuda"), steps=2)
        engine.pager.synchronize()

        arrivals = _generate_poisson_arrivals(args.num_requests, args.rate_rps, args.seed)
        res_clean = run_open_loop(engine, agents, arrivals, inject_inline_updates=False)
        res_inline = run_open_loop(engine, agents, arrivals, inject_inline_updates=True)

        c = res_clean["decode_e2e_ms"]
        i = res_inline["decode_e2e_ms"]
        u = res_inline["inline_update_ms"]

        print("=== DeltaVM Open-Loop Poisson Decode Latency (True End-to-End Wait + Exec) ===")
        print(
            f"Config: 12L hidden=1024 BF16 | rate={args.rate_rps:.0f} req/s | n={args.num_requests}"
        )
        print(
            f"Decode-only (no updates):      p50={c['p50']:>7.2f} ms | "
            f"p95={c['p95']:>7.2f} ms | p99={c['p99']:>7.2f} ms | max={c['max']:>7.2f} ms"
        )
        print(
            f"With inline learn() (HOL):     p50={i['p50']:>7.2f} ms | "
            f"p95={i['p95']:>7.2f} ms | p99={i['p99']:>7.2f} ms | max={i['max']:>7.2f} ms"
        )
        print(
            f"Inline update duration:        n={int(u['n'])} | p50={u['p50']:>7.2f} ms | "
            f"p99={u['p99']:>7.2f} ms"
        )
        print(f"P99 inflation from inline HOL: {i['p99'] / max(c['p99'], 1e-6):.2f}x")

        if args.save_json:
            path = save_benchmark_json(
                "bench_engine_openloop",
                {"num_requests": args.num_requests, "rate_rps": args.rate_rps, "seed": args.seed},
                {"decode_only": res_clean, "inline_updates": res_inline},
            )
            print(f"Saved JSON: {path}")
    finally:
        engine.close()


if __name__ == "__main__":
    main()

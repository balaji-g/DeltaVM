# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""M2 Open-Loop Benchmark: Inline Blocking `learn()` vs. Disaggregated Consolidation Worker.

Replays the exact same open-loop Poisson decode arrival stream across three modes:
    1. `decode_only`:     Baseline decode latency with no weight updates.
    2. `inline_blocking`: Inline `update_agent()` on the serving process (head-of-line stalls).
    3. `disaggregated`:   Background OS worker process (`--worker-device cuda:0` on 1 GPU,
                          or `--worker-device cuda:1` on multi-GPU for true hardware isolation)
                          delivering updated deltas over CUDA IPC + Rust `replace_agent_pages`.
"""

from __future__ import annotations

import argparse
import random
import time

import torch
from deltavm.runtime.consolidation_worker import DisaggregatedConsolidator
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


def _run_mode(
    engine: DeltaVMEngine,
    agents: list[int],
    arrivals: list[float],
    mode: str,
    worker: DisaggregatedConsolidator | None,
    update_every_n_ticks: int = 8,
) -> dict[str, dict[str, float]]:
    t_start = time.perf_counter()
    arrival_idx = 0
    in_flight_arrival: dict[int, float] = {}
    e2e_decode_ms: list[float] = []
    swap_us: list[float] = []
    worker_ms: list[float] = []
    tick = 0

    while arrival_idx < len(arrivals) or in_flight_arrival:
        now = time.perf_counter() - t_start

        # Poll non-blocking CUDA IPC completions and atomically swap updated pages.
        if worker is not None:
            for res in worker.poll_completed():
                t_sw = time.perf_counter()
                engine.pager.commit_external_delta(
                    res.agent_id, res.new_a, res.new_b, timescale="slow"
                )
                swap_us.append((time.perf_counter() - t_sw) * 1e6)
                worker_ms.append(res.worker_ms)

        while arrival_idx < len(arrivals) and arrivals[arrival_idx] <= now:
            aid = agents[arrival_idx % len(agents)]
            req_id = engine.submit_decode(
                aid, torch.randint(0, engine.cfg.vocab_size, (1, 1), device="cuda")
            )
            in_flight_arrival[req_id] = arrivals[arrival_idx]
            arrival_idx += 1

        if (
            mode != "decode_only"
            and tick > 0
            and tick % update_every_n_ticks == 0
            and arrival_idx < len(arrivals)
        ):
            target = agents[tick % len(agents)]
            seq = torch.randint(0, engine.cfg.vocab_size, (1, 48), device="cuda")
            if mode == "inline_blocking":
                engine.submit_update(target, seq, deadline_ticks_from_now=2, lr=3e-2, steps=4)
            elif mode == "disaggregated" and worker is not None and worker.in_flight < 2:
                init_a, init_b = engine.pager.export_agent_tensors(target)
                worker.submit(target, init_a, init_b, seq, lr=3e-2, steps=4)

        if not in_flight_arrival and arrival_idx < len(arrivals):
            wait_s = arrivals[arrival_idx] - (time.perf_counter() - t_start)
            if wait_s > 0:
                time.sleep(min(wait_s, 0.002))
            continue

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
            t_u = time.perf_counter()
            engine.update_agent(agent_id, chunk, lr=lr, steps=steps)
            engine.pager.synchronize()
            worker_ms.append((time.perf_counter() - t_u) * 1e3)
            tick += 1

    # Drain any remaining background IPC jobs cleanly after the arrival window ends.
    if worker is not None:
        while worker.in_flight > 0:
            res = worker.wait_next(timeout=30.0)
            t_sw = time.perf_counter()
            engine.pager.commit_external_delta(res.agent_id, res.new_a, res.new_b, timescale="slow")
            swap_us.append((time.perf_counter() - t_sw) * 1e6)
            worker_ms.append(res.worker_ms)

    return {
        "decode_e2e_ms": summarize_samples(e2e_decode_ms),
        "update_ms": summarize_samples(worker_ms),
        "atomic_swap_us": summarize_samples(swap_us),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="M2 Open-Loop Non-Blocking Consolidation Benchmark")
    parser.add_argument("--num-requests", type=int, default=80)
    parser.add_argument("--rate-rps", type=float, default=120.0)
    parser.add_argument(
        "--worker-device",
        default="cuda:1" if torch.cuda.device_count() > 1 else "cuda:0",
    )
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
    worker = DisaggregatedConsolidator(
        cfg, engine.model, rank=8, alpha=16.0, worker_device=args.worker_device
    )
    try:
        agents = [engine.create_agent("fast") for _ in range(8)]
        # Warmup serving + worker processes
        tok = torch.randint(0, cfg.vocab_size, (4, 1), device="cuda")
        for _ in range(5):
            engine.forward_batch(agents[:4], tok)
        warm_seq = torch.randint(0, cfg.vocab_size, (1, 32), device="cuda")
        engine.update_agent(agents[0], warm_seq, steps=2)
        ia, ib = engine.pager.export_agent_tensors(agents[0])
        worker.submit(agents[0], ia, ib, warm_seq, steps=2)
        res = worker.wait_next(timeout=30.0)
        engine.pager.commit_external_delta(res.agent_id, res.new_a, res.new_b, timescale="slow")
        engine.pager.synchronize()

        arrivals = _generate_poisson_arrivals(args.num_requests, args.rate_rps, args.seed)
        r_clean = _run_mode(engine, agents, arrivals, "decode_only", None)
        r_inline = _run_mode(engine, agents, arrivals, "inline_blocking", None)
        r_disagg = _run_mode(engine, agents, arrivals, "disaggregated", worker)

        print("=== DeltaVM M2: Open-Loop Decode Latency (Inline vs. Disaggregated CUDA IPC) ===")
        print(
            f"GPU: {torch.cuda.get_device_name(0)} | worker_device={args.worker_device} | "
            f"rate={args.rate_rps:.0f} req/s | n={args.num_requests}"
        )
        for label, r in [
            ("decode_only", r_clean),
            ("inline_blocking", r_inline),
            ("disaggregated_ipc", r_disagg),
        ]:
            d = r["decode_e2e_ms"]
            u = r["update_ms"]
            s = r["atomic_swap_us"]
            print(
                f"{label:<18} | p50={d['p50']:>6.2f} ms | p95={d['p95']:>6.2f} ms | "
                f"p99={d['p99']:>6.2f} ms | max={d['max']:>6.2f} ms | "
                f"updates={int(u['n'])} | swap_p50={s['p50']:>6.1f} us"
            )

        p99_red = r_inline["decode_e2e_ms"]["p99"] / max(r_disagg["decode_e2e_ms"]["p99"], 1e-6)
        print(f"P99 reduction (disaggregated vs inline): {p99_red:.2f}x")

        if args.save_json:
            path = save_benchmark_json(
                "bench_nonblocking_m2",
                {
                    "num_requests": args.num_requests,
                    "rate_rps": args.rate_rps,
                    "worker_device": args.worker_device,
                    "seed": args.seed,
                },
                {
                    "decode_only": r_clean,
                    "inline_blocking": r_inline,
                    "disaggregated_ipc": r_disagg,
                },
            )
            print(f"Saved JSON: {path}")
    finally:
        worker.close()
        engine.close()


if __name__ == "__main__":
    main()

# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

"""Unified reproducible experiment harness for DeltaVM paper-grade benchmarks.

Records exact hardware telemetry (GPU model, SM count, PCIe active/max link,
power cap, SM clock, driver/CUDA/PyTorch/Triton versions, git SHA), computes
multi-seed summary statistics (mean, std, p50, p95, p99), and emits structured
JSON artifacts under `bench/results/`.
"""

from __future__ import annotations

import json
import math
import platform
import statistics
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(round((len(ordered) - 1) * p), len(ordered) - 1)
    return float(ordered[idx])


def summarize_samples(values: list[float]) -> dict[str, float]:
    """Return standard distribution statistics for a list of numeric samples."""
    if not values:
        return {"n": 0.0, "mean": 0.0, "std": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return {
        "n": float(len(values)),
        "mean": mean,
        "std": std,
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "max": float(max(values)),
    }


def summarize_across_seeds(per_seed_values: list[float]) -> dict[str, float]:
    """Compute mean, std, and 95% confidence interval half-width across random seeds."""
    n = len(per_seed_values)
    if n == 0:
        return {"n_seeds": 0.0, "mean": 0.0, "std": 0.0, "ci95": 0.0}
    mean = statistics.mean(per_seed_values)
    std = statistics.stdev(per_seed_values) if n > 1 else 0.0
    ci95 = 1.96 * std / math.sqrt(n) if n > 1 else 0.0
    return {"n_seeds": float(n), "mean": mean, "std": std, "ci95": ci95}


def _run_cmd(args: list[str]) -> str:
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def collect_environment() -> dict[str, Any]:
    """Capture hardware, PCIe link, GPU power/clock, and software versions."""
    env: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_sha": _run_cmd(["git", "rev-parse", "--short", "HEAD"]),
        "git_dirty": bool(_run_cmd(["git", "status", "--porcelain"])),
        "os": platform.platform(),
        "python": platform.python_version(),
        "rustc": _run_cmd(["rustc", "--version"]),
    }

    try:
        import torch

        env["pytorch"] = torch.__version__
        env["cuda_runtime"] = str(torch.version.cuda)
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            env["gpu_name"] = props.name
            env["gpu_sm"] = f"sm_{props.major}{props.minor}"
            env["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
            env["gpu_sm_count"] = props.multi_processor_count
    except ImportError:
        pass

    try:
        import triton

        env["triton"] = triton.__version__
    except ImportError:
        pass

    smi = _run_cmd(
        [
            "nvidia-smi",
            (
                "--query-gpu=driver_version,pcie.link.gen.current,pcie.link.width.current,"
                "pcie.link.gen.max,pcie.link.width.max,power.limit,clocks.current.sm"
            ),
            "--format=csv,noheader,nounits",
        ]
    )
    if smi != "unknown" and "," in smi:
        parts = [p.strip() for p in smi.splitlines()[0].split(",")]
        if len(parts) >= 7:
            env["nvidia_driver"] = parts[0]
            env["pcie_current"] = f"Gen{parts[1]}x{parts[2]}"
            env["pcie_max"] = f"Gen{parts[3]}x{parts[4]}"
            env["gpu_power_limit_w"] = parts[5]
            env["gpu_sm_clock_mhz"] = parts[6]

    return env


def save_benchmark_json(
    bench_name: str,
    config: dict[str, Any],
    results: dict[str, Any],
    output_dir: str | Path = "bench/results",
) -> Path:
    """Write structured benchmark JSON artifact and return its path."""
    env = collect_environment()
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    sha = env.get("git_sha", "unknown")
    path = out_root / f"{bench_name}_{ts}_{sha}.json"
    payload = {
        "benchmark": bench_name,
        "environment": env,
        "config": config,
        "results": results,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path

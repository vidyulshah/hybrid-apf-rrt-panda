"""Run metrics and reporting.

Everything a reviewer needs to judge whether a change helped: success,
timing, search effort, path quality and — the one most often omitted —
clearance, because a shorter path that hugs obstacles is usually worse.
"""

from __future__ import annotations

import csv
import json
import platform
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .geometry import path_length, path_smoothness


@dataclass
class RunMetrics:
    seed: int
    success: bool
    reason: str

    plan_time_s: float = 0.0
    optimise_time_s: float = 0.0
    nodes: int = 0
    iterations: int = 0
    collision_checks: int = 0

    raw_length: float = 0.0
    optimised_length: float = 0.0
    length_reduction_pct: float = 0.0

    raw_smoothness: float = 0.0
    optimised_smoothness: float = 0.0

    min_clearance_m: float = float("nan")
    mean_clearance_m: float = float("nan")

    goal_error_m: float = float("nan")
    trajectory_duration_s: float = float("nan")
    max_velocity: List[float] = field(default_factory=list)
    max_acceleration: List[float] = field(default_factory=list)

    n_obstacles: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def summarise(runs: List[RunMetrics]) -> Dict[str, Any]:
    """Aggregate a batch of runs.

    Timing statistics are computed over successful runs only — averaging in
    timed-out failures produces a number that describes neither population.
    """
    if not runs:
        return {"n_runs": 0}

    ok = [r for r in runs if r.success]

    def stats(values: List[float]) -> Dict[str, float]:
        if not values:
            return {"mean": float("nan"), "std": float("nan"),
                    "min": float("nan"), "max": float("nan"), "median": float("nan")}
        arr = np.array(values, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return {"mean": float("nan"), "std": float("nan"),
                    "min": float("nan"), "max": float("nan"), "median": float("nan")}
        return {
            "mean": float(arr.mean()), "std": float(arr.std()),
            "min": float(arr.min()), "max": float(arr.max()),
            "median": float(np.median(arr)),
        }

    failures: Dict[str, int] = {}
    for r in runs:
        if not r.success:
            failures[r.reason] = failures.get(r.reason, 0) + 1

    return {
        "n_runs": len(runs),
        "n_success": len(ok),
        "success_rate": len(ok) / len(runs),
        "failure_reasons": failures,
        "plan_time_s": stats([r.plan_time_s for r in ok]),
        "optimise_time_s": stats([r.optimise_time_s for r in ok]),
        "nodes": stats([float(r.nodes) for r in ok]),
        "collision_checks": stats([float(r.collision_checks) for r in ok]),
        "raw_length": stats([r.raw_length for r in ok]),
        "optimised_length": stats([r.optimised_length for r in ok]),
        "length_reduction_pct": stats([r.length_reduction_pct for r in ok]),
        "min_clearance_m": stats([r.min_clearance_m for r in ok]),
        "trajectory_duration_s": stats([r.trajectory_duration_s for r in ok]),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
    }


def compute_path_metrics(raw: List[np.ndarray], optimised: List[np.ndarray]) -> Dict[str, float]:
    raw_len = path_length(raw)
    opt_len = path_length(optimised)
    reduction = 100.0 * (raw_len - opt_len) / raw_len if raw_len > 1e-9 else 0.0

    # Smoothness is compared on equal waypoint counts, otherwise the metric
    # rewards having fewer waypoints rather than a straighter path.
    n = min(len(raw), len(optimised))
    from .smoothing import PathOptimiser

    return {
        "raw_length": raw_len,
        "optimised_length": opt_len,
        "length_reduction_pct": reduction,
        "raw_smoothness": path_smoothness(PathOptimiser.resample(raw, n)),
        "optimised_smoothness": path_smoothness(PathOptimiser.resample(optimised, n)),
    }


def write_json(path: str | Path, payload: Dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, default=float))


def write_csv(path: str | Path, runs: List[RunMetrics]) -> None:
    if not runs:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    rows = [r.to_dict() for r in runs]
    for row in rows:  # CSV cannot hold lists
        row["max_velocity"] = ";".join(f"{v:.4f}" for v in row["max_velocity"])
        row["max_acceleration"] = ";".join(f"{v:.4f}" for v in row["max_acceleration"])
    with Path(path).open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

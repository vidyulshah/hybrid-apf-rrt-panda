"""End-to-end planning pipeline.

Sequences the stages and collects metrics.  Kept free of any GUI or
simulator-specific code so the same function serves the interactive demo, the
benchmark harness and (in a deployment) a request handler.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .apf import ArtificialPotentialField
from .collision import path_clearance, path_in_collision
from .config import PlannerConfig
from .interfaces import RobotModel
from .metrics import RunMetrics, compute_path_metrics
from .planner import APFGuidedRRT, PlanResult
from .smoothing import PathOptimiser
from .trajectory import Trajectory, parameterise

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    success: bool
    reason: str
    raw_path: Optional[List[np.ndarray]] = None
    optimised_path: Optional[List[np.ndarray]] = None
    trajectory: Optional[Trajectory] = None
    metrics: Optional[RunMetrics] = None


def run_pipeline(
    robot: RobotModel,
    config: PlannerConfig,
    q_start: np.ndarray,
    x_goal: np.ndarray,
    q_goal: Optional[np.ndarray] = None,
    seed: Optional[int] = None,
    n_obstacles: int = 0,
) -> PipelineResult:
    """Plan, post-process, time-parameterise, and measure."""
    seed = config.seed if seed is None else seed

    apf = ArtificialPotentialField(robot, config.apf)
    planner = APFGuidedRRT(robot, apf, config.rrt, config.safety)
    optimiser = PathOptimiser(robot, apf, config.smoothing, config.safety)

    result: PlanResult = planner.plan(q_start, x_goal, q_goal=q_goal, seed=seed)

    if not result.success:
        return PipelineResult(
            success=False,
            reason=result.reason,
            metrics=RunMetrics(
                seed=seed, success=False, reason=result.reason,
                plan_time_s=result.time_s, nodes=result.nodes,
                iterations=result.iterations, collision_checks=result.collision_checks,
                goal_error_m=result.goal_error_m, n_obstacles=n_obstacles,
            ),
        )

    t0 = time.perf_counter()
    optimised = optimiser.optimise(result.path, seed=seed + 999)
    optimise_time = time.perf_counter() - t0

    # Final gate. Nothing downstream should ever see an unvalidated path.
    if path_in_collision(robot, optimised, config.smoothing.validate_resolution):
        logger.error("optimised path failed final validation; refusing to return it")
        return PipelineResult(success=False, reason="validation_failed")

    trajectory = parameterise(
        optimised, robot.velocity_limits, robot.acceleration_limits, config.trajectory
    )

    path_stats = compute_path_metrics(result.path, optimised)
    min_clear, mean_clear = path_clearance(robot, optimised)

    metrics = RunMetrics(
        seed=seed,
        success=True,
        reason="ok",
        plan_time_s=result.time_s,
        optimise_time_s=optimise_time,
        nodes=result.nodes,
        iterations=result.iterations,
        collision_checks=result.collision_checks,
        min_clearance_m=min_clear,
        mean_clearance_m=mean_clear,
        goal_error_m=result.goal_error_m,
        trajectory_duration_s=trajectory.duration,
        max_velocity=trajectory.max_velocity().tolist(),
        max_acceleration=trajectory.max_acceleration().tolist(),
        n_obstacles=n_obstacles,
        **path_stats,
    )

    logger.info(
        "pipeline ok: plan %.3fs, optimise %.3fs, length %.3f -> %.3f rad (-%.1f%%), "
        "min clearance %.3f m, duration %.2fs",
        result.time_s, optimise_time, metrics.raw_length, metrics.optimised_length,
        metrics.length_reduction_pct, min_clear, trajectory.duration,
    )

    return PipelineResult(
        success=True, reason="ok", raw_path=result.path,
        optimised_path=optimised, trajectory=trajectory, metrics=metrics,
    )

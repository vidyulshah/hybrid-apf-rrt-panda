"""Cluttered-canopy scenario construction.

Builds a start configuration, a task-space goal and a field of spherical
obstacles including a deliberate narrow passage between start and goal.

The original placement loop was ``while placed < n_obs`` with no bound: if the
geometry made further placement impossible — small workspace, large radii,
many obstacles — it spun forever with no diagnostic.  Every loop here is
bounded and reports a shortfall instead of hanging.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .config import SceneConfig
from .geometry import unit
from .pybullet_robot import PandaRobot

logger = logging.getLogger(__name__)


@dataclass
class Scenario:
    q_start: np.ndarray
    x_goal: np.ndarray
    q_goal: Optional[np.ndarray]
    n_placed: int
    gate_created: bool


def _try_place(
    robot: PandaRobot, q_start: np.ndarray, position: np.ndarray, radius: float,
    lift_attempts: int = 30, lift_step: float = 0.05,
) -> Optional[int]:
    """Spawn a sphere, lifting it until it no longer overlaps the start pose.

    An obstacle intersecting the start configuration makes the problem
    trivially infeasible, so placement retries upward before giving up.
    """
    position = np.array(position, dtype=np.float64)
    body = robot.add_sphere(position, radius)

    for _ in range(lift_attempts):
        robot.set_configuration(q_start)
        if not robot.in_collision(q_start):
            return body
        position = position.copy()
        position[2] += lift_step
        import pybullet as pb
        pb.resetBasePositionAndOrientation(
            body, position.tolist(), [0, 0, 0, 1], physicsClientId=robot.client
        )
        robot.obstacles[-1].position = position

    robot.remove_obstacle(body)
    return None


def build_cluttered_canopy(
    robot: PandaRobot, config: SceneConfig, seed: int = 0
) -> Scenario:
    """Populate the workspace between start and goal with obstacles."""
    rng = random.Random(seed)
    robot.clear_obstacles()

    q_start = robot.neutral_configuration()[: robot.dof].copy()
    robot.set_configuration(q_start)

    if robot.in_collision(q_start):
        raise RuntimeError(
            "neutral start configuration is already in collision — check the "
            "safety margin and ground plane settings"
        )

    x_start = robot.forward_kinematics(q_start)
    x_goal = x_start + np.array(config.goal_offset, dtype=np.float64)

    direction = unit(x_goal - x_start)
    perpendicular = unit(np.array([-direction[1], direction[0], 0.0]))
    if float(np.linalg.norm(perpendicular)) < 1e-9:
        perpendicular = np.array([0.0, 1.0, 0.0])

    midpoint = 0.5 * (x_start + x_goal)
    centre = np.array(
        [midpoint[0], midpoint[1], float(np.clip(midpoint[2], config.z_min, config.z_max))]
    )

    placed = 0
    gate_created = False

    # --- narrow passage: a matched pair straddling the direct route --------
    for _ in range(config.max_placement_attempts):
        r0 = rng.uniform(*config.radius_range)
        r1 = rng.uniform(*config.radius_range)
        z = float(np.clip(centre[2] + rng.uniform(-0.05, 0.10), config.z_min, config.z_max))
        gate_centre = np.array([centre[0], centre[1], z])
        offset = (r0 + r1 + config.narrow_gap) * 0.5

        left = _try_place(robot, q_start, gate_centre + perpendicular * offset, r0)
        right = _try_place(robot, q_start, gate_centre - perpendicular * offset, r1)

        if left is not None and right is not None:
            placed += 2
            gate_created = True
            break

        robot.clear_obstacles()

    if not gate_created:
        logger.warning(
            "could not create the narrow passage in %d attempts; the scene will "
            "be less constrained than intended", config.max_placement_attempts
        )

    # --- scattered clutter along the route ---------------------------------
    attempts = 0
    while placed < config.n_obstacles and attempts < config.max_placement_attempts:
        attempts += 1
        radius = rng.uniform(*config.radius_range)
        t = rng.uniform(0.15, 0.85)
        base = x_start * (1.0 - t) + x_goal * t
        lateral = rng.uniform(-0.12, 0.12)
        longitudinal = rng.uniform(-0.05, 0.08)
        z = float(np.clip(base[2] + rng.uniform(-0.05, 0.15), config.z_min, config.z_max))

        position = base + perpendicular * lateral + direction * longitudinal
        position = np.array([position[0], position[1], z])

        if _try_place(robot, q_start, position, radius) is not None:
            placed += 1

    if placed < config.n_obstacles:
        logger.warning(
            "placed %d of %d obstacles after %d attempts", placed, config.n_obstacles, attempts
        )

    robot.set_configuration(q_start)
    q_goal = robot.inverse_kinematics(x_goal)
    if q_goal is None:
        logger.warning("no valid IK solution for the goal; falling back to uniform sampling")

    logger.info(
        "scenario ready: %d obstacles, gate=%s, goal at %s",
        placed, gate_created, np.round(x_goal, 3).tolist(),
    )
    return Scenario(
        q_start=q_start, x_goal=x_goal, q_goal=q_goal,
        n_placed=placed, gate_created=gate_created,
    )

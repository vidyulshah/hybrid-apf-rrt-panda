"""GUI helpers: path overlays and trajectory execution.

Execution runs through PyBullet's position controller rather than teleporting
joint states.  Teleporting looks correct but proves nothing: it bypasses the
dynamics entirely, so an infeasible trajectory renders exactly like a
feasible one.  Driving the controller at least exposes gross tracking failure
in the same way the real cell would.
"""

from __future__ import annotations

import logging
import time
from typing import List, Optional, Sequence

import numpy as np
import pybullet as pb

from .pybullet_robot import PandaRobot
from .trajectory import Trajectory

logger = logging.getLogger(__name__)


def set_camera(robot: PandaRobot, target: Sequence[float] = (0.35, 0.10, 0.45)) -> None:
    pb.resetDebugVisualizerCamera(
        cameraDistance=1.2, cameraYaw=45, cameraPitch=-35,
        cameraTargetPosition=list(target), physicsClientId=robot.client,
    )


def draw_path(
    robot: PandaRobot,
    path: Optional[Sequence[np.ndarray]],
    rgb=(0.0, 0.8, 1.0),
    width: float = 2.5,
    lifetime: float = 0.0,
) -> List[int]:
    """Trace the end-effector track of ``path``. Returns debug item ids."""
    if not robot.gui or path is None or len(path) < 2:
        return []

    points = [robot.forward_kinematics(q) for q in path]
    ids = []
    for a, b in zip(points[:-1], points[1:]):
        ids.append(
            pb.addUserDebugLine(
                a.tolist(), b.tolist(), list(rgb), width,
                lifeTime=lifetime, physicsClientId=robot.client,
            )
        )
    return ids


def draw_marker(robot: PandaRobot, position: Sequence[float], rgb=(0.0, 1.0, 0.0),
                size: float = 0.03) -> None:
    """Draw a small axis cross, used to mark the goal."""
    if not robot.gui:
        return
    p = np.asarray(position, dtype=np.float64)
    for axis in np.eye(3):
        pb.addUserDebugLine(
            (p - axis * size).tolist(), (p + axis * size).tolist(),
            list(rgb), 2.0, lifeTime=0, physicsClientId=robot.client,
        )


def execute_trajectory(
    robot: PandaRobot,
    trajectory: Trajectory,
    realtime_factor: float = 1.0,
    position_gain: float = 0.08,
    velocity_gain: float = 1.0,
) -> np.ndarray:
    """Track ``trajectory`` with the position controller.

    Returns the per-step tracking error (radians, max over joints), which is
    the honest measure of whether the trajectory is actually executable.
    """
    if not robot.gui or trajectory is None or len(trajectory.times) < 2:
        return np.zeros(0)

    dt = float(np.mean(np.diff(trajectory.times)))
    pb.setTimeStep(dt, physicsClientId=robot.client)

    # Start at the first waypoint so the controller does not have to catch up.
    robot.set_configuration(trajectory.positions[0])

    errors = []
    for target, target_velocity in zip(trajectory.positions, trajectory.velocities):
        if not pb.isConnected(physicsClientId=robot.client):
            break

        pb.setJointMotorControlArray(
            robot.robot_id,
            robot.plan_joints,
            controlMode=pb.POSITION_CONTROL,
            targetPositions=target.tolist(),
            targetVelocities=target_velocity.tolist(),
            positionGains=[position_gain] * len(robot.plan_joints),
            velocityGains=[velocity_gain] * len(robot.plan_joints),
            physicsClientId=robot.client,
        )
        pb.stepSimulation(physicsClientId=robot.client)

        actual = np.array(
            [
                pb.getJointState(robot.robot_id, j, physicsClientId=robot.client)[0]
                for j in robot.plan_joints
            ]
        )
        errors.append(float(np.max(np.abs(actual - target))))

        if realtime_factor > 0:
            time.sleep(dt / realtime_factor)

    errors_arr = np.array(errors)
    if errors_arr.size:
        logger.info(
            "tracking error: max %.4f rad, mean %.4f rad",
            errors_arr.max(), errors_arr.mean(),
        )
    return errors_arr


def idle(robot: PandaRobot, hz: float = 240.0) -> None:
    """Keep the GUI responsive until the window is closed or Ctrl+C."""
    dt = 1.0 / hz
    try:
        while pb.isConnected(physicsClientId=robot.client):
            pb.stepSimulation(physicsClientId=robot.client)
            time.sleep(dt)
    except KeyboardInterrupt:
        logger.info("interrupted by user")

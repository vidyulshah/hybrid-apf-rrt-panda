"""Abstract interfaces separating planning algorithms from the simulator.

The planner, potential field, smoother and time-parameteriser depend only on
:class:`RobotModel`.  This keeps the algorithmic core free of PyBullet, which
means it can be unit-tested against an analytic mock robot and, more
importantly for deployment, re-targeted to a different collision backend
(FCL, MoveIt, a vendor SDK) without touching planning logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class Contact:
    """A single witness pair between a robot link and an obstacle.

    Attributes
    ----------
    distance:
        Signed separation in metres.  Negative means penetration.
    direction:
        Unit vector in world frame pointing *away* from the obstacle, i.e. the
        direction the robot point must move to increase clearance.
    jacobian:
        Translational Jacobian ``(3, dof)`` evaluated at the witness point on
        the robot, mapping joint velocities to world-frame linear velocity of
        that point.  Using the witness point rather than the link origin is
        what makes the repulsive gradient geometrically correct.
    """

    distance: float
    direction: np.ndarray
    jacobian: np.ndarray


@runtime_checkable
class RobotModel(Protocol):
    """Kinematics + collision queries required by the planning stack."""

    dof: int
    lower: np.ndarray
    upper: np.ndarray
    velocity_limits: np.ndarray
    acceleration_limits: np.ndarray

    def forward_kinematics(self, q: np.ndarray) -> np.ndarray:
        """World position ``(3,)`` of the end effector at configuration ``q``."""

    def ee_jacobian(self, q: np.ndarray) -> np.ndarray:
        """Translational Jacobian ``(3, dof)`` of the end effector at ``q``."""

    def in_collision(self, q: np.ndarray) -> bool:
        """True if ``q`` violates the configured safety margin."""

    def clearance(self, q: np.ndarray, max_distance: float) -> float:
        """Minimum signed distance to any obstacle, capped at ``max_distance``."""

    def contacts(self, q: np.ndarray, max_distance: float) -> List[Contact]:
        """All witness pairs closer than ``max_distance``, evaluated at ``q``."""

    def collision_check_count(self) -> int:
        """Cumulative number of collision queries, for benchmarking."""

"""An analytic planar N-link arm implementing :class:`RobotModel`.

Exists so the planning stack can be exercised in CI with no simulator, no
URDF and no GPU.  Every quantity has a closed form, so a test failure points
at planning logic rather than at simulator configuration.

Geometry: ``n`` revolute joints all rotating about +Z, unit-ish links in the
XY plane at ``z = 0``.  Obstacles are spheres.  Because all joint axes are
+Z, the translational Jacobian column for joint ``j`` at a point ``p`` is
simply ``ẑ × (p - p_j)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from apf_rrt.interfaces import Contact


@dataclass
class Sphere:
    center: np.ndarray
    radius: float


class PlanarChainRobot:
    def __init__(
        self,
        n_links: int = 6,
        link_length: float = 0.25,
        obstacles: Sequence[Sphere] | None = None,
        margin: float = 0.02,
        samples_per_link: int = 5,
    ) -> None:
        self.dof = n_links
        self.link_length = float(link_length)
        self.lower = np.full(n_links, -np.pi)
        self.upper = np.full(n_links, np.pi)
        self.velocity_limits = np.full(n_links, 2.0)
        self.acceleration_limits = np.full(n_links, 5.0)
        self.obstacles: List[Sphere] = list(obstacles or [])
        self.margin = float(margin)
        self.samples_per_link = int(samples_per_link)
        self._checks = 0

    # ------------------------------------------------------------ kinematics
    def joint_positions(self, q: np.ndarray) -> np.ndarray:
        """``(dof + 1, 3)`` positions of joint origins plus the end effector."""
        q = np.asarray(q, dtype=np.float64).reshape(self.dof)
        cum = np.cumsum(q)
        pts = np.zeros((self.dof + 1, 3))
        for i in range(self.dof):
            pts[i + 1] = pts[i] + self.link_length * np.array(
                [np.cos(cum[i]), np.sin(cum[i]), 0.0]
            )
        return pts

    def forward_kinematics(self, q: np.ndarray) -> np.ndarray:
        return self.joint_positions(q)[-1]

    def _jacobian_at(self, joints: np.ndarray, point: np.ndarray, upto: int) -> np.ndarray:
        """Translational Jacobian of ``point``, which lies on link ``upto``."""
        J = np.zeros((3, self.dof))
        for j in range(upto):
            r = point - joints[j]
            # ẑ × r
            J[:, j] = np.array([-r[1], r[0], 0.0])
        return J

    def ee_jacobian(self, q: np.ndarray) -> np.ndarray:
        joints = self.joint_positions(q)
        return self._jacobian_at(joints, joints[-1], self.dof)

    # ------------------------------------------------------------- collision
    def _link_samples(self, q: np.ndarray):
        """Yield ``(point, link_index)`` sampled along the chain."""
        joints = self.joint_positions(q)
        for i in range(self.dof):
            for k in range(1, self.samples_per_link + 1):
                u = k / self.samples_per_link
                yield joints[i] + u * (joints[i + 1] - joints[i]), i + 1, joints

    def in_collision(self, q: np.ndarray) -> bool:
        self._checks += 1
        if not self.obstacles:
            return False
        for point, _, _ in self._link_samples(q):
            for obs in self.obstacles:
                d = float(np.linalg.norm(point - obs.center)) - obs.radius
                if d < self.margin:
                    return True
        return False

    def clearance(self, q: np.ndarray, max_distance: float = 0.5) -> float:
        self._checks += 1
        if not self.obstacles:
            return float("inf")
        best = float("inf")
        for point, _, _ in self._link_samples(q):
            for obs in self.obstacles:
                d = float(np.linalg.norm(point - obs.center)) - obs.radius
                best = min(best, d)
        return min(best, max_distance)

    def contacts(self, q: np.ndarray, max_distance: float) -> List[Contact]:
        self._checks += 1
        out: List[Contact] = []
        if not self.obstacles:
            return out
        for point, link_idx, joints in self._link_samples(q):
            for obs in self.obstacles:
                delta = point - obs.center
                dist = float(np.linalg.norm(delta)) - obs.radius
                if dist >= max_distance:
                    continue
                norm = float(np.linalg.norm(delta))
                direction = delta / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])
                out.append(
                    Contact(
                        distance=dist,
                        direction=direction,
                        jacobian=self._jacobian_at(joints, point, link_idx),
                    )
                )
        return out

    def collision_check_count(self) -> int:
        return self._checks

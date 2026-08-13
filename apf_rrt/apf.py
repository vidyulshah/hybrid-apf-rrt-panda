"""Artificial potential field in joint space.

Both force terms are task-space gradients pulled back through the
translational Jacobian, so the result is a joint-space descent direction.

Correctness note
----------------
The repulsive term evaluates *all* witness points at a single configuration.
The previous implementation interleaved distance queries and Jacobian
evaluations, and the Jacobian call mutated the simulator's joint state.  The
first obstacle was therefore measured at one configuration and the remainder
at another, making the resulting force silently dependent on obstacle
iteration order.  Gathering contacts through :meth:`RobotModel.contacts`,
which sets the configuration exactly once, removes that coupling.
"""

from __future__ import annotations

import numpy as np

from .config import APFConfig
from .geometry import unit
from .interfaces import RobotModel


class ArtificialPotentialField:
    def __init__(self, robot: RobotModel, config: APFConfig) -> None:
        self.robot = robot
        self.cfg = config

    # ------------------------------------------------------------------ #
    def repulsive(self, q: np.ndarray) -> np.ndarray:
        """Joint-space repulsive force at ``q``."""
        q = np.asarray(q, dtype=np.float64).reshape(self.robot.dof)
        f = np.zeros(self.robot.dof, dtype=np.float64)

        for c in self.robot.contacts(q, self.cfg.d0):
            d = float(c.distance)
            if d >= self.cfg.d0:
                continue
            # Penetration is clamped rather than extrapolated: 1/d² diverges,
            # and a single deeply-penetrating witness would otherwise swamp
            # every other term before the global clamp is applied.
            d_eff = max(d, 1e-3)

            direction = unit(c.direction)
            if float(np.linalg.norm(direction)) < 1e-9:
                continue

            # FIRAS gradient (Khatib): k * (1/d - 1/d0) * 1/d²
            mag = self.cfg.k_rep * (1.0 / d_eff - 1.0 / self.cfg.d0) / (d_eff * d_eff)
            force_ws = mag * direction

            # Per-contact clamp keeps any one witness bounded.
            n = float(np.linalg.norm(force_ws))
            if n > self.cfg.f_contact_max:
                force_ws *= self.cfg.f_contact_max / n

            f += c.jacobian.T @ force_ws

        return self._clamp(f)

    def attractive(self, q: np.ndarray, x_goal: np.ndarray) -> np.ndarray:
        """Joint-space attractive force pulling the end effector to ``x_goal``."""
        q = np.asarray(q, dtype=np.float64).reshape(self.robot.dof)
        error = self.robot.forward_kinematics(q) - np.asarray(x_goal, dtype=np.float64)
        J = self.robot.ee_jacobian(q)
        return self._clamp(-self.cfg.k_att * (J.T @ error))

    def total(self, q: np.ndarray, x_goal: np.ndarray) -> np.ndarray:
        return self._clamp(self.attractive(q, x_goal) + self.repulsive(q))

    # ------------------------------------------------------------------ #
    def _clamp(self, f: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(f))
        if n > self.cfg.f_max:
            return f * (self.cfg.f_max / n)
        return f

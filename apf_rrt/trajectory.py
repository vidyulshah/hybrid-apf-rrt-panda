"""Time parameterisation of a geometric path.

A path is a sequence of configurations; a *trajectory* additionally says when
each configuration is reached.  The original code multiplied joint deltas by
a scalar speed, which ignores acceleration entirely: the implied profile
starts at full speed, changes velocity discontinuously at every waypoint, and
stops instantly.  On hardware that is either rejected by the controller or
tracked badly.

This module implements the standard forward–backward pass over a scalar path
parameter ``s`` (a simplified TOPP).  With ``q(s)`` the geometric path::

    q̇ = q' ṡ
    q̈ = q'' ṡ² + q' s̈

Velocity limits bound ``ṡ`` pointwise; acceleration limits bound ``s̈`` given
``ṡ``.  A forward sweep integrates the maximum feasible acceleration from
rest, a backward sweep does the same for deceleration to rest, and the
pointwise minimum of the two profiles is feasible for both.

The bound used here is conservative — it charges the full ``q'' ṡ²`` term
against the acceleration budget for every joint independently rather than
solving the coupled problem exactly.  Conservative is the correct direction
to err for something that drives a manipulator.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from .config import TrajectoryConfig

logger = logging.getLogger(__name__)


@dataclass
class Trajectory:
    """Sampled trajectory at a fixed control rate.

    ``positions``/``velocities`` are ``(T, dof)``; ``times`` is ``(T,)`` in
    seconds starting at zero.  This is the shape most controllers want
    (ros2_control ``JointTrajectory``, franka_ros, etc.).
    """

    times: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray

    @property
    def duration(self) -> float:
        return float(self.times[-1]) if len(self.times) else 0.0

    def max_velocity(self) -> np.ndarray:
        return np.max(np.abs(self.velocities), axis=0)

    def max_acceleration(self) -> np.ndarray:
        if len(self.times) < 2:
            return np.zeros(self.positions.shape[1])
        dt = np.diff(self.times)[:, None]
        acc = np.diff(self.velocities, axis=0) / np.maximum(dt, 1e-9)
        return np.max(np.abs(acc), axis=0)

    def to_dict(self) -> dict:
        return {
            "times": self.times.tolist(),
            "positions": self.positions.tolist(),
            "velocities": self.velocities.tolist(),
            "duration_s": self.duration,
        }


def _densify(pts: np.ndarray, min_samples: int) -> np.ndarray:
    """Resample uniformly in arc length to at least ``min_samples`` points.

    The forward/backward sweeps need interior samples to integrate through:
    a two-waypoint path has its first point pinned to rest by the forward
    sweep and its last pinned by the backward sweep, leaving no point free to
    carry velocity and collapsing the duration to zero.  Densifying first
    gives the profile somewhere to put the acceleration phase.
    """
    n = pts.shape[0]
    if n >= min_samples:
        return pts

    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-12:
        return pts

    grid = np.linspace(0.0, s[-1], min_samples)
    dense = np.stack([np.interp(grid, s, pts[:, d]) for d in range(pts.shape[1])], axis=1)
    dense[0] = pts[0]
    dense[-1] = pts[-1]
    return dense


def parameterise(
    path: Sequence[np.ndarray],
    velocity_limits: np.ndarray,
    acceleration_limits: np.ndarray,
    config: TrajectoryConfig,
    min_profile_samples: int = 64,
) -> Trajectory:
    """Convert a geometric path into a time-stamped trajectory."""
    pts = np.asarray([np.asarray(q, dtype=np.float64) for q in path], dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0:
        raise ValueError("path must be a non-empty sequence of configurations")

    dof = pts.shape[1]
    v_max = np.abs(np.asarray(velocity_limits, dtype=np.float64)) * config.velocity_scale
    a_max = np.abs(np.asarray(acceleration_limits, dtype=np.float64)) * config.acceleration_scale
    if np.any(v_max <= 0) or np.any(a_max <= 0):
        raise ValueError("velocity and acceleration limits must be strictly positive")

    if pts.shape[0] == 1:
        return Trajectory(
            times=np.zeros(1),
            positions=pts.copy(),
            velocities=np.zeros((1, dof)),
        )

    # Drop consecutive duplicates, which would produce zero-length segments.
    keep = [0]
    for i in range(1, pts.shape[0]):
        if np.linalg.norm(pts[i] - pts[keep[-1]]) > 1e-12:
            keep.append(i)
    pts = pts[keep]
    if pts.shape[0] < 2:
        return Trajectory(np.zeros(1), pts.copy(), np.zeros((1, dof)))

    pts = _densify(pts, min_profile_samples)

    # Arc length in joint space as the path parameter.
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = pts.shape[0]

    # First and second derivatives w.r.t. s (central differences interior).
    dq = np.gradient(pts, s, axis=0)
    ddq = np.gradient(dq, s, axis=0)

    # Pointwise velocity ceiling on ṡ.
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = v_max[None, :] / np.abs(dq)
    ratio[~np.isfinite(ratio)] = np.inf
    sdot_cap = np.min(ratio, axis=1)
    sdot_cap = np.clip(sdot_cap, 1e-6, None)

    def sweep(order: np.ndarray) -> np.ndarray:
        """Integrate the acceleration bound along ``order``, starting at rest."""
        sdot = np.full(n, np.inf)
        sdot[order[0]] = 0.0
        for k in range(len(order) - 1):
            i, j = order[k], order[k + 1]
            ds = abs(s[j] - s[i])
            v2 = min(sdot[i] ** 2, sdot_cap[i] ** 2)

            # Budget left for the s̈ term after the centripetal q'' ṡ² term.
            budget = a_max - np.abs(ddq[i]) * v2
            budget = np.maximum(budget, 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                sddot = np.min(np.where(np.abs(dq[i]) > 1e-12, budget / np.abs(dq[i]), np.inf))
            if not np.isfinite(sddot):
                sddot = np.max(a_max)

            sdot[j] = np.sqrt(max(0.0, v2 + 2.0 * sddot * ds))
        return sdot

    forward = sweep(np.arange(n))
    backward = sweep(np.arange(n - 1, -1, -1))
    sdot = np.minimum(np.minimum(forward, backward), sdot_cap)
    sdot[0] = 0.0
    sdot[-1] = 0.0

    # Trapezoidal integration: dt = 2 ds / (ṡ_i + ṡ_{i+1}).
    times = np.zeros(n)
    for i in range(n - 1):
        ds = s[i + 1] - s[i]
        v_avg = 0.5 * (sdot[i] + sdot[i + 1])
        times[i + 1] = times[i] + (ds / v_avg if v_avg > 1e-9 else 0.0)

    total = float(times[-1])
    if not np.isfinite(total) or total <= 0.0:
        raise RuntimeError("time parameterisation produced a degenerate duration")

    # Resample onto the control grid.
    dt = 1.0 / config.control_rate_hz
    n_samples = max(2, int(np.ceil(total / dt)) + 1)
    grid = np.linspace(0.0, total, n_samples)

    positions = np.stack([np.interp(grid, times, pts[:, d]) for d in range(dof)], axis=1)
    sdot_grid = np.interp(grid, times, sdot)
    dq_grid = np.stack([np.interp(grid, times, dq[:, d]) for d in range(dof)], axis=1)
    velocities = dq_grid * sdot_grid[:, None]
    velocities[0] = 0.0
    velocities[-1] = 0.0

    traj = Trajectory(times=grid, positions=positions, velocities=velocities)

    achieved_v = traj.max_velocity()
    if np.any(achieved_v > v_max * 1.05 + 1e-6):
        logger.warning(
            "velocity limit exceeded after parameterisation: %s vs %s", achieved_v, v_max
        )
    return traj

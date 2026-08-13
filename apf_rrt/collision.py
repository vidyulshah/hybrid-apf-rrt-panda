"""Edge (swept-volume) collision validation.

Two changes relative to the original fixed-step scheme:

1. **Adaptive sampling.**  The number of samples scales with edge length so
   the joint-space gap between consecutive checks never exceeds
   ``resolution``.  With a fixed count, long edges are checked coarsely and a
   thin obstacle can pass entirely between samples.

2. **Bisection ordering.**  Samples are visited midpoint-first rather than
   left-to-right.  Colliding edges tend to fail near the middle, so this
   rejects bad edges after fewer queries.  Collision checking dominates
   planning time, so the ordering is worth the small extra bookkeeping.
"""

from __future__ import annotations

from typing import Iterator, List, Sequence

import numpy as np

from .geometry import edge_samples, interpolate
from .interfaces import RobotModel


def _bisection_order(n: int) -> Iterator[int]:
    """Yield indices ``1..n-1`` in midpoint-first order."""
    if n < 2:
        return
    stack: List[tuple[int, int]] = [(0, n)]
    while stack:
        lo, hi = stack.pop(0)
        mid = (lo + hi) // 2
        if mid == lo or mid == hi:
            continue
        yield mid
        stack.append((lo, mid))
        stack.append((mid, hi))


def edge_in_collision(
    robot: RobotModel,
    q0: np.ndarray,
    q1: np.ndarray,
    resolution: float,
    check_endpoints: bool = True,
) -> bool:
    """True if the straight-line motion ``q0 -> q1`` is unsafe."""
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)

    if check_endpoints:
        if robot.in_collision(q1):
            return True
        if robot.in_collision(q0):
            return True

    n = edge_samples(q0, q1, resolution)
    if n < 2:
        return False

    for idx in _bisection_order(n):
        if robot.in_collision(interpolate(q0, q1, idx / n)):
            return True
    return False


def path_in_collision(
    robot: RobotModel,
    path: Sequence[np.ndarray],
    resolution: float,
) -> bool:
    """Validate a whole path at ``resolution``.

    Used as the final gate before execution, deliberately at a finer
    resolution than planning: a path assembled from individually-valid edges
    should still be re-verified as a unit before it drives a robot.
    """
    if path is None or len(path) < 2:
        return False
    if robot.in_collision(path[0]):
        return True
    for i in range(len(path) - 1):
        if edge_in_collision(robot, path[i], path[i + 1], resolution, check_endpoints=True):
            return True
    return False


def path_clearance(
    robot: RobotModel,
    path: Sequence[np.ndarray],
    max_distance: float = 0.5,
) -> tuple[float, float]:
    """Return ``(min, mean)`` clearance over the path waypoints (metres)."""
    if path is None or len(path) == 0:
        return (float("inf"), float("inf"))
    values = [robot.clearance(q, max_distance) for q in path]
    finite = [v for v in values if np.isfinite(v)]
    if not finite:
        return (float("inf"), float("inf"))
    return (float(min(finite)), float(sum(finite) / len(finite)))

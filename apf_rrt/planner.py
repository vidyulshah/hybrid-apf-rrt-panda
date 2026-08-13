"""APF-guided RRT.

The extension direction blends the RRT sample direction with the APF descent
direction::

    d = normalise(beta * d_rrt + (1 - beta) * d_apf)

``beta = 1`` degenerates to a plain goal-biased RRT; ``beta = 0`` to pure
gradient descent, which is exactly the local-minimum trap the RRT term exists
to escape.  The blend keeps the probabilistic completeness of sampling while
letting the field do the fine work of threading narrow gaps.

Implementation notes
--------------------
*Nearest neighbour* is a vectorised scan over a pre-allocated array rather
than a Python loop over node objects.  Asymptotically still O(n) per query,
but roughly two orders of magnitude faster in practice, which matters because
the original did this inside the main loop with ``max_nodes = 20000``.

*Termination* now includes a stall counter.  The original could spin until
timeout while every extension was rejected — indistinguishable, from the
caller's side, from a hard problem.  A stall is reported distinctly so an
operator can tell "environment is over-constrained" from "needs more time".
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .apf import ArtificialPotentialField
from .collision import edge_in_collision
from .config import RRTConfig, SafetyConfig
from .geometry import clamp, unit
from .interfaces import RobotModel

logger = logging.getLogger(__name__)


@dataclass
class PlanResult:
    """Outcome of a planning attempt.

    ``success`` is authoritative; ``path`` is ``None`` unless it is True.
    ``reason`` is a stable machine-readable string suitable for logging and
    alerting: ok, start_in_collision, goal_unreachable, timeout, max_nodes,
    stalled.
    """

    success: bool
    reason: str
    path: Optional[List[np.ndarray]] = None
    nodes: int = 0
    iterations: int = 0
    time_s: float = 0.0
    collision_checks: int = 0
    goal_error_m: float = float("nan")
    meta: dict = field(default_factory=dict)


class _Tree:
    """Growable node store backed by a contiguous array for fast NN queries."""

    def __init__(self, dof: int, capacity: int = 1024) -> None:
        self._q = np.empty((capacity, dof), dtype=np.float64)
        self._parent = np.empty(capacity, dtype=np.int64)
        self._n = 0
        self._dof = dof

    def __len__(self) -> int:
        return self._n

    def add(self, q: np.ndarray, parent: int) -> int:
        if self._n == self._q.shape[0]:
            self._q = np.resize(self._q, (self._q.shape[0] * 2, self._dof))
            self._parent = np.resize(self._parent, self._parent.shape[0] * 2)
        self._q[self._n] = q
        self._parent[self._n] = parent
        self._n += 1
        return self._n - 1

    def nearest(self, q: np.ndarray) -> int:
        diff = self._q[: self._n] - q
        return int(np.argmin(np.einsum("ij,ij->i", diff, diff)))

    def config(self, idx: int) -> np.ndarray:
        return self._q[idx].copy()

    def reconstruct(self, idx: int) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        seen = set()
        while idx != -1:
            if idx in seen:  # defensive: a cycle would hang the caller
                raise RuntimeError("cycle detected in RRT parent chain")
            seen.add(idx)
            out.append(self._q[idx].copy())
            idx = int(self._parent[idx])
        out.reverse()
        return out


class APFGuidedRRT:
    def __init__(
        self,
        robot: RobotModel,
        apf: ArtificialPotentialField,
        config: RRTConfig,
        safety: SafetyConfig,
    ) -> None:
        self.robot = robot
        self.apf = apf
        self.cfg = config
        self.safety = safety

    # ------------------------------------------------------------------ #
    def _sample(self, rng: random.Random) -> np.ndarray:
        lo, hi = self.robot.lower, self.robot.upper
        return np.array(
            [rng.uniform(float(lo[i]), float(hi[i])) for i in range(self.robot.dof)],
            dtype=np.float64,
        )

    def _direction(self, q_near: np.ndarray, q_rand: np.ndarray, x_goal: np.ndarray) -> Optional[np.ndarray]:
        d_rrt = unit(q_rand - q_near)
        d_apf = unit(self.apf.total(q_near, x_goal))

        has_rrt = float(np.linalg.norm(d_rrt)) > 1e-9
        has_apf = float(np.linalg.norm(d_apf)) > 1e-9

        if not has_rrt and not has_apf:
            return None
        if not has_apf:
            return d_rrt
        if not has_rrt:
            return d_apf

        blended = self.cfg.beta_rrt * d_rrt + (1.0 - self.cfg.beta_rrt) * d_apf
        d = unit(blended)
        # The blend can cancel when the two directions oppose; fall back to the
        # sampling direction, which preserves probabilistic completeness.
        return d if float(np.linalg.norm(d)) > 1e-9 else d_rrt

    # ------------------------------------------------------------------ #
    def plan(
        self,
        q_start: np.ndarray,
        x_goal: np.ndarray,
        q_goal: Optional[np.ndarray] = None,
        seed: int = 0,
    ) -> PlanResult:
        """Grow a tree from ``q_start`` until the end effector reaches ``x_goal``.

        ``q_goal`` is an optional IK seed used for goal biasing.  It is only a
        hint: pass ``None`` and the planner still works, just with uniform
        sampling only.
        """
        rng = random.Random(seed)
        t0 = time.perf_counter()
        checks0 = self.robot.collision_check_count()
        x_goal = np.asarray(x_goal, dtype=np.float64).reshape(3)

        def result(success: bool, reason: str, **kw) -> PlanResult:
            return PlanResult(
                success=success,
                reason=reason,
                nodes=len(tree),
                time_s=time.perf_counter() - t0,
                collision_checks=self.robot.collision_check_count() - checks0,
                **kw,
            )

        q_start = clamp(
            np.asarray(q_start, dtype=np.float64).reshape(self.robot.dof),
            self.robot.lower,
            self.robot.upper,
        )
        tree = _Tree(self.robot.dof)

        if self.robot.in_collision(q_start):
            logger.error("start configuration is in collision")
            return result(False, "start_in_collision", iterations=0)

        tree.add(q_start, -1)

        if q_goal is not None:
            q_goal = clamp(
                np.asarray(q_goal, dtype=np.float64).reshape(self.robot.dof),
                self.robot.lower,
                self.robot.upper,
            )

        iterations = 0
        stalled = 0
        best_idx, best_err = 0, float(np.linalg.norm(self.robot.forward_kinematics(q_start) - x_goal))

        while True:
            iterations += 1

            elapsed = time.perf_counter() - t0
            if elapsed >= self.cfg.timeout_s:
                logger.warning("planning timed out after %.2fs (%d nodes)", elapsed, len(tree))
                return result(False, "timeout", iterations=iterations, goal_error_m=best_err)
            if len(tree) >= self.cfg.max_nodes:
                logger.warning("node limit reached (%d)", len(tree))
                return result(False, "max_nodes", iterations=iterations, goal_error_m=best_err)
            if stalled >= self.cfg.stall_limit:
                logger.warning("planner stalled: %d consecutive rejected extensions", stalled)
                return result(False, "stalled", iterations=iterations, goal_error_m=best_err)

            if q_goal is not None and rng.random() < self.cfg.goal_bias:
                q_rand = q_goal.copy()
            else:
                q_rand = self._sample(rng)

            i_near = tree.nearest(q_rand)
            q_near = tree.config(i_near)

            d = self._direction(q_near, q_rand, x_goal)
            if d is None:
                stalled += 1
                continue

            q_new = clamp(
                q_near + self.cfg.step_size * d,
                self.robot.lower,
                self.robot.upper,
            )

            # Clamping against a joint limit can collapse the step to nothing.
            if float(np.linalg.norm(q_new - q_near)) < 1e-9:
                stalled += 1
                continue

            if edge_in_collision(
                self.robot, q_near, q_new, self.safety.edge_resolution, check_endpoints=True
            ):
                stalled += 1
                continue

            stalled = 0
            idx = tree.add(q_new, i_near)

            err = float(np.linalg.norm(self.robot.forward_kinematics(q_new) - x_goal))
            if err < best_err:
                best_err, best_idx = err, idx

            if err <= self.cfg.goal_tol:
                path = tree.reconstruct(idx)
                path = self._append_exact_goal(path, q_goal)
                logger.info(
                    "solved in %.3fs: %d nodes, %d iterations, goal error %.4f m",
                    time.perf_counter() - t0, len(tree), iterations, err,
                )
                return result(True, "ok", path=path, iterations=iterations, goal_error_m=err)

    # ------------------------------------------------------------------ #
    def _append_exact_goal(
        self, path: List[np.ndarray], q_goal: Optional[np.ndarray]
    ) -> List[np.ndarray]:
        """Snap to the exact IK goal when the final hop is collision-free.

        Stopping inside ``goal_tol`` leaves a residual pose error. If the IK
        configuration is reachable from the last node, ending there instead
        removes it; otherwise the tolerance-satisfying path is returned
        unchanged.
        """
        if q_goal is None or len(path) == 0:
            return path
        if float(np.linalg.norm(path[-1] - q_goal)) < 1e-9:
            return path
        if self.robot.in_collision(q_goal):
            return path
        if edge_in_collision(
            self.robot, path[-1], q_goal, self.safety.edge_resolution, check_endpoints=False
        ):
            return path
        return path + [q_goal.copy()]

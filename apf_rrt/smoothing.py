"""Post-processing: shortcutting, arc-length resampling, APF-aware smoothing.

Raw RRT output is jagged because every waypoint is an artefact of where a
random sample happened to land.  Three stages run in sequence:

1. **Shortcut** — repeatedly try to replace a sub-chain with a straight edge.
   Monotonically non-increasing in length by construction, since a
   replacement is only accepted when the direct edge is collision-free.
2. **Resample** — redistribute waypoints uniformly by arc length, so the
   smoothing stencil sees evenly spaced samples.
3. **Smooth** — Laplacian smoothing with a repulsive correction whose gain
   rises as clearance falls, so tight sections are pushed away from obstacles
   rather than being cut short.

Every stage is followed by validation, and the result degrades gracefully:
if smoothing produces anything unsafe the shortcut-only path is returned.
Silently returning an invalid path would be the dangerous failure mode here.
"""

from __future__ import annotations

import logging
import random
from typing import List, Sequence

import numpy as np

from .apf import ArtificialPotentialField
from .collision import edge_in_collision, path_in_collision
from .config import SafetyConfig, SmoothingConfig
from .geometry import clamp, unit
from .interfaces import RobotModel

logger = logging.getLogger(__name__)


class PathOptimiser:
    def __init__(
        self,
        robot: RobotModel,
        apf: ArtificialPotentialField,
        config: SmoothingConfig,
        safety: SafetyConfig,
    ) -> None:
        self.robot = robot
        self.apf = apf
        self.cfg = config
        self.safety = safety

    # ------------------------------------------------------------------ #
    def shortcut(self, path: Sequence[np.ndarray], seed: int = 0) -> List[np.ndarray]:
        if path is None or len(path) < 3:
            return [np.asarray(q, dtype=np.float64).copy() for q in (path or [])]

        rng = random.Random(seed)
        out = [np.asarray(q, dtype=np.float64).copy() for q in path]

        for _ in range(self.cfg.shortcut_iters):
            if len(out) < 3:
                break
            i = rng.randrange(0, len(out) - 2)
            j = rng.randrange(i + 2, len(out))
            if not edge_in_collision(
                self.robot, out[i], out[j], self.safety.edge_resolution, check_endpoints=False
            ):
                out = out[: i + 1] + out[j:]
        return out

    # ------------------------------------------------------------------ #
    @staticmethod
    def resample(path: Sequence[np.ndarray], n: int) -> List[np.ndarray]:
        """Uniform arc-length resampling to exactly ``n`` waypoints."""
        if path is None or len(path) < 2:
            return [np.asarray(q, dtype=np.float64).copy() for q in (path or [])]

        pts = np.stack([np.asarray(q, dtype=np.float64) for q in path], axis=0)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        total = float(s[-1])

        if total < 1e-9:
            return [pts[0].copy(), pts[-1].copy()]

        targets = np.linspace(0.0, total, max(2, int(n)))
        # Per-joint linear interpolation against cumulative arc length.
        out = [
            np.array([np.interp(t, s, pts[:, d]) for d in range(pts.shape[1])], dtype=np.float64)
            for t in targets
        ]
        out[0] = pts[0].copy()
        out[-1] = pts[-1].copy()
        return out

    # ------------------------------------------------------------------ #
    def smooth(self, path: Sequence[np.ndarray]) -> List[np.ndarray]:
        if path is None or len(path) < 3:
            return [np.asarray(q, dtype=np.float64).copy() for q in (path or [])]

        out = [np.asarray(q, dtype=np.float64).copy() for q in path]
        lo, hi = self.robot.lower, self.robot.upper
        start, goal = out[0].copy(), out[-1].copy()

        for _ in range(self.cfg.smooth_iters):
            updated = [start.copy()]

            for i in range(1, len(out) - 1):
                qi = out[i]
                laplacian = out[i - 1] + out[i + 1] - 2.0 * qi
                q_prop = qi + self.cfg.alpha_smooth * laplacian

                # Gain grows as clearance shrinks: near obstacles the
                # repulsive correction should dominate the shortening pull.
                dmin = self.robot.clearance(qi, max_distance=0.4)
                if not np.isfinite(dmin):
                    dmin = 1.0
                gain = float(np.clip(self.cfg.d_safe / max(1e-3, dmin), 0.0, 6.0))

                q_prop = q_prop + (self.cfg.alpha_rep_base * gain) * unit(
                    self.apf.repulsive(q_prop)
                )
                q_prop = clamp(q_prop, lo, hi)

                # Reject per-waypoint rather than per-iteration: one blocked
                # waypoint should not freeze the rest of the path.
                updated.append(qi.copy() if self.robot.in_collision(q_prop) else q_prop)

            updated.append(goal.copy())
            out = updated

        return out

    # ------------------------------------------------------------------ #
    def optimise(self, path: Sequence[np.ndarray], seed: int = 0) -> List[np.ndarray]:
        """Run the full pipeline, falling back on any stage that fails validation."""
        if path is None or len(path) < 2:
            return [np.asarray(q, dtype=np.float64).copy() for q in (path or [])]

        original = [np.asarray(q, dtype=np.float64).copy() for q in path]

        shortcut = self.shortcut(original, seed=seed)
        if path_in_collision(self.robot, shortcut, self.cfg.validate_resolution):
            # Should not happen — indicates planning resolution was too coarse
            # for the geometry, so the input path itself is suspect.
            logger.warning("shortcut path failed fine-resolution validation; returning raw path")
            return original

        resampled = self.resample(shortcut, self.cfg.resample_n)
        smoothed = self.smooth(resampled)

        if path_in_collision(self.robot, smoothed, self.cfg.validate_resolution):
            logger.warning("smoothed path failed validation; falling back to shortcut path")
            return shortcut

        return smoothed

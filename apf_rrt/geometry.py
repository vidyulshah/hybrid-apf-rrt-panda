"""Small numeric helpers shared across the planning stack."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalise ``v``; return zeros if it is numerically null."""
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < eps:
        return np.zeros_like(v)
    return v / n


def clamp(q: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(np.asarray(q, dtype=np.float64), lo), hi)


def path_length(path: Sequence[np.ndarray]) -> float:
    """Total joint-space arc length in radians."""
    if path is None or len(path) < 2:
        return 0.0
    pts = np.asarray(path, dtype=np.float64)
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def path_smoothness(path: Sequence[np.ndarray]) -> float:
    """Sum of squared second differences.

    A scale-dependent but useful relative measure: lower means less
    zig-zagging.  Only meaningful when comparing paths sampled at the same
    number of waypoints, which is why the benchmark resamples before
    reporting it.
    """
    if path is None or len(path) < 3:
        return 0.0
    pts = np.asarray(path, dtype=np.float64)
    second = pts[2:] - 2.0 * pts[1:-1] + pts[:-2]
    return float(np.sum(second ** 2))


def interpolate(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    return q0 * (1.0 - t) + q1 * t


def edge_samples(q0: np.ndarray, q1: np.ndarray, resolution: float) -> int:
    """Number of interior samples needed to check an edge at ``resolution``.

    Scaling with edge length is what prevents tunnelling: a fixed sample count
    silently coarsens as edges grow, so a thin obstacle can sit entirely
    between two consecutive samples.
    """
    delta = float(np.max(np.abs(np.asarray(q1) - np.asarray(q0))))
    if delta <= 0.0:
        return 1
    return max(1, int(np.ceil(delta / max(1e-9, resolution))))

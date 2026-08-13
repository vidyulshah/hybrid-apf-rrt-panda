"""Typed configuration for the planning stack.

Every tunable lives here rather than being hard-coded at a call site, so a
deployment can ship a JSON profile per cell/task without editing source.
All parameters are validated on construction — a bad config should fail at
startup, not halfway through a motion.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Tuple


class ConfigError(ValueError):
    """Raised when a configuration value is outside its valid range."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


@dataclass
class SafetyConfig:
    """Collision-checking margins.

    ``margin`` is the hard limit: configurations closer than this to an
    obstacle are rejected outright.  It should reflect model error plus
    tracking error of the real controller, not zero.  The original
    implementation used 0.0, which permits grazing contact.
    """

    margin: float = 0.02
    self_collision: bool = True
    check_ground: bool = True
    edge_resolution: float = 0.05  # rad; max joint step between checked samples

    def validate(self) -> None:
        _require(self.margin >= 0.0, "safety.margin must be >= 0")
        _require(self.edge_resolution > 0.0, "safety.edge_resolution must be > 0")


@dataclass
class APFConfig:
    k_att: float = 1.0
    k_rep: float = 0.9
    d0: float = 0.16          # repulsive field cutoff (m)
    f_max: float = 20.0       # global clamp on joint-space force
    f_contact_max: float = 5.0  # per-contact clamp, prevents one witness dominating

    def validate(self) -> None:
        _require(self.d0 > 0.0, "apf.d0 must be > 0")
        _require(self.f_max > 0.0, "apf.f_max must be > 0")
        _require(self.f_contact_max > 0.0, "apf.f_contact_max must be > 0")


@dataclass
class RRTConfig:
    step_size: float = 0.12
    goal_bias: float = 0.18
    beta_rrt: float = 0.70    # 1.0 = pure RRT, 0.0 = pure APF descent
    max_nodes: int = 20000
    timeout_s: float = 12.0
    goal_tol: float = 0.03    # task-space tolerance (m)
    stall_limit: int = 2000   # consecutive failed extensions before giving up

    def validate(self) -> None:
        _require(self.step_size > 0.0, "rrt.step_size must be > 0")
        _require(0.0 <= self.goal_bias <= 1.0, "rrt.goal_bias must be in [0, 1]")
        _require(0.0 <= self.beta_rrt <= 1.0, "rrt.beta_rrt must be in [0, 1]")
        _require(self.max_nodes > 1, "rrt.max_nodes must be > 1")
        _require(self.timeout_s > 0.0, "rrt.timeout_s must be > 0")
        _require(self.goal_tol > 0.0, "rrt.goal_tol must be > 0")


@dataclass
class SmoothingConfig:
    shortcut_iters: int = 250
    resample_n: int = 70
    smooth_iters: int = 140
    alpha_smooth: float = 0.18
    alpha_rep_base: float = 0.03
    d_safe: float = 0.03
    validate_resolution: float = 0.02  # finer than planning; final safety gate

    def validate(self) -> None:
        _require(self.shortcut_iters >= 0, "smoothing.shortcut_iters must be >= 0")
        _require(self.resample_n >= 2, "smoothing.resample_n must be >= 2")
        _require(0.0 < self.alpha_smooth < 1.0, "smoothing.alpha_smooth must be in (0, 1)")
        _require(self.validate_resolution > 0.0, "smoothing.validate_resolution must be > 0")


@dataclass
class TrajectoryConfig:
    """Limits for time parameterisation.

    Defaults are a deliberately conservative fraction of the Franka Panda
    datasheet maxima.  Verify against your controller before running on
    hardware — these are simulation defaults, not a safety certification.
    """

    velocity_scale: float = 0.25
    acceleration_scale: float = 0.25
    control_rate_hz: float = 100.0
    jerk_limited_blend: bool = True

    def validate(self) -> None:
        _require(0.0 < self.velocity_scale <= 1.0, "trajectory.velocity_scale must be in (0, 1]")
        _require(0.0 < self.acceleration_scale <= 1.0, "trajectory.acceleration_scale must be in (0, 1]")
        _require(self.control_rate_hz > 0.0, "trajectory.control_rate_hz must be > 0")


@dataclass
class SceneConfig:
    n_obstacles: int = 10
    radius_range: Tuple[float, float] = (0.03, 0.06)
    narrow_gap: float = 0.14
    z_min: float = 0.35
    z_max: float = 0.75
    goal_offset: Tuple[float, float, float] = (0.25, 0.25, 0.0)
    max_placement_attempts: int = 500

    def validate(self) -> None:
        _require(self.n_obstacles >= 0, "scene.n_obstacles must be >= 0")
        _require(self.radius_range[0] > 0.0, "scene.radius_range lower bound must be > 0")
        _require(
            self.radius_range[1] >= self.radius_range[0],
            "scene.radius_range must be ordered (lo, hi)",
        )
        _require(self.z_max > self.z_min, "scene.z_max must exceed scene.z_min")
        _require(
            self.max_placement_attempts > 0,
            "scene.max_placement_attempts must be > 0",
        )


@dataclass
class PlannerConfig:
    """Top-level config aggregating every subsystem."""

    seed: int = 123
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    apf: APFConfig = field(default_factory=APFConfig)
    rrt: RRTConfig = field(default_factory=RRTConfig)
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    scene: SceneConfig = field(default_factory=SceneConfig)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if is_dataclass(value) and hasattr(value, "validate"):
                value.validate()

    # ---------------------------------------------------------------- io ----
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PlannerConfig":
        sub = {
            "safety": SafetyConfig,
            "apf": APFConfig,
            "rrt": RRTConfig,
            "smoothing": SmoothingConfig,
            "trajectory": TrajectoryConfig,
            "scene": SceneConfig,
        }
        kwargs: Dict[str, Any] = {}
        for key, value in data.items():
            if key in sub:
                known = {f.name for f in fields(sub[key])}
                unknown = set(value) - known
                if unknown:
                    raise ConfigError(f"unknown keys in '{key}': {sorted(unknown)}")
                payload = dict(value)
                # JSON has no tuples; restore them so type hints stay honest.
                for name in ("radius_range", "goal_offset"):
                    if name in payload and isinstance(payload[name], list):
                        payload[name] = tuple(payload[name])
                kwargs[key] = sub[key](**payload)
            elif key in {f.name for f in fields(cls)}:
                kwargs[key] = value
            else:
                raise ConfigError(f"unknown top-level config key: '{key}'")
        return cls(**kwargs)

    @classmethod
    def load(cls, path: str | Path) -> "PlannerConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

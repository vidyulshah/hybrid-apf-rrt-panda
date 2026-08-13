"""Hybrid APF-guided RRT motion planning for redundant manipulators.

The planning core (:mod:`apf_rrt.planner`, :mod:`apf_rrt.smoothing`,
:mod:`apf_rrt.trajectory`) depends only on :class:`apf_rrt.interfaces.RobotModel`
and numpy.  The PyBullet backend is imported lazily so the core can be used --
and tested -- in environments without a simulator.
"""

from .apf import ArtificialPotentialField
from .collision import edge_in_collision, path_clearance, path_in_collision
from .config import (
    APFConfig,
    ConfigError,
    PlannerConfig,
    RRTConfig,
    SafetyConfig,
    SceneConfig,
    SmoothingConfig,
    TrajectoryConfig,
)
from .geometry import clamp, path_length, path_smoothness, unit
from .interfaces import Contact, RobotModel
from .metrics import RunMetrics, summarise
from .pipeline import PipelineResult, run_pipeline
from .planner import APFGuidedRRT, PlanResult
from .smoothing import PathOptimiser
from .trajectory import Trajectory, parameterise

__version__ = "2.0.0"

__all__ = [
    "APFConfig",
    "APFGuidedRRT",
    "ArtificialPotentialField",
    "Contact",
    "ConfigError",
    "PathOptimiser",
    "PipelineResult",
    "PlanResult",
    "PlannerConfig",
    "RRTConfig",
    "RobotModel",
    "RunMetrics",
    "SafetyConfig",
    "SceneConfig",
    "SmoothingConfig",
    "Trajectory",
    "TrajectoryConfig",
    "clamp",
    "edge_in_collision",
    "parameterise",
    "path_clearance",
    "path_in_collision",
    "path_length",
    "path_smoothness",
    "run_pipeline",
    "summarise",
    "unit",
    "__version__",
]

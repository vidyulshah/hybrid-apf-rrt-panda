"""Unit tests for the simulator-independent planning core."""

from __future__ import annotations

import numpy as np
import pytest

from apf_rrt.apf import ArtificialPotentialField
from apf_rrt.collision import edge_in_collision, path_in_collision
from apf_rrt.config import (
    APFConfig,
    ConfigError,
    PlannerConfig,
    RRTConfig,
    SafetyConfig,
    SmoothingConfig,
    TrajectoryConfig,
)
from apf_rrt.geometry import edge_samples, path_length, unit
from apf_rrt.planner import APFGuidedRRT
from apf_rrt.smoothing import PathOptimiser
from apf_rrt.trajectory import parameterise

from mock_robot import PlanarChainRobot, Sphere


# --------------------------------------------------------------------------- #
# geometry
# --------------------------------------------------------------------------- #
def test_unit_handles_zero_vector():
    assert np.allclose(unit(np.zeros(3)), np.zeros(3))
    assert np.isclose(np.linalg.norm(unit(np.array([3.0, 4.0, 0.0]))), 1.0)


def test_edge_samples_scales_with_length():
    """Sample count must grow with edge length or long edges tunnel."""
    short = edge_samples(np.zeros(6), np.full(6, 0.05), resolution=0.05)
    long = edge_samples(np.zeros(6), np.full(6, 1.00), resolution=0.05)
    assert long > short
    assert long >= 20


def test_path_length_matches_manual_sum():
    path = [np.zeros(2), np.array([3.0, 4.0]), np.array([3.0, 0.0])]
    assert np.isclose(path_length(path), 9.0)


# --------------------------------------------------------------------------- #
# collision
# --------------------------------------------------------------------------- #
def test_edge_collision_detects_obstacle_in_the_middle():
    """A fixed-step checker with few samples is exactly what this catches."""
    robot = PlanarChainRobot(n_links=2, link_length=0.5)
    q0 = np.array([0.0, 0.0])
    q1 = np.array([np.pi, 0.0])

    # Place a small sphere where the arm passes at the midpoint of the sweep.
    mid = robot.forward_kinematics(np.array([np.pi / 2, 0.0]))
    robot.obstacles = [Sphere(center=mid, radius=0.05)]

    assert edge_in_collision(robot, q0, q1, resolution=0.02)


def test_edge_collision_free_in_empty_space():
    robot = PlanarChainRobot(n_links=6)
    assert not edge_in_collision(robot, np.zeros(6), np.full(6, 0.3), resolution=0.05)


def test_path_in_collision_flags_bad_waypoint():
    robot = PlanarChainRobot(n_links=2, link_length=0.5)
    q_bad = np.array([0.5, 0.5])
    robot.obstacles = [Sphere(center=robot.forward_kinematics(q_bad), radius=0.05)]
    assert path_in_collision(robot, [np.zeros(2), q_bad], resolution=0.02)


# --------------------------------------------------------------------------- #
# APF
# --------------------------------------------------------------------------- #
def test_attractive_force_points_toward_goal():
    robot = PlanarChainRobot(n_links=6)
    apf = ArtificialPotentialField(robot, APFConfig())
    q = np.full(6, 0.1)

    x_goal = robot.forward_kinematics(np.full(6, 0.3))
    f = apf.attractive(q, x_goal)

    # Moving a small step along f must reduce task-space error.
    before = np.linalg.norm(robot.forward_kinematics(q) - x_goal)
    after = np.linalg.norm(robot.forward_kinematics(q + 1e-3 * unit(f)) - x_goal)
    assert after < before


def test_repulsive_force_increases_clearance():
    robot = PlanarChainRobot(n_links=3, link_length=0.3)
    q = np.array([0.3, 0.2, 0.1])

    ee = robot.forward_kinematics(q)
    robot.obstacles = [Sphere(center=ee + np.array([0.06, 0.0, 0.0]), radius=0.03)]

    apf = ArtificialPotentialField(robot, APFConfig(k_rep=1.0, d0=0.2))
    f = apf.repulsive(q)
    assert np.linalg.norm(f) > 0.0

    before = robot.clearance(q)
    after = robot.clearance(q + 1e-3 * unit(f))
    assert after > before


def test_repulsive_force_is_order_independent():
    """Regression: the force must not depend on obstacle iteration order.

    The original implementation evaluated distances and Jacobians at
    different configurations, so shuffling the obstacle list changed the
    result.
    """
    robot = PlanarChainRobot(n_links=4, link_length=0.3)
    q = np.array([0.4, 0.3, 0.2, 0.1])
    ee = robot.forward_kinematics(q)
    robot.obstacles = [
        Sphere(center=ee + np.array([0.08, 0.0, 0.0]), radius=0.03),
        Sphere(center=ee + np.array([0.0, 0.09, 0.0]), radius=0.03),
        Sphere(center=ee + np.array([-0.07, 0.05, 0.0]), radius=0.03),
    ]

    apf = ArtificialPotentialField(robot, APFConfig())
    f1 = apf.repulsive(q)

    robot.obstacles = list(reversed(robot.obstacles))
    f2 = apf.repulsive(q)

    assert np.allclose(f1, f2, atol=1e-12)


def test_force_is_clamped():
    robot = PlanarChainRobot(n_links=3, link_length=0.3)
    q = np.array([0.3, 0.2, 0.1])
    ee = robot.forward_kinematics(q)
    # Deep penetration: unclamped FIRAS would return an enormous magnitude.
    robot.obstacles = [Sphere(center=ee, radius=0.05)]

    cfg = APFConfig(f_max=10.0)
    apf = ArtificialPotentialField(robot, cfg)
    assert np.linalg.norm(apf.repulsive(q)) <= cfg.f_max + 1e-9


# --------------------------------------------------------------------------- #
# planner
# --------------------------------------------------------------------------- #
def _make_planner(robot, rrt=None, safety=None):
    apf = ArtificialPotentialField(robot, APFConfig())
    return APFGuidedRRT(
        robot,
        apf,
        rrt or RRTConfig(timeout_s=10.0, goal_tol=0.05, step_size=0.15),
        safety or SafetyConfig(margin=0.01, edge_resolution=0.05),
    )


def test_planner_solves_empty_space():
    robot = PlanarChainRobot(n_links=6, link_length=0.2)
    q_goal = np.full(6, 0.25)
    x_goal = robot.forward_kinematics(q_goal)

    result = _make_planner(robot).plan(np.zeros(6), x_goal, q_goal=q_goal, seed=1)

    assert result.success, result.reason
    assert result.path is not None
    assert np.allclose(result.path[0], np.zeros(6))
    assert np.linalg.norm(robot.forward_kinematics(result.path[-1]) - x_goal) <= 0.05


def test_planner_path_is_collision_free():
    robot = PlanarChainRobot(n_links=4, link_length=0.3, margin=0.01)
    q_goal = np.array([0.8, -0.4, 0.3, 0.2])
    x_goal = robot.forward_kinematics(q_goal)
    robot.obstacles = [Sphere(center=np.array([0.55, 0.25, 0.0]), radius=0.08)]

    result = _make_planner(robot).plan(np.zeros(4), x_goal, q_goal=q_goal, seed=3)

    if result.success:
        assert not path_in_collision(robot, result.path, resolution=0.02)


def test_planner_respects_joint_limits():
    robot = PlanarChainRobot(n_links=6, link_length=0.2)
    robot.lower = np.full(6, -0.5)
    robot.upper = np.full(6, 0.5)

    q_goal = np.full(6, 0.4)
    x_goal = robot.forward_kinematics(q_goal)
    result = _make_planner(robot).plan(np.zeros(6), x_goal, q_goal=q_goal, seed=2)

    if result.path:
        for q in result.path:
            assert np.all(q >= robot.lower - 1e-9)
            assert np.all(q <= robot.upper + 1e-9)


def test_planner_detects_start_in_collision():
    robot = PlanarChainRobot(n_links=3, link_length=0.3)
    q_start = np.zeros(3)
    robot.obstacles = [Sphere(center=robot.forward_kinematics(q_start), radius=0.05)]

    result = _make_planner(robot).plan(q_start, np.array([0.5, 0.5, 0.0]), seed=0)
    assert not result.success
    assert result.reason == "start_in_collision"


def test_planner_reports_timeout_not_crash():
    """An unreachable goal must terminate cleanly with a stable reason code."""
    robot = PlanarChainRobot(n_links=3, link_length=0.1)
    x_goal = np.array([100.0, 100.0, 0.0])  # far outside the workspace

    result = _make_planner(
        robot, rrt=RRTConfig(timeout_s=0.5, goal_tol=0.01, stall_limit=10**9)
    ).plan(np.zeros(3), x_goal, seed=0)

    assert not result.success
    assert result.reason in {"timeout", "max_nodes", "stalled"}
    assert result.path is None
    assert result.collision_checks > 0


def test_planner_is_deterministic_under_seed():
    robot = PlanarChainRobot(n_links=5, link_length=0.2)
    q_goal = np.full(5, 0.3)
    x_goal = robot.forward_kinematics(q_goal)

    a = _make_planner(robot).plan(np.zeros(5), x_goal, q_goal=q_goal, seed=42)
    b = _make_planner(robot).plan(np.zeros(5), x_goal, q_goal=q_goal, seed=42)

    assert a.success == b.success
    if a.success:
        assert len(a.path) == len(b.path)
        assert np.allclose(np.array(a.path), np.array(b.path))


# --------------------------------------------------------------------------- #
# smoothing
# --------------------------------------------------------------------------- #
def _optimiser(robot):
    apf = ArtificialPotentialField(robot, APFConfig())
    return PathOptimiser(
        robot,
        apf,
        SmoothingConfig(shortcut_iters=100, resample_n=30, smooth_iters=20),
        SafetyConfig(margin=0.01, edge_resolution=0.05),
    )


def test_shortcut_never_lengthens_path():
    robot = PlanarChainRobot(n_links=6, link_length=0.2)
    rng = np.random.default_rng(0)
    path = [np.zeros(6)]
    for _ in range(20):
        path.append(path[-1] + rng.normal(0, 0.1, 6))

    out = _optimiser(robot).shortcut(path, seed=0)
    assert path_length(out) <= path_length(path) + 1e-9


def test_resample_preserves_endpoints_and_count():
    path = [np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([1.0, 1.0, 0.0])]
    out = PathOptimiser.resample(path, 25)
    assert len(out) == 25
    assert np.allclose(out[0], path[0])
    assert np.allclose(out[-1], path[-1])


def test_resample_is_uniform_in_arc_length():
    path = [np.zeros(2), np.array([1.0, 0.0]), np.array([3.0, 0.0])]
    out = PathOptimiser.resample(path, 11)
    seg = np.linalg.norm(np.diff(np.array(out), axis=0), axis=1)
    assert np.allclose(seg, seg[0], atol=1e-9)


def test_smoothing_preserves_endpoints():
    robot = PlanarChainRobot(n_links=6, link_length=0.2)
    rng = np.random.default_rng(1)
    path = [np.zeros(6)]
    for _ in range(15):
        path.append(path[-1] + rng.normal(0, 0.08, 6))

    out = _optimiser(robot).smooth(path)
    assert np.allclose(out[0], path[0])
    assert np.allclose(out[-1], path[-1])


def test_smoothing_reduces_jaggedness():
    robot = PlanarChainRobot(n_links=6, link_length=0.2)
    rng = np.random.default_rng(2)
    base = np.linspace(0, 1, 40)[:, None] * np.full(6, 0.5)
    noisy = [b + rng.normal(0, 0.02, 6) for b in base]
    noisy[0] = base[0]
    noisy[-1] = base[-1]

    from apf_rrt.geometry import path_smoothness

    out = _optimiser(robot).smooth(noisy)
    assert path_smoothness(out) < path_smoothness(noisy)


def test_optimise_returns_collision_free_path():
    robot = PlanarChainRobot(n_links=4, link_length=0.3, margin=0.01)
    robot.obstacles = [Sphere(center=np.array([0.6, 0.3, 0.0]), radius=0.07)]

    q_goal = np.array([0.9, -0.3, 0.2, 0.1])
    x_goal = robot.forward_kinematics(q_goal)
    result = _make_planner(robot).plan(np.zeros(4), x_goal, q_goal=q_goal, seed=7)

    if result.success:
        out = _optimiser(robot).optimise(result.path, seed=0)
        assert not path_in_collision(robot, out, resolution=0.02)


# --------------------------------------------------------------------------- #
# trajectory
# --------------------------------------------------------------------------- #
def test_trajectory_respects_velocity_limits():
    path = [np.zeros(6), np.full(6, 0.5), np.full(6, 1.0)]
    v_max = np.full(6, 2.0)
    a_max = np.full(6, 5.0)

    traj = parameterise(path, v_max, a_max, TrajectoryConfig(velocity_scale=0.5))
    assert np.all(traj.max_velocity() <= v_max * 0.5 * 1.05 + 1e-6)


def test_trajectory_respects_acceleration_limits():
    path = [np.zeros(6), np.full(6, 0.4), np.full(6, 0.8), np.full(6, 1.2)]
    v_max = np.full(6, 2.0)
    a_max = np.full(6, 3.0)

    traj = parameterise(
        path, v_max, a_max, TrajectoryConfig(acceleration_scale=1.0, control_rate_hz=200.0)
    )
    # Numerical differentiation of a resampled profile is noisy; allow slack.
    assert np.all(traj.max_acceleration() <= a_max * 1.5)


def test_trajectory_starts_and_ends_at_rest():
    path = [np.zeros(4), np.full(4, 0.3), np.full(4, 0.9)]
    traj = parameterise(path, np.full(4, 1.0), np.full(4, 2.0), TrajectoryConfig())
    assert np.allclose(traj.velocities[0], 0.0)
    assert np.allclose(traj.velocities[-1], 0.0)


def test_trajectory_endpoints_match_path():
    path = [np.zeros(4), np.full(4, 0.3), np.full(4, 0.9)]
    traj = parameterise(path, np.full(4, 1.0), np.full(4, 2.0), TrajectoryConfig())
    assert np.allclose(traj.positions[0], path[0], atol=1e-6)
    assert np.allclose(traj.positions[-1], path[-1], atol=1e-6)


def test_trajectory_duration_grows_when_slowed():
    path = [np.zeros(4), np.full(4, 1.0)]
    fast = parameterise(path, np.full(4, 1.0), np.full(4, 2.0), TrajectoryConfig(velocity_scale=1.0))
    slow = parameterise(path, np.full(4, 1.0), np.full(4, 2.0), TrajectoryConfig(velocity_scale=0.25))
    assert slow.duration > fast.duration


def test_trajectory_handles_duplicate_waypoints():
    path = [np.zeros(3), np.zeros(3), np.full(3, 0.5), np.full(3, 0.5)]
    traj = parameterise(path, np.full(3, 1.0), np.full(3, 2.0), TrajectoryConfig())
    assert traj.duration > 0.0
    assert np.all(np.diff(traj.times) >= 0)


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
def test_config_rejects_bad_values():
    with pytest.raises(ConfigError):
        SafetyConfig(margin=-0.1).validate()
    with pytest.raises(ConfigError):
        RRTConfig(goal_bias=1.5).validate()
    with pytest.raises(ConfigError):
        RRTConfig(beta_rrt=-0.1).validate()
    with pytest.raises(ConfigError):
        TrajectoryConfig(velocity_scale=0.0).validate()


def test_config_roundtrip(tmp_path):
    cfg = PlannerConfig(seed=7)
    cfg.rrt.step_size = 0.2
    cfg.scene.n_obstacles = 15

    path = tmp_path / "cfg.json"
    cfg.save(path)
    loaded = PlannerConfig.load(path)

    assert loaded.seed == 7
    assert loaded.rrt.step_size == 0.2
    assert loaded.scene.n_obstacles == 15
    assert isinstance(loaded.scene.radius_range, tuple)


def test_config_rejects_unknown_keys():
    with pytest.raises(ConfigError):
        PlannerConfig.from_dict({"rrt": {"nonexistent_param": 1.0}})

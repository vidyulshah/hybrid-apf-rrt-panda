"""Command-line entry point.

Two modes:

``demo``
    One run with the GUI, drawing the raw and optimised paths and executing
    the resulting trajectory.

``benchmark``
    Repeated headless runs over a seed range, writing per-run CSV and an
    aggregate JSON summary.  This is what makes a parameter change arguable
    rather than anecdotal: a single seed tells you almost nothing about a
    randomised planner.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List

from .config import ConfigError, PlannerConfig
from .metrics import RunMetrics, summarise, write_csv, write_json
from .pipeline import run_pipeline

logger = logging.getLogger("apf_rrt")


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s  %(levelname)-7s  %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _load_config(path: str | None) -> PlannerConfig:
    if path is None:
        return PlannerConfig()
    try:
        return PlannerConfig.load(path)
    except (ConfigError, OSError, ValueError) as exc:
        logger.error("failed to load config %s: %s", path, exc)
        raise SystemExit(2)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="apf-rrt",
        description="Hybrid APF-guided RRT motion planning for the Franka Panda.",
    )
    parser.add_argument("--config", help="path to a JSON config file")
    parser.add_argument("--log-level", default="info",
                        choices=["debug", "info", "warning", "error"])
    parser.add_argument("--dump-config", metavar="PATH",
                        help="write the effective config to PATH and exit")

    sub = parser.add_subparsers(dest="command", required=False)

    demo = sub.add_parser("demo", help="single interactive run")
    demo.add_argument("--seed", type=int, default=None)
    demo.add_argument("--headless", action="store_true", help="disable the GUI")
    demo.add_argument("--no-execute", action="store_true",
                      help="plan and draw but do not run the trajectory")
    demo.add_argument("--realtime-factor", type=float, default=4.0,
                      help="playback speed; >1 is faster than real time")
    demo.add_argument("--out", help="write run metrics to this JSON path")

    bench = sub.add_parser("benchmark", help="repeated headless runs")
    bench.add_argument("--runs", type=int, default=20)
    bench.add_argument("--start-seed", type=int, default=0)
    bench.add_argument("--out-dir", default="results")

    return parser


def _demo(args, config: PlannerConfig) -> int:
    from .pybullet_robot import PandaRobot
    from .scenario import build_cluttered_canopy
    from .visualisation import draw_marker, draw_path, execute_trajectory, idle, set_camera

    seed = config.seed if args.seed is None else args.seed
    gui = not args.headless

    with PandaRobot(safety=config.safety, gui=gui) as robot:
        if gui:
            set_camera(robot)

        scenario = build_cluttered_canopy(robot, config.scene, seed=seed)
        result = run_pipeline(
            robot, config, scenario.q_start, scenario.x_goal,
            q_goal=scenario.q_goal, seed=seed, n_obstacles=scenario.n_placed,
        )

        if not result.success:
            logger.error("planning failed: %s", result.reason)
            if gui:
                draw_marker(robot, scenario.x_goal, rgb=(1.0, 0.0, 0.0))
                idle(robot)
            return 1

        m = result.metrics
        print()
        print(f"  status                : {result.reason}")
        print(f"  obstacles             : {m.n_obstacles}")
        print(f"  plan time             : {m.plan_time_s:.3f} s")
        print(f"  optimise time         : {m.optimise_time_s:.3f} s")
        print(f"  nodes / checks        : {m.nodes} / {m.collision_checks}")
        print(f"  length raw -> opt     : {m.raw_length:.3f} -> {m.optimised_length:.3f} rad "
              f"({m.length_reduction_pct:+.1f}%)")
        print(f"  smoothness raw -> opt : {m.raw_smoothness:.4f} -> {m.optimised_smoothness:.4f}")
        print(f"  clearance min / mean  : {m.min_clearance_m:.3f} / {m.mean_clearance_m:.3f} m")
        print(f"  goal error            : {m.goal_error_m:.4f} m")
        print(f"  trajectory duration   : {m.trajectory_duration_s:.2f} s")
        print()

        if args.out:
            write_json(args.out, m.to_dict())
            logger.info("metrics written to %s", args.out)

        if gui:
            draw_marker(robot, scenario.x_goal)
            draw_path(robot, result.raw_path, rgb=(1.0, 0.8, 0.0), width=2.0)
            draw_path(robot, result.optimised_path, rgb=(0.0, 0.8, 1.0), width=3.0)
            if not args.no_execute:
                execute_trajectory(robot, result.trajectory,
                                   realtime_factor=args.realtime_factor)
            idle(robot)

    return 0


def _benchmark(args, config: PlannerConfig) -> int:
    from .pybullet_robot import PandaRobot
    from .scenario import build_cluttered_canopy

    runs: List[RunMetrics] = []

    for i in range(args.runs):
        seed = args.start_seed + i
        try:
            with PandaRobot(safety=config.safety, gui=False) as robot:
                scenario = build_cluttered_canopy(robot, config.scene, seed=seed)
                result = run_pipeline(
                    robot, config, scenario.q_start, scenario.x_goal,
                    q_goal=scenario.q_goal, seed=seed, n_obstacles=scenario.n_placed,
                )
                metrics = result.metrics or RunMetrics(
                    seed=seed, success=False, reason=result.reason
                )
        except Exception as exc:  # one bad seed must not lose the whole batch
            logger.exception("run %d (seed %d) raised: %s", i, seed, exc)
            metrics = RunMetrics(seed=seed, success=False, reason="exception")

        runs.append(metrics)
        logger.info("run %d/%d (seed %d): %s", i + 1, args.runs, seed, metrics.reason)

    out_dir = Path(args.out_dir)
    write_csv(out_dir / "runs.csv", runs)

    summary = summarise(runs)
    summary["config"] = config.to_dict()
    write_json(out_dir / "summary.json", summary)

    print()
    print(f"  runs          : {summary['n_runs']}")
    print(f"  success rate  : {summary['success_rate']:.1%}")
    if summary["failure_reasons"]:
        print(f"  failures      : {summary['failure_reasons']}")
    if summary["n_success"]:
        print(f"  plan time     : {summary['plan_time_s']['mean']:.3f} "
              f"± {summary['plan_time_s']['std']:.3f} s")
        print(f"  length reduc. : {summary['length_reduction_pct']['mean']:.1f}%")
        print(f"  min clearance : {summary['min_clearance_m']['mean']:.3f} m")
    print(f"\n  results written to {out_dir.resolve()}")
    return 0


def main(argv: List[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.log_level)

    config = _load_config(args.config)

    if args.dump_config:
        config.save(args.dump_config)
        print(f"wrote {args.dump_config}")
        return 0

    command = args.command or "demo"
    if command == "demo":
        if not hasattr(args, "seed"):  # bare invocation with no subcommand
            args = parser.parse_args(["demo"])
        return _demo(args, config)
    if command == "benchmark":
        return _benchmark(args, config)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())

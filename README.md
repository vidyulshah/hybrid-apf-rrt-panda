# Hybrid APF-Guided RRT Planning (Franka Panda, PyBullet)

Sampling-based motion planning for a manipulator in a cluttered 3D workspace,
combining goal-biased RRT with artificial-potential-field guidance, followed
by optimisation-based post-processing and time parameterisation.

Version 2.0 restructures the original single-file prototype into a tested
package. See [What changed](#what-changed) for the list of fixes.

---

## 1. Architecture

The planning core depends only on numpy and an abstract robot interface. The
simulator sits behind that interface as one implementation among possible
others.

```
                    ┌──────────────────────────┐
                    │  interfaces.RobotModel   │   FK, Jacobian, collision,
                    └────────────┬─────────────┘   contacts, clearance
                                 │
            ┌────────────────────┼────────────────────┐
            │                    │                    │
   ┌────────▼────────┐  ┌────────▼────────┐  ┌────────▼────────┐
   │ pybullet_robot  │  │ tests/mock_robot│  │  (your backend) │
   │ PandaRobot      │  │ PlanarChain     │  │  FCL / MoveIt   │
   └─────────────────┘  └─────────────────┘  └─────────────────┘

   consumers, simulator-free:
   apf → planner → smoothing → trajectory → pipeline → metrics
```

Why it matters in practice: the algorithmic modules are unit-tested against
an analytic robot with no URDF, no GPU and no simulator, so CI catches
planning regressions in seconds. Retargeting to a different collision backend
means implementing one interface, not editing the planner.

| Module | Responsibility |
|---|---|
| `interfaces.py` | `RobotModel` protocol, `Contact` record |
| `config.py` | Typed, validated, serialisable configuration |
| `geometry.py` | Vector helpers, path metrics, sampling density |
| `collision.py` | Adaptive-resolution edge and path validation |
| `apf.py` | Attractive/repulsive fields in joint space |
| `planner.py` | APF-guided RRT |
| `smoothing.py` | Shortcut, resample, APF-aware smoothing |
| `trajectory.py` | Forward–backward time parameterisation |
| `pipeline.py` | Stage sequencing + metrics |
| `metrics.py` | Aggregation, CSV/JSON reporting |
| `pybullet_robot.py` | PyBullet backend for the Panda |
| `scenario.py` | Cluttered-canopy environment builder |
| `visualisation.py` | Debug overlays, controller-based execution |
| `cli.py` | `demo` and `benchmark` entry points |

---

## 2. Installation

Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -U pip
pip install -e ".[dev]"
```

Or without packaging:

```bash
pip install -r requirements.txt
```

---

## 3. Usage

```bash
# Interactive run: plan, draw both paths, execute the trajectory
python -m apf_rrt.cli demo

# Headless, specific seed, metrics to file
python -m apf_rrt.cli demo --headless --seed 7 --out results/run7.json

# Statistical evaluation over 50 environments
python -m apf_rrt.cli benchmark --runs 50 --out-dir results/

# Config handling
python -m apf_rrt.cli --dump-config my.json
python -m apf_rrt.cli --config my.json demo
```

Installed as a package, `apf-rrt demo` works too.

Run the tests:

```bash
pytest                    # 31 tests, no simulator required
```

### Library use

```python
from apf_rrt import PlannerConfig, run_pipeline
from apf_rrt.pybullet_robot import PandaRobot
from apf_rrt.scenario import build_cluttered_canopy

config = PlannerConfig()
with PandaRobot(safety=config.safety, gui=False) as robot:
    scenario = build_cluttered_canopy(robot, config.scene, seed=0)
    result = run_pipeline(
        robot, config, scenario.q_start, scenario.x_goal, q_goal=scenario.q_goal
    )
    if result.success:
        traj = result.trajectory      # times, positions, velocities
```

---

## 4. What changed

### Correctness

**Repulsive force was order-dependent.** `repulsive_force(q)` never applied
`q` before querying distances, and the Jacobian helper it called internally
*did* write joint state. The first obstacle in the list was therefore
measured at the previous configuration and the rest at `q`, so shuffling the
obstacle list changed the computed force. Contacts are now gathered through
`RobotModel.contacts`, which applies the configuration exactly once.
Regression test: `test_repulsive_force_is_order_independent`.

**Jacobians were evaluated at link origins, not contact points.** The
repulsive gradient used `localPosition=[0,0,0]`, which misdirects the force
whenever the witness point is far from the link origin — i.e. most of the
time on a long link. Now transformed into the link inertial frame at the
actual witness point.

**Self-collision and ground collision were never checked.** Only
robot-versus-obstacle pairs were tested, so a plan could fold the arm through
itself or sweep through the floor and be reported valid.

**Safety margin was zero.** `getClosestPoints(..., 0.0)` only reports actual
interpenetration, so grazing contact counted as collision-free with no
allowance for model or tracking error. Default margin is now 20 mm.

**Edge checking used a fixed sample count.** Long edges were checked as
coarsely as short ones, so a thin obstacle could sit entirely between two
consecutive samples. Sampling now scales with edge length, and visits
midpoints first so colliding edges are rejected sooner.

**IK results were used unverified.** PyBullet solves over all seven joints;
joint 7 was then forced back to a fixed value, generally invalidating the
solution. The result is now re-checked by forward kinematics and discarded if
it misses or collides, rather than silently biasing sampling toward an
unreachable configuration.

**Obstacle placement could hang.** `while placed < n_obs` had no bound and
looped forever when the geometry made placement impossible. All loops are now
bounded and report shortfalls.

**Global PyBullet calls.** No call passed `physicsClientId`, so two instances
in one process corrupt each other — which rules out parallel benchmarking and
concurrent request handling.

### Capability

**Time parameterisation.** `estimate_time` multiplied joint deltas by a
scalar speed, implying instant acceleration and discontinuous velocity at
every waypoint. Replaced with a forward–backward sweep over a scalar path
parameter that respects both velocity and acceleration limits, resampled to a
fixed control rate and emitting positions *and* velocities.

**Execution through the controller.** Playback teleported joint states via
`resetJointState`, bypassing dynamics entirely — an infeasible trajectory
rendered identically to a feasible one. Execution now drives
`POSITION_CONTROL` and reports tracking error.

**Validation before return.** The optimised path is re-validated at finer
resolution than planning, and the pipeline refuses to return a path that
fails. Each post-processing stage falls back to the last known-good result.

**Configuration, logging, CLI, metrics.** All tunables moved into validated
dataclasses with JSON round-trip; `print` replaced with `logging`; `demo` and
`benchmark` subcommands added; per-run CSV plus aggregate JSON including
clearance and smoothness, since a shorter path that hugs obstacles is usually
worse.

**Tests.** 31 unit tests covering geometry, collision, field behaviour,
planner termination and determinism, smoothing invariants, trajectory limits
and config validation.

### Performance

- `performCollisionDetection` no longer runs inside the joint-state setter,
  so pure FK and Jacobian queries stop paying collision cost.
- Nearest-neighbour search is a vectorised scan over a contiguous array
  instead of a Python loop over node objects.
- Per-contact force clamping prevents one deeply-penetrating witness from
  saturating the global clamp and erasing every other term.

---

## 5. Algorithm

Extension direction blends the sampling and field directions:

```
d = normalise( β · d_rrt + (1 − β) · d_apf )
```

`β = 1` is a plain goal-biased RRT; `β = 0` is gradient descent, which is
exactly the local-minimum trap the sampling term exists to escape. The blend
keeps probabilistic completeness while letting the field do the fine work of
threading gaps. If the two directions cancel, the planner falls back to the
sampling direction rather than stalling.

Repulsion uses the FIRAS form `k·(1/d − 1/d₀)·1/d²`, clamped per contact and
globally.

Key parameters (`config.default.json`):

| Parameter | Default | Effect |
|---|---|---|
| `rrt.beta_rrt` | 0.70 | Lower = more field guidance, more local-minimum risk |
| `rrt.step_size` | 0.12 | Larger = faster growth, coarser obstacle negotiation |
| `rrt.goal_bias` | 0.18 | Too high degenerates toward greedy descent |
| `apf.d0` | 0.16 | Repulsive cutoff; below the narrowest gap or it closes it |
| `safety.margin` | 0.02 | Should exceed model + tracking error |
| `safety.edge_resolution` | 0.05 | Below the thinnest obstacle dimension |

---

## 6. Deployment notes

What this codebase provides: a tested, configurable, observable planner with
validated output and hardware-shaped trajectories.

What it does **not** provide, and what a real cell additionally requires:

- **Safety certification.** Nothing here is a substitute for a risk
  assessment, a certified safety controller, or ISO 10218 / ISO/TS 15066
  compliance. The margins are defaults, not verified stopping distances.
- **Perception.** Obstacles are ground truth. A real cell needs a sensed
  collision environment (octomap, depth-camera pipeline) and the planner must
  handle stale or noisy geometry.
- **Real-time guarantees.** Planning time is unbounded in the worst case;
  only a timeout bounds it. Anything with a hard cycle time needs a
  precomputed roadmap or a bounded-time fallback.
- **Hardware interface.** `Trajectory` matches the shape of a ROS 2
  `JointTrajectory` but no driver is included. Verify limits against your
  controller's own limits before commanding motion.
- **Sim-to-real gap.** URDF collision geometry is approximate. Real
  deployment should re-derive `safety.margin` from measured tracking error.

Recommended next steps, roughly in value order: bidirectional (RRT-Connect)
search for large speedups on constrained pro
blems; a KD-tree or spatial hash
once trees routinely exceed ~50k nodes; capsule swept-volume checking instead
of discrete interpolation for full resolution completeness; and orientation
constraints in the attractive term, which is currently position-only.
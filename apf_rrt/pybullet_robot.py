"""PyBullet implementation of :class:`RobotModel` for the Franka Panda.

Differences from the original single-file implementation, all of which are
correctness or safety issues rather than style:

**Client isolation.**  Every PyBullet call passes ``physicsClientId``.  The
module-level API silently targets "the most recent connection", so two
instances in one process (parallel benchmarking, a planning service handling
concurrent requests) corrupt each other's state.

**Non-zero safety margin.**  A configuration is rejected when any distance
falls below ``safety.margin``.  With the original threshold of 0.0, only
actual interpenetration counted as collision, so a "valid" plan could graze
an obstacle — with no allowance for model error or controller tracking error.

**Self-collision and ground.**  Previously only robot-versus-obstacle pairs
were tested, so a plan could fold the arm through itself or sweep through the
floor and still be reported collision-free.

**Witness-point Jacobians.**  The repulsive gradient is evaluated at the
actual closest point on the link, transformed into the link's inertial frame,
rather than at the link origin.  Using the origin misdirects the force
whenever the contact is far from it, which is most of the time on long links.

**Separated kinematic and collision queries.**  ``performCollisionDetection``
no longer runs on every forward-kinematics call.  It was previously invoked
inside the setter used by every FK and Jacobian query, making pure kinematics
pay full collision cost.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import SafetyConfig
from .geometry import clamp, unit
from .interfaces import Contact

logger = logging.getLogger(__name__)

try:
    import pybullet as pb
    import pybullet_data
except ImportError as exc:  # pragma: no cover - exercised only without pybullet
    raise ImportError(
        "pybullet is required for the simulation backend. Install it with "
        "`pip install pybullet`. The planning core in apf_rrt.planner / "
        ".smoothing / .trajectory does not need it."
    ) from exc


# Franka Panda datasheet limits for joints 1-7 (rad/s, rad/s^2).
PANDA_VELOCITY_LIMITS = np.array([2.175, 2.175, 2.175, 2.175, 2.610, 2.610, 2.610])
PANDA_ACCELERATION_LIMITS = np.array([15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0])


@dataclass
class Obstacle:
    body_id: int
    position: np.ndarray
    radius: float


class PandaRobot:
    """Franka Panda planning model over a configurable subset of joints."""

    def __init__(
        self,
        safety: SafetyConfig,
        gui: bool = False,
        planning_dof: int = 6,
        fixed_joint_values: Optional[Dict[int, float]] = None,
    ) -> None:
        self.safety = safety
        self.gui = gui
        self._checks = 0

        self.client = pb.connect(pb.GUI if gui else pb.DIRECT)
        if self.client < 0:
            raise RuntimeError("failed to connect to PyBullet")

        pb.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)
        pb.setGravity(0, 0, -9.81, physicsClientId=self.client)

        self.plane_id = pb.loadURDF("plane.urdf", physicsClientId=self.client)
        self.robot_id = pb.loadURDF(
            "franka_panda/panda.urdf", [0, 0, 0], useFixedBase=True, physicsClientId=self.client
        )

        self._parse_joints()

        if not 1 <= planning_dof <= len(self.arm_joints):
            raise ValueError(
                f"planning_dof must be in [1, {len(self.arm_joints)}], got {planning_dof}"
            )
        self.dof = planning_dof
        self.plan_joints = self.arm_joints[:planning_dof]
        self.frozen_joints = self.arm_joints[planning_dof:]

        neutral = self.neutral_configuration()
        self.frozen_values = {
            jid: float(neutral[self.arm_joints.index(jid)]) for jid in self.frozen_joints
        }
        if fixed_joint_values:
            self.frozen_values.update(fixed_joint_values)

        self._plan_columns = [self._dof_index[j] for j in self.plan_joints]
        self.lower, self.upper = self._joint_limits(self.plan_joints)
        self.velocity_limits = PANDA_VELOCITY_LIMITS[:planning_dof].copy()
        self.acceleration_limits = PANDA_ACCELERATION_LIMITS[:planning_dof].copy()

        self.obstacles: List[Obstacle] = []
        self._self_pairs = self._build_self_collision_pairs()

        logger.info(
            "Panda model ready: %d planning DOF, %d self-collision pairs, margin %.3f m",
            self.dof, len(self._self_pairs), self.safety.margin,
        )

    # -------------------------------------------------------------- lifecycle
    def __enter__(self) -> "PandaRobot":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        """Disconnect. Safe to call twice; a leaked client blocks the port."""
        try:
            if pb.isConnected(physicsClientId=self.client):
                pb.disconnect(physicsClientId=self.client)
        except Exception:  # pragma: no cover
            pass

    # ------------------------------------------------------------------ setup
    def _parse_joints(self) -> None:
        n = pb.getNumJoints(self.robot_id, physicsClientId=self.client)
        arm, fingers, movable = [], [], []
        ee = None

        for j in range(n):
            info = pb.getJointInfo(self.robot_id, j, physicsClientId=self.client)
            name = info[1].decode()
            jtype = info[2]
            link = info[12].decode()

            if jtype in (pb.JOINT_REVOLUTE, pb.JOINT_PRISMATIC):
                movable.append(j)
            if jtype == pb.JOINT_REVOLUTE and name.startswith("panda_joint"):
                arm.append(j)
            if "finger_joint" in name:
                fingers.append(j)
            if link == "panda_hand":
                ee = j

        if not arm:
            raise RuntimeError("no panda_joint* revolute joints found in URDF")

        self.arm_joints = arm[:7]
        self.finger_joints = fingers
        self.movable_joints = movable
        self._dof_index = {jid: i for i, jid in enumerate(movable)}
        self.ee_link = ee if ee is not None else self.arm_joints[-1]
        self.num_links = n

    def _joint_limits(self, joints: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        lo, hi = [], []
        for jid in joints:
            info = pb.getJointInfo(self.robot_id, jid, physicsClientId=self.client)
            a, b = float(info[8]), float(info[9])
            if b <= a:  # URDF marks continuous joints this way
                a, b = -math.pi, math.pi
            lo.append(a)
            hi.append(b)
        return np.array(lo), np.array(hi)

    @staticmethod
    def neutral_configuration() -> np.ndarray:
        """Panda's conventional ready pose (7 joints)."""
        return np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])

    def _build_self_collision_pairs(self) -> List[Tuple[int, int]]:
        """Link pairs worth testing for self-collision.

        Adjacent links always touch, and some non-adjacent ones touch in every
        reachable configuration.  Testing those wastes time and would report
        permanent collision, so they are filtered out by probing the neutral
        pose — the standard "allowed collision matrix" construction.
        """
        if not self.safety.self_collision:
            return []

        links = list(range(-1, self.num_links))
        candidates = [
            (a, b)
            for i, a in enumerate(links)
            for b in links[i + 1:]
            if abs(a - b) >= 3  # nearby links cannot reach each other
        ]

        self._apply_configuration(self.neutral_configuration()[: self.dof])
        allowed = []
        for a, b in candidates:
            pts = pb.getClosestPoints(
                self.robot_id, self.robot_id, self.safety.margin,
                linkIndexA=a, linkIndexB=b, physicsClientId=self.client,
            )
            if not pts:
                allowed.append((a, b))
        return allowed

    # ------------------------------------------------------------- kinematics
    def _apply_configuration(self, q: np.ndarray) -> None:
        """Write ``q`` into the simulator without running collision detection."""
        q = np.asarray(q, dtype=np.float64).reshape(self.dof)
        for i, jid in enumerate(self.plan_joints):
            pb.resetJointState(self.robot_id, jid, float(q[i]), physicsClientId=self.client)
        for jid, value in self.frozen_values.items():
            pb.resetJointState(self.robot_id, jid, float(value), physicsClientId=self.client)
        for jid in self.finger_joints:
            pb.resetJointState(self.robot_id, jid, 0.04, physicsClientId=self.client)

    def set_configuration(self, q: np.ndarray) -> None:
        """Public setter, used by visualisation."""
        self._apply_configuration(q)

    def forward_kinematics(self, q: np.ndarray) -> np.ndarray:
        self._apply_configuration(q)
        state = pb.getLinkState(
            self.robot_id, self.ee_link, computeForwardKinematics=True,
            physicsClientId=self.client,
        )
        return np.array(state[4], dtype=np.float64)

    def _full_dof_vector(self) -> List[float]:
        return [
            float(pb.getJointState(self.robot_id, jid, physicsClientId=self.client)[0])
            for jid in self.movable_joints
        ]

    def _jacobian(self, link: int, local_point: Sequence[float]) -> np.ndarray:
        """Translational Jacobian at ``local_point`` on ``link``.

        Assumes the simulator already holds the configuration of interest.
        """
        q_dof = self._full_dof_vector()
        zeros = [0.0] * len(q_dof)
        jac_t, _ = pb.calculateJacobian(
            self.robot_id, link, list(local_point), q_dof, zeros, zeros,
            physicsClientId=self.client,
        )
        return np.array(jac_t, dtype=np.float64)[:, self._plan_columns]

    def ee_jacobian(self, q: np.ndarray) -> np.ndarray:
        self._apply_configuration(q)
        return self._jacobian(self.ee_link, [0.0, 0.0, 0.0])

    def _world_to_link_frame(self, link: int, world_point: np.ndarray) -> np.ndarray:
        """Express a world point in the link's inertial frame.

        ``calculateJacobian`` interprets ``localPosition`` relative to the
        link centre of mass, which is what ``getLinkState`` returns at
        indices 0/1 — not the URDF link frame at indices 4/5.
        """
        state = pb.getLinkState(
            self.robot_id, link, computeForwardKinematics=True, physicsClientId=self.client
        )
        inv_pos, inv_orn = pb.invertTransform(state[0], state[1])
        local, _ = pb.multiplyTransforms(inv_pos, inv_orn, list(world_point), [0, 0, 0, 1])
        return np.array(local, dtype=np.float64)

    # -------------------------------------------------------------- collision
    def _external_bodies(self) -> List[int]:
        bodies = [o.body_id for o in self.obstacles]
        if self.safety.check_ground:
            bodies.append(self.plane_id)
        return bodies

    def in_collision(self, q: np.ndarray) -> bool:
        self._checks += 1
        self._apply_configuration(q)

        for body in self._external_bodies():
            pts = pb.getClosestPoints(
                self.robot_id, body, self.safety.margin, physicsClientId=self.client
            )
            if any(float(pt[8]) < self.safety.margin for pt in pts):
                return True

        for a, b in self._self_pairs:
            pts = pb.getClosestPoints(
                self.robot_id, self.robot_id, self.safety.margin,
                linkIndexA=a, linkIndexB=b, physicsClientId=self.client,
            )
            if any(float(pt[8]) < self.safety.margin for pt in pts):
                return True

        return False

    def clearance(self, q: np.ndarray, max_distance: float = 0.5) -> float:
        self._checks += 1
        self._apply_configuration(q)

        best = float("inf")
        for body in self._external_bodies():
            for pt in pb.getClosestPoints(
                self.robot_id, body, max_distance, physicsClientId=self.client
            ):
                best = min(best, float(pt[8]))
        return best if np.isfinite(best) else max_distance

    def contacts(self, q: np.ndarray, max_distance: float) -> List[Contact]:
        """Witness pairs at ``q``, all evaluated at one configuration.

        The configuration is applied once up front and never changed inside
        the loop, so every distance and every Jacobian refers to the same
        pose.
        """
        self._checks += 1
        self._apply_configuration(q)

        raw: List[Tuple[int, np.ndarray, np.ndarray, float]] = []
        for body in self._external_bodies():
            for pt in pb.getClosestPoints(
                self.robot_id, body, max_distance, physicsClientId=self.client
            ):
                link = int(pt[3])          # link index on the robot
                if link < 0:               # base link has no Jacobian
                    continue
                on_robot = np.array(pt[5], dtype=np.float64)
                on_obstacle = np.array(pt[6], dtype=np.float64)
                raw.append((link, on_robot, on_obstacle, float(pt[8])))

        out: List[Contact] = []
        for link, on_robot, on_obstacle, distance in raw:
            direction = unit(on_robot - on_obstacle)
            if float(np.linalg.norm(direction)) < 1e-9:
                continue
            local = self._world_to_link_frame(link, on_robot)
            out.append(
                Contact(distance=distance, direction=direction, jacobian=self._jacobian(link, local))
            )
        return out

    def collision_check_count(self) -> int:
        return self._checks

    # ---------------------------------------------------------------- goal IK
    def inverse_kinematics(
        self,
        target: np.ndarray,
        quaternion: Optional[Sequence[float]] = None,
        position_tolerance: float = 0.01,
    ) -> Optional[np.ndarray]:
        """IK for the planning subset, verified by forward kinematics.

        PyBullet solves over all seven joints, but joints outside the planning
        subset are then forced back to their frozen values — which generally
        invalidates the solution.  The result is therefore re-checked with FK
        and rejected if it misses, rather than silently returned as a goal
        that biases sampling toward an unreachable point.
        """
        if quaternion is None:
            quaternion = pb.getQuaternionFromEuler([math.pi, 0.0, 0.0])

        solution = pb.calculateInverseKinematics(
            self.robot_id, self.ee_link, list(target), list(quaternion),
            restPoses=self.neutral_configuration().tolist(),
            maxNumIterations=300, residualThreshold=1e-6,
            physicsClientId=self.client,
        )
        q = clamp(np.array(solution[: self.dof], dtype=np.float64), self.lower, self.upper)

        error = float(np.linalg.norm(self.forward_kinematics(q) - np.asarray(target)))
        if error > position_tolerance:
            logger.info("IK rejected: residual %.4f m exceeds %.4f m", error, position_tolerance)
            return None
        if self.in_collision(q):
            logger.info("IK solution is in collision; discarding goal hint")
            return None
        return q

    # -------------------------------------------------------------- obstacles
    def add_sphere(self, position: Sequence[float], radius: float,
                   rgba=(0.85, 0.2, 0.2, 1.0)) -> int:
        col = pb.createCollisionShape(
            pb.GEOM_SPHERE, radius=float(radius), physicsClientId=self.client
        )
        vis = pb.createVisualShape(
            pb.GEOM_SPHERE, radius=float(radius), rgbaColor=list(rgba),
            physicsClientId=self.client,
        )
        body = pb.createMultiBody(
            baseMass=0.0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis,
            basePosition=list(position), baseOrientation=[0, 0, 0, 1],
            physicsClientId=self.client,
        )
        self.obstacles.append(
            Obstacle(body_id=body, position=np.array(position, dtype=np.float64), radius=float(radius))
        )
        return body

    def remove_obstacle(self, body_id: int) -> None:
        try:
            pb.removeBody(body_id, physicsClientId=self.client)
        except Exception:  # pragma: no cover
            pass
        self.obstacles = [o for o in self.obstacles if o.body_id != body_id]

    def clear_obstacles(self) -> None:
        for obstacle in list(self.obstacles):
            self.remove_obstacle(obstacle.body_id)
        self.obstacles = []

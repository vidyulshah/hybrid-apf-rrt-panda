import time
import math
import random
from dataclasses import dataclass
from typing import List

import numpy as np
import pybullet as p
import pybullet_data


def unit(v, eps=1e-12):
    n = float(np.linalg.norm(v))
    if n < eps:
        return np.zeros_like(v)
    return v / n


def clamp_vec(q, lo, hi):
    return np.minimum(np.maximum(q, lo), hi)


def path_length(path):
    if len(path) < 2:
        return 0.0
    return float(sum(np.linalg.norm(path[i + 1] - path[i]) for i in range(len(path) - 1)))


@dataclass
class Obstacle:
    body_id: int
    pos: np.ndarray
    radius: float


class Panda6DOF:
    def __init__(self, gui=True):
        self.gui = gui
        self.cid = p.connect(p.GUI, options="--renderer=TinyRenderer") if gui else p.connect(p.DIRECT)
        if self.cid < 0:
            raise RuntimeError("Failed to connect to PyBullet")

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.resetSimulation()
        p.setGravity(0, 0, -9.81)

        p.loadURDF("plane.urdf")
        self.robot_id = p.loadURDF("franka_panda/panda.urdf", [0, 0, 0], useFixedBase=True)

        self.arm_joint_ids = []
        self.finger_joint_ids = []
        self.dof_joint_ids = []
        self.dof_index = {}
        self.ee_link = None

        self._parse_joints()

        self.plan_joint_ids = self.arm_joint_ids[:6]
        self.fixed_j7 = self.arm_joint_ids[6] if len(self.arm_joint_ids) >= 7 else None

        self.plan_cols = [self.dof_index[j] for j in self.plan_joint_ids]
        self.j7_col = self.dof_index[self.fixed_j7] if self.fixed_j7 is not None else None

        self.plan_lower, self.plan_upper = self._plan_limits()
        self.q7_fixed_value = self._neutral_full()[6] if self.fixed_j7 is not None else 0.0

        self.obstacles: List[Obstacle] = []

    def close(self):
        try:
            if p.isConnected():
                p.disconnect()
        except Exception:
            pass

    def _parse_joints(self):
        nj = p.getNumJoints(self.robot_id)
        arm, fingers, dofs = [], [], []
        ee = None
        for j in range(nj):
            info = p.getJointInfo(self.robot_id, j)
            jname = info[1].decode("utf-8")
            jtype = info[2]
            link_name = info[12].decode("utf-8")

            if jtype in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC):
                dofs.append(j)
            if jtype == p.JOINT_REVOLUTE and jname.startswith("panda_joint"):
                arm.append(j)
            if "finger_joint" in jname:
                fingers.append(j)
            if link_name == "panda_hand":
                ee = j

        if ee is None:
            ee = arm[-1] if arm else (nj - 1)

        self.arm_joint_ids = arm[:7]
        self.finger_joint_ids = fingers
        self.dof_joint_ids = dofs
        self.dof_index = {jid: i for i, jid in enumerate(self.dof_joint_ids)}
        self.ee_link = ee

    def _neutral_full(self):
        return np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785], dtype=np.float64)

    def _plan_limits(self):
        lo, hi = [], []
        for jid in self.plan_joint_ids:
            info = p.getJointInfo(self.robot_id, jid)
            a, b = float(info[8]), float(info[9])
            if b <= a:
                a, b = -math.pi, math.pi
            lo.append(a)
            hi.append(b)
        return np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64)

    def set_q6(self, q6, open_fingers=True):
        q6 = np.asarray(q6, dtype=np.float64).reshape(6)
        for i, jid in enumerate(self.plan_joint_ids):
            p.resetJointState(self.robot_id, jid, float(q6[i]))
        if self.fixed_j7 is not None:
            p.resetJointState(self.robot_id, self.fixed_j7, float(self.q7_fixed_value))
        if open_fingers:
            for fj in self.finger_joint_ids:
                p.resetJointState(self.robot_id, fj, 0.04)
        p.performCollisionDetection()

    def ee_pos(self, q6=None):
        if q6 is not None:
            self.set_q6(q6)
        ls = p.getLinkState(self.robot_id, self.ee_link, computeForwardKinematics=True)
        return np.array(ls[4], dtype=np.float64)

    def _q_dof(self):
        return [float(p.getJointState(self.robot_id, jid)[0]) for jid in self.dof_joint_ids]

    def jacobian_trans_6(self, link_idx, q6):
        self.set_q6(q6)
        qd = self._q_dof()
        zeros = [0.0] * len(qd)
        jac_t, _ = p.calculateJacobian(self.robot_id, link_idx, [0, 0, 0], qd, zeros, zeros)
        Jt = np.array(jac_t, dtype=np.float64)
        return Jt[:, self.plan_cols]

    def ik_q6(self, x_goal, quat=None):
        if quat is None:
            quat = p.getQuaternionFromEuler([math.pi, 0.0, 0.0])
        rest = self._neutral_full().tolist()
        sol = p.calculateInverseKinematics(
            self.robot_id,
            self.ee_link,
            list(x_goal),
            quat,
            restPoses=rest,
            maxNumIterations=250,
            residualThreshold=1e-6,
        )
        q7 = np.array(list(sol)[:7], dtype=np.float64)
        if self.fixed_j7 is not None:
            q7[6] = self.q7_fixed_value
        q6 = q7[:6].copy()
        return clamp_vec(q6, self.plan_lower, self.plan_upper)

    def clear_obstacles(self):
        for o in self.obstacles:
            try:
                p.removeBody(o.body_id)
            except Exception:
                pass
        self.obstacles = []

    def _spawn_sphere(self, pos, radius, rgba=(0.85, 0.2, 0.2, 1.0)):
        col = p.createCollisionShape(p.GEOM_SPHERE, radius=float(radius))
        vis = p.createVisualShape(p.GEOM_SPHERE, radius=float(radius), rgbaColor=list(rgba))
        bid = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=list(pos),
            baseOrientation=[0, 0, 0, 1],
        )
        return bid

    def _try_add_sphere_no_penetration(self, q6_start, pos, rad, tries_raise=30):
        bid = self._spawn_sphere(pos, rad)
        ok = False
        for _ in range(tries_raise):
            self.set_q6(q6_start)
            pts = p.getClosestPoints(self.robot_id, bid, 0.0)
            if not any(float(pt[8]) < 0.0 for pt in pts):
                ok = True
                break
            pos = np.array(pos, dtype=np.float64)
            pos[2] += 0.05
            p.resetBasePositionAndOrientation(bid, list(pos), [0, 0, 0, 1])
        if not ok:
            try:
                p.removeBody(bid)
            except Exception:
                pass
            return None
        self.obstacles.append(Obstacle(body_id=bid, pos=np.array(pos, dtype=np.float64), radius=float(rad)))
        return bid

    def build_clutter_canopy(
        self,
        seed=123,
        n_obs=10,
        radius_range=(0.03, 0.06),
        narrow_gap=0.14,
        z_min=0.35,
        z_max=0.75,
        goal_offset=(0.25, 0.25, 0.0),
    ):
        rng = random.Random(seed)
        self.clear_obstacles()

        q6_start = self._neutral_full()[:6].copy()
        self.set_q6(q6_start)
        x_start = self.ee_pos(q6_start)
        x_goal = x_start + np.array(goal_offset, dtype=np.float64)

        d = unit(x_goal - x_start)
        perp = unit(np.array([-d[1], d[0], 0.0], dtype=np.float64))
        if float(np.linalg.norm(perp)) < 1e-9:
            perp = np.array([0.0, 1.0, 0.0], dtype=np.float64)

        mid = (x_start + x_goal) * 0.5
        center = np.array([mid[0], mid[1], float(np.clip(mid[2], z_min, z_max))], dtype=np.float64)

        placed = 0
        for _ in range(120):
            r0 = rng.uniform(*radius_range)
            r1 = rng.uniform(*radius_range)
            zc = float(np.clip(center[2] + rng.uniform(-0.05, 0.10), z_min, z_max))
            c = np.array([center[0], center[1], zc], dtype=np.float64)
            off = (r0 + r1 + narrow_gap) * 0.5
            p0 = c + perp * off
            p1 = c - perp * off
            b0 = self._try_add_sphere_no_penetration(q6_start, p0, r0)
            b1 = self._try_add_sphere_no_penetration(q6_start, p1, r1)
            if b0 is not None and b1 is not None:
                placed += 2
                break
            self.clear_obstacles()

        while placed < n_obs:
            rad = rng.uniform(*radius_range)
            t = rng.uniform(0.15, 0.85)
            base = x_start * (1.0 - t) + x_goal * t
            lat = rng.uniform(-0.12, 0.12)
            lon = rng.uniform(-0.05, 0.08)
            z = float(np.clip(base[2] + rng.uniform(-0.05, 0.15), z_min, z_max))
            pos = base + perp * lat + d * lon
            pos = np.array([pos[0], pos[1], z], dtype=np.float64)
            b = self._try_add_sphere_no_penetration(q6_start, pos, rad)
            if b is not None:
                placed += 1

        self.set_q6(q6_start)
        return q6_start, x_goal

    def config_in_collision(self, q6):
        self.set_q6(q6)
        for o in self.obstacles:
            pts = p.getClosestPoints(self.robot_id, o.body_id, 0.0)
            if any(float(pt[8]) < 0.0 for pt in pts):
                return True
        return False

    def edge_in_collision(self, q1, q2, steps=25):
        q1 = np.asarray(q1, dtype=np.float64)
        q2 = np.asarray(q2, dtype=np.float64)
        for i in range(steps + 1):
            t = i / steps
            q = q1 * (1.0 - t) + q2 * t
            if self.config_in_collision(q):
                return True
        return False

    def min_distance_to_obstacles(self, q6, query_dist=0.5):
        self.set_q6(q6)
        dmin = float("inf")
        for o in self.obstacles:
            pts = p.getClosestPoints(self.robot_id, o.body_id, float(query_dist))
            for pt in pts:
                d = float(pt[8])
                if d < dmin:
                    dmin = d
        return dmin


@dataclass
class APFParams:
    k_att: float = 1.0
    k_rep: float = 0.9
    d0: float = 0.16
    f_max: float = 20.0


class APF:
    def __init__(self, robot: Panda6DOF, params: APFParams):
        self.r = robot
        self.p = params

    def repulsive_force(self, q6):
        q6 = np.asarray(q6, dtype=np.float64).reshape(6)
        f_rep = np.zeros(6, dtype=np.float64)
        for o in self.r.obstacles:
            pts = p.getClosestPoints(self.r.robot_id, o.body_id, float(self.p.d0))
            for pt in pts:
                link_a = int(pt[2])
                if link_a < 0:
                    continue
                pos_a = np.array(pt[5], dtype=np.float64)
                pos_b = np.array(pt[6], dtype=np.float64)
                dist = float(pt[8])
                if dist <= 0.0:
                    dist = 1e-3
                if dist >= self.p.d0:
                    continue
                dir_away = unit(pos_a - pos_b)
                if float(np.linalg.norm(dir_away)) < 1e-9:
                    continue
                mag = self.p.k_rep * (1.0 / dist - 1.0 / self.p.d0) * (1.0 / (dist * dist))
                F = mag * dir_away
                Jl = self.r.jacobian_trans_6(link_a, q6)
                f_rep += (Jl.T @ F)
        n = float(np.linalg.norm(f_rep))
        if n > self.p.f_max:
            f_rep = f_rep * (self.p.f_max / n)
        return f_rep

    def force(self, q6, x_goal):
        q6 = np.asarray(q6, dtype=np.float64).reshape(6)
        x = self.r.ee_pos(q6)
        e = (x - x_goal).reshape(3)
        J = self.r.jacobian_trans_6(self.r.ee_link, q6)
        f_att = -self.p.k_att * (J.T @ e)
        f_rep = self.repulsive_force(q6)
        f = f_att + f_rep
        n = float(np.linalg.norm(f))
        if n > self.p.f_max:
            f = f * (self.p.f_max / n)
        return f


@dataclass
class RRTParams:
    step_size: float = 0.12
    goal_bias: float = 0.18
    beta_rrt: float = 0.7
    max_nodes: int = 20000
    timeout_s: float = 12.0
    edge_steps: int = 25
    goal_tol: float = 0.03


@dataclass
class Node:
    q: np.ndarray
    parent: int


class APF_RRT_Baseline:
    def __init__(self, robot: Panda6DOF, apf: APF, params: RRTParams):
        self.r = robot
        self.apf = apf
        self.p = params

    def sample_uniform(self, rng):
        lo, hi = self.r.plan_lower, self.r.plan_upper
        return np.array([rng.uniform(float(lo[i]), float(hi[i])) for i in range(6)], dtype=np.float64)

    @staticmethod
    def nearest(nodes: List[Node], q):
        best_i, best_d = 0, float("inf")
        for i, nd in enumerate(nodes):
            d = float(np.linalg.norm(nd.q - q))
            if d < best_d:
                best_d, best_i = d, i
        return best_i

    def reconstruct(self, nodes, idx):
        out = []
        while idx != -1:
            out.append(nodes[idx].q.copy())
            idx = nodes[idx].parent
        out.reverse()
        return out

    def plan(self, q_start, x_goal, seed=0):
        rng = random.Random(seed)
        t0 = time.perf_counter()

        q_start = clamp_vec(np.asarray(q_start, dtype=np.float64).reshape(6), self.r.plan_lower, self.r.plan_upper)
        if self.r.config_in_collision(q_start):
            return None, {"success": False, "reason": "start_in_collision", "nodes": 0, "time_s": time.perf_counter() - t0}

        try:
            q_goal = self.r.ik_q6(x_goal)
        except Exception:
            q_goal = None

        nodes = [Node(q=q_start.copy(), parent=-1)]

        while True:
            if (time.perf_counter() - t0) >= self.p.timeout_s:
                return None, {"success": False, "reason": "timeout", "nodes": len(nodes), "time_s": time.perf_counter() - t0}

            if len(nodes) >= self.p.max_nodes:
                return None, {"success": False, "reason": "max_nodes", "nodes": len(nodes), "time_s": time.perf_counter() - t0}

            if (q_goal is not None) and (rng.random() < self.p.goal_bias):
                q_rand = q_goal.copy()
            else:
                q_rand = self.sample_uniform(rng)

            i_near = self.nearest(nodes, q_rand)
            q_near = nodes[i_near].q

            f = self.apf.force(q_near, x_goal)
            d_apf = unit(f)
            d_rrt = unit(q_rand - q_near)

            if float(np.linalg.norm(d_rrt)) < 1e-9 and float(np.linalg.norm(d_apf)) < 1e-9:
                continue
            if float(np.linalg.norm(d_apf)) < 1e-9:
                d = d_rrt
            else:
                d = unit(self.p.beta_rrt * d_rrt + (1.0 - self.p.beta_rrt) * d_apf)

            q_new = q_near + self.p.step_size * d
            q_new = clamp_vec(q_new, self.r.plan_lower, self.r.plan_upper)

            if self.r.edge_in_collision(q_near, q_new, steps=self.p.edge_steps):
                continue

            nodes.append(Node(q=q_new.copy(), parent=i_near))

            if float(np.linalg.norm(self.r.ee_pos(q_new) - x_goal)) <= self.p.goal_tol:
                path = self.reconstruct(nodes, len(nodes) - 1)
                return path, {"success": True, "reason": "ok", "nodes": len(nodes), "time_s": time.perf_counter() - t0}


@dataclass
class EnhanceParams:
    shortcut_iters: int = 250
    resample_n: int = 70
    smooth_iters: int = 140
    alpha_smooth: float = 0.18
    alpha_rep_base: float = 0.03
    d_safe: float = 0.03
    edge_steps: int = 30


class OptimizerSmoother:
    def __init__(self, robot: Panda6DOF, apf: APF, params: EnhanceParams):
        self.r = robot
        self.apf = apf
        self.p = params

    def shortcut(self, path: List[np.ndarray], seed=0) -> List[np.ndarray]:
        if len(path) < 3:
            return [q.copy() for q in path]
        rng = random.Random(seed)
        out = [q.copy() for q in path]
        for _ in range(self.p.shortcut_iters):
            if len(out) < 3:
                break
            i = rng.randrange(0, len(out) - 2)
            j = rng.randrange(i + 2, len(out))
            if not self.r.edge_in_collision(out[i], out[j], steps=self.p.edge_steps):
                out = out[: i + 1] + out[j:]
        return out

    @staticmethod
    def resample(path: List[np.ndarray], n: int) -> List[np.ndarray]:
        if len(path) <= 2:
            return [q.copy() for q in path]
        pts = np.stack(path, axis=0)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        total = float(s[-1])
        if total < 1e-9:
            return [path[0].copy(), path[-1].copy()]
        targets = np.linspace(0.0, total, n)
        out = []
        k = 0
        for t in targets:
            while k < len(s) - 2 and s[k + 1] < t:
                k += 1
            s0, s1 = s[k], s[k + 1]
            if s1 <= s0:
                out.append(pts[k].copy())
                continue
            u = (t - s0) / (s1 - s0)
            out.append((pts[k] * (1 - u) + pts[k + 1] * u).copy())
        return out

    def smooth(self, path: List[np.ndarray]) -> List[np.ndarray]:
        if len(path) < 3:
            return [q.copy() for q in path]

        out = [q.copy() for q in path]
        lo, hi = self.r.plan_lower, self.r.plan_upper
        start, goal = out[0].copy(), out[-1].copy()

        for _ in range(self.p.smooth_iters):
            new_out = [out[0].copy()]
            for i in range(1, len(out) - 1):
                qi = out[i]
                q_prev = out[i - 1]
                q_next = out[i + 1]

                lap = (q_prev + q_next - 2.0 * qi)
                q_prop = qi + self.p.alpha_smooth * lap

                dmin = self.r.min_distance_to_obstacles(qi, query_dist=0.4)
                if not np.isfinite(dmin):
                    dmin = 1.0
                dmin = max(1e-3, float(dmin))
                gain = (self.p.d_safe / dmin)
                gain = min(6.0, max(0.0, gain))
                alpha_rep = self.p.alpha_rep_base * gain

                f_rep = self.apf.repulsive_force(q_prop)
                q_prop = q_prop + alpha_rep * unit(f_rep)

                q_prop = clamp_vec(q_prop, lo, hi)

                if self.r.config_in_collision(q_prop):
                    q_prop = qi.copy()

                new_out.append(q_prop)

            new_out.append(out[-1].copy())
            out = new_out
            out[0] = start.copy()
            out[-1] = goal.copy()

        return out

    def enhance(self, path: List[np.ndarray], seed=0) -> List[np.ndarray]:
        p1 = self.shortcut(path, seed=seed)
        p2 = self.resample(p1, self.p.resample_n)
        p3 = self.smooth(p2)
        if self.path_in_collision(p3):
            return p1
        return p3

    def path_in_collision(self, path: List[np.ndarray]) -> bool:
        for i in range(len(path) - 1):
            if self.r.edge_in_collision(path[i], path[i + 1], steps=self.p.edge_steps):
                return True
        return False


def draw_path(robot: Panda6DOF, path: List[np.ndarray], rgb=(0.0, 0.8, 1.0), width=2.5, life=0):
    if not robot.gui or path is None or len(path) < 2:
        return
    pts = [robot.ee_pos(q) for q in path]
    for i in range(len(pts) - 1):
        p.addUserDebugLine(pts[i].tolist(), pts[i + 1].tolist(), list(rgb), width, lifeTime=life)


def estimate_time(path: List[np.ndarray], qdot_max=0.5):
    if path is None or len(path) < 2:
        return 0.0
    qdot_max = max(1e-3, float(qdot_max))
    T = 0.0
    for i in range(len(path) - 1):
        dq = np.abs(path[i + 1] - path[i])
        T += float(np.max(dq) / qdot_max)
    return T


def play_path(robot: Panda6DOF, path: List[np.ndarray], qdot_max=0.5, speed=0.25, hz=240):
    if not robot.gui or path is None or len(path) < 2:
        return
    qdot = max(1e-3, float(qdot_max)) * max(1e-3, float(speed))
    dt = 1.0 / float(hz)
    for i in range(len(path) - 1):
        q0 = path[i]
        q1 = path[i + 1]
        dq = np.abs(q1 - q0)
        T = float(np.max(dq) / qdot)
        steps = max(2, int(T / dt))
        for k in range(steps):
            if not p.isConnected():
                return
            t = k / (steps - 1)
            q = q0 * (1 - t) + q1 * t
            robot.set_q6(q)
            p.stepSimulation()
            time.sleep(dt)


def main():
    gui = True
    seed = 123

    robot = Panda6DOF(gui=gui)
    p.resetDebugVisualizerCamera(
        cameraDistance=1.2,
        cameraYaw=45,
        cameraPitch=-35,
        cameraTargetPosition=[0.35, 0.10, 0.45],
    )

    q_start, x_goal = robot.build_clutter_canopy(seed=seed, n_obs=10)

    apf = APF(robot, APFParams(k_att=1.0, k_rep=0.9, d0=0.16, f_max=20.0))

    baseline = APF_RRT_Baseline(robot, apf, RRTParams(
        step_size=0.12,
        goal_bias=0.18,
        beta_rrt=0.70,
        max_nodes=20000,
        timeout_s=12.0,
        edge_steps=25,
        goal_tol=0.03,
    ))

    t0 = time.perf_counter()
    path0, stats0 = baseline.plan(q_start, x_goal, seed=seed)
    t_plan = time.perf_counter() - t0

    print("Baseline success:", stats0["success"])
    print("Baseline reason:", stats0["reason"])
    print("Baseline time (s):", stats0["time_s"])
    print("Baseline nodes:", stats0["nodes"])
    if path0 is None:
        try:
            while p.isConnected():
                p.stepSimulation()
                time.sleep(1.0 / 240.0)
        except KeyboardInterrupt:
            pass
        finally:
            robot.close()
        return

    print("Baseline path length (joint):", path_length(path0))
    print("Baseline est exec time (s):", estimate_time(path0, qdot_max=0.5))

    enh = OptimizerSmoother(robot, apf, EnhanceParams(
        shortcut_iters=260,
        resample_n=70,
        smooth_iters=160,
        alpha_smooth=0.18,
        alpha_rep_base=0.03,
        d_safe=0.03,
        edge_steps=30,
    ))

    t1 = time.perf_counter()
    path1 = enh.enhance(path0, seed=seed + 999)
    t_enh = time.perf_counter() - t1

    print("Enhanced time (s):", t_enh)
    print("Enhanced path length (joint):", path_length(path1))
    print("Enhanced est exec time (s):", estimate_time(path1, qdot_max=0.5))

    p.removeAllUserDebugItems()
    draw_path(robot, path0, rgb=(1.0, 0.8, 0.0), width=2.0, life=0)
    draw_path(robot, path1, rgb=(0.0, 0.8, 1.0), width=3.0, life=0)

    play_path(robot, path1, qdot_max=0.5, speed=0.25, hz=240)

    try:
        while p.isConnected():
            p.stepSimulation()
            time.sleep(1.0 / 240.0)
    except KeyboardInterrupt:
        pass
    finally:
        robot.close()


if __name__ == "__main__":
    main()
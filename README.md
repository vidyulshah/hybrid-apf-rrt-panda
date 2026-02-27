# Hybrid APF-Guided RRT Planning (Franka Panda, PyBullet)

Hybrid motion planning for a manipulator in a cluttered 3D environment:

- Goal-biased sampling (occasionally samples the goal / IK goal).
- APF-guided expansion (attractive + repulsive field guidance).
- Collision checking for configurations and swept-volume edges (interpolated).
- Phase B enhancement: optimization-based post-processing (shortcutting + smoothing).

This repository is intended as a reference implementation for a technical task: Hybrid APF-guided RRT planning in an obstacle-dense "cluttered canopy" environment.

---

## 1. Environment / Robot

- **Simulator:** PyBullet
- **Robot:** Franka Panda (`franka_panda/panda.urdf` from `pybullet_data`)
- **Obstacles:** Static spheres arranged between start and goal with a narrow passage

---

## 2. Requirements

- Windows 10/11 (works on Linux/macOS too)
- Python 3.10 or 3.11 recommended

---

## 3. Installation

### Option A: Conda (recommended)

```bash
conda create -n apf_rrt python=3.10 -y
conda activate apf_rrt
pip install -r requirements.txt
```

### Option B: venv

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -U pip
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

---

## 4. Dependencies

The following packages are listed in `requirements.txt`:

- `pybullet`
- `numpy`
- `matplotlib`

Install with:

```bash
pip install -r requirements.txt
```

---

## 5. Running

Run the planner in GUI mode:

```bash
python hybrid_apf_rrt_panda.py
```

**What you should see:**

- PyBullet GUI opens with the Panda robot and obstacles.
- The planner attempts to find a collision-free path to the goal position.
- After planning, the path is drawn as debug lines and the robot executes the trajectory.

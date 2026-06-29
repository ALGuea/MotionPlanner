# MotionPlanner

A small motion-planning sandbox for the **Universal Robots UR10e** arm. It cleanly
separates **planning** (kinematics/IK, no physics) from **simulation/visualization**
(MuJoCo physics + viewer).

## Flow

```
planner.py                          sandbox.py
TrajectoryPlanner  ── joint path ──▶ MujocoSimulator
(roboticstoolbox, IK)               (MuJoCo physics + viewer)
```

## Components

### `planner.py` — `TrajectoryPlanner`
Generates a smooth joint-space trajectory using
[Robotics Toolbox for Python](https://github.com/petercorke/robotics-toolbox-python)
(`roboticstoolbox`) and `spatialmath`:

1. Starts from a fixed joint pose `q_start`; computes the end-effector frame via
   forward kinematics (`fkine`).
2. Defines Cartesian waypoints by offsetting that frame (`Tx`/`Ty`) — a small
   square/diagonal path — each tagged with a gripper on/off state.
3. Solves inverse kinematics (`ik_LM`) at each waypoint.
4. Interpolates between waypoints with quintic joint trajectories (`jtraj`,
   `steps` points each) for smooth motion.
5. Optionally appends a 7th "gripper" channel (`use_gripper`).
6. Helpers to plot the EE path in 3D (matplotlib) and animate it in the toolbox's
   PyPlot backend.

### `sandbox.py` — `MujocoSimulator`
Plays the trajectory back in MuJoCo physics using the `mujoco_menagerie` UR10e
scene:

- Loads the model, steps through the trajectory feeding each joint vector into
  `data.ctrl` (the actuators), and renders it in the interactive viewer.
- `TrajectoryIterator` walks the trajectory and holds the last pose once it runs out.
- Collects per-step data (time, `qpos`, `qvel`) for later analysis.

## Running

```fish
python sandbox.py
```

## Dependencies

- `roboticstoolbox-python`, `spatialmath-python`
- `mujoco`
- `matplotlib`, `numpy`
- A sibling checkout of
  [`mujoco_menagerie`](https://github.com/google-deepmind/mujoco_menagerie) at
  `../mujoco_menagerie`

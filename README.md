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
6. Helpers to plot the EE path in 3D (matplotlib), animate it in the toolbox's
   PyPlot backend, and save the animation to a video (`save_trajectory_video`).

### `sandbox.py` — `MujocoSimulator`
Plays the trajectory back in MuJoCo physics using the `mujoco_menagerie` UR10e
scene:

- Loads the model, steps through the trajectory feeding each joint vector into
  `data.ctrl` (the actuators), and renders it in the interactive viewer.
- Applies runtime actuator tuning to the UR10e position servos. The default
  scales are `kp_scale=10`, `kv_scale=0.5`, and `force_scale=1`, which reduce
  tracking lag without editing the external `mujoco_menagerie` model files.
- `TrajectoryIterator` walks the trajectory and holds the last pose once it runs out.
- Collects per-step data (time, `qpos`, `qvel`) for later analysis.
- `record_video` runs headless, renders frames with an offscreen `mujoco.Renderer`,
  and writes them to a video file — no interactive viewer required.

## Running

Interactive:

```fish
python sandbox.py                 # MuJoCo viewer
python planner.py                 # 3D plot + PyPlot animation
python sandbox.py --scene my_scene.xml   # use a custom scene
```

### Recording videos

```fish
# Kinematic path from roboticstoolbox -> kinematic_path.gif (1280x720 by default)
python planner.py --video

# MuJoCo physics sim -> mujoco_sim.mp4 (headless offscreen render)
MUJOCO_GL=egl python sandbox.py --record

# Physics sim + tracking-error graph, settling free objects on camera
MUJOCO_GL=egl python sandbox.py --record --error-plot --force-plot --settle-steps 300
```

Both `--video` and `--record` take an optional filename; the extension picks the
format (`.gif`, or `.mp4` with the ffmpeg plugin). On headless machines set
`MUJOCO_GL=egl` (or `osmesa`) so the offscreen renderer can create a GL context.

**Matching camera.** Both videos default to the same viewpoint so they line up
side-by-side as demos: MuJoCo uses `azimuth=300, elevation=-20` and the kinematic
GIF mirrors it with `azim=300, elev=20`. Override per-script with
`--azimuth/--elevation/--distance` (sandbox) or
`--azim/--elev/--width/--height` (planner).

**Tracking-error graph.** `--error-plot [FILE]` (default `tracking_error.png`)
saves per-joint tracking plots in radians. Each subplot overlays the *kinematic
trajectory* sent to the actuator with the *MuJoCo sensed joint position* from the
dynamic simulation, and reports a compact normalized tracking error percentage
plus that joint's peak actuator torque.

**Actuator tuning.** The MuJoCo recorder/viewer defaults to tuned position-servo
gains: `--actuator-kp-scale 10`, `--actuator-kv-scale 0.5`, and
`--actuator-force-scale 1`. Pass `--actuator-kp-scale 1 --actuator-kv-scale 1`
to compare against the untuned menagerie defaults.

**Actuator forces.** `--force-plot [FILE]` (default `joint_forces.png`) saves
per-joint torque plots from MuJoCo `data.actuator_force`, with dashed lines for
the configured actuator force limits and a secondary axis showing limit usage.

## Dependencies

- `roboticstoolbox-python`, `spatialmath-python`
- `mujoco`
- `matplotlib`, `numpy`
- `imageio` (with the ffmpeg plugin for `.mp4`: `pip install 'imageio[ffmpeg]'`) —
  for MuJoCo video recording
- A sibling checkout of
  [`mujoco_menagerie`](https://github.com/google-deepmind/mujoco_menagerie) at
  `../mujoco_menagerie`

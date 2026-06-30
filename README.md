# MotionPlanner

A small **kinematic-plan to physics-tracking** pipeline for the Universal Robots
UR10e arm. The repo exists to demonstrate one simple loop:

1. Generate a joint-space trajectory from kinematic waypoints.
2. Feed that planned trajectory into MuJoCo position actuators.
3. Compare the ideal kinematic command against the physics-simulated joint motion.

The visuals are supporting artifacts for inspecting that pipeline.

## Flow

```
planner.py                          sandbox.py                         visuals.py
TrajectoryPlanner  ── joint path ──▶ MujocoSimulator ── tracking data ──▶ visual outputs
(kinematic plan)                    (MuJoCo physics tracking)          (rendering/plots)
```

## Components

### `planner.py` — `TrajectoryPlanner`
Generates the kinematic trajectory using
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
6. Helpers to plot the EE path in 3D and animate it in the toolbox's PyPlot backend.

### `sandbox.py` — `MujocoSimulator`
Tracks the planned joint trajectory in MuJoCo physics using the
`mujoco_menagerie` UR10e scene:

- Loads the model and steps through the trajectory by feeding each planned joint
  vector into `data.ctrl` (the position actuators).
- Applies runtime actuator tuning to the UR10e position servos. The default
  scales are `kp_scale=10`, `kv_scale=0.5`, and `force_scale=1`, which reduce
  tracking lag without editing the external `mujoco_menagerie` model files.
- `TrajectoryIterator` walks the trajectory and holds the last pose once it runs out.
- Collects per-step data (time, `qpos`, `qvel`) for later analysis.
- `record_video` runs headless and delegates visual outputs to `visuals.py`.

### `visuals.py`
Creates the supporting visuals for the pipeline outputs.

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

Both `--video` and `--record` take an optional filename. On headless machines set
`MUJOCO_GL=egl` (or `osmesa`) so the offscreen renderer can create a GL context.

**Actuator tuning.** The MuJoCo recorder/viewer defaults to tuned position-servo
gains: `--actuator-kp-scale 10`, `--actuator-kv-scale 0.5`, and
`--actuator-force-scale 1`. Pass `--actuator-kp-scale 1 --actuator-kv-scale 1`
to compare against the untuned menagerie defaults.

## Dependencies

- `roboticstoolbox-python`, `spatialmath-python`
- `mujoco`
- `matplotlib`, `numpy`
- `imageio` (with the ffmpeg plugin for `.mp4`: `pip install 'imageio[ffmpeg]'`) —
  for MuJoCo video recording
- A sibling checkout of
  [`mujoco_menagerie`](https://github.com/google-deepmind/mujoco_menagerie) at
  `../mujoco_menagerie`

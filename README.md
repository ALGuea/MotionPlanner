# UR10e palletizing cell in MuJoCo

![A UR10e lifts a carton off the conveyor and stacks it on the third layer of the pallet](media/pallet_cycle.gif)

https://github.com/user-attachments/assets/4a24a6dc-76da-439c-bfe8-18f000c1e446

This project asks two things. Does the arm still follow its planned motion once
real physics drives it? And how heavy can a carton get before the arm starts to
lag or a joint runs out of torque? Short answers: yes, to within half a
milliradian, and 13 kg at 80 % speed.

A UR10e with a vacuum gripper picks cartons off a live conveyor and stacks a
full pallet of 24. Everything runs in MuJoCo physics: the belt, the photo-eye,
the suction cups, and the arm. The arm follows its program through joint
servos with real torque limits, so every number below is measured in the
simulation, not read from the plan.

| 5 kg cartons, 80 % of rated speed | |
| --- | --- |
| Throughput | 467 cartons per hour, 7.7 s per carton |
| Full pallet | 24 cartons in 3 interlocked layers, 185 s |
| Placement | every carton within 0.2 mm of its slot |
| Tracking error | 0.47 mrad peak, joint target vs measured position |
| Peak joint torque | 62 % of the limit, shoulder |
| Heaviest carton | 13 kg at 80 % speed, 15 kg at 50 % |
| Collisions | none |

## The cell

![The palletizing cell: a UR10e on a pedestal between the infeed conveyor and the pallet](media/cell_hero.png)

- **Robot:** a UR10e from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
  on a 0.6 m pedestal, with a four-cup vacuum plate.
- **Infeed:** a case sealer feeds a belt conveyor. A photo-eye 30 mm before the
  end stop sees each carton arrive. The belt stops 0.12 s later and restarts
  when the robot lifts the carton clear.
- **Pallet:** a half-EUR pallet with 3 layers of 8 cartons (0.30 × 0.20 × 0.15 m).
  Each layer turns against the one below, so the stack interlocks. Cartons sit
  5 mm apart.
- **Cell:** safety fence, control cabinet, and a stack of empty pallets.

## How it works

The cell plans the arm's motion first, then tracks it in physics.

**Plan.** Before the simulation starts, each cycle becomes a joint trajectory.
Inverse kinematics runs on the same UR10e model as the physics. The arm lifts
the carton straight up, carries it at a fixed height, and lowers it straight
onto its slot. Moves blend at the corners, so the arm doesn't stop between
them.

**Track.** MuJoCo's joint servos follow the planned trajectory. Each joint's
torque is capped at the UR10e's limit, so an overloaded joint falls behind the
plan, as a real motor would. The servos also get the torque the planned motion
needs, including the carton's weight, so they don't wait for an error to build
up.

**Gripper.** The cups seal only when the plate sits flat on a carton top: a gap
of 6 mm or less and a tilt of 8° or less. A weld then holds the carton until
release. The weld stands in for the suction, so it can't drop a carton. The
sweep checks the grip force against the cups' holding force instead.

**Conveyor.** The robot program waits at the pick until the photo-eye reports a
carton. At 80 % speed the belt keeps up, so the robot never waits.

## Payload and speed sweep

The sweep simulates 90 full pallets: speeds from 50 % to 100 % and cartons from
2 to 16 kg. A run passes when no joint reaches its torque limit, every carton
lands within 1 mm of its slot, every grip seals, and nothing collides.

![Peak joint torque against carton mass, and the heaviest carton at each speed](media/sweep.png)

| Speed | Heaviest carton | Cartons per hour | Limiting joint |
| --- | --- | --- | --- |
| 50 % | 15 kg | 299 | elbow |
| 60 % | 14 kg | 356 | elbow |
| 70 % | 14 kg | 412 | elbow |
| 80 % | 13 kg | 467 | elbow |
| 90 % | 12 kg | 521 | elbow |
| 100 % | 11 kg | 575 | shoulder |

The UR10e is rated for 12.5 kg including the tool, which leaves 11.7 kg for the
carton. Up to 90 % speed the torque limits allow more than that, so the rating
sets the limit. At full speed the shoulder torque limits the carton to 11 kg.

Every passing run placed its cartons within 0.3 mm. The peak grip force stayed
below 42 % of the cups' theoretical holding force of 434 N.

## Engineering notes

- **Measure tracking error at the control tick.** Logging after the physics
  step counted one 2 ms step of motion as error, about 4.5 mrad. The real peak
  is under 0.5 mrad.
- **Solve path IK tightly.** A loose IK tolerance left jitter between path
  samples. Differentiating the path turned that jitter into torque spikes: a
  77 % wrist torque peak was mostly noise.
- **Let the arm settle before release.** A carton released while the arm still
  moved landed up to 1 mm off its slot. A 0.12 s dwell fixed it.
- **Hold the carton stiffly.** At full speed the carton swayed 5 mm on a soft
  vacuum weld and brushed its neighbour on the pallet. A stiffer weld cut the
  sway to 0.8 mm.

The cell's source code isn't public. The servo tracking study below includes
its full source.

## Earlier study: servo tracking

The scripts for this study are in [`studies/tracking/`](studies/tracking/).

Physics-based trajectory tracking in MuJoCo for the **Universal Robots UR10e** arm.
A kinematic plan (inverse kinematics + quintic joint interpolation) is generated
offline, then played back through the MuJoCo position servos so the **physics** has
to actually follow it. The interesting part is not the motion — it's how faithfully
the simulated dynamics track the commanded path and how much actuator effort that
costs.

### Plan vs. physics

The left clip is the pure kinematic plan (`roboticstoolbox`, no dynamics). The right
clip is the same joint path executed in MuJoCo physics under tuned position-servo
actuators.

<table>
<tr>
<td align="center"><b>Kinematic plan (IK)</b></td>
<td align="center"><b>MuJoCo physics</b></td>
</tr>
<tr>
<td><img src="studies/tracking/kinematic_path.gif" width="100%"></td>
<td>

  https://github.com/user-attachments/assets/23626d07-8610-493f-b1c7-eea1e5cb9a55

</td>
</tr>
</table>

### Tracking fidelity

Commanded joint angles (kinematic plan, blue) vs. the achieved MuJoCo joint
positions (orange). Per-joint error is the RMS deviation as a percentage of that
joint's travel.

![Joint tracking: kinematic trajectory vs MuJoCo physics](studies/tracking/tracking_error.png)

The tuned servos (`kp_scale=10`, `kv_scale=0.5`) keep the physics on the planned
path almost everywhere:

- **Mean absolute tracking error ≈ 0.0012 rad**, peak ≈ 0.0058 rad over the run.
- Every actuated joint tracks within **~0.4 %** of its range.
- On the moving joints (pan, lift, elbow, wrist 1/3) the orange and blue curves are
  visually indistinguishable — the lag the physics introduces is sub-degree.
- `wrist_2` reports 1.1 % only because it barely moves (commanded travel ~1e-4 rad);
  1.1 % of a near-zero range is a microscopic absolute error, visible as the
  noise-floor wiggle on the magnified y-axis — not a real tracking problem.

### Actuator effort and headroom

Per-joint actuator torque during the run, with the model's hard force limits drawn
in red. The right axis shows the same trace as a percentage of the limit.

![Actuator force during MuJoCo tracking](studies/tracking/joint_forces.png)

The motion stays well within the UR10e's torque envelope — the most-loaded joint
(elbow) peaks at just over a third of its limit:

| Joint           | Peak torque | Force limit | Utilization |
| --------------- | ----------- | ----------- | ----------- |
| shoulder_pan    | 46.2 Nm     | ±330 Nm     | 14 %        |
| shoulder_lift   | 96.5 Nm     | ±330 Nm     | 29 %        |
| elbow           | 54.9 Nm     | ±150 Nm     | 37 %        |
| wrist_1         | 7.4 Nm      | ±56 Nm      | 13 %        |
| wrist_2         | 0.1 Nm      | ±56 Nm      | 0 %         |
| wrist_3         | 7.2 Nm      | ±56 Nm      | 13 %        |

Torque scales with the mass each joint carries: the proximal shoulder/elbow joints
hold up the whole arm and do most of the work, while the wrists carry almost
nothing. The large remaining headroom means the plan could be run faster (higher
joint velocities/accelerations) before the actuators saturate.

> **Note on "sensed" values.** The UR10e scene defines no `<sensor>` elements, so the
> achieved positions and torques are read straight from MuJoCo's state (`data.qpos`,
> `data.actuator_force`). For an ideal joint that is exactly what a `<jointpos>` /
> `<actuatorfrc>` sensor reports — those sensors are clones of the underlying
> joint/actuator data (default `noise=0`) — so the metrics here are the true
> simulator quantities, not a re-echo of the command.

### How it fits together

```
planner.py                          sandbox.py                      visuals.py
TrajectoryPlanner  ── joint path ──▶ MujocoSimulator ── data/media ──▶ tracking + force plots
(roboticstoolbox, IK)               (MuJoCo physics)                 (renders, graphs)
```

- **`planner.py`** — builds the Cartesian waypoints, solves IK (`ik_LM`), and stitches
  them with quintic joint trajectories (`jtraj`) into the smooth plan.
- **`sandbox.py`** — loads the `mujoco_menagerie` UR10e scene, scales the
  position-servo gains at runtime, steps the physics, and logs commanded vs. achieved
  joint state plus actuator force.
- **`visuals.py`** — renders the MuJoCo video and draws the tracking / force plots
  above.

### Dependencies

`roboticstoolbox-python`, `spatialmath-python`, `mujoco`, `matplotlib`, `numpy`,
`imageio[ffmpeg]`, and a sibling checkout of
[`mujoco_menagerie`](https://github.com/google-deepmind/mujoco_menagerie) at
`../mujoco_menagerie`.

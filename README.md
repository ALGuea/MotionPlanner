# UR10e palletizing cell in MuJoCo

![A UR10e lifts a carton off the conveyor and stacks it on the third layer of the pallet](media/pallet_cycle.gif)

https://github.com/user-attachments/assets/4a24a6dc-76da-439c-bfe8-18f000c1e446

A UR10e palletizing cell running end-to-end in MuJoCo physics: live belt conveyor, photo-eye trigger, four-cup vacuum gripper, and torque-limited joint servos stacking 24 cartons onto a half-EUR pallet.

Kinematic plans always look clean on paper. The point here is checking what survives once real dynamics, contact forces, and joint torque limits are in the loop: how tightly the arm tracks its trajectory under load, and how heavy a carton gets before a joint saturates or lags. Every number below is measured directly from the physics simulation, not pulled from the planner.

| Baseline run (5 kg cartons, 80% rated speed) | |
| --- | --- |
| Cartons per hour | 467 (7.7 s per carton) |
| Full pallet | 24 cartons, 3 interlocked layers, 185 s |
| Placement error | ≤ 0.2 mm from target slot across all 24 cartons |
| Tracking error | 0.47 mrad (~0.03°) peak, target vs. measured joint angle |
| Peak joint torque | 62% of limit (shoulder) |
| Max carton mass | 13 kg at 80% speed, 15 kg at 50% (torque limit; the UR rating is lower, see below) |
| Collisions | 0 |

Best case by design: the simulation has perfect sensing and calibration, and the feedforward uses the simulator's own model. A real cell would show more error.

## The cell

![The palletizing cell: a UR10e on a pedestal between the infeed conveyor and the pallet](media/cell_hero.png)

- **Robot:** UR10e from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) on a 0.6 m pedestal, fitted with a four-cup vacuum plate.
- **Infeed:** Case sealer feeding a belt conveyor. A photo-eye sits 30 mm ahead of the end stop; once a carton breaks the beam, the belt runs on for 0.12 s to seat it, stops, and restarts once the arm lifts the carton clear.
- **Pallet:** Half-EUR pallet stacked 3 layers high, 8 cartons per layer (0.30 × 0.20 × 0.15 m, 5 mm slot gaps). Alternating layer orientations interlock the stack.
- **Layout:** Safety fence, control cabinet, and empty pallet stack.

## How it works

The full palletizing program is solved offline into joint trajectories, then tracked in MuJoCo physics.

- **Plan**
  - IK targets a few Cartesian waypoints per cycle: pickup, lift, and pallet placement.
  - The arm lifts straight off the belt, carries at a fixed height, and drops vertically onto the slot.
  - Blended corners keep the arm moving between moves.
- **Track**
  - The joint trajectory runs in full MuJoCo dynamics, not kinematic playback.
  - Controller: PD on position and velocity error, plus inverse-dynamics feedforward (arm dynamics + held carton mass).
  - Gravity compensation counts inside each joint's `forcerange` cap, so an overloaded joint saturates and falls behind the plan.
- **Gripper**
  - Suction seals when the plate sits square on a carton (≤ 6 mm gap, ≤ 8° tilt), through a MuJoCo `weld` constraint.
  - A weld can't drop a box mid-air, so the sweep checks peak constraint force against the cups' theoretical 434 N holding force instead.
- **Conveyor**
  - The arm waits at the pick approach until the photo-eye detects a carton.
  - At 80% speed the belt outpaces the cycle, so there's zero wait time.

The controller, per joint:

```math
\tau = \operatorname{sat}_{\tau_{\max}}\Big(
\underbrace{K_p\,(q_d - q) + K_d\,(\dot q_d - \dot q)}_{\text{PD feedback}}
+ \underbrace{M(q)\,\ddot q_d + c(q,\dot q) + J_c^{\top} m_c\,(J_c\,\ddot q_d - g)}_{\text{inverse-dynamics feedforward}}
+ \underbrace{g_{\text{arm}}(q)}_{\text{gravity comp.}}
\Big)
```

## Payload and speed sweep

One clean nominal run doesn't show the safety margin. To map the failure boundary in simulation, the sweep simulates 90 full pallets across 50%–100% speed and 2–16 kg carton mass. A run passes only if no joint hits 100% torque, every carton lands within 1 mm of its slot, every vacuum seal engages, and nothing collides.

![Peak joint torque against carton mass, and the heaviest carton at each speed](media/sweep.png)

| Speed | Max carton | Cartons per hour | Limiting joint |
| --- | --- | --- | --- |
| 50% | 15 kg | 299 | elbow |
| 60% | 14 kg | 356 | elbow |
| 70% | 14 kg | 412 | elbow |
| 80% | 13 kg | 467 | elbow |
| 90% | 12 kg | 521 | elbow |
| 100% | 11 kg | 575 | shoulder |

The UR10e is rated for 12.5 kg at the flange; subtracting the 0.77 kg vacuum plate leaves 11.7 kg for the carton. Up through 90% speed, joint torque has headroom past that rating, so the spec sheet is the binding limit. At 100% speed the dynamic load catches up and shoulder torque caps the carton at 11 kg.

Across every passing run, worst-case placement error stayed under 0.3 mm, and peak grip load stayed below 42% of the cups' theoretical 434 N holding force.

## Limits of the model

- **Gripper:** a weld constraint stands in for suction. It can't leak or drop a carton, so the sweep checks grip force instead.
- **Drives:** joints have torque caps but no motor or drive model: no speed-torque curve, current limits, or protective stops.
- **Sensing:** joint states are exact, and the feedforward uses the simulator's own model, so tracking and placement are best-case numbers.
- **Contacts:** MuJoCo's soft contact model, with one friction value for every carton.

## Earlier study: servo tracking

Scripts and plots live in [`studies/tracking/`](studies/tracking/).

This is the standalone prototype the palletizing cell grew out of: plan a joint trajectory offline on roboticstoolbox's UR10 (IK + quintic interpolation), run it through the position servos of MuJoCo's UR10e, and measure how closely the dynamics actually follow it and how much actuator torque it costs. The study compares joint angles only, so the two arms' different link lengths don't affect the results.

### Plan vs. physics

Left: pure kinematic path from `roboticstoolbox` (no dynamics). Right: the same joint trajectory executed in MuJoCo through tuned position servos.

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

Commanded joint angles (blue) vs. achieved MuJoCo `qpos` (orange). Per-joint error is RMS deviation as a percentage of that joint's travel.

![Joint tracking: kinematic trajectory vs MuJoCo physics](studies/tracking/tracking_error.png)

With tuned servo gains (`kp_scale=10`, `kv_scale=0.5`), the physics stays locked to the plan:

- **Mean absolute error:** ~0.0012 rad (0.0058 rad peak).
- **Moving joints** (pan, lift, elbow, wrist 1/3): all within ~0.4% of range. Blue and orange sit right on top of each other, with sub-degree lag.
- **`wrist_2` (1.1%):** artifact of dividing by near-zero travel (~1e-4 rad). Just noise-floor wiggle on a zoomed y-axis.

### Actuator effort and headroom

Per-joint actuator torque against MuJoCo's hard force limits (red), with percent utilization on the right axis.

![Actuator force during MuJoCo tracking](studies/tracking/joint_forces.png)

Peak load lands on the elbow at 37% of its limit — plenty of headroom to push speeds and accelerations higher before saturating anything.

| Joint           | Peak torque | Force limit | Utilization |
| --------------- | ----------- | ----------- | ----------- |
| shoulder_pan    | 46.2 Nm     | ±330 Nm     | 14%         |
| shoulder_lift   | 96.5 Nm     | ±330 Nm     | 29%         |
| elbow           | 54.9 Nm     | ±150 Nm     | 37%         |
| wrist_1         | 7.4 Nm      | ±56 Nm      | 13%         |
| wrist_2         | 0.1 Nm      | ±56 Nm      | 0%          |
| wrist_3         | 7.2 Nm      | ±56 Nm      | 13%         |

Torque scales with carried mass: shoulder and elbow haul the arm, wrists barely register.

> **Note on measurements:** The UR10e XML defines no `<sensor>` tags, so joint positions and torques come straight from `data.qpos` and `data.actuator_force`. With ideal sensors (`noise=0`), MuJoCo's `<jointpos>` and `<actuatorfrc>` sensors are just pass-throughs of those same state arrays — these are real simulated dynamics, not echoed commands.

### How it fits together

```
planner.py                          sandbox.py                      visuals.py
TrajectoryPlanner  ── joint path ──▶ MujocoSimulator ── data/media ──▶ tracking + force plots
(roboticstoolbox, IK)               (MuJoCo physics)                 (renders, graphs)
```

- **`planner.py`** — defines Cartesian waypoints, solves IK (`ik_LM`), and stitches them with quintic joint trajectories (`jtraj`).
- **`sandbox.py`** — loads the `mujoco_menagerie` UR10e scene, scales servo gains at runtime, steps the sim, and logs commanded vs. achieved state and actuator forces.
- **`visuals.py`** — renders the sim video and generates the tracking and torque plots.

### Dependencies

`roboticstoolbox-python`, `spatialmath-python`, `mujoco`, `matplotlib`, `numpy`,
`imageio[ffmpeg]`, and a sibling checkout of
[`mujoco_menagerie`](https://github.com/google-deepmind/mujoco_menagerie) at
`../mujoco_menagerie`.

import mujoco
import mujoco.viewer
import numpy as np
import time
from pathlib import Path

from planner import TrajectoryPlanner
from visuals import (
    DEFAULT_MUJOCO_CAMERA,
    MujocoVideoRecorder,
    save_force_plot,
    save_tracking_plot,
)

# mujoco_menagerie is checked out next to the repo: <repo>/../mujoco_menagerie
MENAGERIE = Path(__file__).resolve().parents[3] / 'mujoco_menagerie'
UR10E_SCENE = MENAGERIE / 'universal_robots_ur10e' / 'scene.xml'


class TrajectoryIterator:
    def __init__(self, trajectory):
        self.trajectory = trajectory
        self.index = 0
    
    def next(self):
        # Return the next control signal, or the last one if we've reached the end
        if self.index < len(self.trajectory):
            control_signal = self.trajectory[self.index]
            self.index += 1
        else:
            control_signal = self.trajectory[-1]  # Keep returning the last signal
        
        return control_signal

class MujocoSimulator:
    DEFAULT_ACTUATOR_TUNING = dict(kp_scale=10.0, kv_scale=0.5, force_scale=1.0)

    def __init__(self, model_path, actuator_tuning=None):
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        self.configure_actuators(actuator_tuning)
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)

    def configure_actuators(self, actuator_tuning=None):
        """Scale affine position-servo gains without editing the source MJCF."""
        tuning = dict(self.DEFAULT_ACTUATOR_TUNING)
        if actuator_tuning:
            tuning.update(actuator_tuning)

        kp_scale = tuning['kp_scale']
        kv_scale = tuning['kv_scale']
        force_scale = tuning['force_scale']

        base_kp = self.model.actuator_gainprm[:, 0].copy()
        base_kv = -self.model.actuator_biasprm[:, 2].copy()

        self.model.actuator_gainprm[:, 0] = base_kp * kp_scale
        self.model.actuator_biasprm[:, 1] = -base_kp * kp_scale
        self.model.actuator_biasprm[:, 2] = -base_kv * kv_scale
        self.model.actuator_forcerange[:] *= force_scale

        self.actuator_tuning = tuning

    def set_initial_conditions(self):
        pass
        # Uncomment and modify if needed:
        # self.data.qpos[:6] = np.array([0, 0, 0, 0, 0, 0])  # Example values
        # self.data.qpos[6:9] = np.array([0.1, 0.2, 0.0])    # Box position

    def run_simulation(self, trajectory, use_viewer=True, max_duration=6000, timestep=0.005):
        num_steps = int(max_duration / timestep)
        all_data = []

        trajectory_iterator = TrajectoryIterator(trajectory)  # Use the iterator

        if use_viewer:
            with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
                return self._run_with_viewer(viewer, trajectory_iterator, num_steps, timestep, all_data)
        else:
            return self._run_headless(trajectory_iterator, num_steps, timestep, all_data)

    def _run_with_viewer(self, viewer, trajectory_iterator, num_steps, timestep, all_data):
        step_counter = 0  # Use an explicit step counter
        while viewer.is_running() and step_counter < num_steps:
            step_start = time.time()

            if not self._simulation_step(trajectory_iterator, step_counter, timestep, all_data):
                break

            viewer.sync()

            time_until_next_step = timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)
            
            step_counter += 1  # Increment the step counter

        return all_data

    def _run_headless(self, trajectory_iterator, num_steps, timestep, all_data):
        step_counter = 0
        for step in range(num_steps):
            if not self._simulation_step(trajectory_iterator, step_counter, timestep, all_data):
                break
            time.sleep(timestep)
            step_counter += 1  # Increment the step counter
        return all_data

    def _simulation_step(self, trajectory_iterator, step_counter, timestep, all_data):
        current_time = self.data.time  # Keep time tracking for logging

        # Get the next control signal using the iterator
        control_signal = trajectory_iterator.next()
        self.data.ctrl[:] = control_signal

        # Debugging print statement to verify control signal and step counter
        mujoco.mj_step(self.model, self.data)

        all_data.append(self._collect_data(current_time))

        return True

    DEFAULT_CAMERA = DEFAULT_MUJOCO_CAMERA

    def record_video(self, trajectory, filename='mujoco_sim.mp4', fps=60,
                     width=1280, height=720, settle_steps=0,
                     camera=None, error_plot=None, force_plot=None):
        """Run the trajectory headless, render offscreen, and write a video file.

        Steps the physics while rendering frames with an offscreen mujoco.Renderer
        (no interactive viewer needed) and writes them to `filename` via imageio.
        Requires `imageio` with the ffmpeg plugin for `.mp4` (pip install
        'imageio[ffmpeg]'); a `.gif` extension also works. On headless machines set
        the env var MUJOCO_GL=egl (or osmesa) before launching.

        `camera` is a dict of free-camera params (azimuth, elevation, distance,
        lookat); defaults to DEFAULT_CAMERA so the viewpoint matches the kinematic
        video. `settle_steps` runs extra steps after the trajectory ends so free
        objects (e.g. a knocked sphere) finish settling on camera.

        While running, the commanded joint angles (the kinematic path fed to the
        actuators) and the achieved joint angles (MuJoCo qpos for the actuated
        joints) are logged. If `error_plot` is given, each joint's commanded
        kinematic trajectory is plotted against the sensed dynamic joint position.
        Returns the tracking log as a dict of arrays.
        """
        recorder = MujocoVideoRecorder(self.model, fps=fps, width=width,
                                       height=height, camera=camera)
        iterator = TrajectoryIterator(trajectory)

        # qpos addresses of the actuated joints, so the achieved angles line up with
        # the commanded ctrl even if the scene adds extra free bodies (e.g. a sphere).
        actuated_joints = self.model.actuator_trnid[:, 0]
        qpos_adr = self.model.jnt_qposadr[actuated_joints]

        total_steps = len(trajectory) + settle_steps

        times, commands, achieved_positions, actuator_forces, mse = [], [], [], [], []
        for step in range(total_steps):
            command = np.asarray(iterator.next(), dtype=float)
            self.data.ctrl[:] = command
            mujoco.mj_step(self.model, self.data)

            # Tracking error: commanded (kinematic path) vs achieved (physics) joints.
            achieved = self.data.qpos[qpos_adr].copy()
            times.append(self.data.time)
            commands.append(command.copy())
            achieved_positions.append(achieved)
            actuator_forces.append(self.data.actuator_force.copy())
            mse.append(float(np.mean((achieved - command) ** 2)))

            recorder.capture(self.data, step)

        recorder.save(filename, fps=fps)

        joint_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, int(joint_id))
            or f'joint_{i + 1}'
            for i, joint_id in enumerate(actuated_joints)
        ]
        command_array = np.array(commands)
        achieved_array = np.array(achieved_positions)
        joint_mse = np.mean((achieved_array - command_array) ** 2, axis=0)
        joint_range = np.ptp(command_array, axis=0)
        joint_error_percent = np.divide(
            np.sqrt(joint_mse),
            joint_range,
            out=np.zeros_like(joint_mse),
            where=joint_range > 1e-12,
        ) * 100.0
        error_log = {
            'time': np.array(times),
            'command': command_array,
            'achieved': achieved_array,
            'actuator_force': np.array(actuator_forces),
            'actuator_forcerange': self.model.actuator_forcerange.copy(),
            'mse': np.array(mse),
            'joint_mse': joint_mse,
            'joint_error_percent': joint_error_percent,
            'joint_names': joint_names,
        }
        if error_plot:
            save_tracking_plot(error_log, error_plot)
        if force_plot:
            save_force_plot(error_log, force_plot)
        return error_log

    def _collect_data(self, current_time):
        return {
            'time': current_time,
            'qpos': self.data.qpos.copy(),
            'qvel': self.data.qvel.copy(),
            # Add more data collection as needed
        }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="UR10e MuJoCo trajectory sandbox")
    parser.add_argument('--scene', default=str(UR10E_SCENE),
                        help="Path to the MuJoCo scene XML")
    parser.add_argument('--steps', type=int, default=300,
                        help="Interpolation steps between waypoints")
    parser.add_argument('--record', metavar='FILE', nargs='?', const='mujoco_sim.mp4',
                        help="Render headless and save a video to FILE (default mujoco_sim.mp4) "
                             "instead of opening the interactive viewer")
    parser.add_argument('--settle-steps', type=int, default=0,
                        help="Extra physics steps to record after the trajectory ends "
                             "(lets free objects settle on camera)")
    parser.add_argument('--error-plot', metavar='FILE', nargs='?', const='tracking_error.png',
                        help="Save per-joint kinematic vs MuJoCo tracking plots "
                             "(default tracking_error.png); only applies with --record")
    parser.add_argument('--force-plot', metavar='FILE', nargs='?', const='joint_forces.png',
                        help="Save per-joint actuator torque plots "
                             "(default joint_forces.png); only applies with --record")
    parser.add_argument('--azimuth', type=float, default=MujocoSimulator.DEFAULT_CAMERA['azimuth'],
                        help="Camera azimuth (degrees)")
    parser.add_argument('--elevation', type=float, default=MujocoSimulator.DEFAULT_CAMERA['elevation'],
                        help="Camera elevation (degrees)")
    parser.add_argument('--distance', type=float, default=MujocoSimulator.DEFAULT_CAMERA['distance'],
                        help="Camera distance from the lookat point")
    parser.add_argument('--actuator-kp-scale', type=float,
                        default=MujocoSimulator.DEFAULT_ACTUATOR_TUNING['kp_scale'],
                        help="Scale factor for position actuator stiffness")
    parser.add_argument('--actuator-kv-scale', type=float,
                        default=MujocoSimulator.DEFAULT_ACTUATOR_TUNING['kv_scale'],
                        help="Scale factor for position actuator velocity damping")
    parser.add_argument('--actuator-force-scale', type=float,
                        default=MujocoSimulator.DEFAULT_ACTUATOR_TUNING['force_scale'],
                        help="Scale factor for actuator force limits")
    args = parser.parse_args()

    # Initialize planner and generate trajectory
    # The UR10e scene has 6 actuators and no gripper, so keep the trajectory 6-DOF.
    planner = TrajectoryPlanner(steps=args.steps, use_gripper=False)
    q_trajectory = planner.generate_smooth_trajectory()

    # Initialize MuJoCo simulation
    actuator_tuning = dict(kp_scale=args.actuator_kp_scale,
                           kv_scale=args.actuator_kv_scale,
                           force_scale=args.actuator_force_scale)
    simulator = MujocoSimulator(args.scene, actuator_tuning=actuator_tuning)
    simulator.set_initial_conditions()

    if args.record:
        print(f"Recording simulation to {args.record}...")
        camera = dict(azimuth=args.azimuth, elevation=args.elevation,
                      distance=args.distance)
        simulator.record_video(q_trajectory, filename=args.record,
                               settle_steps=args.settle_steps,
                               camera=camera, error_plot=args.error_plot,
                               force_plot=args.force_plot)
    else:
        print("Running simulation with viewer...")
        simulator.run_simulation(q_trajectory, use_viewer=True)

if __name__ == "__main__":
    main()

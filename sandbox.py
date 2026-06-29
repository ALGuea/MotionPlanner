import mujoco
import mujoco.viewer
import numpy as np
import time
from planner import TrajectoryPlanner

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
    def __init__(self, model_path):
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)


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

    # Default free-camera pose, matching the scene's <global azimuth/elevation> and
    # <statistic center>. Shared with the planner so both videos use one viewpoint.
    DEFAULT_CAMERA = dict(azimuth=300.0, elevation=-20.0, distance=2.5,
                          lookat=(0.2, 0.0, 0.4))

    def record_video(self, trajectory, filename='mujoco_sim.mp4', fps=60,
                     width=1280, height=720, settle_steps=0,
                     camera=None, error_plot=None):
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
        actuators) and the achieved joint angles (what physics produces) are logged.
        If `error_plot` is given, an MSE-over-time graph of the two is saved there.
        Returns the error log as a dict of arrays.
        """
        import imageio

        # The scene's default offscreen framebuffer may be smaller than the
        # requested resolution; enlarge it so the Renderer can allocate.
        self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, width)
        self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, height)

        renderer = mujoco.Renderer(self.model, height=height, width=width)
        cam = self._make_camera(camera)
        iterator = TrajectoryIterator(trajectory)

        # qpos addresses of the actuated joints, so the achieved angles line up with
        # the commanded ctrl even if the scene adds extra free bodies (e.g. a sphere).
        actuated_joints = self.model.actuator_trnid[:, 0]
        qpos_adr = self.model.jnt_qposadr[actuated_joints]

        timestep = self.model.opt.timestep
        render_every = max(1, round((1.0 / fps) / timestep))
        total_steps = len(trajectory) + settle_steps

        frames = []
        times, mse = [], []
        for step in range(total_steps):
            command = np.asarray(iterator.next(), dtype=float)
            self.data.ctrl[:] = command
            mujoco.mj_step(self.model, self.data)

            # Tracking error: commanded (kinematic path) vs achieved (physics) joints.
            achieved = self.data.qpos[qpos_adr]
            times.append(self.data.time)
            mse.append(float(np.mean((achieved - command) ** 2)))

            if step % render_every == 0:
                renderer.update_scene(self.data, camera=cam)
                frames.append(renderer.render())

        renderer.close()
        imageio.mimsave(filename, frames, fps=fps)
        print(f"Saved MuJoCo simulation video to {filename} ({len(frames)} frames)")

        error_log = {'time': np.array(times), 'mse': np.array(mse)}
        if error_plot:
            self._save_error_plot(error_log['time'], error_log['mse'], error_plot)
        return error_log

    def _make_camera(self, camera):
        """Build an MjvCamera from a params dict (falling back to DEFAULT_CAMERA)."""
        params = dict(self.DEFAULT_CAMERA)
        if camera:
            params.update(camera)
        cam = mujoco.MjvCamera()
        cam.azimuth = params['azimuth']
        cam.elevation = params['elevation']
        cam.distance = params['distance']
        cam.lookat[:] = params['lookat']
        return cam

    def _save_error_plot(self, times, mse, filename):
        """Save an MSE-over-time graph of physics-sim vs kinematic-path tracking."""
        import matplotlib
        matplotlib.use('Agg')  # headless-safe; just writes the file
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(times, mse, color='tab:red', linewidth=1.5)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Joint MSE (rad$^2$)')
        ax.set_title('Tracking error: physics sim vs kinematic path')
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(filename, dpi=120)
        plt.close(fig)
        print(f"Saved tracking-error plot to {filename}")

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
    parser.add_argument('--scene', default='../mujoco_menagerie/universal_robots_ur10e/scene.xml',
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
                        help="Save an MSE-over-time graph of physics vs kinematic path "
                             "(default tracking_error.png); only applies with --record")
    parser.add_argument('--azimuth', type=float, default=MujocoSimulator.DEFAULT_CAMERA['azimuth'],
                        help="Camera azimuth (degrees)")
    parser.add_argument('--elevation', type=float, default=MujocoSimulator.DEFAULT_CAMERA['elevation'],
                        help="Camera elevation (degrees)")
    parser.add_argument('--distance', type=float, default=MujocoSimulator.DEFAULT_CAMERA['distance'],
                        help="Camera distance from the lookat point")
    args = parser.parse_args()

    # Initialize planner and generate trajectory
    # The UR10e scene has 6 actuators and no gripper, so keep the trajectory 6-DOF.
    planner = TrajectoryPlanner(steps=args.steps, use_gripper=False)
    q_trajectory = planner.generate_smooth_trajectory()

    # Initialize MuJoCo simulation
    simulator = MujocoSimulator(args.scene)
    simulator.set_initial_conditions()

    if args.record:
        print(f"Recording simulation to {args.record}...")
        camera = dict(azimuth=args.azimuth, elevation=args.elevation,
                      distance=args.distance)
        simulator.record_video(q_trajectory, filename=args.record,
                               settle_steps=args.settle_steps,
                               camera=camera, error_plot=args.error_plot)
    else:
        print("Running simulation with viewer...")
        simulator.run_simulation(q_trajectory, use_viewer=True)

if __name__ == "__main__":
    main()

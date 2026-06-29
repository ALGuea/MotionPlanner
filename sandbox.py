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

    def record_video(self, trajectory, filename='mujoco_sim.mp4', fps=60,
                     width=1280, height=720, camera=-1, settle_steps=0):
        """Run the trajectory headless, render offscreen, and write a video file.

        Steps the physics while rendering frames with an offscreen mujoco.Renderer
        (no interactive viewer needed) and writes them to `filename` via imageio.
        Requires `imageio` with the ffmpeg plugin for `.mp4` (pip install
        'imageio[ffmpeg]'); a `.gif` extension also works. On headless machines set
        the env var MUJOCO_GL=egl (or osmesa) before launching.

        `settle_steps` lets the sim run extra steps after the trajectory ends so any
        free-floating objects (e.g. a knocked sphere) finish settling on camera.
        """
        import imageio

        # The scene's default offscreen framebuffer may be smaller than the
        # requested resolution; enlarge it so the Renderer can allocate.
        self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, width)
        self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, height)

        renderer = mujoco.Renderer(self.model, height=height, width=width)
        iterator = TrajectoryIterator(trajectory)

        timestep = self.model.opt.timestep
        render_every = max(1, round((1.0 / fps) / timestep))
        total_steps = len(trajectory) + settle_steps

        frames = []
        for step in range(total_steps):
            self.data.ctrl[:] = iterator.next()
            mujoco.mj_step(self.model, self.data)
            if step % render_every == 0:
                renderer.update_scene(self.data, camera=camera)
                frames.append(renderer.render())

        renderer.close()
        imageio.mimsave(filename, frames, fps=fps)
        print(f"Saved MuJoCo simulation video to {filename} ({len(frames)} frames)")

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
        simulator.record_video(q_trajectory, filename=args.record,
                               settle_steps=args.settle_steps)
    else:
        print("Running simulation with viewer...")
        simulator.run_simulation(q_trajectory, use_viewer=True)

if __name__ == "__main__":
    main()

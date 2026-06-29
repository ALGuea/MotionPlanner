import roboticstoolbox as rtb
from spatialmath import SE3
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def draw_axes(ax, length=0.3):
    # Draw x-axis (red)
    ax.plot([0, length], [0, 0], [0, 0], 'r', linewidth=2)
    # Draw y-axis (green)
    ax.plot([0, 0], [0, length], [0, 0], 'g', linewidth=2)
    # Draw z-axis (blue)
    ax.plot([0, 0], [0, 0], [0, length], 'b', linewidth=2)

class TrajectoryPlanner:
    def __init__(self, steps=200, use_gripper=False):
        self.robot = rtb.models.UR10()
        self.steps = steps  # Number of steps between waypoints
        self.use_gripper = use_gripper  # Option to add the 7th joint (gripper)

    def generate_smooth_trajectory(self):
        # Define a custom starting pose (in radians)
        q_start = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0])

        # Set the robot to the starting configuration
        self.robot.q = q_start

        # Get the current end-effector position (start point)
        T_start = self.robot.fkine(q_start)

        trajectory = []
        delta_z = 0.25  # Vertical movement
        delta_y = 0.45  # Horizontal movement

        # Generate trajectory points with gripper states
        trajectory = [
            (T_start, 0),  # Start with gripper off
            (T_start * SE3.Tx(delta_z), 1),  # Move vertically and turn gripper on
            (T_start, 1),  # Gripper remains on
            (T_start * SE3.Ty(delta_y), 1),  # Move horizontally, gripper on
            (T_start * SE3.Ty(delta_y) * SE3.Tx(delta_z), 0),  # Move diagonally, gripper off
            (T_start * SE3.Ty(delta_y), 0),  # Move horizontally, gripper off
            (T_start, 0)  # Back to start position and turn gripper off
        ]

        # Calculate inverse kinematics for each point
        q_trajectory = []
        q_current = q_start
        gripper_states = []

        for T, gripper in trajectory:
            sol = self.robot.ik_LM(T, q0=q_current)
            if sol[0] is not None:
                q_trajectory.append(sol[0])
                q_current = sol[0]
                gripper_states.append(gripper)  # Store the gripper state (on/off)
            else:
                print(f"Warning: No IK solution found for point {len(q_trajectory)+1}")
                q_trajectory.append(q_current if q_trajectory else q_start)
                gripper_states.append(gripper)  # Keep the same gripper state

        # Generate a smooth joint space trajectory
        smooth_trajectory = []
        smooth_gripper = []

        for i in range(len(q_trajectory) - 1):
            traj = rtb.jtraj(q_trajectory[i], q_trajectory[i+1], self.steps)  # Use the steps parameter
            smooth_trajectory.extend(traj.q.tolist())
            # Interpolate gripper state (hold it constant between points)
            smooth_gripper.extend([gripper_states[i]] * self.steps)

        # Add the 7th joint if `use_gripper` is set to True
        if self.use_gripper:
            extended_trajectory = self.add_gripper(smooth_trajectory, smooth_gripper)
        else:
            extended_trajectory = smooth_trajectory

        return extended_trajectory

    def add_gripper(self, trajectory, gripper_states):
        extended_trajectory = []
        for q, gripper in zip(trajectory, gripper_states):
            # Append the 7th joint value (gripper state) to the trajectory
            extended_trajectory.append(np.append(q, gripper))

        return extended_trajectory

    def plot_trajectory(self, trajectory):
        # Create a 3D plot of the trajectory
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        # Extract x, y, z coordinates from the trajectory
        x, y, z = [], [], []
        for q in trajectory:
            T = self.robot.fkine(q[:6])  # Only use the first 6 joints for plotting
            x.append(T.t[0])
            y.append(T.t[1])
            z.append(T.t[2])

        # Plot the smooth trajectory
        ax.plot(x, y, z, 'b-', linewidth=2, label='Smooth Trajectory')

        # Set labels and title
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('End-Effector Trajectory')
        ax.legend()

        plt.show()

    def animate_trajectory(self, smooth_trajectory):
        # Visualize the trajectory
        env = rtb.backends.PyPlot.PyPlot()
        env.launch()
        env.add(self.robot)

        # Add world frame
        draw_axes(env.ax)

        # Animate the smooth trajectory
        for q in smooth_trajectory:
            self.robot.q = q[:6]  # Animate using the first 6 joints
            env.step(0.05)

        print("Animation complete. Close the plot window to exit.")

    def save_trajectory_video(self, smooth_trajectory, filename='kinematic_path.gif',
                              dt=0.05, max_frames=200, elev=20.0, azim=300.0,
                              xlim=(-0.8, 1.0), ylim=(-1.0, 0.8), zlim=(0.0, 1.4),
                              width=1280, height=720, dpi=100):
        """Animate the kinematic path with the PyPlot backend and save it to a GIF.

        Captures each rendered frame from the figure's RGBA buffer and writes the
        animation with Pillow. We do the capture/save ourselves rather than using
        roboticstoolbox's built-in ``movie=`` argument, which calls
        ``canvas.tostring_rgb()`` — a method removed in matplotlib >= 3.10.

        The trajectory is subsampled to at most ``max_frames`` configurations to keep
        the GIF a reasonable size and the render time short. ``elev``/``azim`` set the
        matplotlib 3D viewpoint to match the MuJoCo recording's camera (its azimuth /
        -elevation) so the two demo videos line up. ``xlim``/``ylim``/``zlim`` fix the
        axes: the PyPlot backend otherwise autoscales to the arm each step, which zooms
        erratically (and degenerately at the near-vertical start pose).
        """
        from PIL import Image

        # Subsample so a long, dense trajectory doesn't produce a huge GIF.
        stride = max(1, len(smooth_trajectory) // max_frames)
        configs = smooth_trajectory[::stride]

        env = rtb.backends.PyPlot.PyPlot()
        env.launch()
        env.fig.set_dpi(dpi)
        env.fig.set_size_inches(width / dpi, height / dpi, forward=True)
        env.add(self.robot)
        draw_axes(env.ax)

        def set_view():
            # Reassert after env.step(), which re-autoscales and resets the view.
            ax = env.ax
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_zlim(*zlim)
            # Box aspect proportional to the ranges gives equal unit scaling.
            ax.set_box_aspect((xlim[1] - xlim[0], ylim[1] - ylim[0], zlim[1] - zlim[0]))
            ax.view_init(elev=elev, azim=azim)

        frames = []
        for qi in configs:
            self.robot.q = np.asarray(qi)[:6]  # animate using the first 6 joints
            env.step(dt)
            set_view()
            env.fig.canvas.draw()
            buf = np.asarray(env.fig.canvas.buffer_rgba())
            frames.append(Image.fromarray(buf[..., :3].copy()))  # drop alpha

        frames[0].save(filename, save_all=True, append_images=frames[1:],
                       duration=int(dt * 1000), loop=0)
        print(f"Saved kinematic path video to {filename} ({len(frames)} frames)")

        # Tk can raise while tearing down the window; the GIF is already saved.
        try:
            env.close()
        except Exception:
            pass

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="UR10 kinematic trajectory planner")
    parser.add_argument('--steps', type=int, default=500,
                        help="Interpolation steps between waypoints")
    parser.add_argument('--video', metavar='FILE', nargs='?', const='kinematic_path.gif',
                        help="Save the kinematic animation to FILE (default kinematic_path.gif) "
                             "instead of opening interactive plots")
    parser.add_argument('--elev', type=float, default=20.0,
                        help="Camera elevation for the saved video (degrees)")
    parser.add_argument('--azim', type=float, default=300.0,
                        help="Camera azimuth for the saved video (degrees), matching the "
                             "MuJoCo recording")
    parser.add_argument('--width', type=int, default=1280,
                        help="Pixel width for the saved kinematic GIF")
    parser.add_argument('--height', type=int, default=720,
                        help="Pixel height for the saved kinematic GIF")
    args = parser.parse_args()

    # You can pass the number of steps and use_gripper when creating the planner
    planner = TrajectoryPlanner(steps=args.steps, use_gripper=False)
    smooth_trajectory = planner.generate_smooth_trajectory()

    if args.video:
        planner.save_trajectory_video(smooth_trajectory, filename=args.video,
                                      elev=args.elev, azim=args.azim,
                                      width=args.width, height=args.height)
    else:
        planner.plot_trajectory(smooth_trajectory)
        planner.animate_trajectory(smooth_trajectory)
        print("Trajectory generation, plotting, and animation complete.")

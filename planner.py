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

if __name__ == "__main__":
    # You can pass the number of steps and use_gripper when creating the planner
    planner = TrajectoryPlanner(steps=500, use_gripper=True)  # Set use_gripper to True to add the 7th joint
    smooth_trajectory = planner.generate_smooth_trajectory()
    planner.plot_trajectory(smooth_trajectory)
    planner.animate_trajectory(smooth_trajectory)
    print("Trajectory generation, plotting, and animation complete.")

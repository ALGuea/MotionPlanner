import roboticstoolbox as rtb
from spatialmath import SE3
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Toggle for path plotting
PLOT_PATH = False  # Set to False to disable path plotting

def draw_axes(ax, length=0.3):
    # Draw x-axis (red)
    ax.plot([0, length], [0, 0], [0, 0], 'r', linewidth=2)
    # Draw y-axis (green)
    ax.plot([0, 0], [0, length], [0, 0], 'g', linewidth=2)
    # Draw z-axis (blue)
    ax.plot([0, 0], [0, 0], [0, length], 'b', linewidth=2)

# Create the robot model
robot = rtb.models.UR10()

# Define a custom starting pose (in radians)
q_start = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0])

# Set the robot to the starting configuration
robot.q = q_start

# Get the current end-effector position (start point)
T_start = robot.fkine(q_start)
print("Start point:")
print(T_start)

trajectory = []
delta_z = 0.25  # Vertical movement
delta_y = 0.45  # Horizontal movement

# 1. Start point
trajectory.append(T_start)

# 2. Move down to pick
T_pick_down = T_start * SE3.Tx(delta_z)
trajectory.append(T_pick_down)

# 3. Move back up after picking
trajectory.append(T_start)

# 4. Move to place position
T_place = T_start * SE3.Ty(delta_y)
trajectory.append(T_place)

# 5. Move down to place
T_place_down = T_place * SE3.Tx(delta_z)
trajectory.append(T_place_down)

# 6. Move back up after placing
trajectory.append(T_place)

# 7. Move back to original start
trajectory.append(T_start)

# Print the trajectory points
for i, T in enumerate(trajectory):
    print(f"\nPoint {i+1}:")
    print(T)

# Calculate inverse kinematics for each point
q_trajectory = []
q_current = q_start  # Start with the initial configuration

for T in trajectory:
    sol = robot.ik_LM(T, q0=q_current)  # Use current config as initial guess
    if sol[0] is not None:
        q_trajectory.append(sol[0])
        q_current = sol[0]  # Update current configuration
    else:
        print(f"Warning: No IK solution found for point {len(q_trajectory)+1}")
        if q_trajectory:
            q_trajectory.append(q_trajectory[-1])  # Repeat last valid configuration
        else:
            q_trajectory.append(q_start)  # Use start configuration if no valid solution yet

# Generate a smooth joint space trajectory
smooth_trajectory = []
steps = 50  # Number of steps between each waypoint

for i in range(len(q_trajectory) - 1):
    traj = rtb.jtraj(q_trajectory[i], q_trajectory[i+1], steps)
    smooth_trajectory.extend(traj.q.tolist())

# Visualize the trajectory
env = rtb.backends.PyPlot.PyPlot()
env.launch()
env.add(robot)

# Add world frame
draw_axes(env.ax)

# Animate the smooth trajectory
for q in smooth_trajectory:
    robot.q = q
    env.step(0.05)

print("Animation complete. Close the plot window to exit.")

# Print the start and end joint configurations
print("\nStarting joint configuration:")
print(q_start)
print("\nFinal joint configuration:")
print(smooth_trajectory[-1])

if PLOT_PATH:
    # Create a 3D plot of the trajectory
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Extract x, y, z coordinates from the smooth trajectory
    x = []
    y = []
    z = []
    for q in smooth_trajectory:
        T = robot.fkine(q)
        x.append(T.t[0])
        y.append(T.t[1])
        z.append(T.t[2])

    # Plot the smooth trajectory
    ax.plot(x, y, z, 'b-', linewidth=2, label='Smooth Trajectory')

    # Plot the original waypoints
    waypoints_x = [T.t[0] for T in trajectory]
    waypoints_y = [T.t[1] for T in trajectory]
    waypoints_z = [T.t[2] for T in trajectory]
    ax.plot(waypoints_x, waypoints_y, waypoints_z, 'ro', markersize=6, label='Waypoints')

    # Add labels for each waypoint
    for i, (xi, yi, zi) in enumerate(zip(waypoints_x, waypoints_y, waypoints_z)):
        ax.text(xi, yi, zi, f'P{i+1}', fontsize=10)

    # Set labels and title
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('End-Effector Trajectory')
    ax.legend()

    # Show the plot
    plt.show()

env.hold()
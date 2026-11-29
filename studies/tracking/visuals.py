import numpy as np


DEFAULT_MUJOCO_CAMERA = dict(
    azimuth=300.0,
    elevation=-20.0,
    distance=2.5,
    lookat=(0.2, 0.0, 0.4),
)

DEFAULT_KINEMATIC_CAMERA = dict(
    elev=20.0,
    azim=300.0,
    xlim=(-0.8, 1.0),
    ylim=(-1.0, 0.8),
    zlim=(0.0, 1.4),
    width=1280,
    height=720,
    dpi=100,
)


def draw_axes(ax, length=0.3):
    ax.plot([0, length], [0, 0], [0, 0], 'r', linewidth=2)
    ax.plot([0, 0], [0, length], [0, 0], 'g', linewidth=2)
    ax.plot([0, 0], [0, 0], [0, length], 'b', linewidth=2)


def save_kinematic_path_gif(robot, trajectory, filename='kinematic_path.gif',
                            dt=0.05, max_frames=200, camera=None):
    import roboticstoolbox as rtb
    from PIL import Image

    params = dict(DEFAULT_KINEMATIC_CAMERA)
    if camera:
        params.update(camera)

    stride = max(1, len(trajectory) // max_frames)
    configs = trajectory[::stride]

    env = rtb.backends.PyPlot.PyPlot()
    env.launch()
    env.fig.set_dpi(params['dpi'])
    env.fig.set_size_inches(
        params['width'] / params['dpi'],
        params['height'] / params['dpi'],
        forward=True,
    )
    env.add(robot)
    draw_axes(env.ax)

    def set_view():
        ax = env.ax
        xlim, ylim, zlim = params['xlim'], params['ylim'], params['zlim']
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_zlim(*zlim)
        ax.set_box_aspect((xlim[1] - xlim[0], ylim[1] - ylim[0], zlim[1] - zlim[0]))
        ax.view_init(elev=params['elev'], azim=params['azim'])

    frames = []
    for qi in configs:
        robot.q = np.asarray(qi)[:6]
        env.step(dt)
        set_view()
        env.fig.canvas.draw()
        buf = np.asarray(env.fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(buf[..., :3].copy()))

    frames[0].save(filename, save_all=True, append_images=frames[1:],
                   duration=int(dt * 1000), loop=0)
    print(f"Saved kinematic path video to {filename} ({len(frames)} frames)")

    try:
        env.close()
    except Exception:
        pass


def make_mujoco_camera(camera=None):
    import mujoco

    params = dict(DEFAULT_MUJOCO_CAMERA)
    if camera:
        params.update(camera)

    cam = mujoco.MjvCamera()
    cam.azimuth = params['azimuth']
    cam.elevation = params['elevation']
    cam.distance = params['distance']
    cam.lookat[:] = params['lookat']
    return cam


class MujocoVideoRecorder:
    def __init__(self, model, fps=60, width=1280, height=720, camera=None):
        import mujoco

        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height)

        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.camera = make_mujoco_camera(camera)
        self.render_every = max(1, round((1.0 / fps) / model.opt.timestep))
        self.frames = []

    def capture(self, data, step):
        if step % self.render_every == 0:
            self.renderer.update_scene(data, camera=self.camera)
            self.frames.append(self.renderer.render())

    def save(self, filename, fps):
        import imageio

        self.renderer.close()
        imageio.mimsave(filename, self.frames, fps=fps)
        print(f"Saved MuJoCo simulation video to {filename} ({len(self.frames)} frames)")


def save_tracking_plot(error_log, filename):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    times = error_log['time']
    commands = error_log['command']
    achieved = error_log['achieved']
    forces = error_log['actuator_force']
    joint_error_percent = error_log['joint_error_percent']
    joint_names = error_log['joint_names']

    joint_count = commands.shape[1]
    rows = int(np.ceil(joint_count / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(12, 2.8 * rows), sharex=True)
    axes = np.asarray(axes).reshape(-1)

    for i in range(joint_count):
        ax = axes[i]
        ax.plot(times, commands[:, i], color='tab:blue', linewidth=1.4,
                label='Kinematic trajectory')
        ax.plot(times, achieved[:, i], color='tab:orange', linewidth=1.2,
                linestyle='--', label='MuJoCo sensed position')
        peak_force = float(np.max(np.abs(forces[:, i])))
        ax.set_title(
            f'{joint_names[i] or f"Joint {i + 1}"} '
            f'(error: {joint_error_percent[i]:.1f}%, peak: {peak_force:.1f} Nm)'
        )
        ax.set_ylabel('Position (rad)')
        ax.ticklabel_format(useOffset=False)
        ax.grid(True, alpha=0.3)

    for ax in axes[joint_count:]:
        ax.set_visible(False)

    for ax in axes[-2:]:
        if ax.get_visible():
            ax.set_xlabel('Time (s)')

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle('Joint tracking: kinematic trajectory vs MuJoCo physics', y=0.985)
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.955),
               ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(filename, dpi=120)
    plt.close(fig)
    print(f"Saved joint tracking plot to {filename}")


def save_force_plot(error_log, filename):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    times = error_log['time']
    forces = error_log['actuator_force']
    force_limits = error_log['actuator_forcerange'][:, 1]
    joint_names = error_log['joint_names']

    joint_count = forces.shape[1]
    rows = int(np.ceil(joint_count / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(12, 2.8 * rows), sharex=True)
    axes = np.asarray(axes).reshape(-1)

    for i in range(joint_count):
        ax = axes[i]
        abs_peak = float(np.max(np.abs(forces[:, i])))
        utilization = abs_peak / force_limits[i] * 100.0
        ax.plot(times, forces[:, i], color='tab:purple', linewidth=1.3)
        ax.axhline(force_limits[i], color='tab:red', linestyle='--', linewidth=0.9)
        ax.axhline(-force_limits[i], color='tab:red', linestyle='--', linewidth=0.9)
        ax.set_title(
            f'{joint_names[i] or f"Joint {i + 1}"} '
            f'(peak: {abs_peak:.1f} Nm, {utilization:.0f}% limit)'
        )
        ax.set_ylabel('Torque (Nm)')
        ax.grid(True, alpha=0.3)

        utilization_axis = ax.secondary_yaxis(
            'right',
            functions=(
                lambda torque, limit=force_limits[i]: torque / limit * 100.0,
                lambda percent, limit=force_limits[i]: percent / 100.0 * limit,
            ),
        )
        utilization_axis.set_ylabel('Limit (%)')

    for ax in axes[joint_count:]:
        ax.set_visible(False)

    for ax in axes[-2:]:
        if ax.get_visible():
            ax.set_xlabel('Time (s)')

    fig.suptitle('Actuator force during MuJoCo tracking', y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(filename, dpi=120)
    plt.close(fig)
    print(f"Saved actuator force plot to {filename}")

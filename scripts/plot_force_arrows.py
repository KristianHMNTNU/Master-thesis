# Script to show the thruster forces as arrows on the
# vessel seen from above, from the same ros2 bag as scripts/plot_allocation.py.
#
# Run from ~/master_ws, in a terminal where ROS2 and the venv are sourced:
#   python3 scripts/plot_force_arrows.py bags/<name>             snapshots chosen automatically
#   python3 scripts/plot_force_arrows.py bags/<name> 9.5 19.5    snapshots at these times [s]
#
# Automatic snapshots: one at the end of each constant, nonzero tau_cmd,
# when the forces have had time to settle.
#
# The vessel is fixed in the figure, x (forward) up and y (starboard) to the right.
# Each thruster arrow is the force on the vessel, at the thruster position, in
# direction alpha. The arrows in the middle are the total force (X, Y), from the
# simulator (solid) and tau_cmd (dashed). The hull is only a sketch around the
# thruster positions.
#
# The snapshots are made at the text width of the report, with the command and
# the time as title. The gif also shows X, Y and N as text in each frame.
#
# Saved in scripts/plots/<name>/: force_arrows.gif, force_snapshots.png and .pdf

import os
import sys
import yaml
import numpy as np
import matplotlib
matplotlib.use("Agg")   # only save files, do not open windows
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.animation import FuncAnimation, PillowWriter

from plot_allocation import read_bag, get_topic, TEXT_WIDTH

NAMES = ["tunnel", "port", "starboard"]
FORCE_SCALE = 0.8   # arrow length [m] per N
FRAME_DT = 0.1      # time between frames in the gif [s]
FPS = 20            # frames per second in the gif, 20 * 0.1 s = 2x real time

# Sketch of the hull, points (x, y) [m]
HULL = np.array([[-0.55, -0.15], [0.25, -0.15], [0.55, 0.0], [0.25, 0.15], [-0.55, 0.15]])

# Limits of the plot, y horizontal and x vertical [m]
Y_LIM = (-0.5, 0.5)
X_LIM = (-0.8, 0.8)


def thruster_positions():
    # (l_x, l_y) of each thruster, read from the simulator config so they are the same
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "src", "master_sim", "config", "voyager.yaml")
    with open(path) as file:
        params = yaml.safe_load(file)["/**"]["ros__parameters"]["thrusters"]
    return {name: (params[name]["l_x"], params[name]["l_y"]) for name in NAMES}


def load(data):
    # Actual thrust f and angle alpha, in the order of NAMES
    t_thr, thr = get_topic(data, "/simulator/thrusters")
    names = list(thr[0].name)
    order = [names.index(name) for name in NAMES]
    f = np.array([m.effort for m in thr])[:, order]
    alpha = np.array([m.position for m in thr])[:, order]

    # Total force from the simulator, and the commanded force
    t_sim, sim = get_topic(data, "/simulator/tau")
    tau_sim = np.array([[m.wrench.force.x, m.wrench.force.y, m.wrench.torque.z] for m in sim])
    t_cmd, cmd = get_topic(data, "/control/tau_cmd")
    tau_cmd = np.array([[m.force.x, m.force.y, m.torque.z] for m in cmd])

    return {"t_thr": t_thr, "f": f, "alpha": alpha,
            "t_sim": t_sim, "tau_sim": tau_sim,
            "t_cmd": t_cmd, "tau_cmd": tau_cmd}


def latest(t, times, values, default):
    # The latest value at time t, or default before the first message
    k = np.searchsorted(times, t, side="right") - 1
    return values[k] if k >= 0 else default


def state_at(d, t):
    return {"f": latest(t, d["t_thr"], d["f"], np.zeros(3)),
            "alpha": latest(t, d["t_thr"], d["alpha"], np.zeros(3)),
            "tau_sim": latest(t, d["t_sim"], d["tau_sim"], np.zeros(3)),
            "tau_cmd": latest(t, d["t_cmd"], d["tau_cmd"], np.zeros(3))}


def fmt(value):
    # Two decimals, and no minus sign on values that round to zero
    return f"{value:.2f}" if abs(value) >= 0.005 else "0.00"


def arrow(ax, x, y, F_x, F_y, color, style="-"):
    # Arrow from (x, y) along (F_x, F_y), drawn with y to the right and x up.
    # Forces close to zero are skipped, otherwise only an arrow head is drawn.
    if np.hypot(F_x, F_y) < 0.005:
        return
    ax.annotate("", xy=(y + FORCE_SCALE * F_y, x + FORCE_SCALE * F_x), xytext=(y, x),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5, linestyle=style,
                                mutation_scale=10, shrinkA=0, shrinkB=0))


def legend_handles():
    return [Line2D([], [], color="C0", lw=1.5, label="thruster force"),
            Line2D([], [], color="C3", lw=1.5, label="total, simulator"),
            Line2D([], [], color="k", lw=1.5, ls="--", label=r"total, $\tau_{\mathrm{cmd}}$")]


def draw(ax, pos, s):
    # The vessel and the arrows at one time, used both in the snapshots and the gif
    ax.clear()

    # Hull and thruster positions
    ax.fill(HULL[:, 1], HULL[:, 0], facecolor="lightgray", edgecolor="gray")
    for name in NAMES:
        l_x, l_y = pos[name]
        ax.plot(l_y, l_x, "ko", ms=3)

    # Force from each thruster, in direction alpha
    for i, name in enumerate(NAMES):
        l_x, l_y = pos[name]
        f, alpha = s["f"][i], s["alpha"][i]
        arrow(ax, l_x, l_y, f * np.cos(alpha), f * np.sin(alpha), "C0")

    # Total force on the vessel, from the simulator and commanded
    tau, cmd = s["tau_sim"], s["tau_cmd"]
    arrow(ax, 0.0, 0.0, tau[0], tau[1], "C3")
    arrow(ax, 0.0, 0.0, cmd[0], cmd[1], "k", style="--")

    ax.set_xlim(*Y_LIM)
    ax.set_ylim(*X_LIM)
    ax.set_xticks([-0.4, 0.0, 0.4])
    ax.set_aspect("equal")
    ax.set_xlabel("y [m]")
    ax.grid(True, alpha=0.3)


def command_text(cmd):
    # The nonzero parts of tau_cmd, for the title of a snapshot
    parts = []
    for value, name, unit in zip(cmd, ["X", "Y", "N"], ["N", "N", "Nm"]):
        if abs(value) >= 0.005:
            parts.append(f"${name} = {value:.2f}$ {unit}")
    return ", ".join(parts) or "zero command"


def snapshot_times(d):
    # End of each constant, nonzero tau_cmd, minus 0.5 s
    t_cmd, tau_cmd = d["t_cmd"], d["tau_cmd"]
    t_end = d["t_thr"][-1]
    times = []
    start = 0
    for k in range(1, len(t_cmd) + 1):
        if k == len(t_cmd) or not np.allclose(tau_cmd[k], tau_cmd[start]):
            t_stop = t_cmd[k] if k < len(t_cmd) else t_end
            if np.any(tau_cmd[start] != 0):
                times.append(t_stop - 0.5)
            start = k
    return times


def save_snapshots(d, pos, times, out_dir):
    fig, axes = plt.subplots(1, len(times), figsize=(TEXT_WIDTH, 3.9), sharey=True, squeeze=False)
    for j, t in enumerate(times):
        ax = axes[0, j]
        s = state_at(d, t)
        draw(ax, pos, s)
        ax.set_title(f"{command_text(s['tau_cmd'])}\n$t = {t:.1f}$ s", fontsize=9)
    axes[0, 0].set_ylabel("x [m]")

    # One legend for all panels, below them
    fig.legend(handles=legend_handles(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"force_snapshots.{ext}"))
    print(f"saved {os.path.join(out_dir, 'force_snapshots')}.png and .pdf")


def draw_gif_frame(ax, pos, s, t):
    draw(ax, pos, s)
    ax.set_ylabel("x [m]")
    tau, cmd = s["tau_sim"], s["tau_cmd"]
    text = (f"t = {t:.1f} s\n"
            f"X = {fmt(tau[0])} N   (cmd {fmt(cmd[0])})\n"
            f"Y = {fmt(tau[1])} N   (cmd {fmt(cmd[1])})\n"
            f"N = {fmt(tau[2])} Nm  (cmd {fmt(cmd[2])})")
    ax.text(0.03, 0.98, text, transform=ax.transAxes, va="top", family="monospace", fontsize=7)


def save_gif(d, pos, out_dir):
    frames = np.arange(0.0, d["t_thr"][-1], FRAME_DT)
    print(f"making gif with {len(frames)} frames, this can take a minute")
    fig, ax = plt.subplots(figsize=(4.2, 6.0))
    fig.legend(handles=legend_handles(), loc="lower center", ncol=2, frameon=False)

    # Draw the first frame before the layout is set, so the axis labels get room
    draw_gif_frame(ax, pos, state_at(d, 0.0), 0.0)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    anim = FuncAnimation(fig, lambda t: draw_gif_frame(ax, pos, state_at(d, t), t), frames=frames)
    path = os.path.join(out_dir, "force_arrows.gif")
    anim.save(path, writer=PillowWriter(fps=FPS))
    print(f"saved {path}")


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python3 scripts/plot_force_arrows.py bags/<name> [t1 t2 ...]")
    bag = sys.argv[1].rstrip("/")

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots", os.path.basename(bag))
    os.makedirs(out_dir, exist_ok=True)

    d = load(read_bag(bag))
    pos = thruster_positions()

    # Snapshot times from the command line, or chosen from tau_cmd
    times = [float(t) for t in sys.argv[2:]] or snapshot_times(d)
    if times:
        print("snapshots at t = " + ", ".join(f"{t:.1f}" for t in times) + " s")
        save_snapshots(d, pos, times, out_dir)
    else:
        print("no nonzero tau_cmd found, no snapshots")

    save_gif(d, pos, out_dir)


if __name__ == "__main__":
    main()

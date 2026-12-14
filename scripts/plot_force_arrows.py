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
# simulator (solid) and tau_cmd (dashed). The moment N is written as text.
# The hull is only a sketch around the thruster positions.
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

from plot_allocation import read_bag, get_topic

NAMES = ["tunnel", "port", "starboard"]
FORCE_SCALE = 0.4   # arrow length [m] per N
FRAME_DT = 0.1      # time between frames in the gif [s]
FPS = 20            # frames per second in the gif, 20 * 0.1 s = 2x real time

# Sketch of the hull, points (x, y) [m]
HULL = np.array([[-0.55, -0.15], [0.25, -0.15], [0.55, 0.0], [0.25, 0.15], [-0.55, 0.15]])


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


def arrow(ax, x, y, F_x, F_y, color, style="-"):
    # Arrow from (x, y) along (F_x, F_y), drawn with y to the right and x up.
    # Forces close to zero are skipped, otherwise only an arrow head is drawn.
    if np.hypot(F_x, F_y) < 0.005:
        return
    ax.annotate("", xy=(y + FORCE_SCALE * F_y, x + FORCE_SCALE * F_x), xytext=(y, x),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2, linestyle=style,
                                mutation_scale=15, shrinkA=0, shrinkB=0))


def draw(ax, pos, s, t, legend=True):
    ax.clear()

    # Hull and thruster positions
    ax.fill(HULL[:, 1], HULL[:, 0], facecolor="lightgray", edgecolor="gray")
    for name in NAMES:
        l_x, l_y = pos[name]
        ax.plot(l_y, l_x, "ko", ms=4)

    # Force from each thruster, in direction alpha
    for i, name in enumerate(NAMES):
        l_x, l_y = pos[name]
        f, alpha = s["f"][i], s["alpha"][i]
        arrow(ax, l_x, l_y, f * np.cos(alpha), f * np.sin(alpha), "C0")

    # Total force on the vessel, from the simulator and commanded
    tau, cmd = s["tau_sim"], s["tau_cmd"]
    arrow(ax, 0.0, 0.0, tau[0], tau[1], "C3")
    arrow(ax, 0.0, 0.0, cmd[0], cmd[1], "k", style="--")

    text = (f"t = {t:.1f} s\n"
            f"X = {tau[0]:.2f} N   (cmd {cmd[0]:.2f})\n"
            f"Y = {tau[1]:.2f} N   (cmd {cmd[1]:.2f})\n"
            f"N = {tau[2]:.2f} Nm  (cmd {cmd[2]:.2f})")
    ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", family="monospace", fontsize=8)

    if legend:
        ax.legend(handles=[Line2D([], [], color="C0", lw=2, label="thruster force"),
                           Line2D([], [], color="C3", lw=2, label="total, simulator"),
                           Line2D([], [], color="k", lw=2, ls="--", label=r"total, $\tau_{cmd}$")],
                  loc="lower right", fontsize=8)

    ax.set_xlim(-0.8, 0.8)
    ax.set_ylim(-0.9, 0.9)
    ax.set_aspect("equal")
    ax.set_xlabel("y [m]")
    ax.set_ylabel("x [m]")
    ax.grid(True, alpha=0.3)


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
    fig, axes = plt.subplots(1, len(times), figsize=(4 * len(times), 4.8), squeeze=False)
    for j, t in enumerate(times):
        draw(axes[0, j], pos, state_at(d, t), t, legend=(j == 0))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"force_snapshots.{ext}"))
    print(f"saved {os.path.join(out_dir, 'force_snapshots')}.png and .pdf")


def save_gif(d, pos, out_dir):
    frames = np.arange(0.0, d["t_thr"][-1], FRAME_DT)
    print(f"making gif with {len(frames)} frames, this can take a minute")
    fig, ax = plt.subplots(figsize=(5, 5.5))
    anim = FuncAnimation(fig, lambda t: draw(ax, pos, state_at(d, t), t), frames=frames)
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

# Script to plot a test of the kinematic controller from a
# ros2 bag, recorded with the whole chain running and a target sent on
# /voyager/guidance/target.
#
# Run from ~/master_ws, in a terminal where ROS2 and the venv are sourced:
#   python3 scripts/plot_kinematic.py bags/<name>
#
# Time zero is the first message on nu_d, which the kinematic controller sends
# as soon as it has a target.
#
# Topics that must be in the bag:
#   /voyager/guidance/target     target position and heading (Pose2D)
#   /voyager/guidance/nu_d       desired velocity from the kinematic controller
#   /voyager/measurement/odom    true position, heading and velocity from the simulator
#   /voyager/control/tau_cmd     force and moment from the velocity controller
#   /voyager/simulator/tau       force and moment the thrusters actually give
# Optional:
#   /voyager/observer/odom       estimated velocity, drawn dotted if it is in the bag
#
# Saved in scripts/plots/<name>/:
#   kin_path       the path seen from above, with the heading every ARROW_EVERY seconds
#   kin_pose       north, east and heading against time, with the target
#   kin_velocity   desired, true and (if recorded) estimated velocity
#   kin_forces     commanded (solid) and actual (dashed) force and moment

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")   # only save files, do not open windows
import matplotlib.pyplot as plt

from plot_allocation import read_bag, get_topic, save, TEXT_WIDTH
from plot_observer import odom_arrays, stamp_times, remove_spikes

ARROW_EVERY = 10.0    # [s] time between the heading arrows in kin_path
ARROW_LENGTH = 0.3    # [m]


def wrench(msgs):
    return np.array([[m.force.x, m.force.y, m.torque.z] for m in msgs])


def load(bag):
    data = read_bag(bag)

    # Time zero at the first desired velocity from the kinematic controller
    t_d, nu_d_msgs = get_topic(data, "/guidance/nu_d")
    nu_d = np.array([[m.linear.x, m.linear.y, m.angular.z] for m in nu_d_msgs])
    t0 = t_d[0]

    # The last target that was sent
    _, targets = get_topic(data, "/guidance/target")
    target = np.array([targets[-1].x, targets[-1].y, targets[-1].theta])

    # True pose and velocity, without the single wrong messages (see plot_observer.py)
    t, meas = get_topic(data, "/measurement/odom")
    t = stamp_times(t, meas)
    eta, nu = odom_arrays(meas)
    t, eta, nu = remove_spikes(t, eta, nu)

    # Estimated velocity from the observer, only if it was recorded
    t_hat, nu_hat = None, None
    if len(data.get("/voyager/observer/odom", ([], []))[1]) > 0:
        t_hat, obs = data["/voyager/observer/odom"]
        t_hat = stamp_times(t_hat, obs)
        eta_hat, nu_hat = odom_arrays(obs)
        t_hat, eta_hat, nu_hat = remove_spikes(t_hat, eta_hat, nu_hat)
        t_hat = t_hat - t0

    t_cmd, cmd = get_topic(data, "/control/tau_cmd")
    t_sim, sim = get_topic(data, "/simulator/tau")

    return {"name": os.path.basename(bag.rstrip("/")), "target": target,
            "t_d": t_d - t0, "nu_d": nu_d,
            "t": t - t0, "eta": eta, "nu": nu,
            "t_hat": t_hat, "nu_hat": nu_hat,
            "t_cmd": t_cmd - t0, "tau_cmd": wrench(cmd),
            "t_sim": t_sim - t0, "tau_sim": np.array([[m.wrench.force.x, m.wrench.force.y, m.wrench.torque.z]
                                                      for m in sim])}


def heading_arrows(ax, north, east, psi, color, label):
    # In NED, north is up and east is to the right, psi is measured clockwise from north
    ax.quiver(east, north, ARROW_LENGTH * np.sin(psi), ARROW_LENGTH * np.cos(psi), color=color,
              angles="xy", scale_units="xy", scale=1, width=0.004, label=label)


def plot_path(d, out_dir):
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 3.2))
    after = d["t"] >= 0.0
    north, east, psi = d["eta"][after, 0], d["eta"][after, 1], d["eta"][after, 2]
    ax.plot(east, north, color="C0", label="path")

    # Heading every ARROW_EVERY seconds
    t = d["t"][after]
    idx = [np.argmin(np.abs(t - ti)) for ti in np.arange(0.0, t[-1], ARROW_EVERY)]
    heading_arrows(ax, north[idx], east[idx], psi[idx], "C0", f"heading every {ARROW_EVERY:.0f} s")

    n_t, e_t, psi_t = d["target"]
    ax.plot(e_t, n_t, "x", color="k", ms=7, label="target")
    heading_arrows(ax, np.array([n_t]), np.array([e_t]), np.array([psi_t]), "k", "target heading")

    # The arrows are not part of the automatic limits, so the arrow tips are added
    # as invisible points
    all_east = np.concatenate([east, east[idx] + ARROW_LENGTH * np.sin(psi[idx]),
                               [e_t, e_t + ARROW_LENGTH * np.sin(psi_t)]])
    all_north = np.concatenate([north, north[idx] + ARROW_LENGTH * np.cos(psi[idx]),
                                [n_t, n_t + ARROW_LENGTH * np.cos(psi_t)]])
    ax.plot(all_east, all_north, ls="none")
    ax.margins(0.1)
    ax.set_aspect("equal", adjustable="datalim")

    ax.set_xlabel("East [m]")
    ax.set_ylabel("North [m]")
    ax.grid(True)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    save(fig, out_dir, "kin_path")


def plot_pose(d, out_dir):
    labels = ["North [m]", "East [m]", r"$\psi$ [deg]"]
    true = d["eta"].copy()
    true[:, 2] = np.rad2deg(np.unwrap(true[:, 2]))
    target = d["target"].copy()
    target[2] = np.rad2deg(target[2])

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(TEXT_WIDTH, 4.8))
    for i, ax in enumerate(axes):
        ax.plot(d["t"], true[:, i], color="C0", label="true")
        ax.axhline(target[i], color="k", ls="--", label="target")
        ax.set_ylabel(labels[i])
        ax.grid(True)
    axes[0].legend()
    axes[-1].set_xlabel("Time [s]")
    axes[-1].set_xlim(left=-2.0)
    save(fig, out_dir, "kin_pose")


def plot_velocity(d, out_dir):
    labels = ["u [m/s]", "v [m/s]", "r [deg/s]"]
    scale = [1.0, 1.0, np.rad2deg(1.0)]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(TEXT_WIDTH, 4.8))
    for i, ax in enumerate(axes):
        ax.plot(d["t_d"], scale[i] * d["nu_d"][:, i], color="k", ls="--", label="desired")
        ax.plot(d["t"], scale[i] * d["nu"][:, i], color="C0", label="true")
        if d["nu_hat"] is not None:
            ax.plot(d["t_hat"], scale[i] * d["nu_hat"][:, i], color="C0", ls=":", lw=1.0, label="estimated")
        ax.set_ylabel(labels[i])
        ax.grid(True)
    axes[0].legend()
    axes[-1].set_xlabel("Time [s]")
    axes[-1].set_xlim(left=-2.0)
    save(fig, out_dir, "kin_velocity")


def plot_forces(d, out_dir):
    labels = ["X [N]", "Y [N]", "N [Nm]"]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(TEXT_WIDTH, 4.8))
    for i, ax in enumerate(axes):
        ax.plot(d["t_cmd"], d["tau_cmd"][:, i], color="C0", label="commanded")
        ax.plot(d["t_sim"], d["tau_sim"][:, i], color="C1", ls="--", lw=0.8, label="actual")
        ax.set_ylabel(labels[i])
        ax.grid(True)
    axes[0].legend()
    axes[-1].set_xlabel("Time [s]")
    axes[-1].set_xlim(left=-2.0)
    save(fig, out_dir, "kin_forces")


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 scripts/plot_kinematic.py bags/<name>")
    bag = sys.argv[1]

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots",
                           os.path.basename(bag.rstrip("/")))
    os.makedirs(out_dir, exist_ok=True)

    d = load(bag)
    plot_path(d, out_dir)
    plot_pose(d, out_dir)
    plot_velocity(d, out_dir)
    plot_forces(d, out_dir)


if __name__ == "__main__":
    main()

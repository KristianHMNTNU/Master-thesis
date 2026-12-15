# Script to plot a test of the velocity controller from one
# or more ros2 bags, recorded with the whole chain running and scripts/nu_d_steps.py
# sending the desired velocity.
#
# Run from ~/master_ws, in a terminal where ROS2 and the venv are sourced:
#   python3 scripts/plot_velocity.py bags/<name>
#   python3 scripts/plot_velocity.py bags/<pi bag> bags/<mrac bag>   PI and MRAC in the same figures
#
# Time zero is when nu_d_steps.py started, found from the first nonzero step in nu_d,
# so several bags line up even if the recording started a bit late.
#
# Topics that must be in the bag:
#   /voyager/guidance/nu_d       desired velocity
#   /voyager/measurement/odom    true velocity from the simulator
#   /voyager/control/tau_cmd     force and moment from the velocity controller
#   /voyager/simulator/tau       force and moment the thrusters actually give
# Optional:
#   /voyager/observer/odom       estimated velocity, drawn dotted if it is in the bag
#
# Saved in scripts/plots/<name of the first bag>/:
#   vel_tracking   desired, true and (if recorded) estimated velocity
#   vel_forces     commanded (solid) and actual (dashed) force and moment

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")   # only save files, do not open windows
import matplotlib.pyplot as plt

from plot_allocation import read_bag, get_topic, save, TEXT_WIDTH
from plot_observer import odom_arrays, stamp_times, remove_spikes
from nu_d_steps import STEPS

# Start time of the first nonzero step in nu_d_steps.py
FIRST_STEP = next(start for start, values in STEPS if any(values))

COLORS = ["C0", "C1", "C2", "C3"]


def wrench(msgs):
    return np.array([[m.force.x, m.force.y, m.torque.z] for m in msgs])


def load(bag):
    data = read_bag(bag)

    # Time zero where nu_d_steps.py started, FIRST_STEP before the first nonzero step
    t_d, nu_d_msgs = get_topic(data, "/guidance/nu_d")
    nu_d = np.array([[m.linear.x, m.linear.y, m.angular.z] for m in nu_d_msgs])
    t0 = t_d[np.argmax(np.any(nu_d != 0, axis=1))] - FIRST_STEP

    # True velocity from the simulator, without the single wrong messages (see plot_observer.py)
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

    return {"name": os.path.basename(bag.rstrip("/")),
            "t_d": t_d - t0, "nu_d": nu_d,
            "t": t - t0, "nu": nu,
            "t_hat": t_hat, "nu_hat": nu_hat,
            "t_cmd": t_cmd - t0, "tau_cmd": wrench(cmd),
            "t_sim": t_sim - t0, "tau_sim": np.array([[m.wrench.force.x, m.wrench.force.y, m.wrench.torque.z]
                                                      for m in sim])}


def plot_tracking(runs, out_dir):
    labels = ["u [m/s]", "v [m/s]", "r [deg/s]"]
    scale = [1.0, 1.0, np.rad2deg(1.0)]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(TEXT_WIDTH, 4.8))
    for i, ax in enumerate(axes):
        d = runs[0]
        ax.step(d["t_d"], scale[i] * d["nu_d"][:, i], where="post", color="k", ls="--", label="desired")
        for d, color in zip(runs, COLORS):
            ax.plot(d["t"], scale[i] * d["nu"][:, i], color=color, label=f"{d['name']}, true")
            if d["nu_hat"] is not None:
                ax.plot(d["t_hat"], scale[i] * d["nu_hat"][:, i], color=color, ls=":", lw=1.0,
                        label=f"{d['name']}, estimated")
        ax.set_ylabel(labels[i])
        ax.grid(True)
    axes[0].legend(fontsize=7)
    axes[-1].set_xlabel("Time [s]")
    axes[-1].set_xlim(left=-2.0)
    save(fig, out_dir, "vel_tracking")


def plot_forces(runs, out_dir):
    labels = ["X [N]", "Y [N]", "N [Nm]"]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(TEXT_WIDTH, 4.8))
    for i, ax in enumerate(axes):
        for d, color in zip(runs, COLORS):
            ax.plot(d["t_cmd"], d["tau_cmd"][:, i], color=color, label=f"{d['name']}, commanded")
            ax.plot(d["t_sim"], d["tau_sim"][:, i], color=color, ls="--", lw=0.8, label=f"{d['name']}, actual")
        ax.set_ylabel(labels[i])
        ax.grid(True)
    axes[0].legend(fontsize=7)
    axes[-1].set_xlabel("Time [s]")
    axes[-1].set_xlim(left=-2.0)
    save(fig, out_dir, "vel_forces")


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python3 scripts/plot_velocity.py bags/<name> [bags/<name2> ...]")
    bags = sys.argv[1:]

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots",
                           os.path.basename(bags[0].rstrip("/")))
    os.makedirs(out_dir, exist_ok=True)

    runs = [load(bag) for bag in bags]
    plot_tracking(runs, out_dir)
    plot_forces(runs, out_dir)


if __name__ == "__main__":
    main()

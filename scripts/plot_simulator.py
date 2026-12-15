# Script to plot a test of the simulator alone, with fixed
# thruster commands sent from the terminal and no controller or allocation.
#
# Run from ~/master_ws, in a terminal where ROS2, the venv and install/ are sourced
# (install/ is needed for master_sim.thruster_model):
#   python3 scripts/plot_simulator.py bags/<name>
#
# Topics that must be in the bag:
#   /voyager/thrusters/command      u and alpha sent from the terminal
#   /voyager/simulator/thrusters    actual alpha, omega and f of each thruster
#   /voyager/simulator/tau          force and moment from the thrusters
#   /voyager/measurement/odom       velocity of the vessel
#
# The desired omega_d and alpha_d are computed from the command with the same
# function as in the simulator (command_to_setpoint), so u = 0 keeps the angle.
#
# Saved in scripts/plots/<name>/:
#   sim_thrusters   omega and alpha of each thruster, actual and desired
#   sim_steps       zoom on the largest step in alpha and the largest step up in omega
#   sim_vessel      force and moment from the thrusters, and the velocity of the vessel
# Gray areas are the times when at least one thruster has u != 0.

import os
import sys
import yaml
import numpy as np
import matplotlib
matplotlib.use("Agg")   # only save files, do not open windows
import matplotlib.pyplot as plt

from plot_allocation import read_bag, get_topic, save, TEXT_WIDTH
from master_sim.thruster_model import command_to_setpoint

NAMES = ["tunnel", "port", "starboard"]
AZIMUTHS = ["port", "starboard"]
COLORS = {"tunnel": "C0", "port": "C1", "starboard": "C2"}


def simulator_config():
    # Thruster parameters and the order of the command message, from the simulator config
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "src", "master_sim", "config", "voyager.yaml")
    with open(path) as file:
        params = yaml.safe_load(file)["/**"]["ros__parameters"]
    return params["thrusters"], params["u_order"], params["alpha_order"]


def latest_index(t, times):
    # Index of the latest message at time t, or -1 before the first message
    return np.searchsorted(times, t, side="right") - 1


def load(data):
    thrusters, u_order, alpha_order = simulator_config()

    # Actual state of each thruster, in the order of NAMES
    t, thr = get_topic(data, "/simulator/thrusters")
    names = list(thr[0].name)
    order = [names.index(name) for name in NAMES]
    omega = np.array([m.velocity for m in thr])[:, order]
    alpha = np.array([m.position for m in thr])[:, order]

    # Command from the terminal, [u..., alpha...] in the order from the config
    t_cmd, cmd = get_topic(data, "/thrusters/command")
    command = np.array([m.data for m in cmd])

    # Desired values at each thruster sample, from the latest command
    omega_d = np.zeros_like(omega)
    alpha_d = alpha.copy()
    u = np.zeros_like(omega)
    for k in range(len(t)):
        j = latest_index(t[k], t_cmd)
        if j < 0:
            continue
        for i, name in enumerate(NAMES):
            u[k, i] = command[j, u_order.index(name)]
            alpha_cmd = command[j, len(u_order) + alpha_order.index(name)] if name in alpha_order else alpha[k, i]
            alpha_d[k, i], omega_d[k, i] = command_to_setpoint(u[k, i], alpha_cmd, alpha[k, i], thrusters[name])

    # Force and moment from the thrusters, and the velocity of the vessel
    t_tau, sim = get_topic(data, "/simulator/tau")
    tau = np.array([[m.wrench.force.x, m.wrench.force.y, m.wrench.torque.z] for m in sim])
    t_nu, odom = get_topic(data, "/measurement/odom")
    nu = np.array([[m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.angular.z]
                   for m in odom])

    # The simulator wraps alpha to [-pi, pi), so 180 deg can show up as -180 deg.
    # For the plots, the actual angle is unwrapped in time so it has no jumps, and the
    # desired angle is drawn within 180 deg of it. The angles are the same, only drawn
    # without the jumps of 360 deg.
    alpha = np.unwrap(alpha, axis=0)
    alpha_d = alpha + np.angle(np.exp(1j * (alpha_d - alpha)))

    return {"t": t, "omega": omega, "omega_d": omega_d, "alpha": alpha, "alpha_d": alpha_d, "u": u,
            "t_tau": t_tau, "tau": tau, "t_nu": t_nu, "nu": nu}


def shade_active(ax, d):
    # Gray where at least one thruster has u != 0
    active = np.any(d["u"] != 0, axis=1)
    edges = np.flatnonzero(np.diff(active.astype(int)))
    starts = list(d["t"][edges[~active[edges]] + 1]) if len(edges) else []
    stops = list(d["t"][edges[active[edges]] + 1]) if len(edges) else []
    if active[0]:
        starts.insert(0, d["t"][0])
    if active[-1]:
        stops.append(d["t"][-1])
    for t0, t1 in zip(starts, stops):
        ax.axvspan(t0, t1, color="0.9", zorder=0)


def plot_thrusters(d, out_dir):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(TEXT_WIDTH, 4.2))

    for i, name in enumerate(NAMES):
        axes[0].plot(d["t"], d["omega"][:, i], color=COLORS[name], label=name)
        axes[0].plot(d["t"], d["omega_d"][:, i], color=COLORS[name], ls="--")
    axes[0].set_ylabel(r"$\omega$ [rad/s]")
    axes[0].legend(ncol=3)

    for name in AZIMUTHS:
        i = NAMES.index(name)
        axes[1].plot(d["t"], np.rad2deg(d["alpha"][:, i]), color=COLORS[name], label=name)
        axes[1].plot(d["t"], np.rad2deg(d["alpha_d"][:, i]), color=COLORS[name], ls="--")
    axes[1].set_ylabel(r"$\alpha$ [deg]")
    axes[1].legend(ncol=2)

    for ax in axes:
        shade_active(ax, d)
        ax.grid(True)
    axes[-1].set_xlabel("Time [s]")
    axes[0].set_title("Actual (solid) and desired (dashed)", fontsize=9)
    save(fig, out_dir, "sim_thrusters")


def largest_increase(t, values):
    # Time and column of the largest increase between two samples in any column
    jumps = np.diff(values, axis=0)
    k, i = np.unravel_index(np.argmax(jumps), jumps.shape)
    return t[k + 1], i


def plot_steps(d, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.6))
    before, after = 0.5, 2.5   # [s] shown before and after the step

    # Largest step in alpha_d among the azimuths (wrapped, so 179 -> -179 deg is small)
    az = [NAMES.index(name) for name in AZIMUTHS]
    jumps = np.abs(np.angle(np.exp(1j * np.diff(d["alpha_d"][:, az], axis=0))))
    k, j = np.unravel_index(np.argmax(jumps), jumps.shape)
    t0, i = d["t"][k + 1], az[j]
    window = (d["t"] > t0 - before) & (d["t"] < t0 + after)
    name = NAMES[i]
    axes[0].plot(d["t"][window] - t0, np.rad2deg(d["alpha"][window, i]), color=COLORS[name], label="actual")
    axes[0].plot(d["t"][window] - t0, np.rad2deg(d["alpha_d"][window, i]), color="k", ls="--", label="desired")
    axes[0].set_title(f"Angle, {name} azimuth", fontsize=9)
    axes[0].set_ylabel(r"$\alpha$ [deg]")

    # Largest step up in omega_d among all thrusters
    t0, i = largest_increase(d["t"], d["omega_d"])
    window = (d["t"] > t0 - before) & (d["t"] < t0 + after)
    name = NAMES[i]
    axes[1].plot(d["t"][window] - t0, d["omega"][window, i], color=COLORS[name], label="actual")
    axes[1].plot(d["t"][window] - t0, d["omega_d"][window, i], color="k", ls="--", label="desired")
    axes[1].set_title(f"Propeller speed, {name}", fontsize=9)
    axes[1].set_ylabel(r"$\omega$ [rad/s]")

    for ax in axes:
        ax.set_xlabel("Time from step [s]")
        ax.grid(True)
        ax.legend()
    save(fig, out_dir, "sim_steps")


def plot_vessel(d, out_dir):
    fig, axes = plt.subplots(3, 2, sharex=True, figsize=(TEXT_WIDTH, 4.8))
    tau_labels = ["X [N]", "Y [N]", "N [Nm]"]
    nu_labels = ["u [m/s]", "v [m/s]", "r [rad/s]"]
    for row in range(3):
        axes[row, 0].plot(d["t_tau"], d["tau"][:, row], color="C3")
        axes[row, 0].set_ylabel(tau_labels[row])
        axes[row, 1].plot(d["t_nu"], d["nu"][:, row], color="C0")
        axes[row, 1].set_ylabel(nu_labels[row])
    axes[0, 0].set_title("Force and moment from the thrusters", fontsize=9)
    axes[0, 1].set_title("Velocity of the vessel", fontsize=9)
    for ax in axes.flat:
        shade_active(ax, d)
        ax.grid(True)
    for ax in axes[-1]:
        ax.set_xlabel("Time [s]")
    save(fig, out_dir, "sim_vessel")


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 scripts/plot_simulator.py bags/<name>")
    bag = sys.argv[1].rstrip("/")

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots", os.path.basename(bag))
    os.makedirs(out_dir, exist_ok=True)

    d = load(read_bag(bag))
    plot_thrusters(d, out_dir)
    plot_steps(d, out_dir)
    plot_vessel(d, out_dir)


if __name__ == "__main__":
    main()

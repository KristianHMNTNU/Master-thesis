# Script to plot a test of the thrust allocation node from
# a ros2 bag recorded while the node runs together with the simulator.
#
# Run from ~/master_ws, in a terminal where ROS2 and the venv are sourced:
#   python3 scripts/plot_allocation.py bags/<name>
#
# Topics that must be in the bag:
#   /voyager/control/tau_cmd        commanded force, sent from the terminal
#   /voyager/simulator/tau          force the simulator actually applies
#   /voyager/thrusters/command      u and alpha from the allocation node
#   /voyager/simulator/thrusters    actual alpha, omega and f of each thruster
#   /voyager/measurement/odom       velocity of the vessel
#
# The plots are saved as png and pdf in scripts/plots/<name>/.

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")   # only save files, do not open windows
import matplotlib.pyplot as plt
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

NS = "/voyager"

# The figures are made at the text width of the report (150 mm = 5.9 in) and are
# included at that width, so the font sizes below are the sizes in the report.
TEXT_WIDTH = 5.9   # [in]
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8})


def read_bag(path):
    # Returns {topic: (t, msgs)}, t is the receive time [s] from the start of the bag
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))

    # Message type of each topic, for example geometry_msgs/msg/Wrench
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}

    data = {name: ([], []) for name in types}
    while reader.has_next():
        topic, raw, t = reader.read_next()
        msg = deserialize_message(raw, get_message(types[topic]))
        data[topic][0].append(t * 1e-9)
        data[topic][1].append(msg)

    # Time from the first message in the bag
    t0 = min(times[0] for times, _ in data.values() if times)
    return {name: (np.array(times) - t0, msgs) for name, (times, msgs) in data.items()}


def get_topic(data, name):
    # Stop with a clear message if a topic is missing or empty
    topic = NS + name
    if topic not in data or len(data[topic][1]) == 0:
        sys.exit(f"No messages on {topic} in the bag, record it as well")
    return data[topic]


def save(fig, out_dir, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"))
    print(f"saved {os.path.join(out_dir, name)}.png and .pdf")


def plot_forces(data, out_dir):
    # Commanded force (held between messages, like in the node) and the force from the simulator
    t_cmd, cmd = get_topic(data, "/control/tau_cmd")
    tau_cmd = np.array([[m.force.x, m.force.y, m.torque.z] for m in cmd])

    t_sim, sim = get_topic(data, "/simulator/tau")
    tau_sim = np.array([[m.wrench.force.x, m.wrench.force.y, m.wrench.torque.z] for m in sim])

    labels = ["X [N]", "Y [N]", "N [Nm]"]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(TEXT_WIDTH, 4.8))
    for i, ax in enumerate(axes):
        ax.step(t_cmd, tau_cmd[:, i], where="post", linestyle="--", label=r"$\tau_{cmd}$")
        ax.plot(t_sim, tau_sim[:, i], label="simulator")
        ax.set_ylabel(labels[i])
        ax.grid(True)
    axes[0].legend()
    axes[-1].set_xlabel("Time [s]")
    save(fig, out_dir, "forces")


def plot_thrusters(data, out_dir):
    # Command from the allocation node: [u_tunnel, u_port, u_stb, alpha_port, alpha_stb]
    t_cmd, cmd = get_topic(data, "/thrusters/command")
    command = np.array([m.data for m in cmd])

    # Actual state from the simulator, in the order given by msg.name
    t_thr, thr = get_topic(data, "/simulator/thrusters")
    names = list(thr[0].name)
    f = np.array([m.effort for m in thr])
    alpha = np.array([m.position for m in thr])

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(TEXT_WIDTH, 5.6))

    # Actual thrust of each thruster
    for name in ["tunnel", "port", "starboard"]:
        axes[0].plot(t_thr, f[:, names.index(name)], label=name)
    axes[0].set_ylabel("f [N]")

    # Commanded u of each thruster
    for j, name in enumerate(["tunnel", "port", "starboard"]):
        axes[1].plot(t_cmd, command[:, j], label=name)
    axes[1].set_ylabel("u [-]")

    # Commanded (dashed) and actual angle of the azimuths
    for j, name in enumerate(["port", "starboard"]):
        line, = axes[2].plot(t_thr, np.rad2deg(alpha[:, names.index(name)]), label=name)
        axes[2].plot(t_cmd, np.rad2deg(command[:, 3 + j]), linestyle="--", color=line.get_color(),
                     label=f"{name} command")
    axes[2].set_ylabel(r"$\alpha$ [deg]")

    axes[0].legend(ncol=3)
    axes[1].legend(ncol=3)
    axes[2].legend(ncol=2)
    for ax in axes:
        ax.grid(True)
    axes[-1].set_xlabel("Time [s]")
    save(fig, out_dir, "thrusters")


def plot_velocity(data, out_dir):
    # Velocity of the vessel in the body frame, to see that it moves the right way
    t, odom = get_topic(data, "/measurement/odom")
    nu = np.array([[m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.angular.z]
                   for m in odom])

    labels = ["u [m/s]", "v [m/s]", "r [rad/s]"]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(TEXT_WIDTH, 4.8))
    for i, ax in enumerate(axes):
        ax.plot(t, nu[:, i])
        ax.set_ylabel(labels[i])
        ax.grid(True)
    axes[-1].set_xlabel("Time [s]")
    save(fig, out_dir, "velocity")


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 scripts/plot_allocation.py bags/<name>")
    bag = sys.argv[1].rstrip("/")

    # One folder of plots per bag, named after the bag
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots", os.path.basename(bag))
    os.makedirs(out_dir, exist_ok=True)

    data = read_bag(bag)
    plot_forces(data, out_dir)
    plot_thrusters(data, out_dir)
    plot_velocity(data, out_dir)


if __name__ == "__main__":
    main()

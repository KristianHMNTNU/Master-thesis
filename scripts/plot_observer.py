# Script to plot a test of the observer node from a ros2 bag
# recorded with the simulator, the thrust allocation and the observer running.
#
# Run from ~/master_ws, in a terminal where ROS2 and the venv are sourced:
#   python3 scripts/plot_observer.py bags/<name>
#
# Topics that must be in the bag:
#   /voyager/measurement/odom   measured position and heading, and the true velocity
#   /voyager/observer/odom      estimated position, heading and velocity
#   /voyager/observer/bias      estimated bias
#   /voyager/control/tau_cmd    commanded force, also the input to the observer
#
# The simulator has no measurement noise, and its velocity is the true velocity.
#
# Expected bias at constant speed and heading. With all time derivatives zero,
# the observer equations (with z = R^T y_tilde, since the gains commute with R) give
#   nu_hat = nu - L1 z
#   0 = -D0 nu_hat + Tb L3 z + tau + L2 z
# so (D0 L1 + Tb L3 + L2) z = D0 nu - tau, and b = R(psi) Tb L3 z.
# D0 nu - tau is the model error the bias has to explain. Because of the finite
# Tb, the bias takes most of it, and a small part stays in the position error and
# in nu_hat. D0, L1, L2, L3 and Tb are read from src/master_control/config/voyager.yaml,
# and nu is the true velocity from the simulator. Only valid at constant speed.
#
# Saved in scripts/plots/<name>/:
#   obs_position   measured and estimated position and heading, and the error
#   obs_velocity   true and estimated velocity, and the error
#   obs_bias       estimated bias, and the expected bias at constant speed if SHOW_EXPECTED

import os
import sys
import yaml
import numpy as np
import matplotlib
matplotlib.use("Agg")   # only save files, do not open windows
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

from plot_allocation import read_bag, get_topic, save, TEXT_WIDTH

# Draw the expected bias from the steady state of the observer equations (see the top
# of the file) as a dashed line in obs_bias. Off for the preproject report.
SHOW_EXPECTED = False


def observer_config():
    # D0 and the observer gains as matrices, from the config of the observer node
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "src", "master_control", "config", "voyager.yaml")
    with open(path) as file:
        params = yaml.safe_load(file)
    D0 = np.array(params["/**"]["ros__parameters"]["D0"]).reshape(3, 3)
    obs = params["/**/observer"]["ros__parameters"]
    L1, L2, L3, Tb = (np.diag(obs[key]) for key in ["L1", "L2", "L3", "Tb"])
    return D0, L1, L2, L3, Tb


def wrap(angle):
    # Wraps an angle to [-pi, pi)
    return (angle + np.pi) % (2 * np.pi) - np.pi


def odom_arrays(msgs):
    # eta = [x, y, psi] and nu = [u, v, r] from Odometry messages
    eta = np.array([[m.pose.pose.position.x, m.pose.pose.position.y,
                     Rotation.from_quat([m.pose.pose.orientation.x, m.pose.pose.orientation.y,
                                         m.pose.pose.orientation.z, m.pose.pose.orientation.w]).as_euler("xyz")[2]]
                    for m in msgs])
    nu = np.array([[m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.angular.z]
                   for m in msgs])
    return eta, nu


def stamp_times(t_receive, msgs):
    # Times from the header stamps, set when each message was made. The receive
    # times in the bag vary by a few ms, which shows up as noise in the errors.
    # The stamps are moved by the median delay, so they share the time axis with
    # the other topics.
    stamps = np.array([m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec for m in msgs])
    return stamps - np.median(stamps - t_receive)


def remove_spikes(t, eta, nu):
    # A few single messages in the bag hold the state from about 1.2 s later than
    # their neighbours, probably because the clock in WSL jumps. The vessel cannot
    # move 5 cm or turn 1 deg in one time step, so a sample that jumps that far away
    # and straight back is removed.
    step_pos = np.hypot(np.diff(eta[:, 0]), np.diff(eta[:, 1]))
    step_psi = np.abs(wrap(np.diff(eta[:, 2])))
    jump = (step_pos > 0.05) | (step_psi > np.deg2rad(1.0))
    bad = np.zeros(len(t), dtype=bool)
    bad[1:-1] = jump[:-1] & jump[1:]
    if np.any(bad):
        print(f"removed {np.sum(bad)} single samples at t = {np.round(t[bad], 2)} s")
    return t[~bad], eta[~bad], nu[~bad]


def latest(t, times, values):
    # The latest value at each time in t, zero before the first message
    k = np.searchsorted(times, t, side="right") - 1
    out = values[np.maximum(k, 0)].copy()
    out[k < 0] = 0.0
    return out


def load(data):
    t, meas = get_topic(data, "/measurement/odom")
    t_hat, obs = get_topic(data, "/observer/odom")
    t_b, bias = get_topic(data, "/observer/bias")
    t_cmd, cmd = get_topic(data, "/control/tau_cmd")

    t = stamp_times(t, meas)
    t_hat = stamp_times(t_hat, obs)
    eta, nu = odom_arrays(meas)
    eta_hat, nu_hat = odom_arrays(obs)
    t, eta, nu = remove_spikes(t, eta, nu)
    t_hat, eta_hat, nu_hat = remove_spikes(t_hat, eta_hat, nu_hat)
    b_hat = np.array([[m.force.x, m.force.y, m.torque.z] for m in bias])
    tau_cmd = np.array([[m.force.x, m.force.y, m.torque.z] for m in cmd])

    # The heading is unwrapped in time so it has no jumps of 360 deg, and the
    # estimated heading is drawn within 180 deg of the measured one
    eta[:, 2] = np.unwrap(eta[:, 2])
    psi_at_hat = np.interp(t_hat, t, eta[:, 2])
    eta_hat[:, 2] = psi_at_hat + wrap(eta_hat[:, 2] - psi_at_hat)

    # The estimates at the times of the measurements, for the errors
    eta_hat_m = np.column_stack([np.interp(t, t_hat, eta_hat[:, i]) for i in range(3)])
    nu_hat_m = np.column_stack([np.interp(t, t_hat, nu_hat[:, i]) for i in range(3)])

    # Expected bias at constant speed, at the times of the bias, see the top of the file
    D0, L1, L2, L3, Tb = observer_config()
    A = D0 @ L1 + Tb @ L3 + L2
    tau = latest(t_b, t_cmd, tau_cmd)
    nu_b = np.column_stack([np.interp(t_b, t, nu[:, i]) for i in range(3)])
    psi = np.interp(t_b, t, eta[:, 2])
    b_exp = np.zeros_like(b_hat)
    for k in range(len(t_b)):
        z = np.linalg.solve(A, D0 @ nu_b[k] - tau[k])
        b_body = Tb @ L3 @ z
        c, s = np.cos(psi[k]), np.sin(psi[k])
        b_exp[k] = [c * b_body[0] - s * b_body[1], s * b_body[0] + c * b_body[1], b_body[2]]

    # Not drawn while the velocity changes, or in the first 5 s after tau_cmd changes,
    # where the expression is not valid
    nu_dot = np.gradient(nu_b, t_b, axis=0)
    previous = np.vstack([np.zeros(3), tau_cmd[:-1]])   # zero before the first command
    changes = t_cmd[np.any(tau_cmd != previous, axis=1)]
    k = np.searchsorted(changes, t_b, side="right") - 1
    recent = (k >= 0) & (t_b - changes[np.maximum(k, 0)] < 5.0)
    b_exp[np.any(np.abs(nu_dot) > 1e-3, axis=1) | recent] = np.nan

    return {"t": t, "eta": eta, "nu": nu, "eta_err": eta - eta_hat_m, "nu_err": nu - nu_hat_m,
            "t_hat": t_hat, "eta_hat": eta_hat, "nu_hat": nu_hat,
            "t_b": t_b, "b_hat": b_hat, "b_exp": b_exp}


def plot_pair(d, true, estimate, error, labels, error_labels, true_label, title_left, name, out_dir, scale):
    # Left: true and estimated values. Right: true minus estimated.
    fig, axes = plt.subplots(3, 2, sharex=True, figsize=(TEXT_WIDTH, 4.8))
    for i in range(3):
        axes[i, 0].plot(d["t"], scale[i] * d[true][:, i], color="C0", label=true_label)
        axes[i, 0].plot(d["t_hat"], scale[i] * d[estimate][:, i], color="C1", ls="--", label="estimated")
        axes[i, 0].set_ylabel(labels[i])
        axes[i, 1].plot(d["t"], scale[i] * d[error][:, i], color="C3")
        axes[i, 1].set_ylabel(error_labels[i])
    axes[0, 0].legend(fontsize=7)
    axes[0, 0].set_title(title_left, fontsize=9)
    axes[0, 1].set_title("Error", fontsize=9)
    for ax in axes.flat:
        ax.grid(True)
    for ax in axes[-1]:
        ax.set_xlabel("Time [s]")
    save(fig, out_dir, name)


def plot_bias(d, out_dir):
    labels = [r"$\hat{b}_N$ [N]", r"$\hat{b}_E$ [N]", r"$\hat{b}_\psi$ [Nm]"]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(TEXT_WIDTH, 4.2))
    for i, ax in enumerate(axes):
        ax.plot(d["t_b"], d["b_hat"][:, i], color="C1", label="estimated")
        if SHOW_EXPECTED:
            ax.plot(d["t_b"], d["b_exp"][:, i], color="k", ls="--", label="expected at constant speed")
        ax.set_ylabel(labels[i])
        ax.grid(True)
    if SHOW_EXPECTED:
        axes[0].legend(fontsize=7)
    axes[-1].set_xlabel("Time [s]")
    save(fig, out_dir, "obs_bias")


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 scripts/plot_observer.py bags/<name>")
    bag = sys.argv[1].rstrip("/")

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots", os.path.basename(bag))
    os.makedirs(out_dir, exist_ok=True)

    d = load(read_bag(bag))
    deg = np.rad2deg(1.0)
    plot_pair(d, "eta", "eta_hat", "eta_err",
              ["x [m]", "y [m]", r"$\psi$ [deg]"],
              [r"$\tilde{x}$ [m]", r"$\tilde{y}$ [m]", r"$\tilde{\psi}$ [deg]"],
              "measured", "Position and heading", "obs_position", out_dir, [1.0, 1.0, deg])
    plot_pair(d, "nu", "nu_hat", "nu_err",
              ["u [m/s]", "v [m/s]", "r [deg/s]"],
              [r"$\tilde{u}$ [m/s]", r"$\tilde{v}$ [m/s]", r"$\tilde{r}$ [deg/s]"],
              "true", "Velocity", "obs_velocity", out_dir, [1.0, 1.0, deg])
    plot_bias(d, out_dir)


if __name__ == "__main__":
    main()

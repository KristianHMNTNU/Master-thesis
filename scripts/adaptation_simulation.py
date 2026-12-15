# Script to compare how the PI and MRAC velocity controllers
# handle a repeated manoeuvre and a sudden loss of thrust in surge.
#
# Needs only numpy, scipy, matplotlib and pyyaml, not ROS2. The controllers are
# imported straight from src/master_control, so it also runs on Windows.
# Set N_ROUNDS, FAIL_ROUND and SHOW_PLOTS below and run the file, for example
# with the run button in VS Code.
#
# Scenario:
#   One round is a fixed sequence of steps in nu_d (ROUND_STEPS, ROUND_TIME long).
#   The same round is repeated N_ROUNDS times.
#   The vessel is M0 nu_dot = -D0 nu + Lam (tau + b), with M0 and D0 the same
#   nominal model as the controllers use. Lam and b are only known here.
#   At the start of round FAIL_ROUND, Lam[0, 0] drops from LAM_BEFORE[0] to
#   LAM_AFTER[0], a partial loss of thrust in surge.
#   The controllers get the true velocity, there is no observer and no thrusters.
#
# Expected behaviour:
#   PI stores one force in its integral. Each new nu_d needs a new force when
#   Lam != I, so the integral has to build up again after every step, and PI
#   does the same in every round.
#   MRAC learns K = I - Lam^-1, which scales the whole tau_bl, so once it has
#   learned Lam it gives the right force for every nu_d, and it should get
#   better from round to round.
#
# Comparison:
#   Each controller is also run on the nominal vessel (Lam = I, b = 0).
#   The deviation from that run shows how much the uncertainty hurts each
#   controller, independent of how fast its nominal closed loop is.
#   For MRAC the nominal run is LQR alone, which is the behaviour MRAC aims for.
#
# M0, D0, the LQR weights, the MRAC parameters and the time step are read from
# src/master_control/config/voyager.yaml, so they are the same as in the ROS2 nodes.
#
# Saved in scripts/plots/adaptation/:
#   adapt_deviation   RMS deviation from the nominal vessel in each round, one point per round
#   adapt_K           K_hat against the true K = I - Lam^-1
#   adapt_velocity    desired velocity and the velocity with PI and MRAC, first and last round

# ---------------------------------------------------------------------------
# Settings to change
# ---------------------------------------------------------------------------
N_ROUNDS = 100       # number of rounds
FAIL_ROUND = 51      # round where the surge thrust drops, 0 for no thrust loss
SHOW_PLOTS = True    # also open the figures in windows, they are always saved

import os
import sys
import yaml
import numpy as np
import matplotlib
if not SHOW_PLOTS:
    matplotlib.use("Agg")   # only save files, do not open windows
import matplotlib.pyplot as plt

# The controllers are imported from src/master_control, not from the ROS2 install
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", "src", "master_control"))

from master_control.functions import vessel_dynamics, desired_velocity, baseline_control
from master_control.pi_controller import PIController
from master_control.mrac_controller import MRACController

# ---------------------------------------------------------------------------
# Uncertainty, only known by the simulation
# ---------------------------------------------------------------------------
LAM_BEFORE = np.array([0.6, 0.8, 0.7])
LAM_AFTER = np.array([0.4, 0.8, 0.7])     # surge thrust drops from 60 % to 40 %
B_TRUE = np.array([0.1, -0.05, 0.01])     # [N, N, Nm]

# ---------------------------------------------------------------------------
# One round: steps in nu_d [u, v, r], relative to the start of the round
# ---------------------------------------------------------------------------
ROUND_STEPS = [(0, [0.1, 0.0, 0.0]),
               (20, [0.15, 0.03, 0.0]),
               (40, [0.05, -0.03, 0.1]),
               (60, [0.1, 0.0, -0.1])]
ROUND_TIME = 80     # [s]

# The figures are made at the text width of the report (150 mm = 5.9 in)
TEXT_WIDTH = 5.9    # [in]
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8})
COLOR_PI = "C1"
COLOR_MRAC = "C0"

CONFIG = os.path.join(SCRIPT_DIR, "..", "src", "master_control", "config", "voyager.yaml")


def read_config():
    # Nominal model, tuning and time step from the yaml file of the ROS2 nodes
    with open(CONFIG) as f:
        config = yaml.safe_load(f)
    common = config["/**"]["ros__parameters"]
    vel = config["/**/velocity_controller"]["ros__parameters"]
    return {"M0": np.array(common["M0"]).reshape(3, 3),
            "D0": np.array(common["D0"]).reshape(3, 3),
            "h": vel["dt"],
            "Q_lqr": np.diag(vel["Q_lqr"]), "R_lqr": np.diag(vel["R_lqr"]),
            "Q_xi": np.diag(vel["Q_xi"]),
            "Q0": np.diag(vel["Q0"]), "eps": vel["eps"], "sigma": vel["sigma"],
            "Gamma_k": np.diag(vel["Gamma_k"]), "Gamma_b": np.diag(vel["Gamma_b"])}


def run(name, c, steps, lam_at, n_steps, nominal=False):
    # Simulates one controller ("PI", "MRAC" or "LQR"). nominal=True uses Lam = I and b = 0.
    M0, D0, h = c["M0"], c["D0"], c["h"]
    mrac = MRACController(M0, D0, c["Q_lqr"], c["R_lqr"], c["Q0"], c["eps"], c["sigma"],
                          c["Gamma_k"], c["Gamma_b"])
    if name == "PI":
        controller = PIController(M0, D0, c["Q_lqr"], c["Q_xi"], c["R_lqr"])
    elif name == "MRAC":
        controller = mrac

    nu = np.zeros(3)
    log = {"t": np.zeros(n_steps), "nu": np.zeros((n_steps, 3)), "nu_d": np.zeros((n_steps, 3)),
           "K_hat": np.zeros((n_steps, 3)), "b_hat": np.zeros((n_steps, 3))}

    for k in range(n_steps):
        t = k * h
        nu_d, nu_d_dot = desired_velocity(t, steps)

        if name == "LQR":
            tau = baseline_control(nu, nu_d, nu_d_dot, mrac.K_lqr, M0, D0)
        else:
            if name == "MRAC":
                log["K_hat"][k] = np.diag(controller.K_hat_T)
                log["b_hat"][k] = controller.b_hat
            tau = controller.update(nu, nu_d, nu_d_dot, h)

        log["t"][k] = t
        log["nu"][k] = nu
        log["nu_d"][k] = nu_d

        if nominal:
            nu = nu + h * vessel_dynamics(M0, D0, nu, tau, np.zeros(3), np.eye(3))
        else:
            nu = nu + h * vessel_dynamics(M0, D0, nu, tau, B_TRUE, lam_at(t))

    return log


def rms_per_round(x, n_rounds, h):
    # RMS of each column of x over each round. Returns (n_rounds, 3)
    n = int(round(ROUND_TIME / h))
    return np.array([np.sqrt(np.mean(x[k * n:(k + 1) * n] ** 2, axis=0))
                     for k in range(n_rounds)])


def save(fig, out_dir, name, layout=True):
    if layout:
        fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"))
    print(f"saved {os.path.join(out_dir, name)}.png and .pdf")


def plot_deviation(dev_pi, dev_mrac, fail_round, out_dir):
    rounds = np.arange(1, len(dev_pi) + 1)
    titles = ["Surge", "Sway", "Yaw"]
    units = ["[m/s]", "[m/s]", "[rad/s]"]
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.4))
    for i, ax in enumerate(axes):
        marker = len(rounds) <= 20     # markers only when there are few rounds
        ax.plot(rounds, dev_pi[:, i], "o-" if marker else "-", color=COLOR_PI, ms=3, label="PI")
        ax.plot(rounds, dev_mrac[:, i], "s-" if marker else "-", color=COLOR_MRAC, ms=3, label="MRAC")
        if fail_round:
            ax.axvline(fail_round - 0.5, color="k", lw=0.8, ls=":")
        ax.set_title(titles[i], fontsize=9)
        ax.set_xlabel("Round")
        ax.set_ylabel(f"RMS deviation {units[i]}")
        if len(rounds) <= 12:
            ax.set_xticks(rounds)
        ax.set_ylim(bottom=0)
        ax.grid(True)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, out_dir, "adapt_deviation", layout=False)


def plot_K(log_mrac, lam_at, t_fail, out_dir):
    K_true = np.array([1 - 1 / lam_at(t).diagonal() for t in log_mrac["t"]])
    labels = [r"$\hat{K}_{11}$", r"$\hat{K}_{22}$", r"$\hat{K}_{33}$"]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(TEXT_WIDTH, 4.2))
    for i, ax in enumerate(axes):
        ax.plot(log_mrac["t"], K_true[:, i], color="k", ls="--", label="true")
        ax.plot(log_mrac["t"], log_mrac["K_hat"][:, i], color=COLOR_MRAC, label="estimate")
        if t_fail is not None:
            ax.axvline(t_fail, color="k", lw=0.8, ls=":")
        ax.set_ylabel(labels[i])
        ax.grid(True)
    axes[0].legend()
    axes[-1].set_xlabel("Time [s]")
    axes[-1].set_xlim(0, log_mrac["t"][-1])
    save(fig, out_dir, "adapt_K")


def plot_velocity(log_pi, log_mrac, n_rounds, h, out_dir):
    # The first round (left) and the last round (right), with the time in the round
    labels = ["u [m/s]", "v [m/s]", "r [deg/s]"]
    scale = [1.0, 1.0, np.rad2deg(1.0)]
    n = int(round(ROUND_TIME / h))
    fig, axes = plt.subplots(3, 2, sharex=True, sharey="row", figsize=(TEXT_WIDTH, 4.8))
    for col, k in enumerate([0, n_rounds - 1]):
        part = slice(k * n, (k + 1) * n)
        t = log_pi["t"][part] - k * ROUND_TIME
        for i in range(3):
            ax = axes[i, col]
            ax.plot(t, scale[i] * log_pi["nu_d"][part, i], color="k", ls="--", lw=1.0, label="desired")
            ax.plot(t, scale[i] * log_pi["nu"][part, i], color=COLOR_PI, lw=1.0, label="PI")
            ax.plot(t, scale[i] * log_mrac["nu"][part, i], color=COLOR_MRAC, lw=1.0, label="MRAC")
            ax.grid(True)
        axes[0, col].set_title(f"Round {k + 1}", fontsize=9)
        axes[-1, col].set_xlabel("Time in the round [s]")
    for i in range(3):
        axes[i, 0].set_ylabel(labels[i])
    axes[-1, 0].set_xlim(0, ROUND_TIME)
    handles, labels_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out_dir, "adapt_velocity", layout=False)


def main():
    n_rounds = N_ROUNDS
    fail_round = FAIL_ROUND if 0 < FAIL_ROUND <= n_rounds else 0

    c = read_config()
    h = c["h"]

    # All steps, the same round repeated
    steps = [(k * ROUND_TIME + t0, v) for k in range(n_rounds) for (t0, v) in ROUND_STEPS]
    t_fail = (fail_round - 1) * ROUND_TIME if fail_round else None
    n_steps = int(round(n_rounds * ROUND_TIME / h))

    def lam_at(t):
        if t_fail is not None and t >= t_fail:
            return np.diag(LAM_AFTER)
        return np.diag(LAM_BEFORE)

    log_pi = run("PI", c, steps, lam_at, n_steps)
    log_mrac = run("MRAC", c, steps, lam_at, n_steps)
    log_pi_nom = run("PI", c, steps, lam_at, n_steps, nominal=True)
    log_lqr_nom = run("LQR", c, steps, lam_at, n_steps, nominal=True)

    # Deviation from the same controller on the nominal vessel
    dev_pi = rms_per_round(log_pi["nu"] - log_pi_nom["nu"], n_rounds, h)
    dev_mrac = rms_per_round(log_mrac["nu"] - log_lqr_nom["nu"], n_rounds, h)

    print("RMS deviation from the nominal vessel in each round")
    print("round   surge PI   surge MRAC   sway PI    sway MRAC   yaw PI     yaw MRAC")
    for k in range(n_rounds):
        if n_rounds > 20 and not ((k + 1) % 10 == 0 or k == 0 or k + 1 == fail_round):
            continue
        mark = "  <- thrust loss" if k + 1 == fail_round else ""
        print(f"{k + 1:>5}   {dev_pi[k, 0]:.5f}    {dev_mrac[k, 0]:.5f}      "
              f"{dev_pi[k, 1]:.5f}    {dev_mrac[k, 1]:.5f}     "
              f"{dev_pi[k, 2]:.5f}    {dev_mrac[k, 2]:.5f}{mark}")
    n = int(round(ROUND_TIME / h))
    print("K_hat at the end of each round (true K before / after the loss:",
          (1 - 1 / LAM_BEFORE).round(3), "/", (1 - 1 / LAM_AFTER).round(3), ")")
    every = 1 if n_rounds <= 20 else 10
    for k in range(n_rounds):
        if (k + 1) % every == 0 or k == 0 or k + 1 == fail_round:
            print(f"{k + 1:>5}   {log_mrac['K_hat'][(k + 1) * n - 1].round(3)}")

    out_dir = os.path.join(SCRIPT_DIR, "plots", "adaptation")
    os.makedirs(out_dir, exist_ok=True)
    plot_deviation(dev_pi, dev_mrac, fail_round, out_dir)
    plot_K(log_mrac, lam_at, t_fail, out_dir)
    plot_velocity(log_pi, log_mrac, n_rounds, h, out_dir)

    if SHOW_PLOTS:
        plt.show()


if __name__ == "__main__":
    main()

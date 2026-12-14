# Script to compare how the PI and MRAC velocity controllers
# handle a repeated manoeuvre and a sudden loss of thrust in surge.
#
# Scenario:
#   The same sequence of steps in nu_d is repeated n_rounds times.
#   Lam and b are constant, except that Lam[0, 0] drops from lam_before to
#   lam_after at the start of round fail_round (a partial thruster failure).
#
# Expected behaviour:
#   PI stores one force in its integral. Each new nu_d needs a new force when
#   Lam != I, so the integral has to build up again after every step.
#   MRAC learns K = I - Lam^-1, which scales the whole tau_bl, so once it has
#   learned Lam it should give the right force for every nu_d.
#
# Comparison:
#   Each controller is also run on the nominal vessel (Lam = I, b = 0).
#   The deviation from that run shows how much the uncertainty hurts each
#   controller, independent of how fast its nominal closed loop is.
#   For MRAC the nominal run is LQR alone, which is the behaviour MRAC aims for.

import numpy as np
import matplotlib.pyplot as plt

from master_control.functions import vessel_dynamics, desired_velocity, baseline_control
from master_control.pi_controller import PIController
from master_control.mrac_controller import MRACController

# ---------------------------------------------------------------------------
# Vessel
# ---------------------------------------------------------------------------
M0 = np.array([[25.0, 0.0, 0.0],
               [0.0, 35.0, 1.0],
               [0.0, 1.0, 3.0]])
D0 = np.array([[2.0, 0.0, 0.0],
               [0.0, 7.0, 0.1],
               [0.0, 0.1, 0.5]])

b = np.array([1.0, -0.5, 0.05])
lam_before = np.array([0.6, 0.8, 0.7])
lam_after = np.array([0.4, 0.8, 0.7])     # surge thrust drops from 60 % to 40 %

# ---------------------------------------------------------------------------
# Tuning, same as scripts/simulation.py
# ---------------------------------------------------------------------------
Q_lqr = np.eye(3)
R_lqr = 0.01 * np.eye(3)
Q_xi = 0.1 * np.eye(3)
Q0 = np.eye(3)
eps = 0.5
sigma = 1
Gamma_k = 300 * np.eye(3)
Gamma_b = 300 * np.eye(3)

# ---------------------------------------------------------------------------
# Manoeuvre and time
# ---------------------------------------------------------------------------
# One round: steps in nu_d, relative to the start of the round
round_steps = [(0, [0.3, 0.0, 0.0]),
               (20, [0.6, 0.1, 0.0]),
               (40, [0.2, -0.05, 0.05]),
               (60, [0.5, 0.0, -0.03])]
T_round = 80
n_rounds = 6
fail_round = 4          # Lam changes at the start of this round (counted from 1)

steps = [(k * T_round + t0, v) for k in range(n_rounds) for (t0, v) in round_steps]
t_fail = (fail_round - 1) * T_round

h = 0.005
T = n_rounds * T_round
N = int(round(T / h))


def lam_at(t):
    if t < t_fail:
        return np.diag(lam_before)
    return np.diag(lam_after)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def run(name, nominal=False):
    """Simulates one controller. nominal=True uses Lam = I and b = 0."""
    K_lqr = MRACController(M0, D0, Q_lqr, R_lqr, Q0, eps, sigma, Gamma_k, Gamma_b).K_lqr
    if name == "PI":
        controller = PIController(M0, D0, Q_lqr, Q_xi, R_lqr)
    elif name == "MRAC":
        controller = MRACController(M0, D0, Q_lqr, R_lqr, Q0, eps, sigma, Gamma_k, Gamma_b)

    nu = np.zeros(3)
    log = {"t": np.zeros(N), "nu": np.zeros((N, 3)), "nu_d": np.zeros((N, 3)),
           "K_hat": np.zeros((N, 3)), "b_hat": np.zeros((N, 3))}

    for k in range(N):
        t = k * h
        nu_d, nu_d_dot = desired_velocity(t, steps)

        if name == "LQR":
            tau = baseline_control(nu, nu_d, nu_d_dot, K_lqr, M0, D0)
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
            nu = nu + h * vessel_dynamics(M0, D0, nu, tau, b, lam_at(t))

    return log


def rms_per_round(x):
    """RMS of each column of x over each round. Returns (n_rounds, 3)."""
    n = int(round(T_round / h))
    return np.array([np.sqrt(np.mean(x[k * n:(k + 1) * n] ** 2, axis=0))
                     for k in range(n_rounds)])


log_pi = run("PI")
log_mrac = run("MRAC")
log_pi_nom = run("PI", nominal=True)
log_lqr_nom = run("LQR", nominal=True)

# Deviation from the same controller on the nominal vessel
dev_pi = rms_per_round(log_pi["nu"] - log_pi_nom["nu"])
dev_mrac = rms_per_round(log_mrac["nu"] - log_lqr_nom["nu"])

# Tracking error
err_pi = rms_per_round(log_pi["nu"] - log_pi["nu_d"])
err_mrac = rms_per_round(log_mrac["nu"] - log_mrac["nu_d"])

print("RMS deviation from the nominal vessel per round, surge [m/s]")
print("round   PI       MRAC")
for k in range(n_rounds):
    print(f"{k + 1:>5}   {dev_pi[k, 0]:.4f}   {dev_mrac[k, 0]:.4f}")

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
color_pi = "#f47230"
color_mrac = "#00b894"
color_ref = "#555555"
names = ["u [m/s]", "v [m/s]", "r [rad/s]"]
dof = ["surge", "sway", "yaw"]
rounds = np.arange(1, n_rounds + 1)

# 1. Velocities
fig1, axes1 = plt.subplots(3, 1, sharex=True, figsize=(11, 8))
for i in range(3):
    ax = axes1[i]
    ax.plot(log_pi["t"], log_pi["nu_d"][:, i], "--", color=color_ref, linewidth=1.2, label=r"$\nu_d$")
    ax.plot(log_pi["t"], log_pi["nu"][:, i], color=color_pi, linewidth=1.5, label="PI")
    ax.plot(log_mrac["t"], log_mrac["nu"][:, i], color=color_mrac, linewidth=1.5, label="MRAC")
    ax.axvline(t_fail, color="k", linewidth=1, linestyle=":")
    ax.set_ylabel(names[i])
    ax.grid(True, alpha=0.3)
axes1[0].text(t_fail + 2, axes1[0].get_ylim()[1] * 0.9, "thrust loss in surge", fontsize=9)
axes1[2].set_xlabel("t [s]")
handles, labels = axes1[0].get_legend_handles_labels()
fig1.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
fig1.tight_layout(rect=(0, 0, 1, 0.96))

# 2. RMS per round
fig2, axes2 = plt.subplots(2, 3, figsize=(12, 6))
width = 0.38
for i in range(3):
    for row, (a, c, title) in enumerate([(dev_pi, dev_mrac, "deviation from nominal"),
                                         (err_pi, err_mrac, r"error $\nu - \nu_d$")]):
        ax = axes2[row, i]
        ax.bar(rounds - width / 2, a[:, i], width, color=color_pi, label="PI")
        ax.bar(rounds + width / 2, c[:, i], width, color=color_mrac, label="MRAC")
        ax.axvline(fail_round - 0.5, color="k", linewidth=1, linestyle=":")
        ax.set_title(f"{dof[i]}, {title}", fontsize=10)
        ax.set_xticks(rounds)
        ax.grid(True, axis="y", alpha=0.3)
    axes2[1, i].set_xlabel("round")
axes2[0, 0].set_ylabel("RMS")
axes2[1, 0].set_ylabel("RMS")
handles, labels = axes2[0, 0].get_legend_handles_labels()
fig2.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
fig2.tight_layout(rect=(0, 0, 1, 0.95))

# 3. MRAC estimates against the true values
K_true = np.array([1 - 1 / lam_at(t).diagonal() for t in log_mrac["t"]])
fig3, axes3 = plt.subplots(2, 3, sharex=True, figsize=(12, 6))
for i in range(3):
    ax = axes3[0, i]
    ax.plot(log_mrac["t"], log_mrac["K_hat"][:, i], color=color_mrac, linewidth=1.5, label="estimate")
    ax.plot(log_mrac["t"], K_true[:, i], "--", color=color_ref, linewidth=1.2, label="true")
    ax.set_title(r"$\hat K$ " + dof[i])
    ax.grid(True, alpha=0.3)

    ax = axes3[1, i]
    ax.plot(log_mrac["t"], log_mrac["b_hat"][:, i], color=color_mrac, linewidth=1.5, label="estimate")
    ax.axhline(b[i], linestyle="--", color=color_ref, linewidth=1.2, label="true")
    ax.set_title(r"$\hat b$ " + dof[i])
    ax.set_xlabel("t [s]")
    ax.grid(True, alpha=0.3)
handles, labels = axes3[0, 0].get_legend_handles_labels()
fig3.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
fig3.tight_layout(rect=(0, 0, 1, 0.95))

plt.show()

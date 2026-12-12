import numpy as np
import matplotlib.pyplot as plt

from master_control.functions import (lqr_gain, lqr_pi_gain, vessel_dynamics, desired_velocity,
                       baseline_control, pi_control, reference_matrix,
                       reference_model_dynamics, observer_gain, adaptive_control,
                       update_laws, update_laws_modified)


# Simulation of a 3DOF vessel with LQR, PI and MRAC velocity controllers.
#
# Simulation:  h = Euler time step, T = simulation time, steps = changes in nu_d.
#              Lower h if fast oscillations appear.
# Vessel:      M0, D0 known by the controllers. Lam, b only known by the simulator.
#
# Tuning, in this order:
#   1. Q_lqr, R_lqr    baseline and reference model, used by all three.
#                      Start: Q_ii = 1/(max error)^2, R_ii = 1/(max force)^2.
#   2. Q_xi            PI only. Larger removes the offset faster, more overshoot.
#   3. Gamma_k/_b      MRAC learning rate. Too small: acts like LQR.
#                      Too large: estimates oscillate, needs smaller h.
#   4. Q0, eps, sigma  observer term, can be left as is.
#   5. use_modified    dead-zone and projection, only needed with noise.
#
# Change one parameter at a time and look at the curve it affects.

# ---------------------------------------------------------------------------
# Vessel
# ---------------------------------------------------------------------------
# Nominal model, known by the controllers
M0 = np.array([[25.0, 0.0, 0.0],
               [0.0, 35.0, 1.0],
               [0.0, 1.0, 3.0]])
D0 = np.array([[2.0, 0.0, 0.0],
               [0.0, 7.0, 0.1],
               [0.0, 0.1, 0.5]])

# Uncertainty, only known by the simulator
Lam = np.diag([0.6, 0.8, 0.7])
b = np.array([1.0, -0.5, 0.05])

A = -np.linalg.inv(M0) @ D0
B = np.linalg.inv(M0)

# ---------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------
# LQR baseline
Q_lqr = np.eye(3)
R_lqr = 0.01 * np.eye(3)

# PI
Q_xi = 0.1 * np.eye(3)

# MRAC
Q0 = np.eye(3)
eps = 0.5
sigma = 1
Gamma_k = 300 * np.eye(3)
Gamma_b = 300 * np.eye(3)

# Dead-zone and projection
use_modified = False
e0 = 0.002
delta = 0.5
theta_max_K = 2.0
theta_max_b = 3.0
eps_p = 0.2

# ---------------------------------------------------------------------------
# Gains, computed once
# ---------------------------------------------------------------------------
K_lqr, P_lqr = lqr_gain(A, B, Q_lqr, R_lqr)
Kp, Ki, P_pi = lqr_pi_gain(A, B, Q_lqr, Q_xi, R_lqr)
A_ref = reference_matrix(M0, D0, K_lqr)
L_eps, P_eps = observer_gain(A_ref, Q0, eps, sigma)
P_eps_inv = np.linalg.inv(P_eps)

# ---------------------------------------------------------------------------
# Desired velocity and time
# ---------------------------------------------------------------------------
steps = [(0, [0.3, 0.0, 0.0]),
         (60, [0.6, 0.1, 0.0]),
         (120, [0.3, 0.0, 0.05]),
         (180, [0.5, 0.0, 0.0])]

h = 0.005          # 0.01 gives numerical oscillations in yaw with Gamma = 300
T = 240
N = int(T / h)
t_log = np.zeros(N)

# ---------------------------------------------------------------------------
# Initial states
# ---------------------------------------------------------------------------
nu_lqr = np.zeros(3)

nu_pi = np.zeros(3)
xi = np.zeros(3)

nu_mrac = np.zeros(3)
nu_ref = np.zeros(3)
K_hat_T = np.zeros((3, 3))
b_hat = np.zeros(3)

# Nominal vessel (Lam = I, b = 0) with the baseline, the behaviour MRAC aims for
nu_nom = np.zeros(3)

# Logs, one row per time step
nu_d_log = np.zeros((N, 3))
nu_lqr_log = np.zeros((N, 3))
nu_pi_log = np.zeros((N, 3))
nu_mrac_log = np.zeros((N, 3))
nu_ref_log = np.zeros((N, 3))
K_hat_log = np.zeros((N, 3))   # diagonal of K_hat
b_hat_log = np.zeros((N, 3))
nu_nom_log = np.zeros((N, 3))

# ---------------------------------------------------------------------------
# Simulation loop
# ---------------------------------------------------------------------------
for k in range(N):
    t = k * h
    nu_d, nu_d_dot = desired_velocity(t, steps)

    # LQR alone
    tau_lqr = baseline_control(nu_lqr, nu_d, nu_d_dot, K_lqr, M0, D0)

    # PI
    tau_pi = pi_control(nu_pi, nu_d, nu_d_dot, xi, Kp, Ki, M0, D0)

    # MRAC
    tau_bl = baseline_control(nu_mrac, nu_d, nu_d_dot, K_lqr, M0, D0)
    tau_ad = adaptive_control(tau_bl, K_hat_T, b_hat)
    tau_mrac = tau_bl + tau_ad

    e = nu_mrac - nu_ref
    if use_modified:
        K_hat_T_dot, b_hat_dot = update_laws_modified(e, tau_bl, K_hat_T, b_hat, P_eps_inv, B,
                                                      Gamma_k, Gamma_b, e0, delta,
                                                      theta_max_K, theta_max_b, eps_p)
    else:
        K_hat_T_dot, b_hat_dot = update_laws(e, tau_bl, P_eps_inv, B, Gamma_k, Gamma_b)
    nu_ref_dot = reference_model_dynamics(nu_ref, nu_mrac, nu_d, nu_d_dot, A_ref, L_eps)

    # Nominal vessel
    tau_nom = baseline_control(nu_nom, nu_d, nu_d_dot, K_lqr, M0, D0)

    # Save this time step
    t_log[k] = t
    nu_d_log[k] = nu_d
    nu_lqr_log[k] = nu_lqr
    nu_pi_log[k] = nu_pi
    nu_mrac_log[k] = nu_mrac
    nu_ref_log[k] = nu_ref
    K_hat_log[k] = np.diag(K_hat_T)
    b_hat_log[k] = b_hat
    nu_nom_log[k] = nu_nom

    # Euler step for all states
    nu_lqr = nu_lqr + h * vessel_dynamics(M0, D0, nu_lqr, tau_lqr, b, Lam)

    xi = xi + h * (nu_pi - nu_d)
    nu_pi = nu_pi + h * vessel_dynamics(M0, D0, nu_pi, tau_pi, b, Lam)

    nu_mrac = nu_mrac + h * vessel_dynamics(M0, D0, nu_mrac, tau_mrac, b, Lam)
    nu_ref = nu_ref + h * nu_ref_dot
    K_hat_T = K_hat_T + h * K_hat_T_dot
    b_hat = b_hat + h * b_hat_dot

    nu_nom = nu_nom + h * vessel_dynamics(M0, D0, nu_nom, tau_nom, np.zeros(3), np.eye(3))

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
color_lqr = "#257de0"
color_pi = "#f47230"
color_mrac = "#00b894"
color_ref = "#555555"

names = ["u [m/s]", "v [m/s]", "r [rad/s]"]

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 8))
for i in range(3):
    ax = axes[i]
    ax.plot(t_log, nu_d_log[:, i], "--", color=color_ref, linewidth=1.5, label=r"$\nu_d$")
    ax.plot(t_log, nu_lqr_log[:, i], color=color_lqr, linewidth=2, label="LQR")
    ax.plot(t_log, nu_pi_log[:, i], color=color_pi, linewidth=2, label="PI")
    ax.plot(t_log, nu_mrac_log[:, i], color=color_mrac, linewidth=2, label="MRAC")
    ax.set_ylabel(names[i])
    ax.grid(True, alpha=0.3)
axes[2].set_xlabel("t [s]")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.96))

# True values, for comparison with the estimates
K_true = np.eye(3) - np.linalg.inv(Lam)
dof = ["surge", "sway", "yaw"]

fig2, axes2 = plt.subplots(2, 3, sharex=True, figsize=(11, 6))
for i in range(3):
    ax = axes2[0, i]
    ax.plot(t_log, K_hat_log[:, i], color=color_mrac, linewidth=2, label="estimate")
    ax.axhline(K_true[i, i], linestyle="--", color=color_ref, linewidth=1.5, label="true")
    ax.set_title(r"$\hat K$ " + dof[i])
    ax.grid(True, alpha=0.3)

    ax = axes2[1, i]
    ax.plot(t_log, b_hat_log[:, i], color=color_mrac, linewidth=2, label="estimate")
    ax.axhline(b[i], linestyle="--", color=color_ref, linewidth=1.5, label="true")
    ax.set_title(r"$\hat b$ " + dof[i])
    ax.set_xlabel("t [s]")
    ax.grid(True, alpha=0.3)
handles, labels = axes2[0, 0].get_legend_handles_labels()
fig2.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
fig2.tight_layout(rect=(0, 0, 1, 0.95))

# MRAC compared with the nominal vessel
color_nom = "#1b1b1b"

fig3, axes3 = plt.subplots(3, 1, sharex=True, figsize=(9, 8))
for i in range(3):
    ax = axes3[i]
    ax.plot(t_log, nu_d_log[:, i], "--", color=color_ref, linewidth=1.5, label=r"$\nu_d$")
    ax.plot(t_log, nu_nom_log[:, i], color=color_nom, linewidth=1.5, label="nominal vessel")
    ax.plot(t_log, nu_mrac_log[:, i], ":", color=color_mrac, linewidth=2.5, label="MRAC")
    ax.set_ylabel(names[i])
    ax.grid(True, alpha=0.3)
axes3[2].set_xlabel("t [s]")
handles, labels = axes3[0].get_legend_handles_labels()
fig3.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
fig3.tight_layout(rect=(0, 0, 1, 0.96))

plt.show()
import numpy as np
import matplotlib.pyplot as plt

from master_control.functions import vessel_dynamics, rotation_matrix
from master_control.kinematic_controller import KinematicController
from master_control.reference_filter import ReferenceFilter
from master_control.pi_controller import PIController
from master_control.mrac_controller import MRACController


# Simulation of a 3DOF vessel that moves to a target past one circular obstacle.
# Chain: kinematic controller -> reference filter with CBF -> PI or MRAC -> vessel.
# The controllers use the true position and velocity (no observer yet).

# ---------------------------------------------------------------------------
# Vessel, same as scripts/simulation.py
# ---------------------------------------------------------------------------
M0 = np.array([[25.0, 0.0, 0.0],
               [0.0, 35.0, 1.0],
               [0.0, 1.0, 3.0]])
D0 = np.array([[2.0, 0.0, 0.0],
               [0.0, 7.0, 0.1],
               [0.0, 0.1, 0.5]])

# Uncertainty, only known by the simulator
Lam = np.diag([0.6, 0.8, 0.7])
b = np.array([1.0, -0.5, 0.05])

# ---------------------------------------------------------------------------
# Velocity controllers, same tuning as scripts/simulation.py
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
# Kinematic controller and target
# ---------------------------------------------------------------------------
Kp_kin = 0.1 * np.eye(2)
k_psi = 0.3
r_max = 0.1

p_t = np.array([10.0, 0.3])   # target slightly to the side, to avoid deadlock
psi_t = 0.0

# ---------------------------------------------------------------------------
# Reference filter and obstacle
# ---------------------------------------------------------------------------
k_v = 0.5
v_max = 0.2
a_max = 0.05
u_nom_max = 0.025
t1 = v_max / (a_max - u_nom_max)   # smallest t1 from the rule in the report
t2 = 5.0

p_o = np.array([5.0, 0.0])
r_o = 1.0

# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------
h = 0.005
T = 150
N = int(T / h)


def run(controller_name):
    # Runs one simulation with the given velocity controller and returns the logs

    kin = KinematicController(Kp_kin, k_psi, r_max)
    ref_filter = ReferenceFilter(k_v, v_max, u_nom_max, a_max, t1, t2, p_o, r_o)
    if controller_name == "PI":
        controller = PIController(M0, D0, Q_lqr, Q_xi, R_lqr)
    else:
        controller = MRACController(M0, D0, Q_lqr, R_lqr, Q0, eps, sigma, Gamma_k, Gamma_b)

    # Vessel starts at rest in the origin, heading north
    eta = np.zeros(3)
    nu = np.zeros(3)

    log = {"t": np.zeros(N), "eta": np.zeros((N, 3)), "nu": np.zeros((N, 3)),
           "nu_d": np.zeros((N, 3)), "nu_d_dot": np.zeros((N, 3)),
           "B1": np.zeros(N), "cbf": np.zeros(N), "last_limit": np.zeros(N)}

    for k in range(N):
        t = k * h

        # Kinematic controller, then the reference filter
        nu_d_nom, r_d_dot = kin.update(eta, nu[2], p_t, psi_t)
        nu_d, nu_d_dot, B1, B2 = ref_filter.update(eta[0:2], eta[2], nu[2],
                                                   nu_d_nom, r_d_dot, h)

        # Velocity controller
        tau = controller.update(nu, nu_d, nu_d_dot, h)

        # Save this time step
        log["t"][k] = t
        log["eta"][k] = eta
        log["nu"][k] = nu
        log["nu_d"][k] = nu_d
        log["nu_d_dot"][k] = nu_d_dot
        log["B1"][k] = B1
        log["cbf"][k] = ref_filter.cbf_active
        log["last_limit"][k] = ref_filter.last_limit_active

        # Euler step for the vessel
        eta_dot = rotation_matrix(eta[2]) @ nu
        nu_dot = vessel_dynamics(M0, D0, nu, tau, b, Lam)
        eta = eta + h * eta_dot
        nu = nu + h * nu_dot

    return log


log_pi = run("PI")
log_mrac = run("MRAC")

for name, log in [("PI", log_pi), ("MRAC", log_mrac)]:
    print(f"{name}: smallest distance to obstacle edge = {-log['B1'].max():.3f} m, "
          f"last safeguard active in {int(log['last_limit'].sum())} steps, "
          f"final position = {log['eta'][-1, 0:2].round(3)}")

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
color_pi = "#f47230"
color_mrac = "#00b894"
color_ref = "#555555"

# Trajectory with the obstacle
fig, ax = plt.subplots(figsize=(9, 4))
circle = plt.Circle((p_o[1], p_o[0]), r_o, color=color_ref, alpha=0.3)
ax.add_patch(circle)
ax.plot(log_pi["eta"][:, 1], log_pi["eta"][:, 0], color=color_pi, linewidth=2, label="PI")
ax.plot(log_mrac["eta"][:, 1], log_mrac["eta"][:, 0], color=color_mrac, linewidth=2, label="MRAC")
ax.plot(p_t[1], p_t[0], "x", color="k", markersize=10, label="target")
ax.set_xlabel("East [m]")
ax.set_ylabel("North [m]")
ax.set_aspect("equal")
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()

# Velocities and desired velocities
names = ["u [m/s]", "v [m/s]", "r [rad/s]"]
fig2, axes2 = plt.subplots(3, 1, sharex=True, figsize=(9, 8))
for i in range(3):
    ax = axes2[i]
    # Each controller is compared with its own nu_d, since the two runs take different paths
    ax.plot(log_pi["t"], log_pi["nu_d"][:, i], "--", color=color_pi, linewidth=1.5, label=r"$\nu_d$ PI")
    ax.plot(log_pi["t"], log_pi["nu"][:, i], color=color_pi, linewidth=2, label="PI")
    ax.plot(log_mrac["t"], log_mrac["nu_d"][:, i], "--", color=color_mrac, linewidth=1.5, label=r"$\nu_d$ MRAC")
    ax.plot(log_mrac["t"], log_mrac["nu"][:, i], color=color_mrac, linewidth=2, label="MRAC")
    ax.set_ylabel(names[i])
    ax.grid(True, alpha=0.3)
axes2[2].set_xlabel("t [s]")
handles, labels = axes2[0].get_legend_handles_labels()
fig2.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
fig2.tight_layout(rect=(0, 0, 1, 0.96))

# Distance to the obstacle edge and length of the reference acceleration
fig3, axes3 = plt.subplots(2, 1, sharex=True, figsize=(9, 6))
axes3[0].plot(log_pi["t"], -log_pi["B1"], color=color_pi, linewidth=2, label="PI")
axes3[0].plot(log_mrac["t"], -log_mrac["B1"], color=color_mrac, linewidth=2, label="MRAC")
axes3[0].axhline(0.0, color="k", linewidth=1)
axes3[0].set_ylabel(r"$-B_1$ [m]")
axes3[0].grid(True, alpha=0.3)
axes3[0].legend()

a_pi = np.linalg.norm(log_pi["nu_d_dot"][:, 0:2], axis=1)
axes3[1].plot(log_pi["t"], a_pi, color=color_pi, linewidth=2, label=r"$|\dot\nu_{d,1:2}|$")
axes3[1].axhline(a_max, linestyle="--", color=color_ref, linewidth=1.5, label=r"$a_{\max}$")
axes3[1].fill_between(log_pi["t"], 0, a_max, where=log_pi["cbf"] > 0,
                      color=color_ref, alpha=0.15, label="CBF active")
axes3[1].set_ylabel(r"[m/s$^2$]")
axes3[1].set_xlabel("t [s]")
axes3[1].grid(True, alpha=0.3)
axes3[1].legend()
fig3.tight_layout()

plt.show()

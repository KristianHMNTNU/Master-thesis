# Script to test the kinematic controller and the reference
# filter with CBF together with the PI and MRAC velocity controllers.
#
# Needs only numpy, scipy, matplotlib and pyyaml, not ROS2. The controllers are
# imported straight from src/master_control, so it also runs on Windows.
# Change the settings below and run the file, for example with the run button
# in VS Code.
#
# Scenario:
#   The vessel starts at rest in the origin with heading north, and moves to a
#   target on the other side of one circular obstacle.
#   Chain: kinematic controller -> reference filter with CBF -> PI or MRAC -> vessel.
#   The vessel is M0 nu_dot = -D0 nu + Lam (tau + b), with M0 and D0 the same
#   nominal model as the controllers use. Lam and b are only known here, and are
#   the same as before the thrust loss in scripts/adaptation_simulation.py.
#   The controllers get the true position and velocity, there is no observer
#   and no thrusters.
#   PI is also run with the CBF switched off, to show the path without it.
#
# M0, D0, the LQR weights, the MRAC parameters, the kinematic controller gains and
# the time step are read from src/master_control/config/voyager.yaml, so they are
# the same as in the ROS2 nodes.
#
# Saved in scripts/plots/cbf/:
#   cbf_path       the paths seen from above, with the obstacle and the target
#   cbf_distance   distance to the edge of the obstacle, and the length of the
#                  reference acceleration with a_max and where the CBF is active
#   cbf_velocity   desired and true velocity with PI and MRAC

# ---------------------------------------------------------------------------
# Settings to change
# ---------------------------------------------------------------------------
SHOW_PLOTS = True    # also open the figures in windows, they are always saved
T_END = 150.0        # [s] length of the simulation

# Target position [north, east] and heading
P_TARGET = [10.0, 0.3]   # slightly to the side, to avoid deadlock in front of the obstacle
PSI_TARGET = 0.0

# Obstacle: centre [north, east] and radius
P_OBSTACLE = [5.0, 0.0]
R_OBSTACLE = 1.0          # [m]

# Reference filter
K_V = 0.5                 # [1/s] gain in u_nom = -k_v (v_d - v_d_nom)
V_MAX = 0.2               # [m/s] largest speed of the reference
A_MAX = 0.05              # [m/s^2] largest acceleration of the reference
U_NOM_MAX = 0.025         # [m/s^2] largest length of u_nom
T2 = 5.0                  # [s] time constant in alpha_2 = B2 / t2
# t1 is the smallest value from the rule t1 >= v_max / (a_max - u_nom_max) in the report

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

from master_control.functions import vessel_dynamics, rotation_matrix
from master_control.kinematic_controller import KinematicController
from master_control.reference_filter import ReferenceFilter
from master_control.pi_controller import PIController
from master_control.mrac_controller import MRACController

# ---------------------------------------------------------------------------
# Uncertainty, only known by the simulation
# ---------------------------------------------------------------------------
LAM = np.diag([0.6, 0.8, 0.7])
B_TRUE = np.array([0.1, -0.05, 0.01])     # [N, N, Nm]

# The figures are made at the text width of the report (150 mm = 5.9 in)
TEXT_WIDTH = 5.9    # [in]
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8})
COLOR_PI = "C1"
COLOR_MRAC = "C0"
COLOR_OFF = "0.4"

CONFIG = os.path.join(SCRIPT_DIR, "..", "src", "master_control", "config", "voyager.yaml")


def read_config():
    # Nominal model, tuning and time step from the yaml file of the ROS2 nodes
    with open(CONFIG) as f:
        config = yaml.safe_load(f)
    common = config["/**"]["ros__parameters"]
    vel = config["/**/velocity_controller"]["ros__parameters"]
    kin = config["/**/kinematic_controller"]["ros__parameters"]
    return {"M0": np.array(common["M0"]).reshape(3, 3),
            "D0": np.array(common["D0"]).reshape(3, 3),
            "h": vel["dt"],
            "Q_lqr": np.diag(vel["Q_lqr"]), "R_lqr": np.diag(vel["R_lqr"]),
            "Q_xi": np.diag(vel["Q_xi"]),
            "Q0": np.diag(vel["Q0"]), "eps": vel["eps"], "sigma": vel["sigma"],
            "Gamma_k": np.diag(vel["Gamma_k"]), "Gamma_b": np.diag(vel["Gamma_b"]),
            "Kp_kin": np.diag(kin["Kp"]), "k_psi": kin["k_psi"], "r_max": kin["r_max"]}


class FilterWithoutCBF(ReferenceFilter):
    # The same filter with the CBF switched off, u = u_nom. B1 is still computed for the logs.
    def cbf(self, p, u_nom):
        _, B1, B2 = super().cbf(p, u_nom)
        self.cbf_active = False
        return u_nom, B1, B2


def run(name, c, use_cbf=True):
    # Runs one simulation with the velocity controller "PI" or "MRAC" and returns the logs
    M0, D0, h = c["M0"], c["D0"], c["h"]
    t1 = V_MAX / (A_MAX - U_NOM_MAX)
    p_t = np.array(P_TARGET)

    kin = KinematicController(c["Kp_kin"], c["k_psi"], c["r_max"])
    filter_class = ReferenceFilter if use_cbf else FilterWithoutCBF
    ref_filter = filter_class(K_V, V_MAX, U_NOM_MAX, A_MAX, t1, T2, P_OBSTACLE, R_OBSTACLE)
    if name == "PI":
        controller = PIController(M0, D0, c["Q_lqr"], c["Q_xi"], c["R_lqr"])
    else:
        controller = MRACController(M0, D0, c["Q_lqr"], c["R_lqr"], c["Q0"], c["eps"], c["sigma"],
                                    c["Gamma_k"], c["Gamma_b"])

    # Vessel starts at rest in the origin, heading north
    eta = np.zeros(3)
    nu = np.zeros(3)

    n_steps = int(round(T_END / h))
    log = {"t": np.zeros(n_steps), "eta": np.zeros((n_steps, 3)), "nu": np.zeros((n_steps, 3)),
           "nu_d": np.zeros((n_steps, 3)), "nu_d_dot": np.zeros((n_steps, 3)),
           "tau": np.zeros((n_steps, 3)), "B1": np.zeros(n_steps),
           "cbf": np.zeros(n_steps, dtype=bool), "last_limit": np.zeros(n_steps, dtype=bool)}

    for k in range(n_steps):
        t = k * h

        # Kinematic controller, then the reference filter
        nu_d_nom, r_d_dot = kin.update(eta, nu[2], p_t, PSI_TARGET)
        nu_d, nu_d_dot, B1, B2 = ref_filter.update(eta[0:2], eta[2], nu[2], nu_d_nom, r_d_dot, h)

        # Velocity controller
        tau = controller.update(nu, nu_d, nu_d_dot, h)

        log["t"][k] = t
        log["eta"][k] = eta
        log["nu"][k] = nu
        log["nu_d"][k] = nu_d
        log["nu_d_dot"][k] = nu_d_dot
        log["tau"][k] = tau
        log["B1"][k] = B1
        log["cbf"][k] = ref_filter.cbf_active
        log["last_limit"][k] = ref_filter.last_limit_active

        # Euler step for the vessel
        eta = eta + h * rotation_matrix(eta[2]) @ nu
        nu = nu + h * vessel_dynamics(M0, D0, nu, tau, B_TRUE, LAM)

    return log


def save(fig, out_dir, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"))
    print(f"saved {os.path.join(out_dir, name)}.png and .pdf")


def plot_path(runs, out_dir):
    # North to the right and east downwards, which is the north-east plane turned
    # 90 deg, so the long path fits the width of the page
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 2.0))
    ax.add_patch(plt.Circle((P_OBSTACLE[0], P_OBSTACLE[1]), R_OBSTACLE, color="0.8", label="obstacle"))
    for log, color, ls, label in runs:
        ax.plot(log["eta"][:, 0], log["eta"][:, 1], color=color, ls=ls, label=label)
    ax.plot(P_TARGET[0], P_TARGET[1], "x", color="k", ms=7, label="target")
    ax.set_xlabel("North [m]")
    ax.set_ylabel("East [m]")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.grid(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=5, frameon=False)
    save(fig, out_dir, "cbf_path")


def plot_distance(runs, out_dir):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(TEXT_WIDTH, 3.6))

    # Distance to the edge of the obstacle, -B1, only for the runs with the CBF on
    for log, color, ls, label in runs:
        if ls == "-":
            axes[0].plot(log["t"], -log["B1"], color=color, label=label)
    axes[0].axhline(0.0, color="k", lw=0.8)
    axes[0].set_ylabel("Distance to edge [m]")
    axes[0].set_ylim(-0.2, 2.0)
    axes[0].grid(True)
    axes[0].legend()

    # Length of the reference acceleration, and where the CBF is active
    for log, color, ls, label in runs:
        if ls == "-":
            u = np.linalg.norm(log["nu_d_dot"][:, 0:2], axis=1)
            axes[1].plot(log["t"], u, color=color, label=label)
    log = runs[0][0]
    axes[1].fill_between(log["t"], 0, A_MAX, where=log["cbf"], color="0.85", label="CBF active (PI)")
    axes[1].axhline(A_MAX, color="k", ls="--", lw=0.8, label=r"$a_{\max}$")
    axes[1].set_ylabel(r"$|\dot{w}_d|$ [m/s$^2$]")
    axes[1].set_xlabel("Time [s]")
    axes[1].set_xlim(0, T_END)
    axes[1].grid(True)
    axes[1].legend(loc="upper right")
    save(fig, out_dir, "cbf_distance")


def plot_velocity(runs, out_dir):
    labels = ["u [m/s]", "v [m/s]", "r [deg/s]"]
    scale = [1.0, 1.0, np.rad2deg(1.0)]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(TEXT_WIDTH, 4.8))
    for log, color, ls, label in runs:
        if ls != "-":
            continue
        for i, ax in enumerate(axes):
            ax.plot(log["t"], scale[i] * log["nu_d"][:, i], color=color, ls="--", lw=1.0, label=f"{label}, desired")
            ax.plot(log["t"], scale[i] * log["nu"][:, i], color=color, label=f"{label}, true")
    for i, ax in enumerate(axes):
        ax.set_ylabel(labels[i])
        ax.grid(True)
    axes[0].legend(ncol=2)
    axes[-1].set_xlabel("Time [s]")
    axes[-1].set_xlim(0, T_END)
    save(fig, out_dir, "cbf_velocity")


def main():
    c = read_config()
    p_t = np.array(P_TARGET)

    log_pi = run("PI", c)
    log_mrac = run("MRAC", c)
    log_off = run("PI", c, use_cbf=False)

    print(f"t1 = {V_MAX / (A_MAX - U_NOM_MAX):.1f} s")
    for name, log in [("PI", log_pi), ("MRAC", log_mrac), ("PI without CBF", log_off)]:
        k = np.argmax(log["B1"])
        dist = np.hypot(*(log["eta"][:, 0:2] - p_t).T)
        far = np.where(dist > 0.05)[0]
        t_reach = log["t"][far[-1]] if len(far) else 0.0
        print(f"{name}: smallest distance to the edge = {-log['B1'][k]:.3f} m at t = {log['t'][k]:.1f} s, "
              f"CBF active {log['cbf'].sum() * c['h']:.1f} s, "
              f"last safeguard active in {int(log['last_limit'].sum())} steps, "
              f"within 5 cm of the target after {t_reach:.1f} s")

    out_dir = os.path.join(SCRIPT_DIR, "plots", "cbf")
    os.makedirs(out_dir, exist_ok=True)
    runs = [(log_pi, COLOR_PI, "-", "PI"),
            (log_mrac, COLOR_MRAC, "-", "MRAC"),
            (log_off, COLOR_OFF, "--", "PI without CBF")]
    plot_path(runs, out_dir)
    plot_distance(runs, out_dir)
    plot_velocity(runs, out_dir)

    if SHOW_PLOTS:
        plt.show()


if __name__ == "__main__":
    main()

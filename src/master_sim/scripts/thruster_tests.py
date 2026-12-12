"""Offline tests of the thruster model, without ROS.

Run: python3 src/master_sim/scripts/thruster_tests.py
Plots are saved to src/master_sim/scripts/plots/.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from mcsimpy.simulator.thruster_dynamics import ThrusterDynamics
from master_sim.thruster_model import step_dynamics, command_to_setpoint, thrust, thrust_to_tau

DT = 0.01
# PLACEHOLDER values, the same as planned for config/voyager.yaml
P = {
    "type": "azimuth",
    "t_alpha": 0.5,
    "alpha_dot_max": 2.0,
    "t_omega": 0.3,
    "omega_dot_max": 200.0,
    "omega_max": 100.0,
    "f_max": 0.34,
}
# Voyager geometry from cybership_software_suite: [tunnel, port, starboard]
L_X = [0.3875, -0.4574, -0.4574]
L_Y = [0.0, -0.055, 0.055]
A_T = np.pi / 2  # fixed tunnel angle
PLOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")


def simulate(alpha0, omega0, alpha_d, omega_d, T=3.0):
    """Run the dynamics with constant setpoints. Returns t, alpha, omega."""
    n = int(T / DT)
    t = np.arange(n + 1) * DT
    alpha = np.zeros(n + 1)
    omega = np.zeros(n + 1)
    alpha[0], omega[0] = alpha0, omega0
    for k in range(n):
        alpha[k + 1], omega[k + 1] = step_dynamics(alpha[k], omega[k], alpha_d, omega_d, P, DT)
    return t, alpha, omega


def simulate_command(u, alpha0=0.0, p=P):
    """Run command -> setpoint -> dynamics -> thrust. u has one (u, alpha) row per time step.
    Returns t, alpha, omega, f."""
    n = len(u)
    t = np.arange(n + 1) * DT
    alpha = np.zeros(n + 1)
    omega = np.zeros(n + 1)
    alpha[0] = alpha0
    for k in range(n):
        alpha_d, omega_d = command_to_setpoint(u[k][0], u[k][1], alpha[k], p)
        alpha[k + 1], omega[k + 1] = step_dynamics(alpha[k], omega[k], alpha_d, omega_d, p, DT)
    f = np.array([thrust(w, p) for w in omega])
    return t, alpha, omega, f


def save(fig, name):
    os.makedirs(PLOT_DIR, exist_ok=True)
    fig.savefig(os.path.join(PLOT_DIR, name))
    plt.close(fig)
    print(f"   saved plots/{name}")


def test_a_small_alpha_step():
    """a) Small step: |e| / t_alpha < alpha_dot_max, so a pure exponential."""
    alpha_d = np.deg2rad(10)
    t, alpha, _ = simulate(0.0, 0.0, alpha_d, 0.0)
    exact = alpha_d * (1 - np.exp(-t / P["t_alpha"]))
    print(f"a) max error vs exponential: {np.rad2deg(np.max(np.abs(alpha - exact))):.3f} deg")
    fig, ax = plt.subplots()
    ax.plot(t, np.rad2deg(alpha), label="simulated")
    ax.plot(t, np.rad2deg(exact), "--", label="exponential with t_alpha")
    ax.set(xlabel="t [s]", ylabel="alpha [deg]", title="a) Small step in alpha (0 -> 10 deg)")
    ax.legend()
    save(fig, "a_small_alpha_step.png")


def test_b_large_alpha_step():
    """b) Large step: max rate until |e| < alpha_dot_max * t_alpha, then exponential."""
    alpha_d = np.deg2rad(90)
    t, alpha, _ = simulate(0.0, 0.0, alpha_d, 0.0)
    rate = np.diff(alpha) / DT
    t_switch = (alpha_d - P["alpha_dot_max"] * P["t_alpha"]) / P["alpha_dot_max"]
    print(f"b) max rate: {rate.max():.3f} rad/s (limit {P['alpha_dot_max']}), switch expected at t = {t_switch:.3f} s")
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    ax1.plot(t, np.rad2deg(alpha))
    ax1.axvline(t_switch, ls="--", c="gray")
    ax1.set(ylabel="alpha [deg]", title="b) Large step in alpha (0 -> 90 deg)")
    ax2.plot(t[:-1], rate)
    ax2.axvline(t_switch, ls="--", c="gray")
    ax2.set(xlabel="t [s]", ylabel="alpha_dot [rad/s]")
    save(fig, "b_large_alpha_step.png")


def test_c_wrap():
    """c) 170 deg -> -170 deg: should turn +20 deg through 180 deg, not -340 deg."""
    t, alpha, _ = simulate(np.deg2rad(170), 0.0, np.deg2rad(-170), 0.0)
    turned = np.rad2deg(np.unwrap(alpha)[-1] - alpha[0])
    print(f"c) total rotation: {turned:.2f} deg (expected +20 when settled)")
    fig, ax = plt.subplots()
    ax.plot(t, np.rad2deg(alpha), ".", ms=2)
    ax.set(xlabel="t [s]", ylabel="alpha [deg], wrapped to [-180, 180)", title="c) 170 deg -> -170 deg")
    save(fig, "c_wrap.png")


def test_d_u_step():
    """d) Step in u from 0 to 1 (alpha = 0): omega rises gradually and f follows f_max * (omega / omega_max)^2."""
    u = [[1.0, 0.0]] * int(3.0 / DT)
    t, _, omega, f = simulate_command(u)
    t_switch = (P["omega_max"] - P["omega_dot_max"] * P["t_omega"]) / P["omega_dot_max"]
    print(f"d) max omega_dot: {np.max(np.diff(omega) / DT):.1f} rad/s^2 (limit {P['omega_dot_max']}), "
          f"switch expected at t = {t_switch:.3f} s, final f: {f[-1]:.3f} N (f_max {P['f_max']})")
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    ax1.plot(t, omega)
    ax1.axvline(t_switch, ls="--", c="gray")
    ax1.set(ylabel="omega [rad/s]", title="d) Step in u (0 -> 1)")
    ax2.plot(t, f, label="f")
    ax2.plot(t, P["f_max"] * (omega / P["omega_max"]) ** 2, "--", label="f_max (omega / omega_max)^2")
    ax2.set(xlabel="t [s]", ylabel="f [N]")
    ax2.legend()
    save(fig, "d_u_step.png")


def test_e_zero_command():
    """e) Azimuth with u = 1, alpha = 90 deg for 1 s, then u = 0, alpha = 0: the angle should stand still while omega goes to 0."""
    k_zero = int(1.0 / DT)
    u = [[1.0, np.pi / 2]] * k_zero + [[0.0, 0.0]] * int(2.0 / DT)
    t, alpha, omega, _ = simulate_command(u)
    print(f"e) alpha change after u = 0: {np.rad2deg(np.ptp(alpha[k_zero:])):.4f} deg (expected 0), "
          f"final omega: {omega[-1]:.2f} rad/s")
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    ax1.plot(t, np.rad2deg(alpha))
    ax1.axvline(1.0, ls="--", c="gray")
    ax1.set(ylabel="alpha [deg]", title="e) u = 1, alpha = 90 deg, then u = 0, alpha = 0 at t = 1 s")
    ax2.plot(t, omega)
    ax2.axvline(1.0, ls="--", c="gray")
    ax2.set(xlabel="t [s]", ylabel="omega [rad/s]")
    save(fig, "e_zero_command.png")


def test_negative_u():
    """Negative u: an azimuth gives no thrust, a tunnel thrusts the other way."""
    _, _, omega_az, _ = simulate_command([[-0.5, 0.0]] * int(3.0 / DT))
    _, _, omega_tu, _ = simulate_command([[-1.0, 0.0]] * int(3.0 / DT), alpha0=A_T, p=dict(P, type="tunnel"))
    print(f"neg) azimuth u = -0.5: final omega {omega_az[-1]:.2f} rad/s (expected 0), "
          f"tunnel u = -1: final omega {omega_tu[-1]:.2f} rad/s (expected {-P['omega_max']})")


def test_tau():
    """tau = T(alpha) f against hand-calculated cases with Voyager geometry, and against mcsimpy."""
    cases = [
        # alpha [tunnel, port, stb], f [tunnel, port, stb], expected tau, description
        ([A_T, 0.0, 0.0], [0.0, 1.0, 1.0], [2.0, 0.0, 0.0], "both azimuths forward: pure surge"),
        ([A_T, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.3875], "tunnel: sway, yaw = l_x f"),
        ([A_T, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.055], "port forward: surge, yaw to starboard"),
        ([A_T, np.pi / 2, np.pi / 2], [0.0, 1.0, 1.0], [0.0, 2.0, -0.9148], "both azimuths to starboard: sway, yaw to port"),
    ]
    for alpha, f, expected, text in cases:
        tau = thrust_to_tau(alpha, f, L_X, L_Y)
        print(f"tau) {text}: {tau.round(4)}, expected {expected}, ok: {np.allclose(tau, expected)}")

    # Same result as mcsimpy's ThrusterDynamics (CSAD geometry, arbitrary angles and forces)
    td = ThrusterDynamics()
    alpha = np.array([0.3, -1.2, 2.0, 0.5, 0.1, -2.9])
    f = np.array([0.2, 0.1, -0.3, 0.4, 0.05, 0.25])
    same = np.allclose(td.thruster_configuration(alpha) @ f, thrust_to_tau(alpha, f, td._lx, td._ly))
    print(f"tau) same as mcsimpy ThrusterDynamics: {same}")


if __name__ == "__main__":
    test_a_small_alpha_step()
    test_b_large_alpha_step()
    test_c_wrap()
    test_d_u_step()
    test_e_zero_command()
    test_negative_u()
    test_tau()

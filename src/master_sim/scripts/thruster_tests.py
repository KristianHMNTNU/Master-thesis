"""Offline tests of the thruster model, without ROS.

Run: python3 src/master_sim/scripts/thruster_tests.py
Plots are saved to src/master_sim/scripts/plots/.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from master_sim.thruster_model import step_dynamics

DT = 0.01
# PLACEHOLDER values, the same as planned for config/voyager.yaml
P = {
    "type": "azimuth",
    "t_alpha": 0.5,
    "alpha_dot_max": 2.0,
    "t_omega": 0.3,
    "omega_dot_max": 200.0,
}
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


def test_d_omega_step():
    """d) Step in omega: max rate until |e| < omega_dot_max * t_omega, then exponential."""
    omega_d = 100.0
    t, _, omega = simulate(0.0, 0.0, 0.0, omega_d)
    t_switch = (omega_d - P["omega_dot_max"] * P["t_omega"]) / P["omega_dot_max"]
    print(f"d) max omega_dot: {np.max(np.diff(omega) / DT):.1f} rad/s^2 (limit {P['omega_dot_max']}), switch expected at t = {t_switch:.3f} s")
    fig, ax = plt.subplots()
    ax.plot(t, omega)
    ax.axvline(t_switch, ls="--", c="gray")
    ax.set(xlabel="t [s]", ylabel="omega [rad/s]", title="d) Step in omega (0 -> 100 rad/s)")
    save(fig, "d_omega_step.png")


if __name__ == "__main__":
    test_a_small_alpha_step()
    test_b_large_alpha_step()
    test_c_wrap()
    test_d_omega_step()

import numpy as np


def sat(s, a):
    """Saturate s to [-a, a]: sign(s) * min(|s|, a)."""
    return np.sign(s) * min(abs(s), a)


def wrap_to_pi(angle):
    """Wrap angle to [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def step_dynamics(alpha, omega, alpha_d, omega_d, p, dt):
    """One forward Euler step of the thruster dynamics (eq. 33).

    alpha_dot = -sat(wrap(alpha - alpha_d) / t_alpha, alpha_dot_max)
    omega_dot = -sat((omega - omega_d) / t_omega, omega_dot_max)

    Tunnel thrusters have a fixed angle, so only omega has dynamics.
    """
    omega_dot = -sat((omega - omega_d) / p["t_omega"], p["omega_dot_max"])
    omega = omega + dt * omega_dot

    if p["type"] == "azimuth":
        e_alpha = wrap_to_pi(alpha - alpha_d)
        alpha_dot = -sat(e_alpha / p["t_alpha"], p["alpha_dot_max"])
        alpha = wrap_to_pi(alpha + dt * alpha_dot)

    return alpha, omega

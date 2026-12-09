import numpy as np


def sat(s, a):
    return np.sign(s) * min(abs(s), a)


def wrap_to_pi(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def step_dynamics(alpha, omega, alpha_d, omega_d, p, dt):
    omega_dot = -sat((omega - omega_d) / p["t_omega"], p["omega_dot_max"])
    omega = omega + dt * omega_dot

    if p["type"] == "azimuth":
        e_alpha = wrap_to_pi(alpha - alpha_d)
        alpha_dot = -sat(e_alpha / p["t_alpha"], p["alpha_dot_max"])
        alpha = wrap_to_pi(alpha + dt * alpha_dot)

    return alpha, omega


def command_to_setpoint(u_x, u_y, alpha, p):
    if p["type"] == "tunnel":
        return alpha, np.clip(u_x, -1.0, 1.0) * p["omega_max"]

    u_norm = np.hypot(u_x, u_y)
    # The lab driver (cybership_thrusters/azimuth.cpp) does not clip this length,
    # so (1, 1) gives sqrt(2) there. Here it is limited to 1.
    omega_d = min(u_norm, 1.0) * p["omega_max"]
    if u_norm <= p["u_min"]:
        # Hold the current angle. With u_min = 0 this only happens when the command is exactly 0, as in the lab.
        return alpha, omega_d
    return np.arctan2(u_y, u_x), omega_d


def thrust(omega, p):
    n = omega / p["omega_max"]
    return p["f_max"] * n * abs(n)


def thrust_to_tau(alpha, f, l_x, l_y):
    alpha = np.asarray(alpha)
    l_x = np.asarray(l_x)
    l_y = np.asarray(l_y)
    B = np.array([
        np.cos(alpha),
        np.sin(alpha),
        l_x * np.sin(alpha) - l_y * np.cos(alpha),
    ])
    return B @ np.asarray(f)

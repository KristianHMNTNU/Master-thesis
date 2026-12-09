import numpy as np


# Limits s to [-a, a]
def sat(s, a):
    return np.sign(s) * min(abs(s), a)


# Wraps angle to [-pi, pi)
def wrap_to_pi(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


# One Euler step of the thruster dynamics (first order with rate limit)
def step_dynamics(alpha, omega, alpha_d, omega_d, p, dt):
    omega_dot = -sat((omega - omega_d) / p["t_omega"], p["omega_dot_max"])
    omega = omega + dt * omega_dot

    # Only azimuths can turn
    if p["type"] == "azimuth":
        e_alpha = wrap_to_pi(alpha - alpha_d)
        alpha_dot = -sat(e_alpha / p["t_alpha"], p["alpha_dot_max"])
        alpha = wrap_to_pi(alpha + dt * alpha_dot)

    return alpha, omega


# Command u (force.x, force.y in [-1, 1]) -> desired angle and propeller speed
def command_to_setpoint(u_x, u_y, alpha, p):
    # Tunnel: only force.x is used
    if p["type"] == "tunnel":
        return alpha, np.clip(u_x, -1.0, 1.0) * p["omega_max"]

    u_norm = np.hypot(u_x, u_y)
    # Limited to 1 here. The lab driver (azimuth.cpp) does not limit it.
    omega_d = min(u_norm, 1.0) * p["omega_max"]
    if u_norm <= p["u_min"]:
        # Zero command: keep the current angle, like in the lab
        return alpha, omega_d
    return np.arctan2(u_y, u_x), omega_d


# Thrust from propeller speed: f = f_max * n|n|, n = omega / omega_max
def thrust(omega, p):
    n = omega / p["omega_max"]
    return p["f_max"] * n * abs(n)


# tau = B(alpha) f, same B as ThrusterDynamics in mcsimpy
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

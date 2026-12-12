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


# Command u (and alpha for azimuths) -> desired angle and propeller speed
def command_to_setpoint(u, alpha_cmd, alpha, p):
    # Tunnel: fixed angle, the sign of u gives the direction
    if p["type"] == "tunnel":
        return alpha, np.clip(u, -1.0, 1.0) * p["omega_max"]

    # Azimuth: only positive thrust, the angle gives the direction
    omega_d = np.clip(u, 0.0, 1.0) * p["omega_max"]
    if u == 0:
        return alpha, omega_d  # keep the current angle, like in the lab
    return alpha_cmd, omega_d


# Thrust from propeller speed: f = f_max * n|n|, n = omega / omega_max
def thrust(omega, p):
    n = omega / p["omega_max"]
    return p["f_max"] * n * abs(n)


# tau = T(alpha) f, same thrust configuration matrix as ThrusterDynamics in mcsimpy
def thrust_to_tau(alpha, f, l_x, l_y):
    alpha = np.asarray(alpha)
    l_x = np.asarray(l_x)
    l_y = np.asarray(l_y)
    T = np.array([
        np.cos(alpha),
        np.sin(alpha),
        l_x * np.sin(alpha) - l_y * np.cos(alpha),
    ])
    return T @ np.asarray(f)

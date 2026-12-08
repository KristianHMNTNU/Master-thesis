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


def command_to_setpoint(u_x, u_y, alpha, p):
    """Convert a normalized command in [-1, 1] to desired angle and propeller speed.

    Azimuth: (u_x, u_y) = (force.x, force.y). Tunnel: u_x = force.x, signed, u_y is ignored.
    Returns alpha_d, omega_d.
    """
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
    """Thrust [N] from the actual propeller speed.

    f = f_max * (omega / omega_max) * |omega / omega_max|

    This assumes that the propeller speed is proportional to the command u.
    Cybership's own simulator (cybership_simulator/voyager.py) instead uses f = f_max * u.
    """
    n = omega / p["omega_max"]
    return p["f_max"] * n * abs(n)


def thrust_to_tau(alpha, f, l_x, l_y):
    """Generalized force tau = B(alpha) f in surge, sway and yaw.

    tau_x   = sum_i f_i cos(alpha_i)
    tau_y   = sum_i f_i sin(alpha_i)
    tau_psi = sum_i (l_x_i f_i sin(alpha_i) - l_y_i f_i cos(alpha_i))

    Same B(alpha) as ThrusterDynamics.thruster_configuration in mcsimpy/simulator/thruster_dynamics.py.
    All arguments have one element per thruster.
    """
    alpha = np.asarray(alpha)
    l_x = np.asarray(l_x)
    l_y = np.asarray(l_y)
    B = np.array([
        np.cos(alpha),
        np.sin(alpha),
        l_x * np.sin(alpha) - l_y * np.cos(alpha),
    ])
    return B @ np.asarray(f)

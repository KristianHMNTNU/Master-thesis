from scipy import linalg
import numpy as np

def lqr_gain(A, B, Q, R):
    """LQR gain K for u = -K x. Also returns the Riccati solution P."""
    P = linalg.solve_continuous_are(A, B, Q, R)
    
    # Calculate the LQR gain
    K = np.linalg.inv(R) @ B.T @ P
    
    return K, P

def vessel_dynamics(M0, D0, nu, tau, b, lamb):
    """Real vessel: M0 nu_dot = -D0 nu + Lambda (tau + b). lamb is a 3x3 matrix."""
    M0inv = np.linalg.inv(M0)
    nu_dot = M0inv @ (-D0 @ nu + lamb @ (tau + b))
    return nu_dot

def desired_velocity(t, steps):
    """Step changes in nu_d. steps = [(t_start, nu_d), ...] sorted by time."""
    nu_d = np.zeros(3)

    for step in steps:
        t_start = step[0]
        value = step[1]
        if t >= t_start:
            nu_d = np.array(value)

    nu_d_dot = np.zeros(3)
    return nu_d, nu_d_dot

def baseline_control(nu, nu_d, nu_d_dot, K_lqr, M0, D0):
    """tau_bl = -K_LQR (nu - nu_d) + D0 nu_d + M0 nu_d_dot"""
    z = nu - nu_d

    tau_feedback = -K_lqr @ z
    tau_feedforward = D0 @ nu_d + M0 @ nu_d_dot

    tau_bl = tau_feedback + tau_feedforward
    return tau_bl

def lqr_pi_gain(A, B, Q_z, Q_xi, R):
    """PI gains from LQR on the system augmented with the integral of z."""
    zero = np.zeros((3, 3))
    I = np.eye(3)

    A_a = np.block([[A, zero],
                    [I, zero]])
    B_a = np.vstack([B, zero])
    Q_a = np.block([[Q_z, zero],
                    [zero, Q_xi]])

    K_a, P = lqr_gain(A_a, B_a, Q_a, R)

    Kp = K_a[:, 0:3]
    Ki = K_a[:, 3:6]
    return Kp, Ki, P

def pi_control(nu, nu_d, nu_d_dot, xi, Kp, Ki, M0, D0):
    """
    tau = -Kp (nu - nu_d) - Ki xi + D0 nu_d + M0 nu_d_dot
    xi is the integral of z = nu - nu_d.
    """
    z = nu - nu_d

    tau_feedback = -Kp @ z - Ki @ xi
    tau_feedforward = D0 @ nu_d + M0 @ nu_d_dot

    tau = tau_feedback + tau_feedforward
    return tau

def reference_matrix(M0, D0, K_lqr):
    """A_ref = -M0^-1 (D0 + K_LQR)"""
    A_ref = -np.linalg.inv(M0) @ (D0 + K_lqr)
    return A_ref

def reference_model_dynamics(nu_ref, nu, nu_d, nu_d_dot, A_ref, L_eps):
    """nu_ref_dot = A_ref (nu_ref - nu_d) + nu_d_dot + L_eps (nu - nu_ref)"""
    nu_ref_dot = A_ref @ (nu_ref - nu_d) + nu_d_dot + L_eps @ (nu - nu_ref)
    return nu_ref_dot

def observer_gain(A_ref, Q0, eps, sigma):
    """L_eps and P_eps for the observer-like reference model. sigma = 0 gives L_eps = 0."""
    I = np.eye(3)
    Q_eps = Q0 + (eps + 1) / eps * I
    R_eps = eps / (eps + 1) * I

    if sigma == 1:
        # Riccati: P A_ref^T + A_ref P - P R_eps^-1 P + Q_eps = 0
        K, P_eps = lqr_gain(A_ref.T, I, Q_eps, R_eps)
        L_eps = P_eps @ np.linalg.inv(R_eps)
    else:
        # Lyapunov: A_ref P + P A_ref^T = -Q_eps
        P_eps = linalg.solve_continuous_lyapunov(A_ref, -Q_eps)
        L_eps = np.zeros((3, 3))

    return L_eps, P_eps

def adaptive_control(tau_bl, K_hat_T, b_hat):
    """tau_ad = -K_hat tau_bl - b_hat"""
    K_hat = K_hat_T.T
    tau_ad = -K_hat @ tau_bl - b_hat
    return tau_ad

def update_laws(e, tau_bl, P_eps_inv, B, Gamma_k, Gamma_b):
    """Update laws for K_hat^T and b_hat, without dead-zone and projection."""
    K_hat_T_dot = Gamma_k @ np.outer(tau_bl, e) @ P_eps_inv @ B
    b_hat_dot = Gamma_b @ B.T @ P_eps_inv @ e
    return K_hat_T_dot, b_hat_dot

def dead_zone(e, e0, delta):
    """mu = 0 for |e| < delta*e0, mu = 1 for |e| > e0, linear in between."""
    e_norm = np.linalg.norm(e)

    mu = (e_norm - delta * e0) / ((1 - delta) * e0)
    mu = min(mu, 1.0)
    mu = max(mu, 0.0)

    return mu

def projection(theta, y, Gamma, theta_max, eps_p):
    """Projection operator: keeps |theta| <= theta_max."""
    f = ((1 + eps_p) * (theta @ theta) - theta_max**2) / (eps_p * theta_max**2)
    grad_f = 2 * (1 + eps_p) / (eps_p * theta_max**2) * theta

    normal_update = Gamma @ y
    moving_outwards = y @ Gamma @ grad_f > 0

    if f > 0 and moving_outwards:
        # Remove the outward part of the update, more the closer theta is to theta_max
        scale = f / (grad_f @ Gamma @ grad_f)
        theta_dot = normal_update - scale * (Gamma @ grad_f) * (grad_f @ normal_update)
    else:
        theta_dot = normal_update

    return theta_dot

def update_laws_modified(e, tau_bl, K_hat_T, b_hat, P_eps_inv, B, Gamma_k, Gamma_b,
                         e0, delta, theta_max_K, theta_max_b, eps_p):
    """Update laws for K_hat^T and b_hat with dead-zone and projection."""
    mu = dead_zone(e, e0, delta)

    # b_hat: one vector, one projection
    y_b = mu * B.T @ P_eps_inv @ e
    b_hat_dot = projection(b_hat, y_b, Gamma_b, theta_max_b, eps_p)

    # K_hat_T: 3x3, one projection per column
    y_K = mu * np.outer(tau_bl, e) @ P_eps_inv @ B
    K_hat_T_dot = np.zeros((3, 3))
    for j in range(3):
        K_hat_T_dot[:, j] = projection(K_hat_T[:, j], y_K[:, j], Gamma_k, theta_max_K, eps_p)

    return K_hat_T_dot, b_hat_dot

def rotation_matrix(psi):
    # R(psi) from the kinematics, rotates from body to north-east
    c = np.cos(psi)
    s = np.sin(psi)
    R = np.array([[c, -s, 0.0],
                  [s,  c, 0.0],
                  [0.0, 0.0, 1.0]])
    return R

def wrap_angle(angle):
    # Wraps an angle to [-pi, pi)
    return (angle + np.pi) % (2.0 * np.pi) - np.pi

def limit_length(x, x_max):
    # Shortens the vector x to the length x_max if it is longer, and keeps the direction
    length = np.linalg.norm(x)
    if length > x_max:
        x = x_max * x / length
    return x
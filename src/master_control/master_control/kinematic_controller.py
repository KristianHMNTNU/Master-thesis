import numpy as np

from master_control.functions import rotation_matrix, wrap_angle


class KinematicController:
    # P controller from a fixed target position and heading to a nominal desired velocity

    def __init__(self, Kp, k_psi, r_max):
        # Gain for the position error, 2x2, used in surge and sway
        self.Kp = Kp

        # Gain for the heading error
        self.k_psi = k_psi

        # Largest desired yaw rate
        self.r_max = r_max

    def update(self, eta, r, p_t, psi_t):
        # Returns nu_d_nom = [u, v, r] and the time derivative of r_d

        # Position and heading from the observer
        p = eta[0:2]
        psi = eta[2]

        # Errors: z_p = R2(psi)^T (p - p_t), z_psi = ssa(psi - psi_t)
        R2 = rotation_matrix(psi)[0:2, 0:2]
        z_p = R2.T @ (p - p_t)
        z_psi = wrap_angle(psi - psi_t)

        # Control laws: w_d = -Kp z_p, r_d = -k_psi z_psi
        w_d = -self.Kp @ z_p
        r_d = -self.k_psi * z_psi

        # Time derivative of r_d with a constant target heading
        r_d_dot = -self.k_psi * r

        # Limit the desired yaw rate, r_d_dot is zero while the limit is active
        if abs(r_d) > self.r_max:
            r_d = np.sign(r_d) * self.r_max
            r_d_dot = 0.0

        nu_d_nom = np.array([w_d[0], w_d[1], r_d])
        return nu_d_nom, r_d_dot
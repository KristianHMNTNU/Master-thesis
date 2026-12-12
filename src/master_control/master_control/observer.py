import numpy as np
from master_control.functions import rotation_matrix, wrap_angle


class PassiveObserver:
    # Passive DP observer from Fossen (2021, Sec. 13.5.1), without the wave filter

    def __init__(self, M_o, D_o, L1, L2, L3, Tb, eta0):
        # Observer model, normally the nominal model M0 and D0
        self.M_o = M_o
        self.D_o = D_o
        self.M_o_inv = np.linalg.inv(M_o)

        # Gains, diagonal 3x3 matrices
        self.L1 = L1
        self.L2 = L2
        self.L3 = L3

        # Bias time constants, given as a vector [Tb_x, Tb_y, Tb_psi]
        self.Tb_inv = np.diag(1.0 / np.asarray(Tb))

        # Estimated states
        self.eta_hat = np.array(eta0, dtype=float)
        self.nu_hat = np.zeros(3)
        self.b_hat = np.zeros(3)

    def update(self, eta, tau, dt):
        # Returns nu_hat for this time step, then Euler-steps the states

        # Measurement error y_tilde = eta - eta_hat, with the yaw part wrapped
        y_tilde = np.asarray(eta, dtype=float) - self.eta_hat
        y_tilde[2] = wrap_angle(y_tilde[2])

        # Rotation matrix from the measured heading
        R = rotation_matrix(eta[2])

        # eta_hat_dot = R nu_hat + L1 y_tilde
        eta_hat_dot = R @ self.nu_hat + self.L1 @ y_tilde

        # M_o nu_hat_dot = -D_o nu_hat + R^T b_hat + tau + R^T L2 y_tilde
        nu_hat_dot = self.M_o_inv @ (-self.D_o @ self.nu_hat
                                     + R.T @ self.b_hat
                                     + tau
                                     + R.T @ self.L2 @ y_tilde)

        # b_hat_dot = -Tb^-1 b_hat + L3 y_tilde
        b_hat_dot = -self.Tb_inv @ self.b_hat + self.L3 @ y_tilde

        # Estimate for this time step, before the Euler step
        nu_hat = self.nu_hat.copy()

        # One Euler step for each state
        self.eta_hat = self.eta_hat + dt * eta_hat_dot
        self.nu_hat = self.nu_hat + dt * nu_hat_dot
        self.b_hat = self.b_hat + dt * b_hat_dot

        # Keep the estimated heading in [-pi, pi), like the measurement
        self.eta_hat[2] = wrap_angle(self.eta_hat[2])

        return nu_hat
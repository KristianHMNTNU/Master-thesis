import numpy as np

from master_control.functions import lqr_pi_gain, pi_control


class PIController:
    # PI velocity controller with gains from LQR on the nominal model

    def __init__(self, M0, D0, Q_lqr, Q_xi, R_lqr):
        # Nominal model, used for the gains and the feedforward
        self.M0 = M0
        self.D0 = D0

        # z_dot = A z + B vartheta, as in the report
        A = -np.linalg.inv(M0) @ D0
        B = np.linalg.inv(M0)

        # Gains, computed once
        self.Kp, self.Ki, _ = lqr_pi_gain(A, B, Q_lqr, Q_xi, R_lqr)

        # Integral of z = nu - nu_d, starts at zero
        self.xi = np.zeros(3)

    def update(self, nu, nu_d, nu_d_dot, dt):
        # Returns tau for this time step, then Euler-steps the integral

        # tau = -Kp (nu - nu_d) - Ki xi + D0 nu_d + M0 nu_d_dot
        tau = pi_control(nu, nu_d, nu_d_dot, self.xi, self.Kp, self.Ki, self.M0, self.D0)

        # xi_dot = nu - nu_d, one Euler step
        self.xi = self.xi + dt * (nu - nu_d)

        return tau
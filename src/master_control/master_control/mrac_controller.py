import numpy as np

from master_control.functions import (lqr_gain, reference_matrix, observer_gain, baseline_control,
                       adaptive_control, update_laws, update_laws_modified,
                       reference_model_dynamics)


class MRACController:
    # MRAC velocity controller that augments an LQR baseline

    def __init__(self, M0, D0, Q_lqr, R_lqr, Q0, eps, sigma, Gamma_k, Gamma_b,
                 use_modified=False, e0=0.002, delta=0.5,
                 theta_max_K=2.0, theta_max_b=3.0, eps_p=0.2):
        # Nominal model, used for the baseline and the reference model
        self.M0 = M0
        self.D0 = D0

        # z_dot = A z + B vartheta, as in the report. B is also used in the update laws
        A = -np.linalg.inv(M0) @ D0
        self.B = np.linalg.inv(M0)

        # Baseline LQR gain, computed once
        self.K_lqr, _ = lqr_gain(A, self.B, Q_lqr, R_lqr)

        # Reference model and observer gain, computed once
        self.A_ref = reference_matrix(M0, D0, self.K_lqr)
        self.L_eps, P_eps = observer_gain(self.A_ref, Q0, eps, sigma)
        self.P_eps_inv = np.linalg.inv(P_eps)

        # Adaptation rates
        self.Gamma_k = Gamma_k
        self.Gamma_b = Gamma_b

        # Dead-zone and projection, only used if use_modified is True
        self.use_modified = use_modified
        self.e0 = e0
        self.delta = delta
        self.theta_max_K = theta_max_K
        self.theta_max_b = theta_max_b
        self.eps_p = eps_p

        # States: reference model and estimates, all start at zero
        self.nu_ref = np.zeros(3)
        self.K_hat_T = np.zeros((3, 3))
        self.b_hat = np.zeros(3)

    def update(self, nu, nu_d, nu_d_dot, dt):
        # Returns tau for this time step, then Euler-steps the reference model and the estimates

        # Baseline: tau_bl = -K_LQR (nu - nu_d) + D0 nu_d + M0 nu_d_dot
        tau_bl = baseline_control(nu, nu_d, nu_d_dot, self.K_lqr, self.M0, self.D0)

        # Adaptive term: tau_ad = -K_hat tau_bl - b_hat
        tau_ad = adaptive_control(tau_bl, self.K_hat_T, self.b_hat)
        tau = tau_bl + tau_ad

        # Error between the vessel and the reference model
        e = nu - self.nu_ref

        # Derivatives, all computed from the states at this time step
        if self.use_modified:
            K_hat_T_dot, b_hat_dot = update_laws_modified(e, tau_bl, self.K_hat_T, self.b_hat,
                                                          self.P_eps_inv, self.B,
                                                          self.Gamma_k, self.Gamma_b,
                                                          self.e0, self.delta,
                                                          self.theta_max_K, self.theta_max_b,
                                                          self.eps_p)
        else:
            K_hat_T_dot, b_hat_dot = update_laws(e, tau_bl, self.P_eps_inv, self.B,
                                                 self.Gamma_k, self.Gamma_b)
        nu_ref_dot = reference_model_dynamics(self.nu_ref, nu, nu_d, nu_d_dot,
                                              self.A_ref, self.L_eps)

        # One Euler step for each state
        self.nu_ref = self.nu_ref + dt * nu_ref_dot
        self.K_hat_T = self.K_hat_T + dt * K_hat_T_dot
        self.b_hat = self.b_hat + dt * b_hat_dot

        return tau
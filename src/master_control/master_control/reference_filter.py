import numpy as np

from master_control.functions import rotation_matrix, limit_length


class ReferenceFilter:
    # Second order reference filter with a CBF for one circular obstacle.
    # State: desired velocity v_d in north-east. Input: desired acceleration u.

    def __init__(self, k_v, v_max, u_nom_max, a_max, t1, t2, p_o, r_o, v_d0=None):
        # Gain in u_nom = -k_v (v_d - v_d_nom)
        self.k_v = k_v

        # Limits: speed of the reference, length of u_nom, and what the vessel can do
        self.v_max = v_max
        self.u_nom_max = u_nom_max
        self.a_max = a_max

        # Time constants in alpha_1 = B1 / t1 and alpha_2 = B2 / t2
        self.t1 = t1
        self.t2 = t2

        # Obstacle: centre in north-east and radius
        self.p_o = np.array(p_o, dtype=float)
        self.r_o = r_o

        # Filter state, starts at zero unless given
        if v_d0 is None:
            self.v_d = np.zeros(2)
        else:
            self.v_d = np.array(v_d0, dtype=float)

        # For the logs: is the CBF active, and is the last safeguard active
        self.cbf_active = False
        self.last_limit_active = False

    def nominal_input(self, v_d_nom):
        # Nominal acceleration that drives v_d towards v_d_nom, both in north-east

        # Limit the nominal desired velocity to v_max
        v_d_nom = limit_length(v_d_nom, self.v_max)

        # u_nom = -k_v (v_d - v_d_nom)
        u_nom = -self.k_v * (self.v_d - v_d_nom)

        # Limit the length of u_nom to u_nom_max
        u_nom = limit_length(u_nom, self.u_nom_max)
        return u_nom

    def cbf(self, p, u_nom):
        # Closed form solution of the CBF-QP for one circular obstacle.
        # Returns the safe input u, and B1 and B2 for the logs.

        # Vector and unit vector from the obstacle to the vessel
        p_e = p - self.p_o
        dist = np.linalg.norm(p_e)
        n = p_e / dist

        # B1 = r_o - |p_e| and B2 = -n^T v_d + B1 / t1
        B1 = self.r_o - dist
        B2 = -n @ self.v_d + B1 / self.t1

        # L_f B2 = -(v_d^T v_d - (n^T v_d)^2) / |p_e| - n^T v_d / t1
        n_v = n @ self.v_d
        Lf_B2 = -(self.v_d @ self.v_d - n_v**2) / dist - n_v / self.t1

        # a = L_f B2 - n^T u_nom + B2 / t2
        a = Lf_B2 - n @ u_nom + B2 / self.t2

        # Safe: keep u_nom. Not safe: move u along n by exactly a
        if a > 0:
            u = u_nom + a * n
            self.cbf_active = True
        else:
            u = u_nom
            self.cbf_active = False

        return u, B1, B2

    def update(self, p, psi, r, nu_d_nom, r_d_dot, dt):
        # Returns nu_d and nu_d_dot for this time step, then Euler-steps v_d.
        # p, psi and r from the observer. nu_d_nom and r_d_dot from the kinematic controller.

        R2 = rotation_matrix(psi)[0:2, 0:2]

        # Nominal desired surge and sway rotated to north-east
        v_d_nom = R2 @ nu_d_nom[0:2]

        # Nominal input, then the CBF
        u_nom = self.nominal_input(v_d_nom)
        u, B1, B2 = self.cbf(p, u_nom)

        # Last safeguard: limit |u| to a_max. Should not be active when t1 is chosen right
        self.last_limit_active = np.linalg.norm(u) > self.a_max
        u = limit_length(u, self.a_max)

        # Output rotated back to the body frame
        nu_d_lin = R2.T @ self.v_d
        nu_d_lin_dot = R2.T @ u + r * np.array([nu_d_lin[1], -nu_d_lin[0]])

        # Yaw is passed on unchanged from the kinematic controller
        nu_d = np.array([nu_d_lin[0], nu_d_lin[1], nu_d_nom[2]])
        nu_d_dot = np.array([nu_d_lin_dot[0], nu_d_lin_dot[1], r_d_dot])

        # One Euler step for the filter state
        self.v_d = self.v_d + dt * u

        return nu_d, nu_d_dot, B1, B2
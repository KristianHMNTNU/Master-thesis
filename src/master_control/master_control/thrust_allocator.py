import numpy as np
from scipy import linalg


class ThrustAllocator:
    # Maneuvering-based dynamic thrust allocation (Gezer and Skjetne 2024)

    def __init__(self, azimuths, fixed, W, w, beta, gamma, eps, Omega_bar, zeta, F_max, rho, mu):
        # azimuths: list of (l_x, l_y), fixed: list of (l_x, l_y, alpha)
        self.m1 = len(azimuths)

        # Extended thrust configuration matrix T_e, one column per element in xi
        columns = []
        for l_x, l_y in azimuths:
            columns.append([1.0, 0.0, -l_y])   # F_x of the azimuth
            columns.append([0.0, 1.0, l_x])    # F_y of the azimuth
        for l_x, l_y, alpha in fixed:
            columns.append([np.cos(alpha), np.sin(alpha),
                            l_x * np.sin(alpha) - l_y * np.cos(alpha)])
        self.T_e = np.array(columns).T
        p = self.T_e.shape[1]

        # Weighted pseudoinverse, xi_p = T_pinv tau_cmd
        W_inv = np.linalg.inv(W)
        self.T_pinv = W_inv @ self.T_e.T @ np.linalg.inv(self.T_e @ W_inv @ self.T_e.T)

        # Orthonormal basis Q for the nullspace of T_e
        self.Q = linalg.null_space(self.T_e)
        q = self.Q.shape[1]

        # Which elements of xi belong to each thruster: two for an azimuth, one for a fixed
        self.idx = []

        # Azimuth i has F_x at place 2i and F_y at place 2i + 1
        for i in range(self.m1):
            self.idx.append([2 * i, 2 * i + 1])

        # The fixed thrusters come after all the azimuth elements, from place 2 m1
        for j in range(len(fixed)):
            self.idx.append([2 * self.m1 + j])

        # Filter states, both start at zero
        self.xi = np.zeros(p)
        self.theta = np.zeros(q)

        # Cost function parameters, one w and one beta per thruster
        self.w = w           # weight of each thruster in the cost
        self.beta = beta     # how much each thruster is pulled towards its reference direction
        self.gamma = gamma   # descent gain
        self.eps = eps       # small number added to |xi_d,i|, so we never divide by zero
        
        # Nominal rate parameters, one value per thruster
        self.Omega_bar = Omega_bar   # rate limit: the largest rate the force can change with
        self.zeta = zeta             # shapes the slope of the rate close to zero error
        
        # Saturation limit and CBF time constant, one value per thruster
        self.F_max = F_max   # largest force the thruster can give
        self.rho = rho       # time constant in the CBF condition

        self.mu = mu         # maneuvering gradient gain, pulls xi_d towards xi

        # Start without preferred directions, change later with set_reference
        self.set_reference(None, [0.0])

    def set_reference(self, alpha_ref, sigma_ref):
        # alpha_ref: one reference angle per azimuth [rad], or None for no preferred direction
        # sigma_ref: preferred sign of each fixed thruster, +1, -1 or 0 for no preference
        self.a_ref = []
        for i in range(self.m1):
            if alpha_ref is None:
                a = np.zeros(2)
            else:
                a = np.array([np.cos(alpha_ref[i]), np.sin(alpha_ref[i])])
            self.a_ref.append(a)

        self.sigma_ref = sigma_ref

    def dynamic_assignment(self, xi_d):
        # Sum over all thrusters inside the brackets in the equation for upsilon
        total = np.zeros(len(self.theta))

        # Azimuth thrusters
        for i in range(self.m1):
            xi_d_i = xi_d[self.idx[i]]       # desired force from thruster i, two elements
            Q_i = self.Q[self.idx[i], :]     # the rows of Q that belong to thruster i

            # Reference direction of azimuth i, chosen with set_reference
            a_ref = self.a_ref[i]

            # The bracket for this thruster, then multiplied by w_i Q_i^T
            bracket = xi_d_i / (np.linalg.norm(xi_d_i) + self.eps) - self.beta[i] * a_ref
            total = total + self.w[i] * Q_i.T @ bracket

        # Fixed thrusters, they come after the azimuths
        for i in range(self.m1, len(self.idx)):
            xi_d_i = xi_d[self.idx[i]]        # desired force from thruster i, one element
            Q_i = self.Q[self.idx[i], :]      # the row of Q that belongs to thruster i
            
            # The bracket for this thruster, then multiplied by w_i Q_i^T
            sigma_ref = self.sigma_ref[i - self.m1]
            bracket = xi_d_i / (np.abs(xi_d_i) + self.eps) - self.beta[i] * sigma_ref
            total = total + self.w[i] * Q_i.T @ bracket

        # upsilon = -gamma (gradient of J with respect to theta)^T
        upsilon = -self.gamma * total
        return upsilon

    def nominal_rate(self, i, xi_d, xi_p_dot, upsilon):
        # Nominal rate kappa_i for thruster i
        xi_i = self.xi[self.idx[i]]         # current force from thruster i
        xi_d_i = xi_d[self.idx[i]]          # desired force from thruster i
        xi_tilde_i = xi_i - xi_d_i          # error between them

        # Term 1: pulls the force towards the solution, never larger than Omega_bar
        term1 = -self.Omega_bar[i] * xi_tilde_i / (np.linalg.norm(xi_tilde_i) + self.zeta[i])

        # Term 2: follows the pseudoinverse solution when tau_cmd changes
        term2 = xi_p_dot[self.idx[i]]

        # Term 3: follows the solution when theta changes
        Q_i = self.Q[self.idx[i], :]
        term3 = Q_i @ upsilon

        kappa_i = term1 + term2 + term3
        return kappa_i

    def safe_rate(self, i, kappa_i):
        # Safe rate kappa_i,safe for thruster i, keeps |xi_i| <= F_max
        xi_i = self.xi[self.idx[i]]
        xi_norm = np.linalg.norm(xi_i)

        # With zero force the thruster is far from the limit, so kappa_i is safe
        if xi_norm == 0:
            return kappa_i

        a_i = xi_norm - self.F_max[i]
        b_i = self.rho[i] * xi_i / xi_norm

        # Check the CBF condition a_i + b_i^T kappa_i <= 0
        condition = a_i + b_i @ kappa_i

        if condition <= 0:
            # Safe: use the nominal rate unchanged
            return kappa_i
        else:
            # Not safe: remove the part of kappa_i along b_i that breaks the condition
            kappa_safe = kappa_i - condition / (b_i @ b_i) * b_i
            return kappa_safe
        
    def theta_rate(self, xi_d, upsilon):
        # (dV/dtheta)^T = -sum over all thrusters of c_i Q_i^T xi_tilde_i, with c_i = w_i
        dV_dtheta = np.zeros(len(self.theta))
        for i in range(len(self.idx)):
            xi_tilde_i = self.xi[self.idx[i]] - xi_d[self.idx[i]]   # error for thruster i
            Q_i = self.Q[self.idx[i], :]                            # rows of Q for thruster i
            dV_dtheta = dV_dtheta - self.w[i] * Q_i.T @ xi_tilde_i

        # theta_dot = upsilon - mu (dV/dtheta)^T
        theta_dot = upsilon - self.mu * dV_dtheta
        return theta_dot

    def update(self, tau_cmd, tau_cmd_dot, dt):
        # Pseudoinverse solution and its time derivative
        xi_p = self.T_pinv @ tau_cmd
        xi_p_dot = self.T_pinv @ tau_cmd_dot

        # The solution the forces move towards, xi_d = xi_p + Q theta
        xi_d = xi_p + self.Q @ self.theta

        # Dynamic assignment, used both in kappa_i and in theta_dot
        upsilon = self.dynamic_assignment(xi_d)

        # Safe rate for each thruster, collected in phi with the same places as xi
        phi = np.zeros(len(self.xi))
        for i in range(len(self.idx)):
            kappa_i = self.nominal_rate(i, xi_d, xi_p_dot, upsilon)
            phi[self.idx[i]] = self.safe_rate(i, kappa_i)

        # Rate of theta
        theta_dot = self.theta_rate(xi_d, upsilon)

        # One Euler step for both states, after all rates are computed
        self.xi = self.xi + dt * phi
        self.theta = self.theta + dt * theta_dot

        # Outputs: force and angle of each azimuth, force of each fixed thruster
        f = np.zeros(len(self.idx))
        alpha = np.zeros(self.m1)

        for i in range(self.m1):
            F_x = self.xi[self.idx[i][0]]
            F_y = self.xi[self.idx[i][1]]
            f[i] = np.sqrt(F_x**2 + F_y**2)
            alpha[i] = np.arctan2(F_y, F_x)

        for i in range(self.m1, len(self.idx)):
            f[i] = self.xi[self.idx[i][0]]

        return f, alpha

def force_to_command(f, f_max):
    # Command u that gives the force f when the propeller has reached its set point,
    # from f = f_max u |u| (Section 3.5), solved for u
    u = np.zeros(len(f))
    for i in range(len(f)):
        u[i] = np.sign(f[i]) * np.sqrt(abs(f[i]) / f_max[i])
    return u
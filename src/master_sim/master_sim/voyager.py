import numpy as np
from mcsimpy.simulator.vessel import Vessel
from mcsimpy.utils import Rz


# 3 DOF DP model of Voyager (surge, sway, yaw).
# Same setup as CSAD_DP_6DOF in mcsimpy: low speed, no Coriolis or restoring forces.
class Voyager_DP_3DOF(Vessel):

    def __init__(self, dt=0.01, *args, method="Euler", **kwargs):
        super().__init__(dt, config_file=None, method=method, dof=3)

        # M and D from the DP lab.
        # Assumes the same origin as the thruster positions in cybership_software_suite.
        self._M = np.array([
            [9.9, 0.0, 0.0],
            [0.0, 10.8, 0.23],
            [0.0, 0.23, 0.89],
        ])
        self._Minv = np.linalg.inv(self._M)
        self._D = np.array([
            [1.35, 0.0, 0.0],
            [0.0, 14.25, 2.13],
            [0.0, 2.13, 1.07],
        ])

    def x_dot(self, x, Uc, betac, tau):
        eta = x[: self._dof]
        nu = x[self._dof :]

        # Current, from NED to body
        nu_cn = Uc * np.array([np.cos(betac), np.sin(betac), 0.0])
        nu_c = Rz(eta[2]).T @ nu_cn
        nu_r = nu - nu_c

        eta_dot = Rz(eta[2]) @ nu
        nu_dot = self._Minv @ (tau - self._D @ nu_r)
        return np.concatenate([eta_dot, nu_dot])

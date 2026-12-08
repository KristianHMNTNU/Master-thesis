import numpy as np
from mcsimpy.simulator.vessel import Vessel
from mcsimpy.utils import Rz


class Voyager_DP_3DOF(Vessel):
    """3 DOF DP simulator model for Cybership Voyager (surge, sway, yaw).

    Used the same way as CSAD_DP_6DOF in mcsimpy, with the same assumptions:
    low speed, no Coriolis and no restoring forces.
    """

    def __init__(self, dt=0.01, *args, method="Euler", **kwargs):
        super().__init__(dt, config_file=None, method=method, dof=3)

        # M and D are from the lab assignment in a course (same values as in
        # DP_lab/backstepping_controller.py and NPO.py). Order: [surge, sway, yaw].
        # ASSUMPTION: The origin is assumed to be the same point that the thruster
        # positions in cybership_software_suite (cybership_dp/voyager/force_controller.py)
        # are given relative to.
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

        nu_cn = Uc * np.array([np.cos(betac), np.sin(betac), 0.0])
        nu_c = Rz(eta[2]).T @ nu_cn
        nu_r = nu - nu_c

        eta_dot = Rz(eta[2]) @ nu
        nu_dot = self._Minv @ (tau - self._D @ nu_r)
        return np.concatenate([eta_dot, nu_dot])

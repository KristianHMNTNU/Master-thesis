import numpy as np

from master_control.functions import rotation_matrix


# Eigenvalues of the observer error dynamics, to check the gains in the report.
#
# The error dynamics are linearized for a constant heading psi, without noise,
# and with the observer model equal to the vessel model (M_o = M, D_o = D).
# With x_tilde = [eta_tilde, nu_tilde, b_tilde] the error dynamics are
#
#   eta_tilde_dot = R nu_tilde - L1 eta_tilde
#   M nu_tilde_dot = -D nu_tilde + R^T b_tilde - R^T L2 eta_tilde
#   b_tilde_dot = -Tb^-1 b_tilde - L3 eta_tilde
#
# The gains are equal in x and y, so the eigenvalues do not depend on psi.
# They are computed for psi = 0 (R = I), and checked for a few other headings.


# Vessel model, eq. (voyager_MD) in the report
M = np.array([[9.9, 0.0, 0.0],
              [0.0, 10.8, 0.23],
              [0.0, 0.23, 0.89]])
D = np.array([[1.35, 0.0, 0.0],
              [0.0, 14.25, 2.13],
              [0.0, 2.13, 1.07]])

# Observer gains, Table obs_gains in the report
L1 = np.diag([4.0, 4.0, 4.0])
L2 = np.diag([9.0, 9.0, 7.0])
L3 = np.diag([0.9, 0.9, 0.7])
Tb = np.array([142.0, 142.0, 142.0])


def error_matrix(psi):
    # A in x_tilde_dot = A x_tilde for a constant heading psi
    R = rotation_matrix(psi)
    M_inv = np.linalg.inv(M)
    Tb_inv = np.diag(1.0 / Tb)
    I = np.eye(3)
    Z = np.zeros((3, 3))

    A = np.block([[-L1, R, Z],
                  [-M_inv @ R.T @ L2, -M_inv @ D, M_inv @ R.T],
                  [-L3, Z, -Tb_inv]])
    return A


# Eigenvalues for psi = 0
eigenvalues = np.linalg.eigvals(error_matrix(0.0))
eigenvalues = eigenvalues[np.argsort(eigenvalues.real)]

print("Eigenvalues of the error dynamics (psi = 0):")
for lam in eigenvalues:
    if abs(lam.imag) < 1e-9:
        print(f"  {lam.real:9.4f}")
    else:
        print(f"  {lam.real:9.4f} {lam.imag:+.4f}i")

# All real parts must be negative
largest_real = np.max(eigenvalues.real)
print(f"Largest real part: {largest_real:.4f}")
if largest_real < 0.0:
    print("All eigenvalues are in the left half plane.")
else:
    print("NOT stable: at least one eigenvalue has a non-negative real part.")

# Same eigenvalues for other headings
print("Largest difference from psi = 0:")
for psi_deg in [45.0, 90.0, 180.0, -120.0]:
    eig_psi = np.linalg.eigvals(error_matrix(np.deg2rad(psi_deg)))
    eig_psi = eig_psi[np.argsort(eig_psi.real)]
    difference = np.max(np.abs(np.sort_complex(eig_psi) - np.sort_complex(eigenvalues)))
    print(f"  psi = {psi_deg:6.1f} deg: {difference:.1e}")

# Tuning rule from the report: 1/Tb << L3/L2 < L1
print("Tuning rule 1/Tb << L3/L2 < L1:")
for i in range(3):
    ratio = L3[i, i] / L2[i, i]
    print(f"  DOF {i + 1}: 1/Tb = {1.0 / Tb[i]:.4f}, L3/L2 = {ratio:.4f}, L1 = {L1[i, i]:.1f}")

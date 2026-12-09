"""Geometry of the manifold of constant risk M = {F = 1} from the fundamental matrix, and the
exact n-scenario representation (paper Propositions 3.8, 4.1, 4.3, Theorem 4.6, Table 1).

Public signatures
-----------------
manifold_geometry(R, y0) -> dict with keys
    eigenvalues (asc), normal, support_function, tangent_basis (n x n-1), curvatures (desc),
    principal_directions (n x n-1, columns), gauss_kronecker_det, gauss_kronecker_prod
second_fundamental_form_fd(F, y0, v, steps) -> float            v^T R v from F(y0 +/- t v), Richardson
scenario_factorization(R, y0, principal_directions, curvatures, support_function) -> dict with keys
    scenarios (n x n, rows s_i), weights (n x n, rows w_i), quadratic_forms (n,)
match_scenario_signs(scenarios, reference) -> np.ndarray       flips rows to agree in sign with reference
"""
from typing import Callable

import numpy as np
from scipy import linalg


def manifold_geometry(R: np.ndarray, y0: np.ndarray) -> dict:
    """Curvature data of M at y0 (F(y0) = 1) from R = R(y0).

    nu = R y0/|R y0|, h = 1/|R y0| (support function), shape operator S = h Pi R Pi on the tangent
    space T = {v : y0^T R v = 0}, principal curvatures = eigenvalues of S, K = det(R) h^(n+1) (Prop. 4.3).
    """
    n = R.shape[0]
    assert np.allclose(R, R.T, atol=1e-6)
    ry = R @ y0
    assert abs(y0 @ ry - 1.0) < 1e-6, "y0 must lie on the manifold: y0^T R y0 = F(y0)^2 = 1"
    norm_ry = np.linalg.norm(ry)
    normal = ry / norm_ry
    h = 1.0 / norm_ry
    tangent = linalg.null_space(ry[None, :])  # orthonormal basis of the tangent space
    assert tangent.shape == (n, n - 1)
    shape_operator = h * tangent.T @ R @ tangent
    shape_operator = 0.5 * (shape_operator + shape_operator.T)
    kappa, vecs = np.linalg.eigh(shape_operator)
    order = np.argsort(kappa)[::-1]
    kappa, vecs = kappa[order], vecs[:, order]
    eigenvalues = np.linalg.eigvalsh(R)
    return {
        "eigenvalues": eigenvalues,
        "normal": normal,
        "support_function": float(h),
        "tangent_basis": tangent,
        "curvatures": kappa,
        "principal_directions": tangent @ vecs,
        "gauss_kronecker_det": float(np.prod(eigenvalues) * h ** (n + 1)),
        "gauss_kronecker_prod": float(np.prod(kappa)),
    }


def second_fundamental_form_fd(F: Callable[[np.ndarray], float], y0: np.ndarray, v: np.ndarray,
                               steps: tuple[float, ...]) -> float:
    """v^T R v for a tangent v from F(y0 + t v) = 1 + (t^2/2) v^T R v + O(t^3) (symmetric second difference).

    Richardson extrapolation over the two steps t and t/2 removes the O(t^2) term of the symmetric difference.
    """
    estimates = []
    for t in steps:
        d_t = (F(y0 + t * v) + F(y0 - t * v) - 2.0 * F(y0)) / t ** 2
        d_half = (F(y0 + 0.5 * t * v) + F(y0 - 0.5 * t * v) - 2.0 * F(y0)) / (0.5 * t) ** 2
        estimates.append((4.0 * d_half - d_t) / 3.0)
    return float(np.mean(estimates))


def scenario_factorization(R: np.ndarray, y0: np.ndarray, principal_directions: np.ndarray,
                           curvatures: np.ndarray, support_function: float) -> dict:
    """Exact n-scenario representation (Proposition 3.8 with m = n).

    w_1 = y0, w_2..w_n = principal directions, s_i = R w_i / sqrt(w_i^T R w_i); then sum_i s_i s_i^T = R.
    """
    n = R.shape[0]
    weights = np.vstack([y0[None, :], principal_directions.T])
    quad = np.einsum("ij,jk,ik->i", weights, R, weights)
    scenarios = (R @ weights.T).T / np.sqrt(quad)[:, None]
    assert np.allclose(quad[1:], curvatures / support_function, atol=1e-6), "w_i^T R w_i must equal kappa_i / h"
    assert scenarios.shape == (n, n)
    return {"scenarios": scenarios, "weights": weights, "quadratic_forms": quad}


def match_scenario_signs(scenarios: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Flip rows of scenarios so that each has non-negative inner product with its reference row (signs are arbitrary)."""
    signs = np.sign(np.einsum("ij,ij->i", scenarios, reference))
    signs[signs == 0] = 1.0
    return scenarios * signs[:, None]

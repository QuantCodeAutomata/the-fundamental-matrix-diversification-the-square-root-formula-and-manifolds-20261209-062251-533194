"""Cartan tensor C_xi = (1/4) D^3(F^2)(xi) of the risk function (paper Section 6).

C_ijk(xi) = (1/2) d_k R_ij(xi); C_xi(u, v, w) = (1/2) u^T (D_w R(xi)) v  (Definition 6.3).

Public signatures (F is a callable y -> float in stand-alone units)
------------------------------------------------------------------
cartan_tensor(F, y, eps=config.CARTAN_STEP, eps_cap=config.CARTAN_STEP_RELATIVE_CAP,
              h=config.FD_STEP, h_cap=config.FD_STEP_RELATIVE_CAP) -> (n, n, n) array [i, j, k]
symmetrize(C) -> (n, n, n) array
consistency_residuals(C, y) -> dict   symmetry_residual, contraction_residual (max |sum_j C_ijk y_j|), tensor_scale
cubic_form(C, w) -> float             C(w, w, w)
spectral_norm(C, y, n_starts, seed) -> dict   norm, argmax (unit vector), norm_full_sphere
frobenius_norm(C) -> float            ||C||_F with ||C||_F^2 = sum_ijk C_ijk^2
directional_norm(C, y, n_starts, seed) -> float   (1/2)... sup_{|w|=1} ||D_w R||_op / 2 with D_w R = 2 C(., ., w)
path_identity(F, y0, k, ...) -> dict  left side 2 * int C_gamma(e_k, e_k, gammadot) dt, right side R_kk(y0) - 1
"""
import itertools
from typing import Callable

import numpy as np
from scipy import linalg, optimize

from src import config
from src.fundamental import fundamental_matrix

RiskFunction = Callable[[np.ndarray], float]


def cartan_tensor(F: RiskFunction, y: np.ndarray, eps: float = config.CARTAN_STEP,
                  eps_cap: float = config.CARTAN_STEP_RELATIVE_CAP, h: float = config.FD_STEP,
                  h_cap: float = config.FD_STEP_RELATIVE_CAP) -> np.ndarray:
    """C_ijk(y) = (1/2) d_k R_ij(y): central differences of calibrated R(y +/- eps e_k) with Richardson (eps, eps/2)."""
    y = np.asarray(y, dtype=float)
    n = y.size
    steps = np.minimum(eps, eps_cap * y)

    def d_k_R(k: int, step: float) -> np.ndarray:
        e = np.zeros(n)
        e[k] = step
        plus = fundamental_matrix(F, y + e, h, h_cap)
        minus = fundamental_matrix(F, y - e, h, h_cap)
        return (plus - minus) / (2.0 * step)

    C = np.empty((n, n, n))
    for k in range(n):
        d_full = d_k_R(k, steps[k])
        d_half = d_k_R(k, steps[k] / 2.0)
        C[:, :, k] = 0.5 * (4.0 * d_half - d_full) / 3.0
    return C


def symmetrize(C: np.ndarray) -> np.ndarray:
    """Average of C over all index permutations (C is totally symmetric by Lemma 6.4)."""
    return sum(np.transpose(C, p) for p in itertools.permutations(range(3))) / 6.0


def consistency_residuals(C: np.ndarray, y: np.ndarray) -> dict:
    """Lemma 6.4 residuals: total symmetry and C_y(y, ., .) = 0 (equivalently (D_w R) y = 0)."""
    sym = symmetrize(C)
    contraction = np.einsum("ijk,j->ik", C, y)  # sum_j C_ijk y_j
    return {
        "symmetry_residual": float(np.abs(C - sym).max()),
        "contraction_residual": float(np.abs(contraction).max()),
        "tensor_scale": float(np.abs(C).max()),
    }


def cubic_form(C: np.ndarray, w: np.ndarray) -> float:
    """C(w, w, w) = sum_ijk C_ijk w_i w_j w_k."""
    return float(np.einsum("ijk,i,j,k->", C, w, w, w))


def _maximize_abs(fun: Callable[[np.ndarray], float], dim: int, n_starts: int, seed: int) -> tuple[float, np.ndarray]:
    """Maximise |fun(w)| over the unit sphere of R^dim; fun is evaluated at w/|w| (multi-start BFGS plus axis starts)."""
    rng = np.random.default_rng(seed)
    starts = list(rng.standard_normal((n_starts, dim))) + list(np.eye(dim))
    best_value, best_w = -np.inf, None
    for w0 in starts:
        res = optimize.minimize(lambda w: -abs(fun(w / np.linalg.norm(w))), w0, method="BFGS",
                                options={"gtol": 1e-10})
        if -res.fun > best_value:
            best_value, best_w = -res.fun, res.x / np.linalg.norm(res.x)
    return float(best_value), best_w


def _complement_basis(y: np.ndarray) -> np.ndarray:
    return linalg.null_space(np.asarray(y, dtype=float)[None, :])


def spectral_norm(C: np.ndarray, y: np.ndarray, n_starts: int = config.N_NORM_STARTS,
                  seed: int = config.NORM_SEED) -> dict:
    """||C_y|| = sup_{|w|=1} |C(w,w,w)|, maximised on the unit sphere of the orthogonal complement of y
    (Proposition 6.8 (ii)); the maximum over the whole sphere is returned as a cross-check."""
    Q = _complement_basis(y)
    value, w = _maximize_abs(lambda z: cubic_form(C, Q @ z), Q.shape[1], n_starts, seed)
    full, _ = _maximize_abs(lambda z: cubic_form(C, z), C.shape[0], n_starts, seed)
    return {"norm": value, "argmax": Q @ w, "norm_full_sphere": full}


def frobenius_norm(C: np.ndarray) -> float:
    """||C||_F = sqrt(sum_ijk C_ijk^2) = (1/2) sqrt(sum_k ||d_k R||_F^2) (Proposition 6.8 (iii))."""
    return float(np.sqrt(np.sum(C ** 2)))


def directional_norm(C: np.ndarray, y: np.ndarray, n_starts: int = config.N_NORM_STARTS,
                     seed: int = config.NORM_SEED) -> float:
    """(1/2) sup_{|w|=1} ||D_w R||_op with D_w R = 2 sum_k w_k C_..k; equals ||C|| for symmetric C (Prop. 6.8)."""
    Q = _complement_basis(y)

    def op_norm(z: np.ndarray) -> float:
        d_w_R = 2.0 * np.einsum("ijk,k->ij", C, Q @ z)
        return float(np.abs(np.linalg.eigvalsh(0.5 * (d_w_R + d_w_R.T))).max())

    value, _ = _maximize_abs(op_norm, Q.shape[1], n_starts, seed)
    return 0.5 * value


def path_identity(F: RiskFunction, y0: np.ndarray, k: int, n_nodes: int = config.PATH_NODES,
                  t_min: float = config.PATH_T_MIN,
                  delta: float = config.PATH_STEP, delta_cap: float = config.PATH_STEP_RELATIVE_CAP,
                  h: float = config.FD_STEP, h_cap: float = config.FD_STEP_RELATIVE_CAP) -> dict:
    """Identity (6.2): 2 * int_gamma C_{gamma(t)}(e_k, e_k, gammadot) dt = R(y0)_kk - R(e_k)_kk = R(y0)_kk - 1.

    gamma(t) = (1 - t) e_k + t y0 on the straight segment; the integrand (1/2) e_k^T (D_gammadot R) e_k is
    the central difference in t of R_kk(gamma(t)) with Richardson (delta, delta/2), integrated with
    Gauss-Legendre quadrature on [t_min, 1]. The segment [0, t_min] is not integrated: the series CDF is
    too expensive when some coordinates are nearly zero, and R_kk(gamma(t_min)) - 1 is reported instead
    ("R_kk_start"); "rhs_from_start" = R_kk(y0) - R_kk(gamma(t_min)) is the exact value of the integral truncated at t_min.
    """
    n = y0.size
    e_k = np.zeros(n)
    e_k[k] = 1.0

    def gamma(t: float) -> np.ndarray:
        return (1.0 - t) * e_k + t * y0

    def R_kk(t: float) -> float:
        return float(fundamental_matrix(F, gamma(t), h, h_cap)[k, k])

    def d_dt(t: float) -> float:
        step = min(delta, delta_cap * t, delta_cap * (1.0 - t))
        central = lambda s: (R_kk(t + s) - R_kk(t - s)) / (2.0 * s)
        return (4.0 * central(step / 2.0) - central(step)) / 3.0

    nodes, wts = np.polynomial.legendre.leggauss(n_nodes)
    nodes, wts = t_min + 0.5 * (1.0 - t_min) * (nodes + 1.0), 0.5 * (1.0 - t_min) * wts
    integrand = np.array([0.5 * d_dt(t) for t in nodes])  # C_gamma(e_k, e_k, gammadot)
    lhs = float(2.0 * wts @ integrand)
    r_kk_start = R_kk(t_min)
    r_kk_y0 = float(fundamental_matrix(F, y0, h, h_cap)[k, k])
    return {"lhs": lhs, "rhs": r_kk_y0 - 1.0, "rhs_from_start": r_kk_y0 - r_kk_start,
            "R_kk_start": r_kk_start, "R_kk_y0": r_kk_y0, "nodes": nodes, "integrand": integrand}

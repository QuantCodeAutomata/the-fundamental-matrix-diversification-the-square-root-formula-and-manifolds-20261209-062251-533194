"""Fundamental matrix R(y) = (1/2) Hessian of F^2 and derived quantities (paper Sections 2-3).

Public signatures (F is a callable y -> float, the risk function in stand-alone units)
-----------------------------------------------------------------------------------
fundamental_matrix(F, y, base_step=config.FD_STEP, relative_cap=config.FD_STEP_RELATIVE_CAP) -> (n, n) array
gradient_of_F(F, y, base_step=..., relative_cap=...) -> (n,) array     independent FD gradient of F
marginal_capital_rates(R, y, F_value) -> (n,) array                   (R y)_k / F(y)
euler_allocation(R, y, f1) -> (n,) array                              y_k (R y)_k * f1 / F(y)^2 with F(y) = 1
standalone_understatement(R) -> (n,) array                             1 - sqrt(R_kk)
taylor_remainder(F, R, y0, v, t) -> float                              F^2(y0 + t v) - z^T R z
"""
from typing import Callable

import numpy as np

from src import config
from src.finite_diff import coordinate_steps, gradient_richardson, hessian_richardson

RiskFunction = Callable[[np.ndarray], float]


def fundamental_matrix(F: RiskFunction, y: np.ndarray, base_step: float = config.FD_STEP,
                       relative_cap: float = config.FD_STEP_RELATIVE_CAP) -> np.ndarray:
    """R(y) = (1/2) Hessian of F^2 at y (Definition 3.1), by Richardson-extrapolated central differences."""
    y = np.asarray(y, dtype=float)
    steps = coordinate_steps(y, base_step, relative_cap)
    return 0.5 * hessian_richardson(lambda z: F(z) ** 2, y, steps)


def gradient_of_F(F: RiskFunction, y: np.ndarray, base_step: float = config.FD_STEP,
                  relative_cap: float = config.FD_STEP_RELATIVE_CAP) -> np.ndarray:
    """Gradient of F at y by Richardson-extrapolated central differences (marginal capital rates)."""
    y = np.asarray(y, dtype=float)
    return gradient_richardson(F, y, coordinate_steps(y, base_step, relative_cap))


def marginal_capital_rates(R: np.ndarray, y: np.ndarray, F_value: float) -> np.ndarray:
    """Marginal capital rates grad F(y) = R(y) y / F(y) (Lemma 3.2: R y = F grad F)."""
    return R @ y / F_value


def euler_allocation(R: np.ndarray, y: np.ndarray, f1: float) -> np.ndarray:
    """Euler allocation of the aggregate capital f1 at a point y with F(y) = 1: f1 * y_k (R y)_k."""
    return f1 * y * (R @ y)


def standalone_understatement(R: np.ndarray) -> np.ndarray:
    """Relative understatement 1 - sqrt(R_kk) of the stand-alone capital 1 by the calibrated square-root formula."""
    return 1.0 - np.sqrt(np.diag(R))


def taylor_remainder(F: RiskFunction, R: np.ndarray, y0: np.ndarray, v: np.ndarray, t: float) -> float:
    """F^2(z) - z^T R(y0) z at z = y0 + t v (Theorem 3.3: this is O(t^3))."""
    z = y0 + t * v
    return float(F(z) ** 2 - z @ R @ z)

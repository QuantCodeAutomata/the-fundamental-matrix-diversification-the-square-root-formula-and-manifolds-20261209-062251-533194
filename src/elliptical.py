"""Elliptical (Gaussian) toy model used to validate the Cartan-tensor pipeline (Theorem 6.1, Proposition 6.6).

For a centred elliptical P&L, F(y) = sqrt(y^T P y) in stand-alone units with P the correlation matrix,
so R(y) = P is constant and the Cartan tensor vanishes.

Public signatures
-----------------
gaussian_correlation() -> (n, n) array
elliptical_risk_function(P) -> callable y -> float
"""
from typing import Callable

import numpy as np

from src import config


def gaussian_correlation() -> np.ndarray:
    """Correlation matrix of the claims L_1..L_5 of Example 2.11 (common shock Y loads on lines 1, 2, 5)."""
    P = np.eye(config.N_LINES)
    P[0, 1] = P[1, 0] = config.ELLIPTICAL_CORR_12
    for k in (0, 1):
        P[k, 4] = P[4, k] = config.ELLIPTICAL_CORR_15
    assert np.all(np.linalg.eigvalsh(P) > 0)
    return P


def elliptical_risk_function(P: np.ndarray) -> Callable[[np.ndarray], float]:
    """F(y) = sqrt(y^T P y), the VaR of a centred elliptical portfolio in stand-alone units."""
    return lambda y: float(np.sqrt(np.asarray(y) @ P @ np.asarray(y)))

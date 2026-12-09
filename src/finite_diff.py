"""Central finite differences with Richardson extrapolation (paper Example 2.11: derivatives by
finite differences with Richardson extrapolation).

Public signatures
-----------------
coordinate_steps(y, base_step, relative_cap) -> np.ndarray
gradient_richardson(g, y, steps) -> np.ndarray             g: R^n -> R
hessian_richardson(g, y, steps) -> np.ndarray              symmetric n x n
"""
from typing import Callable

import numpy as np


def coordinate_steps(y: np.ndarray, base_step: float, relative_cap: float) -> np.ndarray:
    """Per-coordinate steps min(base_step, relative_cap * y_k), keeping y +/- step positive."""
    y = np.asarray(y, dtype=float)
    assert np.all(y > 0) and base_step > 0 and 0 < relative_cap < 1
    return np.minimum(base_step, relative_cap * y)


def _gradient_central(g: Callable[[np.ndarray], float], y: np.ndarray, steps: np.ndarray) -> np.ndarray:
    n = y.size
    grad = np.empty(n)
    for k in range(n):
        e = np.zeros(n)
        e[k] = steps[k]
        grad[k] = (g(y + e) - g(y - e)) / (2.0 * steps[k])
    return grad


def _hessian_central(g: Callable[[np.ndarray], float], y: np.ndarray, steps: np.ndarray) -> np.ndarray:
    n = y.size
    g0 = g(y)
    hess = np.empty((n, n))
    for k in range(n):
        ek = np.zeros(n)
        ek[k] = steps[k]
        hess[k, k] = (g(y + ek) - 2.0 * g0 + g(y - ek)) / steps[k] ** 2
        for l in range(k + 1, n):
            el = np.zeros(n)
            el[l] = steps[l]
            value = (g(y + ek + el) - g(y + ek - el) - g(y - ek + el) + g(y - ek - el)) / (
                4.0 * steps[k] * steps[l])
            hess[k, l] = hess[l, k] = value
    return hess


def gradient_richardson(g: Callable[[np.ndarray], float], y: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Gradient of g at y: central differences with steps h and h/2, extrapolated by (4 D_{h/2} - D_h)/3."""
    y = np.asarray(y, dtype=float)
    steps = np.asarray(steps, dtype=float)
    return (4.0 * _gradient_central(g, y, steps / 2.0) - _gradient_central(g, y, steps)) / 3.0


def hessian_richardson(g: Callable[[np.ndarray], float], y: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Hessian of g at y: central differences with steps h and h/2, extrapolated by (4 D_{h/2} - D_h)/3."""
    y = np.asarray(y, dtype=float)
    steps = np.asarray(steps, dtype=float)
    return (4.0 * _hessian_central(g, y, steps / 2.0) - _hessian_central(g, y, steps)) / 3.0

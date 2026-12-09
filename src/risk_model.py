"""Gamma common-shock model of Example 2.11: capital f(u), stand-alone units and F(y).

Public signatures
-----------------
portfolio_gamma_parameters(u) -> (shapes, rates)
capital_f(u) -> float                       f(u) = VaR_0.995(u^T X)
standalone_capitals() -> np.ndarray         x_k = f(e_k)
risk_function_F(y, x) -> float              F(y) = f(D^{-1} y), D = diag(x)
"""
import numpy as np

from src import config
from src.gamma_sum import sum_gamma_quantile


def portfolio_gamma_parameters(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shapes and rates of the independent gammas whose sum is u^T L, for u >= 0 (Example 2.11).

    Uses c * Gamma(alpha, beta) ~ Gamma(alpha, beta / c); components with zero scale are dropped.
    """
    u = np.asarray(u, dtype=float)
    assert u.shape == (config.N_LINES,) and np.all(u >= 0) and np.any(u > 0)
    shapes = list(config.LINE_GAMMA_SHAPES)
    scales = list(u)
    rates = [beta for beta in config.LINE_GAMMA_RATES]
    shock_scale = config.COMMON_SHOCK_LOADING * sum(u[k] for k in config.COMMON_SHOCK_LINES)
    shapes.append(config.COMMON_SHOCK_SHAPE)
    scales.append(shock_scale)
    rates.append(config.COMMON_SHOCK_RATE)
    keep = [i for i, c in enumerate(scales) if c > 0]
    return (np.array([shapes[i] for i in keep]),
            np.array([rates[i] / scales[i] for i in keep]))


def capital_f(u: np.ndarray) -> float:
    """f(u) = VaR_0.995(u^T X) = Q_0.995(u^T L) - E[u^T L], X_k = E[L_k] - L_k (Example 2.11)."""
    u = np.asarray(u, dtype=float)
    shapes, rates = portfolio_gamma_parameters(u)
    return sum_gamma_quantile(config.QUANTILE_LEVEL, shapes, rates) - config.EXPECTED_CLAIM * float(u.sum())


def standalone_capitals() -> np.ndarray:
    """Stand-alone capitals x_k = f(e_k) (Section 2.3)."""
    return np.array([capital_f(np.eye(config.N_LINES)[k]) for k in range(config.N_LINES)])


def risk_function_F(y: np.ndarray, x: np.ndarray) -> float:
    """Risk function in stand-alone units F(y) = f(D^{-1} y), D = diag(x) (Section 2.3)."""
    return capital_f(np.asarray(y, dtype=float) / x)


def build_running_example() -> dict:
    """Running example in stand-alone units: keys x, f1, y0, F (callable y -> F(y)), undiversified, diversification."""
    x = standalone_capitals()
    f1 = capital_f(np.ones(config.N_LINES))
    return {
        "x": x,
        "f1": f1,
        "y0": x / f1,
        "F": lambda y: risk_function_F(y, x),
        "undiversified": float(np.abs(x).sum()),
        "diversification": 1.0 - f1 / float(np.abs(x).sum()),
    }

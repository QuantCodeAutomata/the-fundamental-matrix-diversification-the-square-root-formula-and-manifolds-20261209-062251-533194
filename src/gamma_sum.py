"""Distribution of a sum of independent gamma variables (Moschopoulos series) and its quantile."""
import numpy as np
from scipy import optimize, special, stats

from src import config


def moschopoulos_weights(shapes: np.ndarray, rates: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Mixture weights of the Moschopoulos series for S = sum_i Gamma(a_i, b_i).

    Returns (weights, A, b_star): S has the law sum_k weights[k] * Gamma(A + k, b_star).
    Custom implementation of the series of Moschopoulos (1985) (paper reference [Mo85]).
    """
    shapes = np.asarray(shapes, dtype=float)
    rates = np.asarray(rates, dtype=float)
    assert shapes.shape == rates.shape and shapes.ndim == 1 and shapes.size > 0
    assert np.all(shapes > 0) and np.all(rates > 0)
    b_star = rates.max()
    total_shape = shapes.sum()
    q = 1.0 - rates / b_star
    c_star = float(np.exp(np.sum(shapes * np.log(rates / b_star))))
    max_terms = config.MOSCHOPOULOS_MAX_TERMS
    tail_factor = 1.0 / max(1.0 - q.max(), 1e-300)
    power = np.ones_like(q)
    delta = np.zeros(max_terms + 1)  # delta[j] = sum_i a_i q_i^j
    p = np.zeros(max_terms + 1)
    p[0] = 1.0
    cumulative = c_star
    last = 0
    for k in range(1, max_terms + 1):
        power = power * q
        delta[k] = shapes @ power
        p[k] = np.dot(delta[1:k + 1], p[k - 1::-1]) / k
        cumulative += c_star * p[k]
        last = k
        # Weights are positive; past the mode the tail is bounded by w_k / (1 - q_max).  The residual
        # 1 - cumulative cannot be used alone: summation round-off keeps it near 1e-14.
        past_mode = p[k] < p[k - 1]
        if 1.0 - cumulative < config.MOSCHOPOULOS_TOL or (past_mode and c_star * p[k] * tail_factor < config.MOSCHOPOULOS_TOL):
            break
    else:
        raise RuntimeError("Moschopoulos series did not converge within the term cap")
    weights = c_star * p[:last + 1]
    return weights, float(total_shape), float(b_star)


def sum_gamma_cdf(x: float, weights: np.ndarray, total_shape: float, b_star: float) -> float:
    """CDF at x of the Moschopoulos mixture sum_k weights[k] Gamma(A + k, b_star)."""
    k = np.arange(weights.size)
    return float(weights @ special.gammainc(total_shape + k, b_star * x))


def sum_gamma_quantile(p: float, shapes: np.ndarray, rates: np.ndarray) -> float:
    """p-quantile of a sum of independent Gamma(a_i, b_i) variables (brentq on the series CDF).

    Brackets: Gamma(A, max b) <=_st S <=_st Gamma(A, min b).
    """
    shapes = np.asarray(shapes, dtype=float)
    rates = np.asarray(rates, dtype=float)
    assert 0.0 < p < 1.0
    weights, total_shape, b_star = moschopoulos_weights(shapes, rates)
    lower = stats.gamma.ppf(p, a=total_shape, scale=1.0 / b_star)
    upper = stats.gamma.ppf(p, a=total_shape, scale=1.0 / rates.min())
    if upper <= lower * (1.0 + 1e-15):
        return float(lower)
    root = optimize.brentq(
        lambda x: sum_gamma_cdf(x, weights, total_shape, b_star) - p,
        lower, upper, xtol=config.QUANTILE_XTOL, rtol=4 * np.finfo(float).eps,
    )
    return float(root)

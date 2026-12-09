import numpy as np
from scipy import stats

from src.gamma_sum import moschopoulos_weights, sum_gamma_cdf, sum_gamma_quantile


def test_weights_sum_to_one():
    w, _, _ = moschopoulos_weights(np.array([1 / 3, 2.0, 1.0]), np.array([0.7, 2.0, 1.3]))
    assert abs(w.sum() - 1.0) < 1e-12 and np.all(w >= 0)


def test_equal_rates_reduce_to_single_gamma():
    q = sum_gamma_quantile(0.995, np.array([1.0, 1.0]), np.array([2.0, 2.0]))
    assert abs(q - stats.gamma.ppf(0.995, a=2, scale=0.5)) < 1e-10


def test_two_exponentials_closed_form():
    # S = Exp(1) + Exp(2): CDF = 1 - 2 e^{-x} + e^{-2x}
    w, A, b = moschopoulos_weights(np.array([1.0, 1.0]), np.array([1.0, 2.0]))
    x = 1.7
    assert abs(sum_gamma_cdf(x, w, A, b) - (1 - 2 * np.exp(-x) + np.exp(-2 * x))) < 1e-12


def test_quantile_inverts_cdf():
    shapes, rates = np.array([1 / 3, 1 / 3, 2.0, 1.0]), np.array([2 / 3, 1.0, 2.0, 0.5])
    q = sum_gamma_quantile(0.9, shapes, rates)
    w, A, b = moschopoulos_weights(shapes, rates)
    assert abs(sum_gamma_cdf(q, w, A, b) - 0.9) < 1e-10

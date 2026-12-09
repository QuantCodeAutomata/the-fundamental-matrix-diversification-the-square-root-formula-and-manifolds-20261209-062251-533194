import numpy as np
from scipy import stats

from src import config
from src.risk_model import build_running_example, capital_f, portfolio_gamma_parameters

MODEL = build_running_example()


def test_standalone_capitals_match_paper():
    assert np.allclose(MODEL["x"], config.PAPER_X, atol=config.REPRODUCTION_TOL)
    assert abs(MODEL["x"][2] - (stats.gamma.ppf(0.995, a=2, scale=0.5) - 1)) < 1e-9


def test_aggregate_and_diversification():
    assert abs(MODEL["f1"] - config.PAPER_F1) < config.REPRODUCTION_TOL
    assert abs(MODEL["undiversified"] - config.PAPER_UNDIVERSIFIED) < config.REPRODUCTION_TOL
    assert abs(MODEL["diversification"] - config.PAPER_DIVERSIFICATION) < 1e-3
    assert np.allclose(MODEL["y0"], config.PAPER_Y0, atol=config.REPRODUCTION_TOL)


def test_positive_homogeneity_and_subadditivity():
    u = np.array([0.7, 1.2, 0.9, 1.4, 0.5])
    assert abs(capital_f(3.0 * u) - 3.0 * capital_f(u)) < 1e-9
    assert capital_f(u) < sum(MODEL["x"] * u) + 1e-12


def test_gamma_parameters_pool_common_shock():
    shapes, rates = portfolio_gamma_parameters(np.ones(5))
    assert len(shapes) == 6 and np.isclose(rates[-1], 1 / 1.5)


def test_F_is_one_on_pure_portfolios():
    assert np.allclose([MODEL["F"](e) for e in np.eye(5)], 1.0, atol=1e-10)

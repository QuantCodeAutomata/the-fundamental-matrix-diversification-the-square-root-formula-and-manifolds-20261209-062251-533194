import numpy as np

from src import config
from src.elliptical import elliptical_risk_function, gaussian_correlation
from src.fundamental import euler_allocation, fundamental_matrix, gradient_of_F, standalone_understatement
from src.risk_model import build_running_example

MODEL = build_running_example()
R = fundamental_matrix(MODEL["F"], MODEL["y0"])


def test_R_matches_example_3_5():
    assert np.abs(R - np.array(config.PAPER_R_Y0)).max() < 0.005


def test_lemma_3_2_identities():
    y0, F = MODEL["y0"], MODEL["F"]
    assert np.allclose(R, R.T)
    assert abs(y0 @ R @ y0 - 1.0) < 1e-6
    assert np.allclose(R @ y0, gradient_of_F(F, y0), atol=1e-5)
    assert np.allclose(fundamental_matrix(F, 2 * y0), R, atol=1e-5)


def test_euler_allocation_and_understatement():
    assert abs(euler_allocation(R, MODEL["y0"], MODEL["f1"]).sum() - MODEL["f1"]) < 1e-6
    assert abs(standalone_understatement(R)[2] - config.PAPER_STANDALONE_UNDERSTATEMENT_34) < 0.002


def test_elliptical_model_gives_constant_R():
    P = gaussian_correlation()
    y = np.array([0.3, 0.8, 0.5, 0.2, 0.9])
    assert np.allclose(fundamental_matrix(elliptical_risk_function(P), y), P, atol=1e-8)

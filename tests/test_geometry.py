import numpy as np

from src import config
from src.fundamental import fundamental_matrix
from src.geometry import manifold_geometry, match_scenario_signs, scenario_factorization
from src.risk_model import build_running_example

MODEL = build_running_example()
R = fundamental_matrix(MODEL["F"], MODEL["y0"])
GEO = manifold_geometry(R, MODEL["y0"])


def test_example_3_10_values():
    assert np.allclose(GEO["eigenvalues"], config.PAPER_R_EIGENVALUES, atol=0.002)
    assert abs(GEO["support_function"] - config.PAPER_SUPPORT_FUNCTION) < 0.002
    assert np.allclose(GEO["curvatures"], config.PAPER_PRINCIPAL_CURVATURES, atol=0.002)
    assert abs(GEO["gauss_kronecker_det"] - config.PAPER_GAUSS_KRONECKER) < 0.002


def test_gauss_kronecker_two_routes_agree():
    assert abs(GEO["gauss_kronecker_det"] - GEO["gauss_kronecker_prod"]) < 1e-6


def test_scenarios_reproduce_R_and_table_1():
    fact = scenario_factorization(R, MODEL["y0"], GEO["principal_directions"], GEO["curvatures"], GEO["support_function"])
    assert np.allclose(fact["scenarios"].T @ fact["scenarios"], R, atol=1e-10)
    S = match_scenario_signs(fact["scenarios"], np.array(config.PAPER_SCENARIOS))
    assert np.abs(S - np.array(config.PAPER_SCENARIOS)).max() < 0.005


def test_synthetic_sphere_has_unit_curvatures():
    # F(y) = |y| (R = I) at y0 = e_1: the unit sphere has all principal curvatures 1, h = 1, K = 1
    geo = manifold_geometry(np.eye(4), np.array([1.0, 0, 0, 0]))
    assert np.allclose(geo["curvatures"], 1.0) and abs(geo["gauss_kronecker_det"] - 1.0) < 1e-12

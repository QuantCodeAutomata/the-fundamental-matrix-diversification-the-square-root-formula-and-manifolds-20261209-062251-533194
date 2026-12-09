import numpy as np

from src.cartan import cartan_tensor, consistency_residuals, cubic_form, frobenius_norm, spectral_norm, symmetrize
from src.elliptical import elliptical_risk_function, gaussian_correlation


def test_cartan_vanishes_for_elliptical_model():
    F = elliptical_risk_function(gaussian_correlation())
    assert np.abs(cartan_tensor(F, np.array([0.4, 0.7, 0.5, 0.9, 0.3]))).max() < 1e-6


def test_cubic_form_norm_and_symmetry_on_known_tensor():
    n = 3
    C = np.zeros((n, n, n))
    C[0, 0, 0] = 2.0  # C(w,w,w) = 2 w_1^3, spectral norm 2 on the unit sphere
    y = np.array([0.0, 1.0, 1.0])
    assert abs(spectral_norm(C, np.array([1.0, 1.0, 1.0]), n_starts=20, seed=0)["norm_full_sphere"] - 2.0) < 1e-6
    assert np.allclose(symmetrize(C), C)
    assert abs(frobenius_norm(C) - 2.0) < 1e-12
    assert abs(cubic_form(C, np.array([1.0, 0, 0])) - 2.0) < 1e-12
    assert consistency_residuals(C, y)["symmetry_residual"] < 1e-12

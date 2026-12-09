"""Experiment 4: Cartan tensor of the running example - FD estimation, Lemma 6.4 consistency, spectral norm,
Frobenius bounds, 40 sampled mixes (Example 6.11), path-integral identity (6.2) and elliptical validation.

Run from the repository root: python -m exp.exp4_cartan_tensor
"""
import numpy as np
import pandas as pd

from src import config
from src.cartan import (cartan_tensor, consistency_residuals, directional_norm, frobenius_norm, path_identity,
                        spectral_norm)
from src.elliptical import elliptical_risk_function, gaussian_correlation
from src.fundamental import fundamental_matrix
from src.reporting import write_json, write_table
from src.risk_model import build_running_example
from exp.exp1_running_example import sample_mixes


def norms_at(F, y: np.ndarray, n: int = config.N_LINES) -> dict:
    """Tensor, spectral norm (orthogonal complement of y), Frobenius norm and the Prop. 6.8 bounds at y."""
    C = cartan_tensor(F, y)
    spec = spectral_norm(C, y)
    frob = frobenius_norm(C)
    return {"C": C, "norm": spec["norm"], "frobenius": frob,
            "lower_bound": frob / (n - 1), "upper_bound": frob, "directional_norm": directional_norm(C, y)}


def point_at_y0(model: dict) -> dict:
    """Estimation, consistency checks (Lemma 6.4) and norms of C at y_0, plus the homogeneity check at 2 y_0."""
    y0, F = model["y0"], model["F"]
    res = norms_at(F, y0)
    cons = consistency_residuals(res["C"], y0)
    C2 = cartan_tensor(F, 2.0 * y0, eps=2.0 * config.CARTAN_STEP, h=2.0 * config.FD_STEP)
    cons["homogeneity_residual"] = float(np.abs(C2 - 0.5 * res["C"]).max())
    return {"y0": {k: v for k, v in res.items() if k != "C"}, "consistency": cons, "C": res["C"]}


def sampled_norms(model: dict) -> pd.DataFrame:
    """||C_xi|| at the 40 mixes xi = D u normalised to the manifold, xi / F(xi) (Example 6.11)."""
    rows = []
    for i, u in enumerate(sample_mixes(config.SAMPLE_SEED)):
        xi = model["x"] * u
        xi = xi / model["F"](xi)
        res = norms_at(model["F"], xi)
        rows.append({"sample": i, "cartan_norm": res["norm"], "frobenius": res["frobenius"],
                     "lower_bound": res["lower_bound"], "directional_norm": res["directional_norm"]})
    return pd.DataFrame(rows)


def elliptical_validation() -> dict:
    """Gaussian toy model: R(y) = P and C = 0 at random mixes (Theorem 6.1, Proposition 6.6)."""
    P = gaussian_correlation()
    F = elliptical_risk_function(P)
    rng = np.random.default_rng(config.ELLIPTICAL_SEED)
    r_err, c_max = [], []
    for _ in range(config.N_ELLIPTICAL_POINTS):
        y = rng.uniform(0.2, 1.0, size=config.N_LINES)
        r_err.append(np.abs(fundamental_matrix(F, y) - P).max())
        c_max.append(np.abs(cartan_tensor(F, y)).max())
    return {"max_abs_R_minus_P": float(max(r_err)), "max_abs_C": float(max(c_max))}


def main() -> dict:
    model = build_running_example()
    y0 = model["y0"]
    at_y0 = point_at_y0(model)
    sampled = sampled_norms(model)
    paths = {}
    for k in (2, 3):
        res = path_identity(model["F"], y0, k)
        paths[f"line_{k + 1}"] = {key: val for key, val in res.items() if key not in ("nodes", "integrand")}
    metrics = {
        "cartan_norm_y0": at_y0["y0"], "consistency_y0": at_y0["consistency"],
        "sampled_max_cartan_norm": float(sampled["cartan_norm"].max()),
        "sampled_median_cartan_norm": float(sampled["cartan_norm"].median()),
        "sampled_bounds_hold": bool(((sampled["lower_bound"] <= sampled["cartan_norm"] + 1e-6)
                                     & (sampled["cartan_norm"] <= sampled["frobenius"] + 1e-6)).all()),
        "path_identity": paths, "elliptical_validation": elliptical_validation(),
    }
    write_json("exp4_metrics", metrics)
    write_table("exp4_sampled_cartan_norms", sampled)
    print(metrics)
    return metrics


if __name__ == "__main__":
    main()

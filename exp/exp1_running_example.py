"""Experiment 1: running example (Example 2.11) - capitals, diversification, y_0, convexity/monotonicity on 40 mixes.

Run from the repository root: python -m exp.exp1_running_example
"""
import numpy as np
import pandas as pd

from src import config
from src.fundamental import fundamental_matrix
from src.reporting import write_json, write_table
from src.risk_model import build_running_example, capital_f


def sample_mixes(seed: int, n: int = config.N_SAMPLES) -> np.ndarray:
    """n mixes u with independent components uniform on [SAMPLE_LOW, SAMPLE_HIGH] (Example 2.11)."""
    return np.random.default_rng(seed).uniform(config.SAMPLE_LOW, config.SAMPLE_HIGH, size=(n, config.N_LINES))


def convexity_monotonicity(model: dict, u_samples: np.ndarray) -> pd.DataFrame:
    """Per mix: smallest eigenvalue of R(y), y = D u, and smallest marginal capital rate min_k (R y)_k / F(y)."""
    rows = []
    for i, u in enumerate(u_samples):
        y = model["x"] * u
        R = fundamental_matrix(model["F"], y)
        rates = R @ y / model["F"](y)
        rows.append({"sample": i, "min_eigenvalue": float(np.linalg.eigvalsh(R).min()),
                     "min_marginal_rate": float(rates.min())})
    return pd.DataFrame(rows)


def main() -> dict:
    model = build_running_example()
    x, f1, y0, F = model["x"], model["f1"], model["y0"], model["F"]
    checks = {
        "F_at_pure_portfolios": [F(e) for e in np.eye(config.N_LINES)],
        "F_at_x_minus_f1": F(x) - f1,
        "homogeneity_f": capital_f(2.5 * np.ones(config.N_LINES)) / capital_f(np.ones(config.N_LINES)) - 2.5,
        "homogeneity_F": F(3.0 * y0) / F(y0) - 3.0,
    }
    samples = convexity_monotonicity(model, sample_mixes(config.SAMPLE_SEED))
    seeds = [convexity_monotonicity(model, sample_mixes(s)) for s in range(1, config.N_SEED_SENSITIVITY + 1)]
    seed_min_eig = np.array([s["min_eigenvalue"].min() for s in seeds])
    seed_min_rate = np.array([s["min_marginal_rate"].min() for s in seeds])
    metrics = {
        "standalone_capitals": x, "f1": f1, "undiversified_capital": model["undiversified"],
        "diversification_ratio": model["diversification"], "y0": y0,
        "y0_inf_norm": float(np.abs(y0).max()), "y0_l1_norm": float(np.abs(y0).sum()),
        "sampled_min_eigenvalue": float(samples["min_eigenvalue"].min()),
        "sampled_min_marginal_rate": float(samples["min_marginal_rate"].min()),
        "all_eigenvalues_positive": bool((samples["min_eigenvalue"] > 0).all()),
        "all_marginal_rates_positive": bool((samples["min_marginal_rate"] > 0).all()),
        "seed_sensitivity_min_eigenvalue": {"min": seed_min_eig.min(), "median": np.median(seed_min_eig), "max": seed_min_eig.max()},
        "seed_sensitivity_min_marginal_rate": {"min": seed_min_rate.min(), "median": np.median(seed_min_rate), "max": seed_min_rate.max()},
        "sanity_checks": checks, "sample_seed": config.SAMPLE_SEED,
    }
    write_json("exp1_metrics", metrics)
    write_table("exp1_sampled_mixes", samples)
    print(f"x = {np.round(x, 3)}\nf(1) = {f1:.3f}, ||x||_1 = {model['undiversified']:.3f}, "
          f"diversification = {model['diversification']:.3%}\ny0 = {np.round(y0, 3)}")
    print(f"sampled min eigenvalue = {metrics['sampled_min_eigenvalue']:.3f}, "
          f"min marginal rate = {metrics['sampled_min_marginal_rate']:.3f}")
    return metrics


if __name__ == "__main__":
    main()

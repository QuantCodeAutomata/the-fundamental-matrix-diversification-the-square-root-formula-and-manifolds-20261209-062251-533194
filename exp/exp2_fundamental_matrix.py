"""Experiment 2: fundamental matrix at y_0, Lemma 3.2 identities, marginal rates, Euler allocation,
square-root-formula understatement and the Theorem 3.3 Taylor check (Examples 3.5).

Run from the repository root: python -m exp.exp2_fundamental_matrix
"""
import numpy as np
import pandas as pd

from src import config
from src.finite_diff import coordinate_steps, hessian_richardson
from src.fundamental import (euler_allocation, fundamental_matrix, gradient_of_F, marginal_capital_rates,
                             standalone_understatement, taylor_remainder)
from src.reporting import write_json, write_table
from src.risk_model import build_running_example, capital_f


def hessian_route_via_f(model: dict) -> np.ndarray:
    """Cross-check route: (1/2) Hessian of f^2 at u = 1 rescaled, R = D^{-1} (1/2 Hess f^2) D^{-1} (chain rule)."""
    u1 = np.ones(config.N_LINES)
    D_inv = np.diag(1.0 / model["x"])
    steps = coordinate_steps(u1, config.FD_STEP / model["x"].min(), config.FD_STEP_RELATIVE_CAP)
    H = 0.5 * hessian_richardson(lambda u: capital_f(u) ** 2, u1, steps)
    return D_inv @ H @ D_inv


def taylor_table(model: dict, R: np.ndarray) -> pd.DataFrame:
    """Remainder F^2(y0 + t v) - z^T R z for random unit directions v and steps t; with the fitted order."""
    rng = np.random.default_rng(config.TAYLOR_SEED)
    rows = []
    for d in range(config.N_TAYLOR_DIRECTIONS):
        v = rng.normal(size=config.N_LINES)
        v /= np.linalg.norm(v)
        rem = [taylor_remainder(model["F"], R, model["y0"], v, t) for t in config.TAYLOR_STEPS]
        order = np.polyfit(np.log(config.TAYLOR_STEPS), np.log(np.abs(rem)), 1)[0]
        for t, r in zip(config.TAYLOR_STEPS, rem):
            rows.append({"direction": d, "t": t, "remainder": r, "fitted_order": order})
    return pd.DataFrame(rows)


def main() -> dict:
    model = build_running_example()
    y0, F, f1 = model["y0"], model["F"], model["f1"]
    R = fundamental_matrix(F, y0)
    R_via_f = hessian_route_via_f(model)
    grad = gradient_of_F(F, y0)
    R_scaled = fundamental_matrix(F, config.HOMOGENEITY_SCALE * y0)
    H_F = R - np.outer(grad, grad)  # R = grad F grad F^T + F H_F with F(y0) = 1
    rates = marginal_capital_rates(R, y0, F(y0))
    euler = euler_allocation(R, y0, f1)
    understatement = standalone_understatement(R)
    paper_R = np.array(config.PAPER_R_Y0)
    taylor = taylor_table(model, R)
    identities = {
        "symmetry_max_abs": float(np.abs(R - R.T).max()),
        "homogeneity_max_abs": float(np.abs(R_scaled - R).max()),
        "R_y0_minus_gradF_max_abs": float(np.abs(R @ y0 - grad).max()),
        "y0_R_y0_minus_F2": float(y0 @ R @ y0 - F(y0) ** 2),
        "H_F_y0_max_abs": float(np.abs(H_F @ y0).max()),
        "route_difference_max_abs": float(np.abs(R - R_via_f).max()),
        "F_y0": F(y0),
    }
    metrics = {
        "R_y0": R, "R_y0_via_f_route": R_via_f, "R_y0_max_abs_diff_to_paper": float(np.abs(R - paper_R).max()),
        "identities": identities, "marginal_capital_rates": rates, "gradient_fd": grad,
        "euler_allocation": euler, "euler_allocation_sum": float(euler.sum()),
        "standalone_understatement": understatement,
        "taylor_median_fitted_order": float(taylor["fitted_order"].median()),
        "taylor_min_fitted_order": float(taylor["fitted_order"].min()),
    }
    write_json("exp2_metrics", metrics)
    write_table("exp2_taylor_check", taylor)
    np.set_printoptions(precision=3, suppress=True)
    print(f"R(y0) =\n{R}\nmax |R - paper| = {metrics['R_y0_max_abs_diff_to_paper']:.4f}")
    print(f"rates = {rates}\neuler = {euler} (sum {euler.sum():.3f})\nunderstatement = {understatement}")
    print(identities)
    print("median Taylor order", metrics["taylor_median_fitted_order"])
    return metrics


if __name__ == "__main__":
    main()

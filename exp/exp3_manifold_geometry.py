"""Experiment 3: geometry of the manifold of constant risk at y_0 and its five-scenario representation
(Example 3.10, Propositions 3.8, 4.1, 4.3, Theorem 4.6, Table 1, Example 4.9).

Run from the repository root: python -m exp.exp3_manifold_geometry
"""
import numpy as np
import pandas as pd

from src import config
from src.fundamental import fundamental_matrix
from src.geometry import manifold_geometry, match_scenario_signs, scenario_factorization, second_fundamental_form_fd
from src.reporting import write_json, write_table
from src.risk_model import build_running_example

SCENARIO_LABELS = ("Euler scenario", "swap lines 1,2", "lines 3,4 vs line 5", "line 5 vs lines 1,2", "swap lines 3,4")


def second_form_check(model: dict, R: np.ndarray, geo: dict) -> pd.DataFrame:
    """h v^T R v against the finite-difference second derivative of F along tangent unit vectors."""
    rng = np.random.default_rng(config.GEOMETRY_SEED)
    T = geo["tangent_basis"]
    vectors = [geo["principal_directions"][:, i] for i in range(T.shape[1])]
    for _ in range(config.N_RANDOM_TANGENTS):
        z = rng.normal(size=T.shape[1])
        vectors.append(T @ (z / np.linalg.norm(z)))
    rows = []
    for i, v in enumerate(vectors):
        analytic = float(v @ R @ v)
        fd = second_fundamental_form_fd(model["F"], model["y0"], v, config.CURVATURE_FD_STEPS)
        rows.append({"vector": f"principal_{i + 1}" if i < T.shape[1] else f"random_{i - T.shape[1] + 1}",
                     "vRv": analytic, "vRv_fd": fd, "abs_diff": abs(analytic - fd)})
    return pd.DataFrame(rows)


def main() -> dict:
    model = build_running_example()
    y0 = model["y0"]
    R = fundamental_matrix(model["F"], y0)
    geo = manifold_geometry(R, y0)
    fact = scenario_factorization(R, y0, geo["principal_directions"], geo["curvatures"], geo["support_function"])
    S = match_scenario_signs(fact["scenarios"], np.array(config.PAPER_SCENARIOS))
    paper_S = np.array(config.PAPER_SCENARIOS)
    grad = R @ y0
    H_F = R - np.outer(grad, grad)
    S_rest = fact["scenarios"][1:]
    checks = {
        "sum_ss_minus_R_max_abs": float(np.abs(fact["scenarios"].T @ fact["scenarios"] - R).max()),
        "sum_rest_ss_minus_H_F_max_abs": float(np.abs(S_rest.T @ S_rest - H_F).max()),
        "s1_minus_gradF_max_abs": float(np.abs(fact["scenarios"][0] - grad).max()),
        "orthogonality_max_abs": float(np.abs(fact["weights"] @ R @ fact["weights"].T
                                              - np.diag(fact["quadratic_forms"])).max()),
        "s_dot_w_minus_diag_max_abs": float(np.abs(fact["scenarios"] @ fact["weights"].T
                                                   - np.diag(np.sqrt(fact["quadratic_forms"]))).max()),
        "scenario_max_abs_diff_to_table1": float(np.abs(S - paper_S).max()),
    }
    sff = second_form_check(model, R, geo)
    metrics = {
        "R_eigenvalues": geo["eigenvalues"], "support_function": geo["support_function"],
        "unit_normal": geo["normal"], "principal_curvatures": geo["curvatures"],
        "gauss_kronecker_det_formula": geo["gauss_kronecker_det"],
        "gauss_kronecker_product_of_curvatures": geo["gauss_kronecker_prod"],
        "positive_definite": bool(geo["eigenvalues"].min() > 0),
        "second_fundamental_form_max_abs_diff": float(sff["abs_diff"].max()),
        "scenario_checks": checks, "scenarios_table1_order": S,
        "largest_curvature_scenario_is_swap_12": bool(abs(S[1, 0]) > 0.5 and abs(S[1, 1]) > 0.5 and abs(S[1, 2:]).max() < 0.05),
        "smallest_curvature_scenario_is_swap_34": bool(abs(S[4, 2]) > 0.4 and abs(S[4, 3]) > 0.4 and abs(S[4, [0, 1, 4]]).max() < 0.05),
    }
    write_json("exp3_metrics", metrics)
    scen = pd.DataFrame(S, columns=[f"line_{k + 1}" for k in range(config.N_LINES)])
    scen.insert(0, "curvature", np.concatenate([[np.nan], geo["curvatures"]]))
    scen.insert(0, "scenario", SCENARIO_LABELS)
    write_table("exp3_scenarios", scen)
    write_table("exp3_second_fundamental_form_check", sff)
    np.set_printoptions(precision=3, suppress=True)
    print("eigenvalues", geo["eigenvalues"], "h", round(geo["support_function"], 3))
    print("curvatures", geo["curvatures"], "K", geo["gauss_kronecker_det"], geo["gauss_kronecker_prod"])
    print(S)
    print(checks)
    print("SFF max diff", metrics["second_fundamental_form_max_abs_diff"])
    return metrics


if __name__ == "__main__":
    main()

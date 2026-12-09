# The Fundamental Matrix: Diversification, the Square-Root Formula, and Manifolds of Constant Risk

Paper: Christiane Scholl and Joachim Paulusch, *The Fundamental Matrix: Diversification, the Square-Root Formula, and
Manifolds of Constant Risk*, arXiv:2612.13479v1 [math.SG], 8 Dec 2026.

The repository reproduces the numerical results of the paper's running example (Example 2.11): five lines of business with
gamma claims coupled by a common shock, capitalised by the 99.5% Value-at-Risk of the unexpected loss. The risk function
f(u) = VaR_0.995(u^T X) is evaluated exactly (Moschopoulos series for sums of independent gammas, root-finding for the
quantile); derivatives are central finite differences with Richardson extrapolation. No market data is used, so there is
no data loader and no API key.

| Experiment | Script | Content | Paper reference |
|---|---|---|---|
| 1 | `exp/exp1_running_example.py` | stand-alone capitals, f(1), diversification ratio, y_0, convexity/monotonicity on 40 mixes | Example 2.11, Example 5.5 |
| 2 | `exp/exp2_fundamental_matrix.py` | R(y_0), Lemma 3.2 identities, marginal rates, Euler allocation, square-root understatement, Taylor check | Lemma 3.2, Theorem 3.3, Example 3.5 |
| 3 | `exp/exp3_manifold_geometry.py` | curvature of the manifold of constant risk, five-scenario representation | Example 3.10, Props. 3.8, 4.1, 4.3, Table 1, Example 4.9 |
| 4 | `exp/exp4_cartan_tensor.py` | Cartan tensor, consistency, norms, identity (6.2), elliptical validation | Lemma 6.4, Prop. 6.8, Example 6.11, eq. (6.2) |

## Layout
- `src/` library modules (`config.py` holds all parameters): `gamma_sum.py` (Moschopoulos series, quantile),
  `risk_model.py` (f, F, stand-alone units), `finite_diff.py`, `fundamental.py`, `geometry.py`, `cartan.py`,
  `elliptical.py`, `reporting.py`.
- `exp/` experiment scripts; `tests/` pytest suite; `results/` metrics (`.json`, `.csv`) and `RESULTS.md`.
- `data/` contains only `__init__.py`: the model is analytic and uses neither market data nor simulated data.

## Usage
```
pip install -r requirements.txt
python -m pytest
python -m exp.exp1_running_example
python -m exp.exp2_fundamental_matrix   # seconds
python -m exp.exp3_manifold_geometry    # seconds
python -m exp.exp4_cartan_tensor
bash reproduce.sh                       # tests and all experiments
```
All experiments run with the paper's full configuration; there is no reduced mode. Results are written to `results/`.

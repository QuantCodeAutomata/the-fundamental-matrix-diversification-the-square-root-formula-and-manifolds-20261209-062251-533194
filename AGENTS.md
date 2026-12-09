# Guide for coding agents

Implements the running example of Scholl & Paulusch, *The Fundamental Matrix: Diversification, the Square-Root Formula,
and Manifolds of Constant Risk* (arXiv:2612.13479): fundamental matrix, manifold geometry and Cartan tensor of the
five-line gamma common-shock VaR model.

## Layout
- `src/`: flat modules. `config.py` holds every parameter (module-level, commented with its source); `gamma_sum.py` is the
  Moschopoulos series and quantile; `risk_model.py` gives f, F and `build_running_example()`; `finite_diff.py`,
  `fundamental.py`, `geometry.py`, `cartan.py`, `elliptical.py` implement the paper's objects; `reporting.py` writes results.
- `exp/`: one script per experiment (`python -m exp.exp1_running_example`, `exp2_fundamental_matrix`,
  `exp3_manifold_geometry`, `exp4_cartan_tensor`). `tests/`: pytest. `results/`: aggregate metrics and `RESULTS.md`.
- `data/`: only `__init__.py`; no market data is used (analytic model), so no API keys are needed.

## Commands
- Setup: `pip install -r requirements.txt`. Tests: `python -m pytest` (also `python -m pytest -m "not market_data"`;
  there are no market-data tests). Full paper configuration: the commands in README.md (no reduced mode);
  `bash reproduce.sh` runs all.

## Conventions
- Parameters only in `src/config.py`; data only through `data/` (none is used here); no raw or date-indexed series in the repo.
- API keys, if ever needed, only in an uncommitted `.env`.
- Re-running an experiment overwrites its files in `results/`; numbers and verdicts in `results/RESULTS.md` must be checked
  against the new files and updated by hand.

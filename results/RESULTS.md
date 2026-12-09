# Results: The Fundamental Matrix: Diversification, the Square-Root Formula, and Manifolds of Constant Risk

Christiane Scholl and Joachim Paulusch, arXiv:2612.13479v1 (8 Dec 2026). All numbers below come from the files in
`results/` written by the final runs (`exp1_metrics.json`, `exp2_metrics.json`, `exp3_metrics.json`, `exp4_metrics.json`
and the `.csv` tables). Data: none (the model of Example 2.11 is analytic and evaluated exactly; the paper uses no market
data either). Verdict thresholds: reproduced = within 10% of the paper's value (or within its printed rounding);
partially reproduced = within 50%; otherwise not reproduced.

## Running example: stand-alone capitals, aggregate capital, diversification ratio, convexity and monotonicity checks
| Metric | Paper | Here | Verdict |
|---|---|---|---|
| x_1 = x_2 | 4.679 | 4.679 | reproduced |
| x_3 = x_4 = x_5 | 2.715 | 2.715 | reproduced |
| f(1) | 8.115 | 8.115 | reproduced |
| ‖x‖_1 | 17.503 | 17.503 | reproduced |
| diversification ratio | 53.6% | 53.64% | reproduced |
| y_0 | (0.577, 0.577, 0.335, 0.335, 0.335) | (0.577, 0.577, 0.335, 0.335, 0.335) | reproduced |
| ‖y_0‖_inf, ‖y_0‖_1 | 0.577, 2.157 | 0.577, 2.157 | reproduced |
| smallest eigenvalue of R over 40 mixes (seed 0) | 0.41 | 0.401 | reproduced |
| smallest marginal capital rate over 40 mixes (seed 0) | 0.064 | 0.043 | partially reproduced |
| convexity and monotonicity on all 40 mixes (eigenvalues and rates positive) | holds | holds | reproduced |

Over 20 further seeds the sampled minimum eigenvalue lies in [0.389, 0.432] (median 0.413) and the minimum marginal rate in
[0.046, 0.070] (median 0.055), so the paper's 0.41 and 0.064 lie within the sample-to-sample range; the paper gives no seed.
Sanity checks: F(e_k) = 1 to 1e-15, f(2.5·1) = 2.5 f(1) to 1e-14.

## Fundamental matrix at the current portfolio: marginal capital rates, Euler allocation, square-root understatement
| Metric | Paper | Here | Verdict |
|---|---|---|---|
| R(y_0) (Example 3.5) | printed matrix | max abs. difference 0.0004 | reproduced |
| marginal capital rates | (0.605, 0.605, 0.153, 0.153, 0.598) | (0.605, 0.605, 0.153, 0.153, 0.598) | reproduced |
| Euler allocation (sum) | (2.830, 2.830, 0.416, 0.416, 1.623) (8.115) | (2.830, 2.830, 0.416, 0.416, 1.623) (8.115) | reproduced |
| 1 − sqrt(R_33) = 1 − sqrt(R_44) | 19.4% | 19.44% | reproduced |
| 1 − sqrt(R_11), 1 − sqrt(R_55) | about 0.1%, about −1% | 0.04%, −1.05% | reproduced |

Lemma 3.2 identities hold to finite-difference accuracy (all residuals below 1e-7): symmetry, R(2y_0) = R(y_0),
R y_0 = grad F (independent gradient), y_0^T R y_0 = F² = 1, H_F y_0 = 0; the two routes (Hessian of F² in y, Hessian of f²
at u = 1 rescaled) agree to 5e-8. Theorem 3.3: the remainder F²(y_0 + t v) − z^T R z has fitted order 2.99 in t (median over
10 directions; minimum 2.76), i.e. O(t³).

## Geometry of the manifold of constant risk and its five-scenario representation (Table 1)
| Metric | Paper | Here | Verdict |
|---|---|---|---|
| eigenvalues of R(y_0) | 0.610, 0.636, 0.685, 1.034, 1.353 | 0.610, 0.636, 0.685, 1.034, 1.353 | reproduced |
| support function h | 0.938 | 0.938 | reproduced |
| principal curvatures | 0.970, 0.690, 0.634, 0.597 | 0.970, 0.690, 0.634, 0.597 | reproduced |
| Gauss-Kronecker curvature K | 0.254 | 0.2536 (determinant formula and product of curvatures agree to 2e-8) | reproduced |
| Table 1 scenarios (up to sign) | printed table | max abs. difference 0.0003 | reproduced |

Further checks: Σ s_i s_iᵀ = R to 3e-16, Σ_{i≥2} s_i s_iᵀ = H_F to 3e-8, s_1 = grad F to 3e-8, w_iᵀ R w_j = 0 for i ≠ j,
w_iᵀ R w_i = κ_i/h. The finite-difference second derivative of F along tangent directions matches vᵀRv to 9e-6.
The largest curvature belongs to the swap of lines 1 and 2, the smallest to the swap of lines 3 and 4 (as in the paper).

## Cartan tensor of the running example
| Metric | Paper | Here | Verdict |
|---|---|---|---|
| ‖C_{y_0}‖ | about 0.93 | 0.929 | reproduced |
| largest ‖C_ξ‖ over the 40 normalised mixes | about 1.25 | 1.250 | reproduced |
| identity (6.2), lines 3 and 4: 2∫C(e_k,e_k,γ̇)dt | −0.351 | −0.3511 (integrated from t = 0.05; see deviations) | reproduced |
| elliptical toy model: R = P, C = 0 | holds | max abs. R − P 1.2e-11, max abs. C 6.7e-10 | reproduced |

Consistency of the estimated tensor at y_0 (Lemma 6.4): symmetry residual 1.7e-6, max |Σ_j C_ijk y_j| 3.9e-6 (tensor scale
0.75), homogeneity residual |C_{2y_0} − C_{y_0}/2| 1.6e-10. Prop. 6.8: ‖C_{y_0}‖ = 0.929, (1/2) sup‖D_w R‖_op = 0.929,
Frobenius norm 1.431, lower bound ‖C‖_F/(n−1) = 0.358; the bounds ‖C‖_F/(n−1) ≤ ‖C‖ ≤ ‖C‖_F hold at all 40 sampled mixes.
The median sampled norm is 1.089.

## Deviations from the paper
- Random mixes: the paper gives no distribution beyond u ∈ [0.5, 1.5]^5 and no seed; independent uniform components,
  seed 0 and raw mixes y = Du are used (R is scale-invariant). The sampled minimum marginal rate (0.043 vs 0.064) is
  sample-dependent: the minima over 20 other seeds range over [0.046, 0.070].
- Identity (6.2) is integrated along the straight segment from e_k to y_0 over t ∈ [0.05, 1] (24 Gauss-Legendre nodes). Near
  the pure portfolio the Moschopoulos series needs a very large number of terms (tens of thousands per evaluation for
  t ≤ 0.02), so [0, 0.05] is skipped. There R_kk(γ(0.05)) = 1.000025, so the omitted part of the integral is about 2.5e-5;
  the exact value of the truncated integral, R_kk(y_0) − R_kk(γ(0.05)), is −0.35111, equal to the integral computed.
- Finite-difference steps (h = 0.02 in stand-alone units, capped at 20% of the coordinate; Richardson with h and h/2), the
  series truncation (1e-14) and the quantile tolerance (1e-13) are not specified in the paper.
- Scenario signs 2–5 are arbitrary and matched to Table 1; curvatures are in descending order.
- The eigenvalue and marginal-rate checks are evaluated in stand-alone units y = Du, in which the fundamental matrix is defined.

## Not reproduced
Nothing to report: every compared quantity of the four experiments is computed; the only partially reproduced value is the
sample-dependent minimum marginal rate discussed above.

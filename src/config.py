"""Parameters of all experiments (running example of Example 2.11 and Sections 3-6 of the paper)."""

# ---------------------------------------------------------------- model (Example 2.11)
N_LINES = 5  # number of lines of business n (Example 2.11)
QUANTILE_LEVEL = 0.995  # Value-at-Risk confidence level of the unexpected loss (Example 2.11)
LINE_GAMMA_SHAPES = (1.0 / 3.0, 1.0 / 3.0, 2.0, 2.0, 1.0)  # shape alpha_k of the independent Gamma_k (Example 2.11)
LINE_GAMMA_RATES = (2.0 / 3.0, 2.0 / 3.0, 2.0, 2.0, 2.0)  # rate beta_k of the independent Gamma_k (Example 2.11)
COMMON_SHOCK_SHAPE = 1.0  # shape of the common shock Y (Example 2.11)
COMMON_SHOCK_RATE = 1.0  # rate of the common shock Y (Example 2.11)
COMMON_SHOCK_LINES = (0, 1, 4)  # zero-based indices of lines 1, 2, 5 that load on Y (Example 2.11)
COMMON_SHOCK_LOADING = 0.5  # loading of Y in L_k for k in COMMON_SHOCK_LINES (Example 2.11)
EXPECTED_CLAIM = 1.0  # E[L_k] for every line (Example 2.11)

# ---------------------------------------------------------------- numerics (not specified in the paper)
MOSCHOPOULOS_TOL = 1e-14  # residual weight at which the Moschopoulos series is truncated
MOSCHOPOULOS_MAX_TERMS = 200000  # hard cap on the number of series terms
QUANTILE_XTOL = 1e-13  # absolute tolerance of the root finder for the quantile
FD_STEP = 0.02  # base step h of the central-difference Hessian of F^2, stand-alone units
FD_STEP_RELATIVE_CAP = 0.2  # step in coordinate k is at most this fraction of y_k
CARTAN_STEP = 0.04  # base step eps for d_k R of the Cartan tensor, stand-alone units
CARTAN_STEP_RELATIVE_CAP = 0.25  # eps in coordinate k is at most this fraction of y_k

# ---------------------------------------------------------------- reference values printed in the paper
PAPER_X = (4.679, 4.679, 2.715, 2.715, 2.715)  # stand-alone capitals (Example 2.11)
PAPER_F1 = 8.115  # aggregate capital f(1) (Example 2.11)
PAPER_UNDIVERSIFIED = 17.503  # ||x||_1 (Example 2.11)
PAPER_DIVERSIFICATION = 0.536  # 1 - f(1)/||x||_1 (Example 2.11)
PAPER_Y0 = (0.577, 0.577, 0.335, 0.335, 0.335)  # current mix on M (Example 2.11)
PAPER_Y0_INF_NORM = 0.577  # ||y_0||_inf (Example 5.5)
PAPER_Y0_L1_NORM = 2.157  # ||y_0||_1 (Example 5.5)
PAPER_MIN_EIGENVALUE_SAMPLE = 0.41  # smallest eigenvalue of R over the 40 mixes (Example 2.11)
PAPER_MIN_MARGINAL_RATE_SAMPLE = 0.064  # smallest marginal capital rate over the 40 mixes (Example 2.11)
PAPER_R_Y0 = (  # fundamental matrix R(y_0) (Example 3.5)
    (0.999, -0.035, -0.049, -0.049, 0.243),
    (-0.035, 0.999, -0.049, -0.049, 0.243),
    (-0.049, -0.049, 0.649, 0.013, -0.036),
    (-0.049, -0.049, 0.013, 0.649, -0.036),
    (0.243, 0.243, -0.036, -0.036, 1.021),
)
PAPER_MARGINAL_RATES = (0.605, 0.605, 0.153, 0.153, 0.598)  # grad F(y_0) (Example 3.5)
PAPER_EULER_ALLOCATION = (2.830, 2.830, 0.416, 0.416, 1.623)  # Euler allocation of f(1) (Example 3.5)
PAPER_STANDALONE_UNDERSTATEMENT_34 = 0.194  # 1 - sqrt(R_33) (Example 3.5)
PAPER_R_EIGENVALUES = (0.610, 0.636, 0.685, 1.034, 1.353)  # eigenvalues of R(y_0) (Example 3.10)
PAPER_SUPPORT_FUNCTION = 0.938  # h = 1/|R y_0| (Example 3.10)
PAPER_PRINCIPAL_CURVATURES = (0.970, 0.690, 0.634, 0.597)  # principal curvatures (Example 3.10)
PAPER_GAUSS_KRONECKER = 0.254  # K = det(R) h^(n+1) (Example 4.9)
PAPER_SCENARIOS = (  # Table 1, loss per unit of stand-alone capital (signs of rows 2-5 arbitrary)
    (0.605, 0.605, 0.153, 0.153, 0.598),
    (0.719, -0.719, 0.0, 0.0, 0.0),
    (-0.177, -0.177, 0.530, 0.530, -0.449),
    (-0.292, -0.292, 0.163, 0.163, 0.680),
    (0.0, 0.0, -0.564, 0.564, 0.0),
)
PAPER_CARTAN_NORM_Y0 = 0.93  # ||C_{y_0}|| (Example 6.11)
PAPER_CARTAN_NORM_SAMPLE_MAX = 1.25  # largest ||C_xi|| over the 40 mixes (Example 6.11)
PAPER_ELLIPTICAL_DEVIATION = 0.351  # 1 - R(y_0)_33 (eq. (6.2))
REPRODUCTION_TOL = 0.005  # tolerance on three-decimal reference values (rounding of the paper)

# ---------------------------------------------------------------- exp 1: sampled mixes (Example 2.11)
N_SAMPLES = 40  # number of randomly sampled neighbouring mixes (Example 2.11)
SAMPLE_LOW = 0.5  # lower bound of each component of u (Example 2.11)
SAMPLE_HIGH = 1.5  # upper bound of each component of u (Example 2.11)
SAMPLE_SEED = 0  # seed of the sampling; the paper gives none
N_SEED_SENSITIVITY = 20  # number of alternative seeds for the sample dependence of the minima (not specified)

# ---------------------------------------------------------------- exp 2: identities and Taylor check
HOMOGENEITY_SCALE = 2.0  # lambda in R(lambda y_0) = R(y_0) (Lemma 3.2)
N_TAYLOR_DIRECTIONS = 10  # random unit directions for the Theorem 3.3 check
TAYLOR_STEPS = (0.025, 0.05, 0.1, 0.2)  # step sizes t of the Theorem 3.3 check, stand-alone units
TAYLOR_SEED = 1  # seed of the directions (not specified in the paper)

# ---------------------------------------------------------------- exp 3: geometry
CURVATURE_FD_STEPS = (0.05, 0.1)  # t of the second-fundamental-form check (not specified)
N_RANDOM_TANGENTS = 5  # random tangent unit vectors in the second-fundamental-form check (not specified)
GEOMETRY_SEED = 2  # seed of the random tangent vectors (not specified)

# ---------------------------------------------------------------- exp 4: Cartan tensor
N_NORM_STARTS = 200  # random starts of the cubic-form maximisation (not specified)
NORM_SEED = 3  # seed of the maximisation starts (not specified)
PATH_T_MIN = 0.05  # start of the path integral; [0, PATH_T_MIN] is skipped (series CDF too slow near the pure portfolio)
PATH_NODES = 24  # Gauss-Legendre nodes on [PATH_T_MIN, 1] for the path integral (6.2) (not specified)
PATH_STEP = 0.02  # base step delta in the path parameter t for D_gammadot R (not specified)
PATH_STEP_RELATIVE_CAP = 0.25  # delta is at most this fraction of t (keeps coordinates positive)
ELLIPTICAL_SEED = 4  # seed of the random mixes in the elliptical validation (not specified)
N_ELLIPTICAL_POINTS = 5  # number of mixes in the elliptical validation (not specified)
ELLIPTICAL_VARIANCES = (1.0, 1.0, 0.5, 0.5, 0.5)  # Var(L_k) of the Gaussian toy model (moments of Example 2.11)
ELLIPTICAL_CORR_12 = 0.25  # Corr(L_1, L_2) of the Gaussian toy model (moments of Example 2.11)
ELLIPTICAL_CORR_15 = 0.25 / 0.5 ** 0.5  # Corr(L_1, L_5) = Corr(L_2, L_5) (moments of Example 2.11)

RESULTS_DIR = "results"  # output directory of all experiments

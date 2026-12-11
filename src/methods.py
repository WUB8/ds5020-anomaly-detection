"""
DS5020 Final Project: the method, implemented from scratch
Project 9: Anomaly Detection with the Multivariate Normal Distribution

Equation, algorithm, theorem and proposition numbers in the docstrings refer to
the final report (docs/final_report/main.tex); the block comments keep the
Iteration 2/3 step numbers.

Rules followed here:
  * NumPy arrays, matrix products and elementwise operations only.
    numpy.linalg, SciPy and scikit-learn are NOT used in this file; the scripts
    use them only to check our answers.
  * One function per numbered step of the algorithm in the report (Section
    "Algorithm"), with the equation it computes written above it, in the report's
    symbols:  X (n x d), mu_hat, X_c, Sigma_hat, Q, Lambda, W = Sigma_hat^{-1/2},
    v = x - mu_hat, z, d^2, tau, alpha.
  * The same functions run the tiny example (with fractions.Fraction, where the
    step needs no square root), the simulation and the real data.

Two equivalent ways to compute d^2 are provided:
  (a) the Iteration 2 algorithm: Sigma_hat = Q Lambda Q^T (Jacobi eigenvalue
      method), W = Q Lambda^{-1/2} Q^T, z = W v, d^2 = z^T z         [steps 4, 5, 8, 9]
  (b) Cholesky: Sigma_hat = L L^T, solve L z = v by forward substitution,
      d^2 = z^T z                                                     [Iteration 3, Q2]
Both give v^T Sigma_hat^{-1} v; the scripts check that they agree.
"""
import numpy as np


# ---------------------------------------------------------------------------
# Step 0. Log transform:  X_ij = log X^raw_ij
# ---------------------------------------------------------------------------
def my_log_transform(X_raw):
    """Step 0: entrywise log of positive timings (final report, Algorithm 1 line 1).

    Parameters
    ----------
    X_raw : array (n, d), all entries > 0, timings in seconds.

    Returns
    -------
    X : float array (n, d), X_ij = log X_raw_ij.
    """
    X_raw = np.asarray(X_raw, dtype=float)
    if np.any(X_raw <= 0):
        raise ValueError("log transform needs strictly positive timings")
    return np.log(X_raw)


# ---------------------------------------------------------------------------
# Steps 1-3. MLEs (Iteration 2, Q1)
#   mu_hat    = (1/n) X^T 1
#   X_c       = X - 1 mu_hat^T
#   Sigma_hat = (1/n) X_c^T X_c          (divide by n, not n - 1)
# Works for float arrays and for object arrays of fractions.Fraction.
# ---------------------------------------------------------------------------
def my_mle(X):
    """Maximum-likelihood mean and covariance (final report, Eq. (2); proof in Theorem 1).

    Parameters
    ----------
    X : array (n, d), one reading per row; float or fractions.Fraction (object dtype).

    Returns
    -------
    mu_hat : array (d,), mu_hat = (1/n) X^T 1.
    Sigma_hat : array (d, d), Sigma_hat = (1/n) X_c^T X_c (divides by n, not n - 1).
    """
    X = np.asarray(X)
    n = X.shape[0]
    mu_hat = X.sum(axis=0) / n               # step 1
    X_c = X - mu_hat                         # step 2 (broadcasting = 1 mu_hat^T)
    Sigma_hat = (X_c.T @ X_c) / n            # step 3
    return mu_hat, Sigma_hat


def my_centre(X, mu_hat):
    """Step 2 / step 7:  X_c = X - 1 mu_hat^T  (rows v_i = x_i - mu_hat)."""
    return np.asarray(X) - mu_hat


# ---------------------------------------------------------------------------
# Step 4. Eigendecomposition  Sigma_hat = Q Lambda Q^T  (Iteration 2, Q4)
# Cyclic Jacobi method. Each rotation J (angle chosen so that entry (p, q)
# becomes 0) is orthogonal, so A <- J^T A J keeps the eigenvalues, and
# Q <- Q J stays orthogonal. When all off-diagonal entries are ~0,
# A = Lambda and Sigma_hat = Q Lambda Q^T.
#   theta = (a_qq - a_pp) / (2 a_pq),  t = sign(theta) / (|theta| + sqrt(theta^2 + 1)),
#   c = 1 / sqrt(t^2 + 1),  s = t c
# ---------------------------------------------------------------------------
def my_jacobi_eig(S, tol=1e-14, max_sweeps=100):
    """Cyclic Jacobi eigendecomposition Sigma_hat = Q Lambda Q^T (final report, Proposition 3).

    Parameters
    ----------
    S : array (d, d), symmetric.
    tol : stop when the off-diagonal Frobenius norm is <= tol * ||S||_F.
    max_sweeps : maximum number of full sweeps over all (p, q) pairs.

    Returns
    -------
    lam : array (d,), eigenvalues in ascending order (like numpy.linalg.eigh).
    Q : array (d, d), orthogonal; column j is the eigenvector of lam[j].
    """
    A = np.array(S, dtype=float)
    d = A.shape[0]
    if not np.allclose(A, A.T):
        raise ValueError("Jacobi method needs a symmetric matrix")
    Q = np.eye(d)
    scale = np.sqrt(np.sum(A ** 2))
    for _ in range(max_sweeps):
        off = np.sqrt(np.sum((A - np.diag(np.diag(A))) ** 2))
        if off <= tol * scale:
            break
        for p in range(d - 1):
            for q in range(p + 1, d):
                if abs(A[p, q]) <= 1e-300:
                    continue
                theta = (A[q, q] - A[p, p]) / (2.0 * A[p, q])
                if abs(theta) > 1e150:               # a_pq negligible: t ~ 1 / (2 theta)
                    t = 1.0 / (2.0 * theta)
                else:
                    t = (1.0 if theta >= 0 else -1.0) / (abs(theta) + np.sqrt(theta ** 2 + 1.0))
                c = 1.0 / np.sqrt(t ** 2 + 1.0)
                s = t * c
                # A <- A J  (columns p, q)
                Ap, Aq = A[:, p].copy(), A[:, q].copy()
                A[:, p], A[:, q] = c * Ap - s * Aq, s * Ap + c * Aq
                # A <- J^T A  (rows p, q)
                Ap, Aq = A[p, :].copy(), A[q, :].copy()
                A[p, :], A[q, :] = c * Ap - s * Aq, s * Ap + c * Aq
                # Q <- Q J
                Qp, Qq = Q[:, p].copy(), Q[:, q].copy()
                Q[:, p], Q[:, q] = c * Qp - s * Qq, s * Qp + c * Qq
    lam = np.diag(A).copy()
    order = np.argsort(lam)                  # ascending, like numpy.linalg.eigh
    return lam[order], Q[:, order]


# ---------------------------------------------------------------------------
# Step 5. Inverse square root (Iteration 2, Q4)
#   W = Sigma_hat^{-1/2} = Q Lambda^{-1/2} Q^T,  needs lambda_min > 0 (Assumption 3)
# ---------------------------------------------------------------------------
def my_inv_sqrt(lam, Q):
    """Whitening matrix W = Sigma_hat^(-1/2) = Q Lambda^(-1/2) Q^T (final report, Section 4.1).

    Parameters
    ----------
    lam : array (d,), eigenvalues, all > 0 (Assumption 3).
    Q : array (d, d), orthogonal eigenvectors.

    Returns
    -------
    W : array (d, d), symmetric, with W Sigma_hat W = I.
    """
    if lam.min() <= 0:
        raise ValueError(f"Sigma_hat is not positive definite (lambda_min = {lam.min():.3g})")
    return (Q * lam ** -0.5) @ Q.T           # Q diag(lambda^{-1/2}) Q^T


# ---------------------------------------------------------------------------
# Steps 8-9 (Iteration 2 algorithm). Whiten and take the squared length
#   z_i = W v_i,   d^2_i = z_i^T z_i = v_i^T Sigma_hat^{-1} v_i
# In matrix form Z = V W (W is symmetric), d^2_i = sum_j Z_ij^2.
# ---------------------------------------------------------------------------
def my_whiten_distance2(X, mu_hat, W):
    """Squared Mahalanobis distance by whitening, d^2 = ||W v||^2 (final report, Eq. (3)).

    Parameters
    ----------
    X : array (m, d), readings to score.
    mu_hat : array (d,).
    W : array (d, d), from my_inv_sqrt.

    Returns
    -------
    d2 : array (m,), d2[i] = (x_i - mu_hat)^T Sigma_hat^(-1) (x_i - mu_hat).
    """
    Z = my_centre(X, mu_hat) @ W
    return np.sum(Z ** 2, axis=1)


# ---------------------------------------------------------------------------
# Cholesky route (Iteration 3, Q2)
# LDL^T factorization:  Sigma_hat = L D L^T, L unit lower triangular, D diagonal
#   D_j  = S_jj - sum_{k<j} L_jk^2 D_k
#   L_ij = (S_ij - sum_{k<j} L_ik L_jk D_k) / D_j        (i > j)
# No square roots, so it is exact on fractions. Sigma_hat is positive definite
# exactly when every pivot D_j > 0 (Assumption 3).
# ---------------------------------------------------------------------------
def my_ldl(S, tol=1e-12):
    """LDL^T factorization Sigma_hat = L D L^T (final report, Eq. (6); proof in Proposition 4).

    No square roots, so it is exact on fractions.Fraction arrays.

    Parameters
    ----------
    S : array (d, d), symmetric; float or Fraction.
    tol : relative pivot tolerance. Raises ValueError if D_j <= tol * |S_jj|,
          i.e. Sigma_hat is not (numerically) positive definite (Assumption 3).

    Returns
    -------
    L : array (d, d), unit lower triangular.
    D : array (d,), pivots, all > 0.
    """
    S = np.asarray(S)
    d = S.shape[0]
    one = S[0, 0] / S[0, 0]                  # 1 of the same type (float or Fraction)
    L = np.zeros((d, d), dtype=S.dtype)
    D = np.zeros(d, dtype=S.dtype)
    for j in range(d):
        L[j, j] = one
        D[j] = S[j, j] - np.sum(L[j, :j] ** 2 * D[:j])
        if not D[j] > tol * abs(S[j, j]):
            raise ValueError(f"Sigma_hat is not positive definite: pivot D_{j + 1} = {float(D[j]):.3g}")
        if j + 1 < d:
            L[j + 1:, j] = (S[j + 1:, j] - L[j + 1:, :j] @ (L[j, :j] * D[:j])) / D[j]
    return L, D


# Cholesky factor:  Sigma_hat = L_c L_c^T  with  L_c = L D^{1/2}  (column j scaled by sqrt(D_j))
def my_cholesky(S):
    """Cholesky factor L_c = L D^(1/2), so Sigma_hat = L_c L_c^T (final report, Section 4.1).

    Parameters
    ----------
    S : array (d, d), symmetric positive definite.

    Returns
    -------
    L_c : float array (d, d), lower triangular with positive diagonal.
    """
    L, D = my_ldl(np.asarray(S, dtype=float))
    return L * np.sqrt(D)


# Forward substitution: solve L Z = B for lower-triangular L (B may have many columns)
#   Z_i = (B_i - sum_{k<i} L_ik Z_k) / L_ii,   i = 1, ..., d
def my_forward_sub(L, B):
    """Solve L Z = B by forward substitution (final report, Algorithm 1 line 7).

    Parameters
    ----------
    L : array (d, d), lower triangular with nonzero diagonal.
    B : array (d,) or (d, m), right-hand side(s), one per column.

    Returns
    -------
    Z : array, same shape as B.
    """
    L, B = np.asarray(L), np.asarray(B)
    Z = np.zeros(B.shape, dtype=np.result_type(L, B))
    for i in range(L.shape[0]):
        Z[i] = (B[i] - L[i, :i] @ Z[:i]) / L[i, i]
    return Z


# Squared Mahalanobis distance through a triangular factor
#   Cholesky (D = None):  L z = v,  d^2 = z^T z
#   LDL^T   (D given):    L w = v,  d^2 = sum_j w_j^2 / D_j     (exact on fractions)
# Both equal v^T Sigma_hat^{-1} v, because Sigma_hat^{-1} = L^{-T} D^{-1} L^{-1}.
def my_mahalanobis2(X, mu_hat, L, D=None):
    """Squared Mahalanobis distance through a triangular factor (final report, Algorithm 1 lines 6-8).

    Cholesky (D is None): L z = v, d^2 = z^T z.
    LDL^T (D given):      L w = v, d^2 = sum_j w_j^2 / D_j (Proposition 4; exact on fractions).

    Parameters
    ----------
    X : array (m, d) or (d,), readings to score.
    mu_hat : array (d,).
    L : array (d, d), Cholesky factor, or the unit lower triangular LDL^T factor.
    D : array (d,) or None, LDL^T pivots.

    Returns
    -------
    d2 : array (m,), d2[i] = v_i^T Sigma_hat^(-1) v_i with v_i = x_i - mu_hat.
    """
    V = my_centre(np.atleast_2d(X), mu_hat).T         # d x m, columns v_i
    Zt = my_forward_sub(L, V)                         # d x m, columns z_i
    if D is None:
        return np.sum(Zt ** 2, axis=0)
    return np.sum(Zt ** 2 / np.asarray(D)[:, None], axis=0)


# Inverse from the LDL^T factors (Iteration 3, Q2)
#   Sigma_hat^{-1} = L^{-T} D^{-1} L^{-1},  L^{-1} from forward substitution on I
def my_inverse(S):
    """Inverse from the LDL^T factors, Sigma_hat^(-1) = L^(-T) D^(-1) L^(-1) (final report, Proposition 4).

    Used for checks and for the precision matrix K in Q4/Q5; scoring uses
    my_mahalanobis2, which never forms the inverse.

    Parameters
    ----------
    S : array (d, d), symmetric positive definite; float or Fraction.

    Returns
    -------
    S_inv : array (d, d).
    """
    S = np.asarray(S)
    L, D = my_ldl(S)
    I = np.zeros(S.shape, dtype=S.dtype)
    for j in range(S.shape[0]):
        I[j, j] = S[0, 0] / S[0, 0]          # 1 of the same type (float or Fraction)
    Linv = my_forward_sub(L, I)
    return Linv.T @ (Linv / D[:, None])


# ---------------------------------------------------------------------------
# Step 6. Threshold  tau = chi^2_{d, 1-alpha}:  Pr(chi^2_d <= tau) = 1 - alpha
# The chi^2_d CDF is the regularized lower incomplete gamma function
#   F(t) = P(a, x),  a = d/2,  x = t/2,
#   P(a, x) = e^{-x} x^a / Gamma(a) * sum_{k>=0} x^k / (a (a+1) ... (a+k))
# and tau is found by bisection on F(t) = 1 - alpha.
# ---------------------------------------------------------------------------
def my_log_gamma_half(a):
    """log Gamma(a) for a = k/2 > 0:  Gamma(1) = 1, Gamma(1/2) = sqrt(pi), Gamma(z+1) = z Gamma(z)."""
    k2 = int(round(2 * a))
    if k2 < 1 or abs(2 * a - k2) > 1e-9:
        raise ValueError("a must be a positive multiple of 1/2")
    z, out = (1.0, 0.0) if k2 % 2 == 0 else (0.5, 0.5 * np.log(np.pi))
    while z < a - 1e-9:
        out += np.log(z)
        z += 1.0
    return out


def my_chi2_cdf(t, d):
    """CDF of chi^2_d at t, the regularized lower incomplete gamma P(d/2, t/2) (final report, Section 4.6).

    Series: P(a, x) = e^(-x) x^a / Gamma(a) * sum_k x^k / (a (a+1) ... (a+k)).

    Parameters
    ----------
    t : float, point at which to evaluate.
    d : int, degrees of freedom.

    Returns
    -------
    float in [0, 1].
    """
    if t <= 0:
        return 0.0
    a, x = d / 2.0, t / 2.0
    term = 1.0 / a
    total = term
    k = 1
    while term > 1e-17 * total and k < 100_000:
        term *= x / (a + k)
        total += term
        k += 1
    return float(np.exp(-x + a * np.log(x) - my_log_gamma_half(a)) * total)


def my_bisect_quantile(cdf, p, hi=1.0, tol=1e-15):
    """Solve cdf(t) = p for t >= 0 by bisection (cdf increasing)."""
    lo = 0.0
    while cdf(hi) < p:
        lo, hi = hi, 2.0 * hi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if cdf(mid) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol * hi:
            break
    return 0.5 * (lo + hi)


def my_threshold(alpha, d):
    """Threshold tau = chi^2_{d, 1-alpha} (final report, Eq. (4)), by bisection on my_chi2_cdf.

    Parameters
    ----------
    alpha : float in (0, 1), target false-alarm rate.
    d : int, number of channels.

    Returns
    -------
    tau : float with P(chi^2_d > tau) = alpha.
    """
    return my_bisect_quantile(lambda t: my_chi2_cdf(t, d), 1.0 - alpha, hi=float(d))


# ---------------------------------------------------------------------------
# Small-sample threshold (Assumption 5, Iteration 2 Part D)
# For a NEW observation and estimates from n training points,
#   F = (n - d) / (d (n + 1)) * d^2  ~  F_{d, n-d},
# so the threshold on d^2 is  tau_F = d (n + 1) / (n - d) * F_{d, n-d, 1-alpha}.
# F_{d1,d2} CDF:  I_{u}(d1/2, d2/2) with u = d1 x / (d1 x + d2), the regularized
# incomplete beta function, computed with its continued fraction (Lentz's method).
# ---------------------------------------------------------------------------
def _beta_cf(a, b, x, max_iter=1000, eps=1e-16):
    """Continued fraction for the incomplete beta function (modified Lentz method).

    Parameters
    ----------
    a, b : float > 0.
    x : float in (0, 1).

    Returns
    -------
    float, the continued-fraction factor used by my_beta_inc.
    """
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, dd = 1.0, 1.0 - qab * x / qap
    dd = 1.0 / (dd if abs(dd) > tiny else tiny)
    h = dd
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        dd = 1.0 + aa * dd; dd = 1.0 / (dd if abs(dd) > tiny else tiny)
        c = 1.0 + aa / c; c = c if abs(c) > tiny else tiny
        h *= dd * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        dd = 1.0 + aa * dd; dd = 1.0 / (dd if abs(dd) > tiny else tiny)
        c = 1.0 + aa / c; c = c if abs(c) > tiny else tiny
        delta = dd * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def my_beta_inc(a, b, x):
    """Regularized incomplete beta I_x(a, b) for a, b multiples of 1/2."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    log_bt = (my_log_gamma_half(a + b) - my_log_gamma_half(a) - my_log_gamma_half(b)
              + a * np.log(x) + b * np.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return float(np.exp(log_bt) * _beta_cf(a, b, x) / a)
    return float(1.0 - np.exp(log_bt) * _beta_cf(b, a, 1.0 - x) / b)


def my_f_cdf(x, d1, d2):
    """CDF of F(d1, d2) at x: I_u(d1/2, d2/2) with u = d1 x / (d1 x + d2) (final report, Eq. (5)).

    Parameters
    ----------
    x : float.
    d1, d2 : int, degrees of freedom.

    Returns
    -------
    float in [0, 1].
    """
    if x <= 0:
        return 0.0
    return my_beta_inc(d1 / 2.0, d2 / 2.0, d1 * x / (d1 * x + d2))


def my_threshold_F(alpha, d, n):
    """Small-sample threshold tau_F = d (n + 1) / (n - d) * F_{d, n-d, 1-alpha} (final report, Eq. (5)).

    Parameters
    ----------
    alpha : float in (0, 1), target false-alarm rate.
    d : int, number of channels.
    n : int, training size, n > d.

    Returns
    -------
    tau_F : float with P(d^2 > tau_F) = alpha for a new reading when mu, Sigma are estimated.
    """
    if n <= d:
        raise ValueError("need n > d")
    f_q = my_bisect_quantile(lambda t: my_f_cdf(t, d, n - d), 1.0 - alpha)
    return d * (n + 1) / (n - d) * f_q


# ---------------------------------------------------------------------------
# Step 10. Decide:  flag x as anomalous if d^2(x) > tau
# ---------------------------------------------------------------------------
def my_decide(d2, tau):
    """Decision rule: flag reading i if d2[i] > tau (final report, Eq. (3), Algorithm 1 line 9).

    Parameters
    ----------
    d2 : array (m,).
    tau : float.

    Returns
    -------
    bool array (m,), True = anomalous.
    """
    return np.asarray(d2) > tau


# Evaluation:  false-alarm rate = mean(flag | genuine),  detection rate = mean(flag | impostor)
def my_rates(d2_genuine, d2_impostor, tau):
    """False-alarm and detection rates at threshold tau (final report, Section 5.1).

    Parameters
    ----------
    d2_genuine : array (m_g,), scores of held-out normal readings.
    d2_impostor : array (m_i,), scores of fault (impostor) readings.
    tau : float.

    Returns
    -------
    (fa, dr) : floats, fa = mean(d2_genuine > tau), dr = mean(d2_impostor > tau).
    """
    return float(np.mean(my_decide(d2_genuine, tau))), float(np.mean(my_decide(d2_impostor, tau)))


# ---------------------------------------------------------------------------
# Whole fit + score pipeline (steps 0-10), used by the scripts
# ---------------------------------------------------------------------------
def my_fit(X_train, alpha=0.01, threshold="chi2"):
    """Fit the model (final report, Algorithm 1 lines 2-4).

    Parameters
    ----------
    X_train : float array (n, d), training readings (already log-transformed).
    alpha : float, target false-alarm rate.
    threshold : "chi2" for Eq. (4); anything else gives the F threshold of Eq. (5).

    Returns
    -------
    dict with mu_hat (d,), Sigma_hat (d, d), lam (d,), Q (d, d), W (d, d),
    L (d, d) Cholesky factor, tau, n, d, alpha.
    """
    n, d = X_train.shape
    mu_hat, Sigma_hat = my_mle(X_train)
    lam, Q = my_jacobi_eig(Sigma_hat)
    W = my_inv_sqrt(lam, Q)
    L = my_cholesky(Sigma_hat)
    tau = my_threshold(alpha, d) if threshold == "chi2" else my_threshold_F(alpha, d, n)
    return dict(mu_hat=mu_hat, Sigma_hat=Sigma_hat, lam=lam, Q=Q, W=W, L=L, tau=tau,
                n=n, d=d, alpha=alpha)


def my_score(model, X_new):
    """Score new readings with a fitted model by whitening (final report, Eq. (3)).

    Parameters
    ----------
    model : dict from my_fit.
    X_new : float array (m, d).

    Returns
    -------
    d2 : array (m,).
    """
    return my_whiten_distance2(X_new, model["mu_hat"], model["W"])

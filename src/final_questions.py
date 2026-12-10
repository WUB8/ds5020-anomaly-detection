"""
DS5020 Final Project - final report: experiments for the five assigned report questions
(Team 20). Same data, features and protocol as run_real.py:
  * d = 21 log features (11 hold H, 10 keydown-keydown DD), UD dropped (UD = DD - H);
  * genuine user u: train = sessions 1-4 (200 typings), genuine test = sessions 5-8 (200);
  * impostors = session 1, reps 1-50 of each of the other 50 subjects (2500).

  Q1  per-feature ("per-sensor") thresholds vs the multivariate detector; 2-D example
  Q2  autocorrelation and drift: lag-1 ACF, false alarms by split and by test session,
      window (averaged) features, sliding-window refit
  Q3  thresholds: chi^2, F, empirical, cross-validated, chronological; calibration curve
  Q4  contribution analysis: additive c_j, conditional r_j^2, marginal z_j^2; fault injection
  Q5  (preliminary) adaptive detector: gated EWMA with Sherman-Morrison updates

The method uses the from-scratch functions in methods.py; NumPy linalg / SciPy only check.
Run from the project root:  python3 src/final_questions.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle

from load import load_raw, feature_columns, split_user
from methods import (my_log_transform, my_mle, my_cholesky, my_mahalanobis2, my_inverse,
                     my_threshold, my_threshold_F, my_rates, my_jacobi_eig)
from simulate import simulate_normal
from diagnostics import header, FIG

ALPHA = 0.01
H, DD, _ = feature_columns()
FEATS = H + DD
SHORT = [f.replace("H.", "H ").replace("DD.", "DD ").replace("period", ".").replace("five", "5")
         .replace("Shift.r", "Shift").replace("Return", "Ret") for f in FEATS]
d = len(FEATS)
BLUE, ORANGE, AQUA, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#9a9a9a"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
rng = np.random.default_rng(2026)


def feats(frame):
    return my_log_transform(frame[FEATS].to_numpy(dtype=float))


def fit(X):
    mu, S = my_mle(X)
    return mu, S, my_cholesky(S)


def d2(X, model):
    return my_mahalanobis2(X, model[0], model[2])


def eer(g, i):
    """Equal-error rate by scanning all thresholds (vectorised)."""
    t = np.sort(np.concatenate([g, i]))
    fa = 1 - np.searchsorted(np.sort(g), t, side="right") / len(g)
    miss = np.searchsorted(np.sort(i), t, side="right") / len(i)
    k = np.argmin(np.abs(fa - miss))
    return (fa[k] + miss[k]) / 2


def emp_q(s, alpha):
    s = np.sort(s)
    pos = (1 - alpha) * (len(s) - 1)
    lo = int(np.floor(pos)); hi = min(lo + 1, len(s) - 1)
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


df = load_raw()
USERS = sorted(df["subject"].unique())
DATA = {}
for u in USERS:
    tr, g, i = split_user(df, u, n_imp_reps=50)
    DATA[u] = dict(tr=feats(tr), g=feats(g), i=feats(i), i_subj=i["subject"].to_numpy(),
                   g_sess=g["sessionIndex"].to_numpy(), tr_sess=tr["sessionIndex"].to_numpy())
n = 200
tau_chi = my_threshold(ALPHA, d)
tau_F = my_threshold_F(ALPHA, d, n)
print(f"tau_chi2 = {tau_chi:.3f}, tau_F = {tau_F:.3f}")

# ===========================================================================
header("Q1: per-feature thresholds vs multivariate detector")
# Per-feature rule: flag if any |z_j| > c, Sidak c so that P(no flag) = 1 - alpha if features
# were independent normal: z_j^2 > chi^2_{1, 1 - a1}, a1 = 1 - (1 - alpha)^(1/d)
a1 = 1 - (1 - ALPHA) ** (1 / d)
c_sidak = np.sqrt(my_threshold(a1, 1))
print(f"per-feature cut |z| > c = {c_sidak:.3f} (alpha per feature {a1:.5f})")
res = {k: [] for k in ["box_theory", "box_emp", "mvn_chi", "mvn_F", "mvn_emp", "eer_box",
                       "eer_mvn", "eer_euc", "missed_by_box"]}
for u in USERS:
    D_ = DATA[u]
    m = fit(D_["tr"]); sd = np.sqrt(np.diag(m[1]))
    zmax = lambda X: np.max(np.abs((X - m[0]) / sd), axis=1)
    euc = lambda X: np.sum(((X - m[0])) ** 2, axis=1)
    g_m, i_m, tr_m = d2(D_["g"], m), d2(D_["i"], m), d2(D_["tr"], m)
    g_b, i_b, tr_b = zmax(D_["g"]), zmax(D_["i"]), zmax(D_["tr"])
    res["box_theory"].append(my_rates(g_b, i_b, c_sidak))
    res["box_emp"].append(my_rates(g_b, i_b, emp_q(tr_b, ALPHA)))
    res["mvn_chi"].append(my_rates(g_m, i_m, tau_chi))
    res["mvn_F"].append(my_rates(g_m, i_m, tau_F))
    res["mvn_emp"].append(my_rates(g_m, i_m, emp_q(tr_m, ALPHA)))
    res["eer_box"].append(eer(g_b, i_b)); res["eer_mvn"].append(eer(g_m, i_m))
    res["eer_euc"].append(eer(euc(D_["g"]), euc(D_["i"])))
    det = i_m > tau_F
    res["missed_by_box"].append(np.mean(i_b[det] <= c_sidak))
for k in ["box_theory", "box_emp", "mvn_chi", "mvn_F", "mvn_emp"]:
    a = np.array(res[k]); print(f"{k:12s} FA {a[:,0].mean():.3f}  DR {a[:,1].mean():.3f}")
for k in ["eer_box", "eer_mvn", "eer_euc"]:
    print(f"{k:8s} mean {np.mean(res[k]):.3f} median {np.median(res[k]):.3f}")
print(f"MVN EER lower than per-feature EER for "
      f"{sum(a < b for a, b in zip(res['eer_mvn'], res['eer_box']))} of 51 users")
print(f"share of impostors flagged by MVN (F) that pass every per-feature check: "
      f"mean {np.mean(res['missed_by_box']):.3f}")

# Example user s002: an impostor inside every per-feature limit but far outside the ellipsoid
U0 = "s002"
D0 = DATA[U0]; m0 = fit(D0["tr"]); sd0 = np.sqrt(np.diag(m0[1]))
z_i = (D0["i"] - m0[0]) / sd0
d2_i = d2(D0["i"], m0)
inside = np.max(np.abs(z_i), axis=1) <= c_sidak
print(f"{U0}: {inside.sum()} of 2500 impostors pass all per-feature checks; "
      f"{np.sum(inside & (d2_i > tau_F))} of them have d2 > tau_F")
cand = np.where(inside)[0]
ex = cand[np.argmax(d2_i[cand])]
print(f"example impostor index {ex} (subject {D0['i_subj'][ex]}): d2 = {d2_i[ex]:.1f}, "
      f"max|z| = {np.abs(z_i[ex]).max():.2f}")
EX_X = D0["i"][ex]

# 2-D illustration: the most correlated pair of features for s002
R = m0[1] / np.outer(sd0, sd0)
np.fill_diagonal(R, 0)
p, q = np.unravel_index(np.argmax(np.abs(R)), R.shape)
print(f"most correlated pair: {FEATS[p]} & {FEATS[q]}, r = {R[p, q]:.3f}")
X2 = D0["tr"][:, [p, q]]; I2 = D0["i"][:, [p, q]]
m2 = fit(X2); sd2 = np.sqrt(np.diag(m2[1]))
a2 = 1 - (1 - ALPHA) ** 0.5
c2 = np.sqrt(my_threshold(a2, 1)); t2 = my_threshold(ALPHA, 2)
zi2 = (I2 - m2[0]) / sd2
in_box = np.max(np.abs(zi2), axis=1) <= c2
out_ell = d2(I2, m2) > t2
print(f"2-D: impostors inside box but outside ellipse: {np.sum(in_box & out_ell)} "
      f"({np.mean(in_box & out_ell):.3f}); outside box but inside ellipse: "
      f"{np.sum(~in_box & ~out_ell)}")
fig, ax = plt.subplots(figsize=(6.2, 4.6))
ax.scatter(I2[:, 0], I2[:, 1], s=6, c=GREY, alpha=0.35, lw=0, label="impostor typings")
sel = in_box & out_ell
ax.scatter(I2[sel, 0], I2[sel, 1], s=14, c=ORANGE, lw=0,
           label=f"impostors inside the box, outside the ellipse ({sel.sum()})")
ax.scatter(X2[:, 0], X2[:, 1], s=10, c=BLUE, lw=0, label=f"{U0} training typings")
lam2, Q2 = np.linalg.eigh(m2[1])
ang = np.degrees(np.arctan2(Q2[1, 1], Q2[0, 1]))
ax.add_patch(Ellipse(m2[0], 2 * np.sqrt(t2 * lam2[1]), 2 * np.sqrt(t2 * lam2[0]), angle=ang,
                     fill=False, ec=BLUE, lw=2, label=r"Mahalanobis: $d^2=\chi^2_{2,0.99}$"))
ax.add_patch(Rectangle(m2[0] - c2 * sd2, 2 * c2 * sd2[0], 2 * c2 * sd2[1], fill=False,
                       ec="#333333", lw=1.4, ls="--", label=r"per-feature limits $|z_j|\leq c$"))
ax.set_xlabel(f"log {FEATS[p]} (log s)"); ax.set_ylabel(f"log {FEATS[q]} (log s)")
lo = m2[0] - 6 * sd2; hi = m2[0] + 6 * sd2
ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
ax.legend(fontsize=7.5, loc="upper left", frameon=False)
ax.set_title(f"User {U0}: two correlated timing channels (r = {R[p, q]:.2f}), both at 1% false alarm",
             fontsize=9.5)
fig.tight_layout(); fig.savefig(FIG / "final_q1_box_vs_ellipse.png", dpi=200); plt.close(fig)

# ===========================================================================
header("Q2: autocorrelation and drift")


def acf_lag(X, k, sess):
    """Lag-k autocorrelation of each column, pairs within the same session only,
    centred by the overall mean (includes drift)."""
    Xc = X - X.mean(axis=0)
    same = sess[k:] == sess[:-k]
    num = np.sum(Xc[k:][same] * Xc[:-k][same], axis=0) / same.sum()
    return num / np.mean(Xc ** 2, axis=0)


def acf_within(X, k, sess):
    """Same, but each session centred by its own mean (removes between-session drift)."""
    Xc = X.copy()
    for s in np.unique(sess):
        Xc[sess == s] -= Xc[sess == s].mean(axis=0)
    same = sess[k:] == sess[:-k]
    return np.sum(Xc[k:][same] * Xc[:-k][same], axis=0) / same.sum() / np.mean(Xc ** 2, axis=0)


lags = np.arange(1, 11)
acf_all = np.array([[acf_lag(DATA[u]["tr"], k, DATA[u]["tr_sess"]) for k in lags] for u in USERS])
acf_w = np.array([[acf_within(DATA[u]["tr"], k, DATA[u]["tr_sess"]) for k in lags] for u in USERS])
print(f"lag-1 ACF of features (training), median over users x features: {np.median(acf_all[:,0]):.3f}"
      f" (within-session centred {np.median(acf_w[:,0]):.3f}); share of (user, feature) above "
      f"2/sqrt(200)={2/np.sqrt(200):.3f}: {np.mean(acf_all[:,0] > 2/np.sqrt(200)):.2f}"
      f" ({np.mean(acf_w[:,0] > 2/np.sqrt(200)):.2f} within)")
print(f"lag-1 ACF of total typing time? feature-level max median over users: "
      f"{np.max(np.median(acf_all[:,0], axis=0)):.3f}")
# ACF of the d2 series of the genuine test typings
acf_d2 = []
for u in USERS:
    m = fit(DATA[u]["tr"]); s = d2(DATA[u]["g"], m)[:, None]
    acf_d2.append([acf_lag(np.log(s), k, DATA[u]["g_sess"])[0] for k in lags])
acf_d2 = np.array(acf_d2)
print(f"lag-1 ACF of log d2 (genuine test stream): median {np.median(acf_d2[:,0]):.3f}")

# Effective-sample-size view: AR(1) with rho gives Var(xbar_w) = sigma^2/w * [1 + 2 sum (1-k/w) rho^k]
rho1 = np.median(acf_w[:, 0])

# (a) false-alarm rate by evaluation split
fa_split = {"random": [], "chrono": []}
fa_sess = {s: [] for s in (5, 6, 7, 8)}
for u in USERS:
    D_ = DATA[u]
    allg = np.vstack([D_["tr"], D_["g"]])
    perm = rng.permutation(400)
    mr = fit(allg[perm[:200]])
    fa_split["random"].append(np.mean(d2(allg[perm[200:]], mr) > tau_F))
    m = fit(D_["tr"]); s = d2(D_["g"], m)
    fa_split["chrono"].append(np.mean(s > tau_F))
    for ss in (5, 6, 7, 8):
        fa_sess[ss].append(np.mean(s[D_["g_sess"] == ss] > tau_F))
print(f"FA (F, alpha=.01): random 50/50 split {np.mean(fa_split['random']):.3f}, "
      f"chronological {np.mean(fa_split['chrono']):.3f}")
print("FA by test session: " + ", ".join(f"s{k}: {np.mean(v):.3f}" for k, v in fa_sess.items()))

# (b) window features: mean of w consecutive typings (non-overlapping, within session)


def windows(X, sess, w):
    out = []
    for s in np.unique(sess):
        Xs = X[sess == s]
        for k in range(len(Xs) // w):
            out.append(Xs[k * w:(k + 1) * w].mean(axis=0))
    return np.array(out)


win_res = {}
for w in (1, 5, 10):
    kfac = 1 / w + 1 / n
    tau_w = kfac * n * d / (n - d) * (my_threshold_F(ALPHA, d, n) * (n - d) / (d * (n + 1)))
    # (tau_F * (n-d)/(d(n+1)) is the F quantile)
    fa, dr = [], []
    for u in USERS:
        D_ = DATA[u]; m = fit(D_["tr"])
        Gw = windows(D_["g"], D_["g_sess"], w)
        Iw = windows(D_["i"], D_["i_subj"], w)
        fa.append(np.mean(d2(Gw, m) > tau_w)); dr.append(np.mean(d2(Iw, m) > tau_w))
    win_res[w] = (np.mean(fa), np.mean(dr), tau_w)
    print(f"window w={w:2d}: tau_w={tau_w:7.3f}  FA {np.mean(fa):.3f}  DR {np.mean(dr):.3f}")

# drift vs noise: E[D_w] ~= d*kappa_w/w + d/n + Delta, D_w = (xbar-mu)^T Sigma^-1 (xbar-mu)
Ds = {w: [] for w in (1, 2, 5, 10, 25, 50)}
for u in USERS:
    D_ = DATA[u]; m = fit(D_["tr"])
    for w in Ds:
        Ds[w].append(np.mean(d2(windows(D_["g"], D_["g_sess"], w), m)))
Dm = {w: np.array(v) for w, v in Ds.items()}
print("mean D_w (genuine test), median over users: " + ", ".join(f"w={w}: {np.median(v):.2f}" for w, v in Dm.items()))
# per user least squares fit of D_w = a / w + Delta over w
ws = np.array(list(Dm)); A = np.column_stack([1 / ws, np.ones(len(ws))])
coef = np.array([np.linalg.lstsq(A, np.array([Dm[w][k] for w in ws]), rcond=None)[0] for k in range(51)])
print(f"fit D_w = a/w + Delta: median a = {np.median(coef[:,0]):.1f} (iid value d(n+1)/n... ~{d}), "
      f"median Delta = {np.median(coef[:,1]):.1f}; Delta > 0 for {np.sum(coef[:,1] > 0)} of 51 users")

# (c) sliding-window refit: before each test session s, refit on the latest 200 typings
fa_slide, dr_slide, fa_slide_s = [], [], {s: [] for s in (5, 6, 7, 8)}
for u in USERS:
    D_ = DATA[u]; allg = np.vstack([D_["tr"], D_["g"]])
    fl, dl = [], []
    for k, ss in enumerate((5, 6, 7, 8)):
        Xfit = allg[50 * k: 50 * k + 200]
        m = fit(Xfit)
        f = np.mean(d2(D_["g"][D_["g_sess"] == ss], m) > tau_F)
        fl.append(f); fa_slide_s[ss].append(f)
        dl.append(np.mean(d2(D_["i"], m) > tau_F))
    fa_slide.append(np.mean(fl)); dr_slide.append(np.mean(dl))
print(f"sliding-window refit (latest 200 genuine typings): FA {np.mean(fa_slide):.3f}, "
      f"DR {np.mean(dr_slide):.3f}; by session: "
      + ", ".join(f"s{k}: {np.mean(v):.3f}" for k, v in fa_slide_s.items()))

fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.axhspan(-2 / np.sqrt(200), 2 / np.sqrt(200), color="#eeeeee", lw=0, label=r"$\pm 2/\sqrt{200}$ (white noise)")
ax.plot(lags, np.median(acf_all.reshape(51, len(lags), -1), axis=(0, 2)), "-o", c=BLUE, lw=2, ms=5,
        label="features, centred by training mean")
ax.plot(lags, np.median(acf_w.reshape(51, len(lags), -1), axis=(0, 2)), "-s", c=ORANGE, lw=2, ms=5,
        label="features, centred by session mean")
ax.plot(lags, np.median(acf_d2, axis=0), "-^", c=AQUA, lw=2, ms=5, label=r"$\log d^2$, genuine test stream")
ax.axhline(0, c="#555555", lw=0.8)
ax.set_xlabel("lag (typings, within a session)"); ax.set_ylabel("autocorrelation (median over users)")
ax.set_xticks(lags); ax.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(FIG / "final_q2_acf.png", dpi=200); plt.close(fig)

# ===========================================================================
header("Q3: thresholds and false-alarm rate")
th = {k: [] for k in ["chi2", "F", "emp", "cv", "chrono"]}
for alpha in (0.01, 0.05):
    for k in th: th[k] = []
    for u in USERS:
        D_ = DATA[u]; m = fit(D_["tr"]); g, i = d2(D_["g"], m), d2(D_["i"], m)
        th["chi2"].append(my_rates(g, i, my_threshold(alpha, d)))
        th["F"].append(my_rates(g, i, my_threshold_F(alpha, d, n)))
        th["emp"].append(my_rates(g, i, emp_q(d2(D_["tr"], m), alpha)))
        # 5-fold CV within training (folds of consecutive typings)
        oof = np.empty(n)
        for f in range(5):
            te = np.arange(f * 40, (f + 1) * 40); trn = np.setdiff1d(np.arange(n), te)
            oof[te] = d2(D_["tr"][te], fit(D_["tr"][trn]))
        th["cv"].append(my_rates(g, i, emp_q(oof, alpha)))
        # chronological calibration: fit sessions 1-3, score session 4
        s4 = D_["tr_sess"] == 4
        cal = d2(D_["tr"][s4], fit(D_["tr"][~s4]))
        th["chrono"].append(my_rates(g, i, emp_q(cal, alpha)))
    print(f"alpha = {alpha}")
    for k, v in th.items():
        a = np.array(v)
        print(f"  {k:7s} FA mean {a[:,0].mean():.3f} (median {np.median(a[:,0]):.3f}, "
              f"users within alpha+-2SE: {np.mean(np.abs(a[:,0]-alpha) <= 2*np.sqrt(alpha*(1-alpha)/200)):.2f})"
              f"  DR {a[:,1].mean():.3f}")

# calibration curve: observed vs nominal alpha
alphas = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
sim_chi, sim_F = np.zeros(len(alphas)), np.zeros(len(alphas))
R_SIM = 100
for r in range(R_SIM):
    Xs, _, _ = simulate_normal(d=d, n=n + 2000, seed=0, rep=r)
    ms = fit(Xs[:n]); s = d2(Xs[n:], ms)
    sim_chi += np.array([np.mean(s > my_threshold(a, d)) for a in alphas]) / R_SIM
    sim_F += np.array([np.mean(s > my_threshold_F(a, d, n)) for a in alphas]) / R_SIM
real_chi, real_F, real_ch = np.zeros(len(alphas)), np.zeros(len(alphas)), np.zeros(len(alphas))
for u in USERS:
    D_ = DATA[u]; m = fit(D_["tr"]); g = d2(D_["g"], m)
    s4 = D_["tr_sess"] == 4; cal = d2(D_["tr"][s4], fit(D_["tr"][~s4]))
    real_chi += np.array([np.mean(g > my_threshold(a, d)) for a in alphas]) / 51
    real_F += np.array([np.mean(g > my_threshold_F(a, d, n)) for a in alphas]) / 51
    real_ch += np.array([np.mean(g > emp_q(cal, a)) for a in alphas]) / 51
print("alpha:      " + " ".join(f"{a:6.3f}" for a in alphas))
for nm, v in [("sim chi2", sim_chi), ("sim F", sim_F), ("real chi2", real_chi), ("real F", real_F),
              ("real chrono", real_ch)]:
    print(f"{nm:11s} " + " ".join(f"{x:6.3f}" for x in v))
fig, ax = plt.subplots(figsize=(6.2, 4.0))
ax.plot(alphas, alphas, c="#555555", lw=1, ls="--", label="observed = nominal")
ax.plot(alphas, sim_chi, "-o", c=BLUE, lw=2, ms=5, mfc="white", label=r"simulated iid normal, $\chi^2_{21}$")
ax.plot(alphas, sim_F, "-o", c=BLUE, lw=2, ms=5, label=r"simulated iid normal, $F$")
ax.plot(alphas, real_chi, "-s", c=ORANGE, lw=2, ms=5, mfc="white", label=r"real (sessions 5-8), $\chi^2_{21}$")
ax.plot(alphas, real_F, "-s", c=ORANGE, lw=2, ms=5, label=r"real (sessions 5-8), $F$")
ax.plot(alphas, real_ch, "-^", c=AQUA, lw=2, ms=5, label="real, chronological calibration")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"nominal false-alarm rate $\alpha$"); ax.set_ylabel("observed false-alarm rate")
ax.legend(fontsize=7.5, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "final_q3_calibration.png", dpi=200); plt.close(fig)

# ===========================================================================
header("Q4: contribution analysis")


def contributions(x, model, K):
    """Returns (c, r2, z2): additive c_j = v_j (K v)_j (sums to d2), conditional
    r_j^2 = (K v)_j^2 / K_jj (= d2 - d2 without feature j), marginal z_j^2."""
    v = x - model[0]; Kv = v @ K
    return v * Kv, Kv ** 2 / np.diag(K), v ** 2 / np.diag(model[1])


K0 = my_inverse(m0[1])
c, r2, z2 = contributions(EX_X, m0, K0)
# check r_j^2 = d2(full) - d2(without j) by refitting on the 20 other features
full = d2(EX_X[None], m0)[0]
chk = []
for j in range(d):
    keep = [k for k in range(d) if k != j]
    mj = (m0[0][keep], m0[1][np.ix_(keep, keep)], my_cholesky(m0[1][np.ix_(keep, keep)]))
    chk.append(full - d2(EX_X[keep][None], mj)[0])
print(f"example: d2 = {full:.2f}, sum c_j = {c.sum():.2f}; max |r_j^2 - (d2 - d2_-j)| = "
      f"{np.max(np.abs(r2 - np.array(chk))):.2e}")
order = np.argsort(r2)[::-1]
for j in order[:5]:
    print(f"  {FEATS[j]:18s} z = {np.sign(EX_X[j]-m0[0][j])*np.sqrt(z2[j]):6.2f}  "
          f"c = {c[j]:7.2f}  r^2 = {r2[j]:6.2f}")
fig, ax = plt.subplots(figsize=(6.4, 4.2))
y = np.arange(d)
ax.barh(y - 0.27, z2, height=0.25, color=GREY, label=r"marginal $z_j^2$")
ax.barh(y, c, height=0.25, color=BLUE, label=r"additive $c_j=v_j(\hat\Sigma^{-1}v)_j$ (sums to $d^2$)")
ax.barh(y + 0.27, r2, height=0.25, color=ORANGE, label=r"conditional $r_j^2=d^2-d^2_{(-j)}$")
ax.set_yticks(y); ax.set_yticklabels(SHORT, fontsize=7.5); ax.invert_yaxis()
ax.axvline(0, c="#555555", lw=0.8)
ax.set_xlabel("contribution to the squared distance")
ax.legend(fontsize=7.5, frameon=False, loc="upper right")
ax.set_title(f"Impostor typing scored against {U0}: $d^2$ = {full:.1f}, every $|z_j|$ < {c_sidak:.2f}",
             fontsize=9.5)
fig.tight_layout(); fig.savefig(FIG / "final_q4_contributions.png", dpi=200); plt.close(fig)

# Fault injection on genuine test typings: which rule puts the faulty feature first?
hits = {k: {"z2": 0, "c": 0, "r2": 0, "z2_3": 0, "c_3": 0, "r2_3": 0} for k in ("shift", "break")}
flag_rate = {"shift": [], "break": []}
trials = 0
brk_z = []
for u in USERS:
    D_ = DATA[u]; m = fit(D_["tr"]); K = my_inverse(m[1]); sdu = np.sqrt(np.diag(m[1]))
    idx = rng.choice(len(D_["g"]), 20, replace=False)
    for t in idx:
        for j in range(d):
            for kind in ("shift", "break"):
                x = D_["g"][t].copy()
                if kind == "shift":
                    x[j] += 3 * sdu[j]                    # sensor offset of 3 marginal sd
                else:
                    # relationship break: put x_j 3 conditional sd from its conditional mean
                    # given the other 20 features (on the side opposite to where it was)
                    others = [k for k in range(d) if k != j]
                    cm = m[0][j] - (K[j, others] @ (x[others] - m[0][others])) / K[j, j]
                    csd = 1 / np.sqrt(K[j, j])
                    x[j] = cm + 3 * csd * (1 if x[j] < cm else -1)
                cc, rr, zz = contributions(x, m, K)
                hits[kind]["z2"] += np.argmax(zz) == j
                hits[kind]["c"] += np.argmax(cc) == j
                hits[kind]["r2"] += np.argmax(rr) == j
                for nm, a in (("z2", zz), ("c", cc), ("r2", rr)):
                    hits[kind][nm + "_3"] += j in np.argsort(a)[-3:]
                flag_rate[kind].append(d2(x[None], m)[0] > tau_F)
                if kind == "break":
                    brk_z.append(abs(x[j] - m[0][j]) / sdu[j])
            trials += 1
for kind in hits:
    print(f"fault '{kind}': top-1 accuracy  z2 {hits[kind]['z2']/trials:.3f}  "
          f"c {hits[kind]['c']/trials:.3f}  r2 {hits[kind]['r2']/trials:.3f};  top-3  "
          f"z2 {hits[kind]['z2_3']/trials:.3f}  c {hits[kind]['c_3']/trials:.3f}  r2 {hits[kind]['r2_3']/trials:.3f}  "
          f"(faulty typing flagged: {np.mean(flag_rate[kind]):.3f}; trials {trials})")

print(f"break faults: median marginal |z_j| of the faulty feature {np.median(brk_z):.2f}, "
      f"share with |z_j| < {c_sidak:.2f} (invisible to per-feature limits) {np.mean(np.array(brk_z) < c_sidak):.3f}")

# ===========================================================================
header("Q5 (preliminary): adaptive detector with gated EWMA updates")


def sm_update(Kinv, u_vec, a, b):
    """Inverse of a*S + b*u u^T from Kinv = S^{-1} (Sherman-Morrison)."""
    Ku = Kinv @ u_vec
    return (Kinv - (b / a) * np.outer(Ku, Ku) / (a + b * u_vec @ Ku)) / a


def run_stream(D_, lam, gate, burst, mean_only=False):
    """Genuine sessions 5-8 in order, with an impostor burst (50 typings) inserted after
    genuine typing 100. Score each typing with the current model, then update."""
    mu, S = my_mle(D_["tr"]); K = my_inverse(S)
    stream = np.vstack([D_["g"][:100], burst, D_["g"][100:]])
    is_imp = np.r_[np.zeros(100), np.ones(len(burst)), np.zeros(100)].astype(bool)
    scores = np.empty(len(stream)); max_sm_err = 0.0
    for t, x in enumerate(stream):
        v = x - mu; s = v @ K @ v; scores[t] = s
        if lam > 0 and mean_only and (not gate or s <= tau_F):
            mu = mu + lam * v                       # mean tracks drift, covariance fixed
        elif lam > 0 and (not gate or s <= tau_F):
            # S <- (1 - lam) (S + lam v v^T),  mu <- mu + lam v
            K = sm_update(K, v, 1.0, lam) / (1 - lam)   # (S + lam v v^T)^{-1} / (1 - lam)
            S = (1 - lam) * (S + lam * np.outer(v, v))
            mu = mu + lam * v
            if t % 97 == 0:
                max_sm_err = max(max_sm_err, np.max(np.abs(K - np.linalg.inv(S))) / np.max(np.abs(K)))
    return scores, is_imp, max_sm_err


cfgs = [("static", 0.0, False, False),
        ("mean+cov, ungated", 0.02, False, False), ("mean+cov, gated", 0.02, True, False),
        ("mean+cov, gated, lam=0.01", 0.01, True, False),
        ("mean only, ungated", 0.02, False, True), ("mean only, gated", 0.02, True, True),
        ("mean only, gated, lam=0.05", 0.05, True, True)]
out = {c[0]: {"fa": [], "dr": [], "dr_late": []} for c in cfgs}
sm_err = 0.0
example = None
for ui, u in enumerate(USERS):
    for b in range(3):
        imp = USERS[(ui + 1 + b * 17) % 51]
        burst = DATA[imp]["tr"][:50]          # impostor's first 50 typings (session 1)
        for name, lam, gate, mo in cfgs:
            s, is_imp, e = run_stream(DATA[u], lam, gate, burst, mo)
            sm_err = max(sm_err, e)
            out[name]["fa"].append(np.mean(s[~is_imp] > tau_F))
            out[name]["dr"].append(np.mean(s[is_imp] > tau_F))
            out[name]["dr_late"].append(np.mean(s[is_imp][25:] > tau_F))
            if u == U0 and b == 0:
                example = example or {}
                example[name] = s
print(f"Sherman-Morrison inverse vs numpy.linalg.inv: max relative difference {sm_err:.1e}")
for name in out:
    print(f"{name:24s} FA {np.mean(out[name]['fa']):.3f}  burst DR {np.mean(out[name]['dr']):.3f}"
          f"  (2nd half of burst {np.mean(out[name]['dr_late']):.3f})")

fig, ax = plt.subplots(figsize=(6.4, 3.6))
tt = np.arange(len(example["static"]))
ax.axvspan(100, 150, color="#f6f6f6", lw=0)
ax.text(125, 4.2, "impostor burst", ha="center", fontsize=8, color="#555555")
for name, col, ls in [("static", GREY, "-"), ("mean+cov, ungated", ORANGE, "-"), ("mean only, gated", BLUE, "-")]:
    ax.plot(tt, example[name], c=col, lw=1.4, ls=ls, label=name)
ax.axhline(tau_F, c="#333333", lw=1, ls="--", label=r"$\tau_F$")
ax.set_yscale("log"); ax.set_xlabel("typing index in the test stream (sessions 5-8, burst inserted)")
ax.set_ylabel(r"$d^2$ (log scale)"); ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper right")
ax.set_ylim(3, None)
fig.tight_layout(); fig.savefig(FIG / "final_q5_adaptive.png", dpi=200); plt.close(fig)
print("figures written to", FIG)

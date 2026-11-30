"""
DS5020 Final Project - baseline: Euclidean distance vs Mahalanobis distance
Same protocol as run_real.py (train sessions 1-4, genuine test sessions 5-8,
impostors = first 50 typings of the other 50 users), log of all 21 features.

Euclidean distance ||x - mu_hat||^2 has no chi^2 theory, so for a fair comparison both
scores use the same empirical threshold: the (1 - alpha) quantile of the user's own
training scores. Two threshold-free comparisons are added:
  * matched false alarms: the Euclidean threshold is set per user so that it flags the same
    share of genuine test typings as our method (Mahalanobis, F threshold); this uses the test
    data, which can only help the baseline;
  * equal-error rate (EER): the threshold where false-alarm rate = miss rate, the metric of
    Killourhy and Maxion (2009); lower is better.

Run from the project root:  python3 src/baseline_euclidean.py
"""
import numpy as np

from load import load_raw, feature_columns, split_user
from methods import (my_log_transform, my_mle, my_cholesky, my_mahalanobis2, my_threshold_F,
                     my_rates)

ALPHA = 0.01
H, DD, _ = feature_columns()
FEATS = H + DD


def feats(frame):
    return my_log_transform(frame[FEATS].to_numpy(dtype=float))


def tau_for_false_alarm(genuine_scores, fa):
    """Smallest threshold that flags at most a share fa of the genuine scores."""
    s = np.sort(genuine_scores)[::-1]
    k = int(np.floor(fa * len(s)))
    return s[k] if k < len(s) else -np.inf


def eer(genuine_scores, impostor_scores):
    """Equal-error rate: scan every threshold, take the point where FA and miss are closest."""
    best = (2.0, None)
    for t in np.concatenate([genuine_scores, impostor_scores]):
        fa = np.mean(genuine_scores > t)
        miss = np.mean(impostor_scores <= t)
        if abs(fa - miss) < best[0]:
            best = (abs(fa - miss), (fa + miss) / 2)
    return best[1]


def empirical_tau(train_scores, alpha):
    """(1 - alpha) quantile of the training scores (linear interpolation, sorted by hand)."""
    s = np.sort(train_scores)
    pos = (1 - alpha) * (len(s) - 1)
    lo = int(np.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


df = load_raw()
rows = {"euclid": [], "mahal_emp": [], "mahal_F": [], "euclid_matched": []}
eers = {"euclid": [], "mahal": []}
wins = 0
for u in sorted(df["subject"].unique()):
    train, test_g, test_i = split_user(df, u, n_imp_reps=50)
    X_tr, X_g, X_i = feats(train), feats(test_g), feats(test_i)
    n, d = X_tr.shape
    mu_hat, S_hat = my_mle(X_tr)
    L = my_cholesky(S_hat)

    e = lambda X: np.sum((X - mu_hat) ** 2, axis=1)            # squared Euclidean distance
    m = lambda X: my_mahalanobis2(X, mu_hat, L)                 # squared Mahalanobis distance

    fa_e, dr_e = my_rates(e(X_g), e(X_i), empirical_tau(e(X_tr), ALPHA))
    fa_m, dr_m = my_rates(m(X_g), m(X_i), empirical_tau(m(X_tr), ALPHA))
    fa_f, dr_f = my_rates(m(X_g), m(X_i), my_threshold_F(ALPHA, d, n))
    t_match = tau_for_false_alarm(e(X_g), fa_f)
    rows["euclid_matched"].append(my_rates(e(X_g), e(X_i), t_match))
    eers["euclid"].append(eer(e(X_g), e(X_i)))
    eers["mahal"].append(eer(m(X_g), m(X_i)))
    rows["euclid"].append((fa_e, dr_e))
    rows["mahal_emp"].append((fa_m, dr_m))
    rows["mahal_F"].append((fa_f, dr_f))
    wins += dr_m > dr_e

names = {"euclid": "Euclidean, empirical tau",
         "mahal_emp": "Mahalanobis, empirical tau",
         "mahal_F": "Mahalanobis, F threshold",
         "euclid_matched": "Euclidean, matched FA"}
print(f"All 51 users, log features, alpha = {ALPHA}: mean (median)")
print(f"{'score':28} {'false alarm':>16} {'detection':>16}")
for k, v in rows.items():
    a = np.array(v)
    print(f"{names[k]:28} {a[:, 0].mean():7.3f} ({np.median(a[:, 0]):.3f}) "
          f"{a[:, 1].mean():7.3f} ({np.median(a[:, 1]):.3f})")
print(f"Equal-error rate (genuine test vs impostors): Euclidean {np.mean(eers['euclid']):.3f} "
      f"(median {np.median(eers['euclid']):.3f}),  Mahalanobis {np.mean(eers['mahal']):.3f} "
      f"(median {np.median(eers['mahal']):.3f}),  Mahalanobis lower for "
      f"{sum(a < b for a, b in zip(eers['mahal'], eers['euclid']))} of 51 users")
print(f"Mahalanobis detects more impostors than Euclidean (same threshold rule) "
      f"for {wins} of 51 users")

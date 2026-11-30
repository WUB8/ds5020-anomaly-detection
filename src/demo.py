"""
DS5020 Final Project - live demo for the presentation
Fit one genuine user, score their later typings and the impostors, print the rates.
Change one input on the command line to show its effect, e.g.

    python3 src/demo.py                          # s002, log features, F threshold, alpha 0.01
    python3 src/demo.py --alpha 0.05             # looser threshold: more flags
    python3 src/demo.py --threshold chi2         # large-sample threshold: more false alarms
    python3 src/demo.py --features raw --user s010

Uses only the from-scratch functions in methods.py.
"""
import argparse

import numpy as np

from load import load_raw, feature_columns, split_user
from methods import (my_log_transform, my_mle, my_cholesky, my_mahalanobis2, my_threshold,
                     my_threshold_F, my_rates)

ap = argparse.ArgumentParser()
ap.add_argument("--user", default="s002")
ap.add_argument("--alpha", type=float, default=0.01)
ap.add_argument("--threshold", choices=["F", "chi2"], default="F")
ap.add_argument("--features", choices=["log", "raw"], default="log")
args = ap.parse_args()

H, DD, _ = feature_columns()
FEATS = H + DD
train, test_g, test_i = split_user(load_raw(), args.user, n_imp_reps=50)


def feats(frame):
    X = frame[FEATS].to_numpy(dtype=float)
    return my_log_transform(X) if args.features == "log" else X


X_tr, X_g, X_i = feats(train), feats(test_g), feats(test_i)
n, d = X_tr.shape
mu_hat, S_hat = my_mle(X_tr)                       # steps 1-3
L = my_cholesky(S_hat)                             # LDL^T -> Cholesky, stops if not PD
tau = (my_threshold_F(args.alpha, d, n) if args.threshold == "F"
       else my_threshold(args.alpha, d))           # step 6
d2_g = my_mahalanobis2(X_g, mu_hat, L)             # steps 7-9
d2_i = my_mahalanobis2(X_i, mu_hat, L)
fa, dr = my_rates(d2_g, d2_i, tau)                 # step 10

print(f"user {args.user}: fit on n = {n} typings, d = {d} {args.features} features")
print(f"threshold {args.threshold}, alpha = {args.alpha}:  tau = {tau:.2f}")
print(f"median d^2: genuine {np.median(d2_g):6.1f}   impostors {np.median(d2_i):6.1f}")
print(f"false-alarm rate  {fa:6.1%}   ({int(round(fa * len(d2_g)))} of {len(d2_g)} genuine typings flagged)")
print(f"detection rate    {dr:6.1%}   ({int(round(dr * len(d2_i)))} of {len(d2_i)} impostor typings flagged)")

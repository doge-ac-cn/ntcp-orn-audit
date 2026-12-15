#!/usr/bin/env python3
"""Helpers for the fixed-window binary (logistic) variants: C = 1.0, 63 covariates.

metrics_binary(p, yv) scores one set of in-window probabilities: window AUC, calibration
slope/CITL (unweighted logistic on logit(p)), ICI (natural cubic spline, 4 knots), and
Vickers net benefit at 10/20/30%. Used by repeated_cv_variants.py and events_calibration_binary.py."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import SplineTransformer

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.endpoints import fixed_window_binary
from src.features import build_features
from src.io import orn_columns, load_orn
from src.metrics import _wlogistic
from src.preprocess import preprocess_fold
from src.validation import stratified_folds

EPS = 1e-4
K = 10
NB_THR = (0.1, 0.2, 0.3)


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_predict_binary(X, yv, Xte, seed):
    _, Xp = preprocess_fold(X, np.arange(len(yv)))
    clf = LogisticRegression(C=1.0, max_iter=2000, random_state=seed).fit(Xp, yv)
    _, Xp_te = preprocess_fold(X, np.arange(len(yv)))  # the training-fold spec applied to all rows
    return clf, Xp_te


def metrics_binary(p, yv):
    auc = float(roc_auc_score(yv, p))
    z = _logit(p)
    b = _wlogistic(z, yv.astype(float), np.ones(len(yv)))
    slope, citl = float(b[1]), float(b[0])
    st = SplineTransformer(n_knots=4, degree=3, include_bias=False)
    Zs = st.fit_transform(z.reshape(-1, 1))
    bs = _wlogistic(Zs, yv.astype(float), np.ones(len(yv)))
    p_cal = 1.0 / (1.0 + np.exp(-np.clip(np.column_stack([np.ones(len(Zs)), Zs]) @ bs, -30, 30)))
    ici = float(np.mean(np.abs(p_cal - p)))
    out = {"auc": auc, "slope": slope, "citl": citl, "ici": ici}
    n = len(yv)
    prev = yv.mean()
    for pt in NB_THR:
        flag = p >= pt
        nb = float((yv * flag).sum() / n - ((1 - yv) * flag).sum() / n * pt / (1 - pt))
        out[f"nb{int(pt*100)}"] = nb
    out["prev"] = float(prev)
    return out


def run_arm(arm, X, delta, t, grade, seed):
    """Returns {horizon: metrics} per time window; the grade-threshold variants swap the endpoint label for a grade threshold."""
    res = {}
    for h in (24.0, 60.0):
        if arm == "fixed_window_complete":
            yv_full, mask, _ = fixed_window_binary(t, delta, h, "fixed_window_complete")
        elif arm == "fixed_window_censored":
            yv_full, mask, _ = fixed_window_binary(t, delta, h, "fixed_window_censored")
        elif arm in ("endpoint_ge2", "endpoint_ge3"):
            thr = 2 if arm == "endpoint_ge2" else 3
            # grade-threshold variant: a threshold switch inside the fixed-window framework
            yv_full = ((grade >= thr) & (t <= h)).astype(int)
            mask = (grade >= thr) | (t >= h)  # complete-case semantics (same frame as fixed_window_complete)
        else:
            raise ValueError(arm)
        idx = np.where(mask)[0]
        Xs, ys = X[idx], yv_full[idx]
        if ys.sum() < 5 or (1 - ys).sum() < 5:
            continue
        skf = __import__("sklearn.model_selection", fromlist=["StratifiedKFold"]).StratifiedKFold(
            K, shuffle=True, random_state=seed)
        p = np.zeros(len(idx))
        for tr, te in skf.split(Xs, ys):
            _, Xp = preprocess_fold(Xs, tr)
            clf = LogisticRegression(C=1.0, max_iter=2000, random_state=seed).fit(Xp[tr], ys[tr])
            p[te] = clf.predict_proba(Xp[te])[:, 1]
        res[str(int(h))] = metrics_binary(p, ys)
    return res



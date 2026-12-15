#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
repair.py - calibration repair ladder: unrepaired / affine / spline / stepwise / ridge_update / nested_retrain.
Every level follows "fit on the training part, judge on the held-out part"; fitting on all data and judging on all data is not allowed.
Convention: the caller passes predictions and outcomes for the training part and for the held-out part of a fold or resample;
all judging metrics (slope/CITL/ICI, net benefit) are computed on the held-out part (metrics.py).
unrepaired = no repair (reporting baseline); affine = affine recalibration (slope/intercept in logit domain, IPCW-weighted, fitted on training); spline = natural cubic spline recalibration curve;
stepwise = closed-testing stepwise recalibration (each step's criterion evaluated on the training part only); ridge_update = group-wise inner-CV ridge refit;
nested_retrain = full refit reference (the nested pipeline itself, refit by the caller's fitter).
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import SplineTransformer
from sksurv.linear_model import CoxnetSurvivalAnalysis

from src.metrics import _wlogistic, calibration_slope_citl, ipcw_case_control

HORIZONS = (24.0, 36.0, 60.0)

_LOGIT_EPS = 1e-4


def _logit(p):
    p = np.clip(p, _LOGIT_EPS, 1 - _LOGIT_EPS)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def identity_repair(s_hat_star_train, s_hat_test):
    return np.asarray(s_hat_test, float)


def affine_recalibration(s_hat_star_train, s_hat_test, t_star_train, cr_type_train, h):
    """logit(S') = a + b*logit(S); IPCW-weighted logistic fitted on the training part, applied to the held-out part."""
    keep, yv, w = ipcw_case_control(t_star_train, cr_type_train, h)
    z_tr = _logit(1.0 - np.asarray(s_hat_star_train)[keep])
    a, b = _wlogistic(z_tr, yv, w)
    z_te = _logit(1.0 - np.asarray(s_hat_test))
    return 1.0 - _sigmoid(a + b * z_te)  # returns survival probability S (event probability = sigmoid; complement taken)


def spline_recalibration(s_hat_star_train, s_hat_test, t_star_train, cr_type_train, h, n_knots: int = 4):
    """Curve-level: natural spline calibration curve fitted on the training part, applied to the held-out part."""
    keep, yv, w = ipcw_case_control(t_star_train, cr_type_train, h)
    z_tr = _logit(1.0 - np.asarray(s_hat_star_train)[keep])
    st = SplineTransformer(n_knots=n_knots, degree=3, include_bias=False)
    Zs = st.fit_transform(z_tr.reshape(-1, 1))
    beta = _wlogistic(Zs, yv, w)
    z_te = _logit(1.0 - np.asarray(s_hat_test))
    Zs_te = st.transform(z_te.reshape(-1, 1))
    return 1.0 - _sigmoid(np.column_stack([np.ones(len(Zs_te)), Zs_te]) @ beta)  # same convention as affine


def stepwise_recalibration(s_hat_star_train, s_hat_test, t_star_train, cr_type_train, h,
                      slope_band=(0.8, 1.25), ici_gate: float = 0.02):  # this point-estimate band only triggers the stepwise logic; the pass/fail criterion (bootstrap CI within 0.6-1.5) is applied at the judging layer
    """Closed-testing stepwise recalibration (each step's criterion is evaluated on the training part only):
    training slope within band -> unrepaired; otherwise affine; if the training ICI after affine exceeds the gate, add spline. Returns (held-out repaired predictions, level used)."""
    slope_tr, _ = calibration_slope_citl(t_star_train, cr_type_train, s_hat_star_train, h)
    if slope_band[0] <= slope_tr <= slope_band[1]:
        return identity_repair(s_hat_star_train, s_hat_test), "unrepaired"
    out_te = affine_recalibration(s_hat_star_train, s_hat_test, t_star_train, cr_type_train, h)
    level = "affine"
    ici_tr = _train_ici_after(s_hat_star_train, t_star_train, cr_type_train, h)
    if not (ici_tr == ici_tr) or ici_tr > ici_gate:  # NaN = adequacy cannot be demonstrated - conservatively add spline
        out_te = spline_recalibration(s_hat_star_train, s_hat_test, t_star_train, cr_type_train, h)
        level = "affine+spline"
    return out_te, level


def _train_ici_after(s_hat_star_train, t_star_train, cr_type_train, h):
    from src.metrics import ici
    cal_tr = affine_recalibration(s_hat_star_train, s_hat_star_train, t_star_train, cr_type_train, h)
    return ici(t_star_train, cr_type_train, cal_tr, h)


def ridge_update(X_train, y_train, X_test, groups=None, seed: int = 0):
    """Ridge model update (L2-penalised Cox refit):
    sksurv's Coxnet does not support l1_ratio=0, so CoxPHSurvivalAnalysis with a scalar L2 alpha is used.
    Inner CV folds = leave-group-out stratified by treatment x chemotherapy (groups passed by the caller);
    alpha chosen from logspace(-3, 1) by inner OOF Harrell's C -> refit on the full training part -> held-out S(h)."""
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    from sksurv.metrics import concordance_index_censored
    grid = [float(a) for a in np.logspace(-3, 1, 13)][::2]
    if groups is None:
        folds = [np.setdiff1d(np.arange(len(y_train)), g) for g in []] or []
        folds = list(StratifiedKFold(4, shuffle=True, random_state=seed).split(
            X_train, y_train["event"]))
        fold_pairs = [(tr, te) for tr, te in folds]
    else:
        ug = np.unique(groups)
        fold_pairs = [(np.setdiff1d(np.arange(len(y_train)), np.where(groups == g)[0]),
                       np.where(groups == g)[0]) for g in ug]
    scored = {}
    for a in grid:
        oof = np.zeros(len(y_train))
        ok = True
        for tr, te in fold_pairs:
            try:
                m = CoxPHSurvivalAnalysis(alpha=a).fit(X_train[tr], y_train[tr])
                oof[te] = m.predict(X_train[te])
            except Exception:
                ok = False
                break
        if ok:
            scored[a] = float(concordance_index_censored(y_train["event"], y_train["time"], oof)[0])
    a_star = max(scored, key=scored.get) if scored else float(grid[len(grid) // 2])
    final = CoxPHSurvivalAnalysis(alpha=a_star).fit(X_train, y_train)
    sf = final.predict_survival_function(X_test)
    return {h: np.array([min(max(f(h), 1e-4), 1.0) for f in sf]) for h in HORIZONS}


def nested_retrain(X_train, y_train, X_test, seed: int = 0):
    """nested_retrain reference: alpha picked within the training part (nearest on the path to the 0.4 quantile) -> refit on the full training part (with baseline model) -> held-out S(h)."""
    final = CoxnetSurvivalAnalysis(l1_ratio=1.0, n_alphas=100, max_iter=200000,
                                   fit_baseline_model=True).fit(X_train, y_train)
    a_cand = float(np.quantile(final.alphas_, 0.4))
    a_use = final.alphas_[int(np.argmin(np.abs(final.alphas_ - a_cand)))]
    sf = final.predict_survival_function(X_test, alpha=a_use)
    return {h: np.array([min(max(f(h), 1e-4), 1.0) for f in sf]) for h in HORIZONS}


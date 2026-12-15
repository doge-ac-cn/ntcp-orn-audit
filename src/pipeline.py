#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pipeline.py - the reference pipeline and the defect variants built on it.
Reference pipeline: per outer fold - within-fold preprocessing, penalty chosen by inner CV,
fit, pooled out-of-fold predictions. Defect variants: selection leakage = univariate filter
(p < 0.05) and LASSO support computed on the full data before splitting; preprocessing leakage = preprocessing fitted on the full data. Endpoint-threshold and fixed-window variants live in endpoints.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models import CoxLasso
from src.preprocess import preprocess_fold
from src.selection import lasso_selected, univariate_filter
from src.validation import stratified_folds


def run_reference_model(X, y_struct, delta, time, horizons=(24.0, 60.0), *, k: int = 10, seed: int = 0,
               s3_on: bool = False, s4_on: bool = False, feature_names: list[str] | None = None,
               alpha: float | None = None, n_jobs: int = 8):
    n = len(delta)
    folds = stratified_folds(delta, k, seed)

    if s3_on:
        assert feature_names is not None, "the selection-leakage variant requires feature_names"
        # the full-data selection is the leakage by design; median imputation here only guards against NaN crashes
        from src.preprocess import apply_preprocess, fit_preprocess
        X_imp = apply_preprocess(fit_preprocess(X), X)
        X_df = pd.DataFrame(X_imp, columns=feature_names)
        keep_cols = univariate_filter(X_df, time, delta, alpha=0.05)  # full-data univariate filter (the leakage)
        if len(keep_cols) < 2:
            keep_cols = feature_names
        col_idx = [feature_names.index(c) for c in keep_cols]
        # second step: LASSO support on the full data
        m_full = CoxLasso(alpha=alpha, seed=seed).fit(X_imp[:, col_idx], y_struct)
        nz = lasso_selected(X_imp[:, col_idx], y_struct, m_full.alpha_)
        if nz.sum() < 2:
            nz = np.ones(len(col_idx), bool)
        col_idx = [c for c, z in zip(col_idx, nz) if z]
        X_use = X_imp[:, col_idx]
    else:
        col_idx, X_use = list(range(X.shape[1])), X

    risk = np.zeros(n)
    s_at = {h: np.zeros(n) for h in horizons}

    def one(fold_i):
        tr, te = folds[fold_i]
        _, Xp = preprocess_fold(X_use, tr, leak=s4_on)  # leakage variant: fit on the full data, then split
        mdl = CoxLasso(alpha=alpha, seed=seed * 100 + fold_i).fit(Xp[tr], y_struct[tr])
        r_te = mdl.predict_risk(Xp[te])
        s_te = {h: mdl.predict_surv(Xp[te], h) for h in horizons}
        return te, r_te, s_te

    from joblib import Parallel, delayed
    for te, r_te, s_te in Parallel(n_jobs=n_jobs)(
            delayed(one)(i) for i in range(len(folds))):
        risk[te] = r_te
        for h in horizons:
            s_at[h][te] = s_te[h]

    return {"risk": risk, "S": s_at, "kept_cols": col_idx, "n_features": len(col_idx)}

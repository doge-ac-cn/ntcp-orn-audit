#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
validation.py - judging schemes: nested and non-nested cross-validation, bootstraps, paired differences.
Nested 10-fold CV with event-stratified outer and inner folds; patient-level event-stratified bootstrap;
non-nested CV as the defect-side control; paired differences on shared folds and resamples.
"""
from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold


def stratified_folds(delta: np.ndarray, k: int, seed: int):
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(
        np.zeros(len(delta)), delta))


def nested_cv(fit_predict_fn, X, y_struct, delta, k: int = 10, seed: int = 0, n_jobs: int = 8):
    """Outer k folds stratified by event; fit_predict_fn(Xtr, ytr, Xte, fold_seed) -> (risk_te, S_at_horizons dict).
    Any inner selection (e.g. penalty CV) happens inside fit_predict_fn on the training part (nested, honest). Returns pooled out-of-fold predictions."""
    folds = stratified_folds(delta, k, seed)

    def one(f):
        tr, te = f
        return te, fit_predict_fn(X[tr], y_struct[tr], X[te], seed * 1000 + f[0][0])

    out = Parallel(n_jobs=n_jobs)(delayed(one)(f) for f in folds)
    n = len(delta)
    risk = np.zeros(n)
    s_at = {}
    for te, (r, sdict) in out:
        risk[te] = r
        for h, v in sdict.items():
            s_at.setdefault(h, np.zeros(n))[te] = v
    return risk, s_at


def plain_cv(fit_predict_fn, X, y_struct, delta, k: int = 10, seed: int = 0, n_jobs: int = 8):
    """Non-nested CV (defect-side control; whether an inner selection happens is decided by fit_predict_fn)."""
    return nested_cv(fit_predict_fn, X, y_struct, delta, k=k, seed=seed, n_jobs=n_jobs)


def stratified_bootstrap_idx(delta: np.ndarray, seed: int):
    """Patient-level, event-stratified resampling indices."""
    rng = np.random.RandomState(seed)
    iev = np.where(delta == 1)[0]
    ino = np.where(delta == 0)[0]
    return np.concatenate([rng.choice(iev, len(iev), replace=True),
                           rng.choice(ino, len(ino), replace=True)])


def bootstrap_optimism(score_fn, X, y_struct, delta, B: int = 200, seed0: int = 0, n_jobs: int = 8):
    """Optimism correction: optimism = mean_b[apparent_b - test_b]; corrected = apparent - optimism.
    score_fn(X, y_struct, idx_eval) -> scalar score (higher is better)."""
    def one(b):
        idx = stratified_bootstrap_idx(delta, seed0 + b)
        oob = np.setdiff1d(np.arange(len(delta)), idx)
        if len(oob) < 10:
            return None
        apparent = score_fn(X[idx], y_struct[idx], idx)
        test = score_fn(X[oob], y_struct[oob], oob)
        return apparent - test

    opts = [o for o in Parallel(n_jobs=n_jobs)(delayed(one)(b) for b in range(B)) if o is not None]
    return float(np.mean(opts)), float(np.std(opts))


def split_7030(delta: np.ndarray, seed: int):
    """Event-stratified 10 folds; the union of the first 7 test parts is the training part (~70%),
    the union of the last 3 test parts is the hold-out part (~30%). Disjoint and covering all samples."""
    folds = stratified_folds(delta, 10, seed)
    tr_idx = np.concatenate([f[1] for f in folds[:7]])
    te_idx = np.concatenate([f[1] for f in folds[7:]])
    assert len(np.intersect1d(tr_idx, te_idx)) == 0, "training and hold-out parts overlap"
    return np.sort(tr_idx), np.sort(te_idx)

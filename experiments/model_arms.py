#!/usr/bin/env python3
"""Fitting and scoring helpers for the survival-family model variants.

run_arm(arm, ...) fits one variant with 10-fold cross-fitting and returns (risk, {horizon: S});
score_arm(...) computes Uno's C at 24/60 months, the IPCW slope/CITL/ICI at both horizons, and
decision-curve net benefit at 10/20/30% on a set of pooled out-of-fold predictions.
Used by repeated_cv_variants.py and repair_splits.py."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.arms import run_arm_subgroup, run_arm_stepwise
from src.features import build_features
from src.io import orn_columns, load_orn
from src.endpoints import reconstruct_competing_risk
from src.metrics import calibration_slope_citl, ici, survival_dca, uno_c
from src.pipeline import run_reference_model

HORIZONS = (24.0, 60.0)
NB_THR = (0.1, 0.2, 0.3)
K = 10


def run_arm(arm, X, y, delta, t, names, seed, n_jobs=2):
    if arm in ("reference", "selection_leakage", "preprocessing_leakage"):
        kw = {"s3_on": arm == "selection_leakage", "s4_on": arm == "preprocessing_leakage"}
        out = run_reference_model(X, y, delta, t, horizons=HORIZONS, k=K, seed=seed,
                         feature_names=names, n_jobs=n_jobs, **kw)
        return out["risk"], {h: out["S"][h] for h in HORIZONS}
    if arm == "fixed_penalty_subgroup":
        out = run_arm_subgroup(X, y, delta, t, names, horizons=HORIZONS, k=K, seed=seed, mode="adjusted")
        return out["risk"], {h: out["S"][h] for h in HORIZONS}
    if arm == "stepwise_selection":
        out = run_arm_stepwise(X, y, delta, t, names, horizons=HORIZONS, k=K, seed=seed)
        return out["risk"], {}  # the stepwise arm has no S(h) (unpenalised Cox) -> discrimination channel only
    if arm == "composite_pipeline":
        out = run_reference_model(X, y, delta, t, horizons=HORIZONS, k=K, seed=seed,
                         feature_names=names, s3_on=True, s4_on=True, n_jobs=n_jobs)
        return out["risk"], {h: out["S"][h] for h in HORIZONS}
    raise ValueError(arm)


def score_arm(arm, risk, S, t_star, cr_type, y, delta, tau=(24.0, 60.0)):
    r = {"unoc24": uno_c(y, y, risk, tau=tau[0]), "unoc60": uno_c(y, y, risk, tau=tau[1])}
    for h in tau:
        key = str(int(h))
        if h in S:
            r[f"slope{key}"] = calibration_slope_citl(t_star, cr_type, S[h], h)[0]
            r[f"citl{key}"] = calibration_slope_citl(t_star, cr_type, S[h], h)[1]
            r[f"ici{key}"] = ici(t_star, cr_type, S[h], h)
            d = survival_dca(S[h], t_star, cr_type, h, thresholds=NB_THR)
            for pt in NB_THR:
                r[f"nb{int(pt*100)}_{key}"] = d[pt]["model"]
    return r



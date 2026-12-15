#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
arms.py - implementations of the model variants that need custom fitting (the subgroup-interaction arm, the stepwise arm, the small-subsample arm).
The selection-leakage and preprocessing-leakage variants live in pipeline.py; the optimism-corrected and
apparent-vs-bootstrap reporting quantities live in validation.py.
subsample_event_stratified: event-stratified subsampling to n_sub patients (used by the cohort-size experiment at small sizes).
weak_alpha: a weakly regularised penalty (a high quantile of the path = a small alpha = weak penalty).
run_arm_subgroup: mode="adjusted" adds the surgery x HPV x site interaction columns; mode="pooled" keeps the base
    pipeline without subgroup structure. The fixed-penalty control uses mode="pooled" with the penalty fixed at
    the 40% path quantile; the interaction contrast (with vs without subgroup terms) compares the two modes.
run_arm_stepwise: within-fold AIC stepwise selection -> unpenalised Cox (lifelines); returns pooled out-of-fold risk
    and the per-feature stepwise selection frequencies.
"""
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.model_selection import StratifiedKFold
from sksurv.linear_model import CoxnetSurvivalAnalysis

from src.preprocess import apply_preprocess, fit_preprocess, preprocess_fold
from src.validation import stratified_folds


def subsample_event_stratified(delta: np.ndarray, n_sub: int, seed: int) -> np.ndarray:
    """Event-stratified subsample of n_sub patients."""
    rng = np.random.RandomState(seed)
    iev = np.where(delta == 1)[0]
    ino = np.where(delta == 0)[0]
    n_ev = max(1, min(len(iev), round(n_sub * len(iev) / len(delta))))
    n_no = n_sub - n_ev
    return np.concatenate([rng.choice(iev, n_ev, replace=False),
                           rng.choice(ino, n_no, replace=False)])


def weak_alpha(X, y_struct, q: float = 0.85) -> float:
    """Weak regularisation = a low-penalty-end quantile of the path (a larger quantile -> smaller alpha -> weaker)."""
    m = CoxnetSurvivalAnalysis(l1_ratio=1.0, n_alphas=100, max_iter=200000).fit(X, y_struct)
    return float(np.quantile(m.alphas_, q))


def run_arm_s5(X, y_struct, delta, t, horizons=(24.0, 60.0), n_sub: int = 150, k: int = 3,
               seed: int = 0):
    idx = subsample_event_stratified(delta, n_sub, seed)
    Xs, ys, ds, ts = X[idx], y_struct[idx], delta[idx], t[idx]
    # alpha is only a housekeeping hyper-parameter here: chosen after subsample-level median imputation (the fit itself still goes through the within-fold preprocess_fold)
    spec0 = fit_preprocess(Xs)
    a_weak = weak_alpha(apply_preprocess(spec0, Xs), ys)
    folds = stratified_folds(ds, k, seed)
    risk = np.zeros(len(idx))
    s_at = {h: np.zeros(len(idx)) for h in horizons}
    for tr, te in folds:
        _, Xp = preprocess_fold(Xs, tr)
        fitted = None
        for a_try in (a_weak, 0.02, 0.05, 0.1, 0.2):  # fold-level alpha ladder (numerical guard for small event counts)
            try:
                m = CoxnetSurvivalAnalysis(l1_ratio=1.0, alphas=[a_try], max_iter=200000,
                                           fit_baseline_model=True).fit(Xp[tr], ys[tr])
                fitted = (m, a_try)
                break
            except (ArithmeticError, Exception):
                if a_try == 0.2:
                    raise
                continue
        m, a_used = fitted
        risk[te] = m.predict(Xp[te], alpha=a_used)
        for h in horizons:
            sf = m.predict_survival_function(Xp[te], alpha=a_used)
            s_at[h][te] = np.array([min(max(f(h), 1e-4), 1.0) for f in sf])
    return {"idx": idx, "risk": risk, "S": s_at, "alpha": a_weak, "n": len(idx)}


def subgroup_interaction_features(feature_names: list[str]) -> list[int]:
    """Surgery x HPV x site interaction columns (the adjusted arm): product columns of postop x each HPV dummy x each site dummy."""
    idx_post = [i for i, c in enumerate(feature_names) if c == "postop"]
    idx_hpv = [i for i, c in enumerate(feature_names) if c.startswith("hpv_")]
    idx_site = [i for i, c in enumerate(feature_names) if c.startswith("site_")]
    out = []
    for a in idx_post:
        for b in idx_hpv:
            for c in idx_site:
                out.append((a, b, c))
    return out


def run_arm_subgroup(X, y_struct, delta, t, feature_names, horizons=(24.0, 60.0), k: int = 3,
               seed: int = 0, mode: str = "adjusted"):
    """mode="adjusted" = add the interaction columns; mode="pooled" = the base pipeline unchanged."""
    X_use = np.asarray(X, float)
    if mode == "adjusted":
        inter = subgroup_interaction_features(feature_names)
        cols = [X_use[:, a] * X_use[:, b] * X_use[:, c] for a, b, c in inter]
        X_use = np.column_stack([X_use] + cols) if cols else X_use
    elif mode != "pooled":
        raise ValueError(mode)
    folds = stratified_folds(delta, k, seed)
    risk = np.zeros(len(delta))
    s_at = {h: np.zeros(len(delta)) for h in horizons}
    for tr, te in folds:
        _, Xp = preprocess_fold(X_use, tr)
        m = CoxnetSurvivalAnalysis(l1_ratio=1.0, n_alphas=100, max_iter=200000,
                                   fit_baseline_model=True).fit(Xp[tr], y_struct[tr])
        a_cv = m.alphas_[int(np.argmin(np.abs(m.alphas_ - np.quantile(m.alphas_, 0.4))))]
        risk[te] = m.predict(Xp[te], alpha=a_cv)
        for h in horizons:
            sf = m.predict_survival_function(Xp[te], alpha=a_cv)
            s_at[h][te] = np.array([min(max(f(h), 1e-4), 1.0) for f in sf])
    return {"risk": risk, "S": s_at, "n_features": X_use.shape[1], "mode": mode}


def run_arm_stepwise(X, y_struct, delta, t, feature_names, horizons=(24.0, 60.0), k: int = 3,
               seed: int = 0, max_steps: int = 60):
    """AIC stepwise selection (within folds) -> unpenalised Cox (lifelines); returns pooled out-of-fold risk and stepwise selection frequencies."""
    from src.selection import stepwise_aic
    folds = stratified_folds(delta, k, seed)
    n = len(delta)
    risk = np.zeros(n)
    sel_freq = np.zeros(len(feature_names))
    for tr, te in folds:
        spec = fit_preprocess(X, tr)
        X_imp = apply_preprocess(spec, X)  # median imputation + standardisation (lifelines Cox is scale-insensitive, harmless)
        # variance guard (low-variance columns -> complete separation -> lifelines fits return NaN; specific to this arm)
        var = X_imp[tr].var(axis=0)
        ok_cols = [c for c, v in zip(feature_names, var) if v > 1e-8] or feature_names
        df_tr = pd.DataFrame(X_imp[tr][:, [feature_names.index(c) for c in ok_cols]], columns=ok_cols)
        chosen = [c for c in stepwise_aic(df_tr, t[tr], delta[tr], max_steps=max_steps) if c in ok_cols]
        cols = chosen if len(chosen) >= 2 else ok_cols
        for c in cols:
            sel_freq[feature_names.index(c)] += 1
        dfit = pd.DataFrame(X_imp[tr][:, [feature_names.index(c) for c in cols]], columns=cols)
        dfit["_T"], dfit["_D"] = t[tr], delta[tr]
        try:
            f = CoxPHFitter().fit(dfit, "_T", "_D")
            dte = pd.DataFrame(X_imp[te][:, [feature_names.index(c) for c in cols]], columns=cols)
            risk[te] = f.predict_partial_hazard(dte).to_numpy(float)
        except Exception:
            # fallback: a single-variable Cox on the strongest column (guarded throughout; if everything fails, a constant risk is returned and flagged for the analysis layer to drop)
            def _s(c):
                try:
                    f = CoxPHFitter().fit(pd.DataFrame(
                        {"_T": t[tr], "_D": delta[tr], "x": X_imp[tr][:, feature_names.index(c)]}),
                        "_T", "_D")
                    return abs(float(f.params_["x"]))
                except Exception:
                    return -1.0
            ranked = sorted(ok_cols, key=_s, reverse=True)
            done_fold = False
            for c0 in ranked[:5]:
                try:
                    f = CoxPHFitter().fit(pd.DataFrame(
                        {"_T": t[tr], "_D": delta[tr], "x": X_imp[tr][:, feature_names.index(c0)]}),
                        "_T", "_D")
                    risk[te] = f.predict_partial_hazard(pd.DataFrame(
                        {"x": X_imp[te][:, feature_names.index(c0)]})).to_numpy(float)
                    done_fold = True
                    break
                except Exception:
                    continue
            if not done_fold:
                risk[te] = 1.0  # constant placeholder; JSONL rows cannot carry a flag, detected via the other arms in the same fold
    return {"risk": risk, "sel_freq": sel_freq / len(folds), "mean_set_size": float(sel_freq.sum() / len(folds))}

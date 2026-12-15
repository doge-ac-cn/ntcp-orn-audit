#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
selection.py - feature selection: honest within-fold LASSO support vs defect-side full-data variants.
Honest side: within-fold LASSO support with the penalty chosen by inner CV. Defect side:
full-data univariate filter (p < 0.05) followed by full-data LASSO support; stepwise AIC selection.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sklearn.model_selection import StratifiedKFold


def cox_univariate_pvalues(X_df: pd.DataFrame, time: np.ndarray, delta: np.ndarray) -> pd.Series:
    """Wald p-value of a single-covariate Cox fit per column (input of the selection-leakage variant; the full-data fit is the leakage)."""
    out = {}
    df = X_df.copy()
    df["_T"], df["_D"] = time, delta
    for c in X_df.columns:
        try:
            f = CoxPHFitter()
            f.fit(df[["_T", "_D", c]], "_T", "_D")
            out[c] = float(f.summary.loc[c, "p"])
        except Exception:
            out[c] = 1.0
    return pd.Series(out)


def univariate_filter(X_df: pd.DataFrame, time: np.ndarray, delta: np.ndarray,
                      alpha: float = 0.05) -> list[str]:
    """Selection-leakage variant: full-data univariate filter at p < alpha."""
    pv = cox_univariate_pvalues(X_df, time, delta)
    return pv[pv < alpha].index.tolist()


def lasso_selected(X: np.ndarray, y_struct, alpha: float) -> np.ndarray:
    """LASSO support mask (within-fold call = honest; full-data call = second step of the selection-leakage variant)."""
    m = CoxnetSurvivalAnalysis(l1_ratio=1.0, n_alphas=100, max_iter=200000).fit(X, y_struct)
    a_use = m.alphas_[int(np.argmin(np.abs(m.alphas_ - alpha)))]
    coef = m.coef_[:, int(np.where(np.isclose(m.alphas_, a_use))[0][0])]
    return np.abs(coef) > 1e-12


def cv_alpha(X: np.ndarray, y_struct, seed: int = 0, grid_q=(0.1, 0.25, 0.4, 0.55, 0.7, 0.85)) -> float:
    """Inner-fold penalty selection: warm-start path + quantile grid of the full-data path + pooled OOF Harrell's C."""
    base = CoxnetSurvivalAnalysis(l1_ratio=1.0, n_alphas=100, max_iter=200000).fit(X, y_struct)
    grid = np.quantile(base.alphas_, grid_q)
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    ev = y_struct["event"]
    oofs = {a: np.zeros(len(y_struct)) for a in grid}
    for tr, te in skf.split(X, ev):
        m = CoxnetSurvivalAnalysis(l1_ratio=1.0, n_alphas=100, max_iter=200000).fit(X[tr], y_struct[tr])
        for a in grid:
            a_use = m.alphas_[int(np.argmin(np.abs(m.alphas_ - a)))]
            oofs[a][te] = m.predict(X[te], alpha=a_use)
    scored = {a: float(concordance_index_censored(ev, y_struct["time"], oofs[a])[0]) for a in grid}
    return float(max(scored, key=scored.get))


def stepwise_aic(X_df: pd.DataFrame, time: np.ndarray, delta: np.ndarray,
                 max_steps: int = 200) -> list[str]:
    """Stepwise-selection variant: forward-backward AIC (partial likelihood); per-fold stability not reported. Intended for small covariate sets."""
    cols = list(X_df.columns)
    df = X_df.copy()
    df["_T"], df["_D"] = time, delta

    def fit_aic(cs):
        if not cs:
            return np.inf
        try:
            f = CoxPHFitter()
            f.fit(df[["_T", "_D"] + cs], "_T", "_D")
            return float(f.AIC_partial_)
        except Exception:
            return np.inf

    selected, improved = [], True
    while improved and len(selected) < len(cols) and max_steps > 0:
        improved = False
        best_c, best_aic = None, fit_aic(selected)
        for c in cols:
            if c in selected or max_steps <= 0:
                continue
            max_steps -= 1
            a = fit_aic(selected + [c])
            if a < best_aic - 1e-6:
                best_c, best_aic = c, a
                improved = True
        if best_c:
            selected.append(best_c)
    dropped, improved = [], True
    while improved and selected and max_steps > 0:
        improved = False
        worst_c, best_aic = None, fit_aic(selected)
        for c in list(selected):
            max_steps -= 1
            if max_steps <= 0:
                break
            a = fit_aic([x for x in selected if x != c])
            if a < best_aic - 1e-6:
                worst_c, best_aic = c, a
                improved = True
        if worst_c:
            selected.remove(worst_c)
            dropped.append(worst_c)
    return selected


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)

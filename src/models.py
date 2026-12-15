#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
models.py - model families with a common interface: fit(X, y_struct) -> predict_risk(X) / predict_surv(X, t).
Reference model = Cox with lasso penalty; random survival forests and gradient boosting for robustness; Weibull AFT (official lifelines workflow).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import WeibullAFTFitter
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.linear_model import CoxnetSurvivalAnalysis

from src.selection import cv_alpha


class CoxLasso:
    """Main analysis model. alpha=None -> chosen by inner CV (honest); a fixed value selects the fixed-penalty variant."""

    def __init__(self, alpha: float | None = None, seed: int = 0):
        self.alpha, self.seed = alpha, seed

    def fit(self, X, y_struct):
        self._cols = None
        a = self.alpha if self.alpha is not None else cv_alpha(X, y_struct, seed=self.seed)
        self.model_ = CoxnetSurvivalAnalysis(l1_ratio=1.0, n_alphas=100, max_iter=200000,
                                             fit_baseline_model=True).fit(X, y_struct)
        self.alpha_ = self.model_.alphas_[int(np.argmin(np.abs(self.model_.alphas_ - a)))]
        return self

    def predict_risk(self, X):
        return self.model_.predict(X, alpha=self.alpha_)

    def predict_surv(self, X, t):
        sf = self.model_.predict_survival_function(X, alpha=self.alpha_)
        return np.array([step_at(f, t) for f in sf])


class RSFWrap:
    def __init__(self, seed: int = 0, n_estimators: int = 500):
        self.seed, self.n_estimators = seed, n_estimators

    def fit(self, X, y_struct):
        self.model_ = RandomSurvivalForest(n_estimators=self.n_estimators, random_state=self.seed,
                                           n_jobs=4).fit(X, y_struct)
        return self

    def predict_risk(self, X):
        return -self.model_.predict(X)  # sksurv returns the integrated survival expectation (larger = longer) - negate for risk

    def predict_surv(self, X, t):
        sf = self.model_.predict_survival_function(X)
        return np.array([step_at(f, t) for f in sf])


class GBMSurv:
    def __init__(self, seed: int = 0, n_estimators: int = 200):
        self.seed, self.n_estimators = seed, n_estimators

    def fit(self, X, y_struct):
        self.model_ = GradientBoostingSurvivalAnalysis(n_estimators=self.n_estimators,
                                                       random_state=self.seed).fit(X, y_struct)
        return self

    def predict_risk(self, X):
        return self.model_.predict(X)

    def predict_surv(self, X, t):
        sf = self.model_.predict_survival_function(X)
        return np.array([step_at(f, t) for f in sf])


class WAFT:
    """Weibull AFT reference arm (lifelines WeibullAFTFitter; standard library use only)."""

    def fit(self, X, y_struct):
        df = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
        df["_T"], df["_D"] = y_struct["time"], y_struct["event"].astype(int)
        self.model_ = WeibullAFTFitter()
        self.model_.fit(df, "_T", "_D")
        return self

    def predict_risk(self, X):
        s60 = self.predict_surv(X, 60.0)
        return 1.0 - s60

    def predict_surv(self, X, t):
        df = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
        tab = self.model_.predict_survival_function(df, times=[float(t)])
        return tab.iloc[0].to_numpy(float)


def make_model(name: str, seed: int = 0, **kw):
    return {"cox_lasso": CoxLasso, "rsf": RSFWrap, "gbm": GBMSurv, "waft": WAFT}[name](seed=seed, **kw)


def step_at(sf, t: float) -> float:
    """Evaluate within the StepFunction time domain; clip out-of-domain times to the domain ends (last-value carry, standard KM extrapolation).
    Needed for small subcohorts where the within-fold training time domain may not cover the 60-month horizon."""
    lo, hi = float(sf.domain[0]), float(sf.domain[1])
    return float(max(sf(min(max(t, lo), hi)), 1e-4))

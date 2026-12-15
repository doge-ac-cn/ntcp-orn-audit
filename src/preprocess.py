#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
preprocess.py - within-fold standardisation and within-fold median imputation.
Honest path: fit on the training part of each fold. Preprocessing-leakage variant: fit on the full data before splitting.
"""
from __future__ import annotations

import numpy as np


def fit_preprocess(X: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Fit medians and means/stds on X[mask] (default: all rows); standardisation uses training-part statistics."""
    Z = X if mask is None else X[mask]
    med = np.nanmedian(Z, axis=0)
    filled = np.where(np.isnan(Z), med, Z)
    mu = filled.mean(axis=0)
    sd = filled.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    assert np.isfinite(med).all() and np.isfinite(mu).all(), "column(s) with all-NaN values (median undefined)"
    return {"median": med, "mean": mu, "std": sd}


def apply_preprocess(spec: dict, X: np.ndarray) -> np.ndarray:
    A = np.where(np.isnan(X), spec["median"], X)
    return (A - spec["mean"]) / spec["std"]


def preprocess_fold(X_full: np.ndarray, train_mask: np.ndarray, *, s4_leak: bool = False):
    """Honest path: the spec is fitted on the training part only (leak=False).
    Preprocessing-leakage variant (leak=True): the spec is fitted on the full data, then folds are cut (imputation/standardisation leakage)."""
    fit_mask = None if s4_leak else train_mask
    spec = fit_preprocess(X_full, fit_mask)
    return spec, apply_preprocess(spec, X_full)

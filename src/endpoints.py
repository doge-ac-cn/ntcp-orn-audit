#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
endpoints.py - endpoint transforms and competing-risk reconstruction.

Tie and ordering rules (the delta column is authoritative):
  1. delta=0 and T_ORN > T_OS: truncate to T_OS and register the artifact;
  2. T_ORN == T_OS tie: delta=1 counts ORN first in the CIF; delta=0 classifies the time as a death event (censored if no death to attribute);
  3. counts of the three cr_type classes are tallied; a true contradiction must never occur (asserted below).
  A true contradiction is delta=1 with an OS event and T_ORN > T_OS (must be 0);
  survival-follow-up misalignment (delta=1, no OS event, T_ORN > T_OS) keeps ORN at T_ORN without truncation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CENSOR, ORN, DEATH = "censor", "ORN", "death"


def reconstruct_row(t_orn, delta, t_os, os_event, tol=1e-9):
    """Single-patient competing-risk reconstruction. Returns (cr_time, cr_type, rule)."""
    if delta == 1:
        if os_event == 1 and t_orn > t_os + tol:      # the only asserted contradiction
            return (t_os, "CONTRADICTION", "contradiction")
        if abs(t_orn - t_os) <= tol:                   # rule 2 tie: delta authoritative - ORN precedes
            return (t_orn, ORN, "rule2_tie_delta1_ORN")
        if t_orn > t_os + tol:                         # survival-follow-up misalignment: ORN stays at T_ORN
            return (t_orn, ORN, "alive_drift_orn_at_torn")
        return (t_orn, ORN, "none")
    # delta == 0
    if t_orn > t_os + tol:                             # rule 1: truncate to T_OS
        return (t_os, DEATH if os_event == 1 else CENSOR, "rule1_truncate_to_TOS")
    if abs(t_orn - t_os) <= tol:                       # rule 2 tie, delta=0: classify as death
        if os_event == 1:
            return (t_os, DEATH, "rule2_tie_delta0_death")
        return (t_os, CENSOR, "rule2_tie_delta0_censor")  # no death to attribute - censor
    if os_event == 1 and t_os > t_orn:
        return (t_os, DEATH, "none")
    return (min(t_orn, t_os), CENSOR, "none")


def reconstruct_competing_risk(df: pd.DataFrame, cols: dict, enforce: bool = True) -> pd.DataFrame:
    """Competing-risk reconstruction over the whole cohort; returns Study ID + source columns + cr_time/cr_type/rule.
    With enforce=True the number of true contradictions must be 0."""
    out = df[["Study ID"]].copy()
    out["T_ORN"] = df[cols["t_orn"]].to_numpy(float)
    out["delta_ORN"] = df[cols["delta"]].to_numpy(int)
    out["T_OS"] = df[cols["t_os"]].to_numpy(float)
    out["OS_event"] = df[cols["os_event"]].to_numpy(int)
    applied = out.apply(lambda r: reconstruct_row(r["T_ORN"], r["delta_ORN"], r["T_OS"], r["OS_event"]),
                        axis=1, result_type="expand")
    out["cr_time"], out["cr_type"], out["rule"] = applied[0], applied[1], applied[2]
    n_contra = int((out["cr_type"] == "CONTRADICTION").sum())
    if enforce:
        assert n_contra == 0, f"true contradictions (delta=1 with OS event and T_ORN > T_OS): {n_contra} > 0"
    return out


def fixed_window_binary(t: np.ndarray, delta: np.ndarray, horizon: float,
                        variant: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fixed-window binary endpoints.
    variant="fixed_window_complete": complete cases (censored before the window are excluded; complete-case bias).
    variant="fixed_window_censored": censored before the window counted as event-free (administrative censoring semantics; mixes loss to follow-up with survival - interpret attributions with this in mind).
    Returns (y, mask, info); y in {0, 1}, mask = boolean inclusion."""
    t = np.asarray(t, float)
    delta = np.asarray(delta, int)
    if variant == "fixed_window_complete":
        mask = (delta == 1) | (t >= horizon)
    elif variant == "fixed_window_censored":
        mask = np.ones(len(t), bool)
    else:
        raise ValueError(f"unknown fixed-window variant {variant} (fixed_window_complete / fixed_window_censored)")
    y = ((delta == 1) & (t <= horizon)).astype(int)
    info = {"n_used": int(mask.sum()), "n_dropped": int((~mask).sum()),
            "events_in_window": int(y.sum()),
            "censored_before_window": int(((delta == 0) & (t < horizon)).sum())}
    return y, mask, info


def grade_threshold(grade: np.ndarray, thr: int, t: np.ndarray, horizon: float) -> dict:
    """Grade-threshold endpoint variant (threshold switch within the fixed-window binary framework)."""
    grade = np.asarray(grade, int)
    y = (grade >= thr).astype(int)
    return {"thr": thr, "events": int(y.sum()),
            "events_by_window": int((y.astype(bool) & (np.asarray(t, float) <= horizon)).sum())}

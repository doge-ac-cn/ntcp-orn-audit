#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
metrics.py - metric family.
  Discrimination: time-dependent AUC (Uno's C) at the horizon;
  Calibration: IPCW slope/CITL (weighted logistic on logit(1-S)) + ICI (spline calibration curve, unweighted mean absolute difference);
  Decision: survival-DCA net benefit NB(pt, t) (IPCW-weighted; treat-all and treat-none share the scale);
  the weighting re-estimates the censoring distribution of T* = min(T_ORN, T_OS) with deaths before h removed from the evaluable set;
  Other: KM and Aalen-Johansen CIF.
  Other: KM and Aalen-Johansen CIF.
"""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import SplineTransformer
from sksurv.metrics import concordance_index_ipcw
from sksurv.nonparametric import kaplan_meier_estimator


def uno_c(y_train, y_test, risk, tau):
    return float(concordance_index_ipcw(y_train, y_test, risk, tau=tau)[0])


def km_censor_fn(t_star, cr_type):
    """Censoring distribution G of the T* process: G's "events" are non-ORN non-death (cr_type==0); death (2) is an event for T*.
    cr_type in {0 censored, 1 ORN, 2 death}; if the caller only has the ORN scale, ensure there are no competing deaths."""
    ct, cs = kaplan_meier_estimator(np.asarray(cr_type) == 0, np.asarray(t_star, float))

    def g(x):
        x = np.atleast_1d(np.asarray(x, float))
        i = np.searchsorted(ct, x, side="right") - 1
        return np.where(i >= 0, cs[np.maximum(i, 0)], 1.0)

    return g


def ipcw_case_control(t_star, cr_type, h):
    """Binarised evaluation set at h (T* scale): case = (T* <= h and cause==1), control = T* > h;
    deaths before h (cause==2) leave the evaluable set (weight 0); G is re-estimated on censoring events (cause==0)."""
    time = np.asarray(t_star, float)
    cr_type = np.asarray(cr_type)
    g = km_censor_fn(time, cr_type)
    case = (time <= h) & (cr_type == 1)
    ctrl = time > h
    keep = case | ctrl
    w = np.zeros(len(time))
    w[case] = 1.0 / np.maximum(g(time[case]), 1e-3)
    w[ctrl] = 1.0 / max(float(np.ravel(g(h))[0]), 1e-3)
    return keep, case[keep].astype(float), w[keep]


def _wlogistic(Z, yv, w, max_iter=100):
    Xd = np.column_stack([np.ones(len(yv)), Z])
    beta = np.zeros(Xd.shape[1])
    for _ in range(max_iter):
        eta = np.clip(Xd @ beta, -30, 30)
        p = 1.0 / (1.0 + np.exp(-eta))
        W = np.maximum(w * p * (1 - p), 1e-10)
        z = eta + (yv - p) / np.maximum(p * (1 - p), 1e-10)
        A = Xd.T @ (Xd * W[:, None]) + 1e-9 * np.eye(Xd.shape[1])
        beta_new = np.linalg.solve(A, Xd.T @ (W * z))
        if np.max(np.abs(beta_new - beta)) < 1e-9:
            return beta_new
        beta = beta_new
    return beta


def calibration_slope_citl(t_star, cr_type, s_hat, h):
    """Affine-level criterion inputs: slope (ideal 1) and CITL (ideal 0); s_hat = S(h|x).
    s_hat may cover all samples (slice semantics) or exactly the evaluable set (pre-sliced); handled adaptively."""
    keep, yv, w = ipcw_case_control(t_star, cr_type, h)
    s_arr = np.asarray(s_hat, float)
    if len(s_arr) == int(keep.sum()):
        p_pred = np.clip(1.0 - s_arr, 1e-4, 1 - 1e-4)
    else:
        p_pred = np.clip(1.0 - s_arr[keep], 1e-4, 1 - 1e-4)
    z = np.log(p_pred / (1 - p_pred))
    b = _wlogistic(z, yv, w)
    return float(b[1]), float(b[0])


def ici(t_star, cr_type, s_hat, h, n_knots: int = 4):
    """Spline-level criterion input: integrated calibration index (natural spline calibration curve; unweighted mean absolute difference)."""
    keep, yv, w = ipcw_case_control(t_star, cr_type, h)
    s_arr = np.asarray(s_hat, float)
    if len(s_arr) == int(keep.sum()):
        p_pred = np.clip(1.0 - s_arr, 1e-4, 1 - 1e-4)
    else:
        p_pred = np.clip(1.0 - s_arr[keep], 1e-4, 1 - 1e-4)
    z = np.log(p_pred / (1 - p_pred))
    st = SplineTransformer(n_knots=n_knots, degree=3, include_bias=False)
    Zs = st.fit_transform(z.reshape(-1, 1))
    bs = _wlogistic(Zs, yv, w)
    p_cal = 1.0 / (1.0 + np.exp(-np.clip(np.column_stack([np.ones(len(Zs)), Zs]) @ bs, -30, 30)))
    if float(np.var(p_cal)) < 1e-8:
        return float("nan")  # degenerate p_cal (all 1/0) - criterion unavailable
    ici_val = float(np.mean(np.abs(p_cal - p_pred)))
    if not (ici_val == ici_val) or ici_val > 0.5:
        return float("nan")  # calibration curve degenerate - criterion unavailable (spline coefficients are scale-sensitive; no hard gate on their magnitude)
    return ici_val


def survival_dca(s_hat, t_star, cr_type, h, thresholds=None, competing_death_is_none: bool = True):
    """Survival-DCA net benefit at h (Vickers standard definition; IPCW-weighted).
    With time = T* = min(T_ORN, T_OS): cases = cause 1 (T <= h), controls = T > h, deaths before h get weight 0 (they leave the evaluable set);
    the weighted case fraction is proportional to CIF(h) over the evaluable mass. NB is normalised by the evaluable weighted count, so its absolute value is not directly comparable with a full-cohort KM version; the treat-all reference shares the same scale.
    Arms with competing_death_is_none=False implement "censored-before-window excluded" (complete-case) semantics - a sensitivity comparison only,
    not cell-by-cell comparable with the main convention."""
    s_hat = np.asarray(s_hat, float)
    keep, yv, w = ipcw_case_control(t_star, cr_type, h)
    if not competing_death_is_none:
        w = np.ones_like(w)
    p_model = 1.0 - s_hat[keep]
    n_eff = float(w.sum())
    prev = float((w * yv).sum() / n_eff)
    out = {}
    if thresholds is None:
        thresholds = np.arange(0.02, 0.51, 0.01)
    for pt in thresholds:
        flagged = p_model >= pt
        nb = float((w * yv * flagged).sum() / n_eff
                   - (w * (1 - yv) * flagged).sum() / n_eff * pt / (1 - pt))
        out[float(pt)] = {"model": nb, "all": prev - (1 - prev) * pt / (1 - pt), "none": 0.0}
    return out


def km_surv(time, delta):
    tt, ss = kaplan_meier_estimator(np.asarray(delta) == 1, np.asarray(time, float))
    return tt, ss


def aalen_johansen(cr_time, cr_event_type, horizons=(24.0, 60.0)):
    """Aalen-Johansen cumulative incidence (death as competing event; cr_event_type in {0 censor, 1 ORN, 2 death}).
    Returns (unique_times, CIF_ORN path, 1-KM path, {h: (cif, 1-km)})."""
    time = np.asarray(cr_time, float)
    event = np.asarray(cr_event_type)
    o = np.argsort(time, kind="stable")
    time, event = time[o], event[o]
    ut = np.unique(time[event > 0])
    s, cif = 1.0, 0.0
    cif_path, km1_path = [], []
    for tj in ut:
        at_risk = int((time >= tj).sum())
        d_t = int(((time == tj) & (event == 1)).sum())
        d_all = int(((time == tj) & (event > 0)).sum())
        cif += s * d_t / at_risk
        s *= (1.0 - d_all / at_risk)   # multiplicative form (a subtractive form is wrong at event times with several events)
        cif_path.append(cif)
        km1_path.append(1.0 - s)
    cif_path, km1_path = np.array(cif_path), np.array(km1_path)

    def at(h):
        i = np.searchsorted(ut, h, side="right") - 1
        return (float(cif_path[i]), float(km1_path[i])) if i >= 0 else (0.0, 0.0)

    return ut, cif_path, km1_path, {h: at(h) for h in horizons}

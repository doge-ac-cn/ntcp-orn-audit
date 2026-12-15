#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
events_calibration.py - cohort-size experiment (cross-fitted pooled judging): how the calibration of the reference pipeline (or the fixed-penalty base rule) changes with subcohort size.

Design: event-stratified sampling without replacement of n_sub patients -> k_out-fold cross-fitting -> calibration (IPCW slope / CITL / ICI) at 24 / 60 months on all events of the subcohort.
      affine / spline recalibration maps are fitted on the within-training-part k_in-fold out-of-fold predictions of each outer fold
      and applied to that outer fold's test patients (the same within-training OOF-face construction that repair_splits.py uses for its calibration maps).
      At n_sub = full cohort there is no subsampling and repeats differ only in fold seeds - that size's range reflects fold-assignment stability only and is not homogeneous with the other sizes.
Base (--base):
  reference    = the reference pipeline run_reference_model (CoxLasso, inner-CV alpha). Numerical guard is a two-step ladder: the tuned step on numerical failure -> fixed-alpha step
        (smaller fixed-alpha steps are not numerically reachable either); no further fallback.
  fixed_penalty = the repair-splits base rule (path 0.4 quantile, no tuning; same formula as repair_splits.refit_train_predict_holdout), no ladder.
        Note: the defect-variant experiment's reference rows use bootstrap resampling before cross-fitting - a different convention; values are not comparable row by row.
Reporting rules:
  - the 2.5-97.5% range across repeats is called a range, never a confidence interval; with fewer than 20 repeats no in-band verdict is issued;
  - the full-cohort size additionally gets a patient-level bootstrap interval (out-of-fold predictions fixed, re-scored only; excludes refitting variability);
  - per size: whole-fit failures (k/N + Wilson interval), numerical degeneracy (share of base out-of-fold predictions clipped at 1e-4 / 1.0 >= 5%),
    inner-fold failures / outer folds, ladder-step distribution, and the repeat sets of unrepaired and affine/spline;
  - a size with failures + degeneracy >= 1/3 is "not estimable": failures and degeneracy only, no slopes.
Output: JSONL (per size x b) + out-of-fold predictions npz (subcohort patient ids and predicted event probabilities per level and horizon, for the post-hoc re-scoring bootstrap)
      + full-cohort bootstrap npz, written to results/ by default; no bytecode cache.
Usage: python3 events_calibration.py [--base reference|fixed_penalty] [--kout 10] [--sizes 1129,800,500,300,200,150] [--B 100]
                                   [--jobs 28] [--boot 400] [--out FILE]
"""
import argparse
import json
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")   # loky workers do not inherit sys.dont_write_bytecode; only the env var works
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
ROOT = Path(os.environ.get("ANALYSIS_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(ROOT))
from src.endpoints import reconstruct_competing_risk  # noqa: E402
from src.features import build_features  # noqa: E402
from src.io import orn_columns, load_orn  # noqa: E402
from src.metrics import calibration_slope_citl, ici, uno_c  # noqa: E402
from src.pipeline import run_reference_model  # noqa: E402
from src.repair import affine_recalibration, spline_recalibration  # noqa: E402
from src.validation import stratified_folds  # noqa: E402

HORIZONS = (24.0, 60.0)
K_IN = 5
SEED0 = 90000
BOOT_SEED0 = 500000
LADDER = (None, 0.02, 0.05, 0.1)
SAT_LO, SAT_HI, SAT_FRAC = 1e-4 + 1e-12, 1.0 - 1e-6, 0.05
NOT_ESTIMABLE_FRAC = 1.0 / 3.0
MIN_N_VERDICT = 20
BETA_SEP = 1e3              # spline max|beta| above this = near-complete separation regime (observed |beta| >= 8e2 when separated)
WILSON_Z = 1.959963984540054


def draw(delta, n_sub, seed):
    """Event-stratified subsampling without replacement; n_sub >= cohort returns the whole cohort (only fold seeds vary)."""
    if n_sub >= len(delta):
        return np.arange(len(delta))
    rng = np.random.RandomState(seed)
    iev, ino = np.where(delta == 1)[0], np.where(delta == 0)[0]
    n_ev = int(round(n_sub * len(iev) / len(delta)))
    return np.concatenate([rng.choice(iev, n_ev, replace=False),
                           rng.choice(ino, n_sub - n_ev, replace=False)])


def wilson(k, n):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + WILSON_Z ** 2 / n
    centre = (p + WILSON_Z ** 2 / (2 * n)) / den
    half = WILSON_Z * np.sqrt(p * (1 - p) / n + WILSON_Z ** 2 / (4 * n ** 2)) / den
    return (float(centre - half), float(centre + half))


def sat_frac(S):
    """Share of survival predictions clipped at the bounds (S <= 1e-4 or S >= 1-1e-6): direct evidence of non-convergence / separation-driven overfitting."""
    s = np.asarray(S, float)
    return float(np.mean((s <= SAT_LO) | (s >= SAT_HI)))


def fit_cv(Xb, yb, db, tb, seed, k):
    """Reference pipeline + numerical guard (two-step ladder: tuned step -> fixed-alpha 0.02 step). Returns (run_reference_model output, requested alpha step, ladder index in effect)."""
    last = None
    for i, a in enumerate(LADDER):
        try:
            kw = {} if a is None else {"alpha": a}
            out = run_reference_model(Xb, yb, db, tb, horizons=HORIZONS, k=k, seed=seed, n_jobs=1, **kw)
            if not np.isfinite(out["risk"]).all() or np.ptp(out["risk"]) < 1e-12:
                raise ValueError("DegeneratePredictions")
            for h in HORIZONS:
                if not np.isfinite(out["S"][h]).all():
                    raise ValueError("NonFinitePredictions")
            return out, a, i
        except (ArithmeticError, ValueError) as e:  # noqa: PERF203
            last = e
    raise ArithmeticError(f"all alpha ladder levels failed: {last}")


def fit_fixed_penalty_base(Xb, yb, db, tb, seed, k):
    """Fixed-penalty base rule (same formula as repair_splits.refit_train_predict_holdout): path 0.4 quantile, no tuning; k-fold pooled out-of-fold predictions."""
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from src.preprocess import preprocess_fold
    folds = stratified_folds(db, k, seed)
    risk = np.zeros(len(db))
    S = {h: np.zeros(len(db)) for h in HORIZONS}
    for tr, te in folds:
        _, Xp = preprocess_fold(Xb, tr)
        base = CoxnetSurvivalAnalysis(l1_ratio=1.0, n_alphas=100, max_iter=200000).fit(Xp[tr], yb[tr])
        a_ref = float(np.quantile(base.alphas_, 0.4))
        final = CoxnetSurvivalAnalysis(l1_ratio=1.0, n_alphas=100, max_iter=200000,
                                       fit_baseline_model=True).fit(Xp[tr], yb[tr])
        a_use = final.alphas_[int(np.argmin(np.abs(final.alphas_ - a_ref)))]
        risk[te] = final.predict(Xp[te], alpha=a_use)
        sf = final.predict_survival_function(Xp[te], alpha=a_use)
        for h in HORIZONS:
            S[h][te] = np.array([min(max(f(h), 1e-4), 1.0) for f in sf])
    if not np.isfinite(risk).all() or np.ptp(risk) < 1e-12:
        raise ValueError("DegeneratePredictions")
    return {"risk": risk, "S": S}, None, None


FITTERS = {"reference": fit_cv, "fixed_penalty": fit_fixed_penalty_base}


def _spline_design(z_tr, z_te, n_knots=4):
    """Same spline design as src/repair.spline_recalibration (natural spline basis, fitted on the training part, transforms the test part); returns the design matrix with intercept."""
    from sklearn.preprocessing import SplineTransformer
    st = SplineTransformer(n_knots=n_knots, degree=3, include_bias=False)
    Zs = st.fit_transform(np.asarray(z_tr, float).reshape(-1, 1))
    Zt = st.transform(np.asarray(z_te, float).reshape(-1, 1))
    return np.column_stack([np.ones(len(Zs)), Zs]), np.column_stack([np.ones(len(Zt)), Zt])


def _wlogistic_ridge(Xd, yv, w, lam=1.0, max_iter=100):
    """IPCW-weighted ridge logistic (Newton; same iterations as the repository _wlogistic, coefficient L2 penalty lambda, intercept unpenalised)."""
    beta = np.zeros(Xd.shape[1])
    pen = lam * np.eye(Xd.shape[1])
    pen[0, 0] = 0.0
    for _ in range(max_iter):
        eta = np.clip(Xd @ beta, -30, 30)
        p = 1.0 / (1.0 + np.exp(-eta))
        W = np.maximum(w * p * (1 - p), 1e-10)
        z = eta + (yv - p) / np.maximum(p * (1 - p), 1e-10)
        A = Xd.T @ (Xd * W[:, None]) + pen + 1e-9 * np.eye(Xd.shape[1])
        beta_new = np.linalg.solve(A, Xd.T @ (W * z))
        if np.max(np.abs(beta_new - beta)) < 1e-9:
            return beta_new
        beta = beta_new
    return beta


def _spline_beta_max(s_train_face, t_tr, c_tr, h, n_knots=4):
    """max|beta| of the spline recalibration map: exactly the same inputs and solver as src/repair.spline_recalibration (repository _wlogistic).
    Diverging coefficients (large |beta|) = the fit is in a near-complete separation regime and the slope is decided by the solver's stopping rule."""
    from src.metrics import _wlogistic, ipcw_case_control
    from src.repair import _logit
    keep, yv, w = ipcw_case_control(t_tr, c_tr, h)
    z_tr = _logit(1.0 - np.asarray(s_train_face)[keep])
    Xd, _Xt = _spline_design(z_tr, z_tr, n_knots)
    beta = _wlogistic(Xd, yv, w)
    return float(np.max(np.abs(beta)))


def recal_spline_ridge_surv(s_train_face, s_test, t_tr, c_tr, h, lam=1.0, n_knots=4):
    """Ridge-penalised spline recalibration (survival version, sensitivity): same inputs and design as spline_recalibration, IPCW-weighted, coefficient L2 penalty lambda.
    Input is survival probabilities; returns the test part's survival probabilities."""
    from src.metrics import ipcw_case_control
    from src.repair import _logit
    keep, yv, w = ipcw_case_control(t_tr, c_tr, h)
    z_tr = _logit(1.0 - np.asarray(s_train_face)[keep])
    z_te = _logit(1.0 - np.asarray(s_test))
    Xd, Xt = _spline_design(z_tr, z_te, n_knots)
    beta = _wlogistic_ridge(Xd, yv, w, lam)
    return 1.0 - 1.0 / (1.0 + np.exp(-np.clip(Xt @ beta, -30, 30)))


def _ici_beta_max(t_star, cr_type, risk, h, n_knots=4):
    """max|beta| of the ICI calibration curve: same design matrix and solver as src/metrics.ici."""
    from src.metrics import _wlogistic, ipcw_case_control
    keep, yv, w = ipcw_case_control(t_star, cr_type, h)
    p_pred = np.clip(1.0 - np.asarray(risk)[keep], 1e-4, 1 - 1e-4)
    z = np.log(p_pred / (1 - p_pred))
    Xd, _Xt = _spline_design(z, z, n_knots)
    beta = _wlogistic(Xd, yv, w)
    return float(np.max(np.abs(beta)))


def cal_block(prefix, out, S, ts, ct):
    for h in HORIZONS:
        k = str(int(h))
        sl, citl = calibration_slope_citl(ts, ct, S[h], h)
        out[f"{prefix}slope{k}"] = sl
        out[f"{prefix}citl{k}"] = citl
        out[f"{prefix}ici{k}"] = ici(ts, ct, S[h], h)


def one(n_sub, b, base_kind, k_out, X, y, delta, t, t_star, cr_type, n_boot):
    t0 = time.time()
    seed = SEED0 + b
    cfg = f"{base_kind}_k{k_out}"
    fit = FITTERS[base_kind]
    out = {"cfg": cfg, "n_sub": n_sub, "b": b, "base": base_kind, "k_out": k_out}
    boot, pred = {}, {}
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        try:
            idx = draw(delta, n_sub, seed)
            Xb, yb, db, tb = X[idx], y[idx], delta[idx], t[idx]
            ts, ct = t_star[idx], cr_type[idx]
            out.update(n=len(idx), n_events=int(db.sum()),
                       ev24=int(((ct == 1) & (ts <= 24.0)).sum()),
                       ev60=int(((ct == 1) & (ts <= 60.0)).sum()))

            base, a_outer, ladder_outer = fit(Xb, yb, db, tb, seed, k_out)
            out["alpha_outer"] = ("fixed_penalty" if base_kind == "fixed_penalty" else
                                  ("tuned" if a_outer is None else f"fixed_request_{a_outer}"))
            out["ladder_index_outer"] = ladder_outer
            for h in HORIZONS:
                out[f"sat_base_{int(h)}"] = sat_frac(base["S"][h])
            cal_block("unrepaired_", out, base["S"], ts, ct)
            out["unrepaired_unoc60"] = uno_c(yb, yb, base["risk"], tau=60.0)
            for h in HORIZONS:
                out[f"ici_beta_max_unrepaired_{int(h)}"] = _ici_beta_max(ts, ct, base["S"][h], h)

            folds = stratified_folds(db, k_out, seed)     # same folds as run_reference_model / fit_fixed_penalty (same function, same seeds)
            S1 = {h: np.zeros(len(idx)) for h in HORIZONS}
            S2 = {h: np.zeros(len(idx)) for h in HORIZONS}
            inner_fail, inner_ladder = 0, []
            sat_inner = {h: 0.0 for h in HORIZONS}
            beta_max = {h: 0.0 for h in HORIZONS}
            n_sep = {h: 0 for h in HORIZONS}
            inner_faces = {h: np.full((len(folds), len(idx)), np.nan) for h in HORIZONS}
            for j, (tr, te) in enumerate(folds):
                try:
                    inner, _a_in, l_in = fit(Xb[tr], yb[tr], db[tr], tb[tr], seed * 100 + j, K_IN)
                    inner_ladder.append(l_in)
                    for h in HORIZONS:
                        sat_inner[h] = max(sat_inner[h], sat_frac(inner["S"][h]))
                        inner_faces[h][j, tr] = inner["S"][h]
                        S1[h][te] = affine_recalibration(inner["S"][h], base["S"][h][te], ts[tr], ct[tr], h)
                        bm = _spline_beta_max(inner["S"][h], ts[tr], ct[tr], h)
                        beta_max[h] = max(beta_max[h], bm)
                        n_sep[h] += int(bm > BETA_SEP)
                        S2[h][te] = spline_recalibration(inner["S"][h], base["S"][h][te], ts[tr], ct[tr], h)
                except Exception as e:  # noqa: BLE001
                    inner_fail += 1
                    out.setdefault("inner_errors", []).append(f"fold{j}:{type(e).__name__}: {str(e)[:60]}")
            out["inner_fail"] = inner_fail
            out["inner_ladder_fixed"] = int(sum(1 for z in inner_ladder if z not in (None, 0)))
            for h in HORIZONS:
                out[f"sat_inner_{int(h)}"] = float(sat_inner[h])
                out[f"spline_beta_max_{int(h)}"] = beta_max[h]
                out[f"spline_separated_folds_{int(h)}"] = n_sep[h]
            if inner_fail == 0:
                cal_block("affine_", out, S1, ts, ct)
                cal_block("spline_", out, S2, ts, ct)
                for h in HORIZONS:
                    out[f"sat_affine_{int(h)}"] = sat_frac(S1[h])
                    out[f"sat_spline_{int(h)}"] = sat_frac(S2[h])
                # ridge-penalised spline recalibration (sensitivity, lambda=1): same inputs, coefficients do not diverge
                S2R = {h: np.zeros(len(idx)) for h in HORIZONS}
                r2r_ok = True
                for h in HORIZONS:
                    for j, (tr, te) in enumerate(folds):
                        try:
                            S2R[h][te] = recal_spline_ridge_surv(inner_faces[h][j, tr], base["S"][h][te], ts[tr], ct[tr], h)
                        except Exception:  # noqa: BLE001
                            r2r_ok = False
                if r2r_ok:
                    cal_block("r2r_", out, S2R, ts, ct)
                for h in HORIZONS:
                    out[f"ici_beta_max_affine_{int(h)}"] = _ici_beta_max(ts, ct, S1[h], h)
                    out[f"ici_beta_max_spline_{int(h)}"] = _ici_beta_max(ts, ct, S2[h], h)
        # save out-of-fold predictions (subcohort patient ids + predicted event probabilities per level and horizon) for the post-hoc patient-level bootstrap;
        # also save the spline map's inputs (per outer fold's inner-fold OOF face + base out-of-fold predictions) so the spline can be recomputed post hoc with any solver
            pred["idx"] = np.asarray(idx, float)
            for h in HORIZONS:
                k = str(int(h))
                pred[f"unrepaired_{k}"] = 1.0 - np.asarray(base["S"][h], float)
                pred[f"base_{k}"] = 1.0 - np.asarray(base["S"][h], float)
                pred[f"affine_{k}"] = 1.0 - np.asarray(S1[h], float)
                pred[f"spline_{k}"] = 1.0 - np.asarray(S2[h], float)
                for j in range(inner_faces[h].shape[0]):
                    pred[f"inner_{k}_f{j}"] = 1.0 - np.nan_to_num(inner_faces[h][j], nan=1.0)
            if inner_fail:
                pred = {k2: v for k2, v in pred.items()
                        if k2 == "idx" or k2.startswith(("unrepaired_", "base_")) or k2.startswith("inner_")}
            for h in HORIZONS:
                out[f"degenerate_{int(h)}"] = bool(out[f"sat_base_{int(h)}"] >= SAT_FRAC)

        except Exception as e:  # noqa: BLE001
            out["error"] = f"{type(e).__name__}: {str(e)[:160]}"
            pred = {}
        # full-cohort size: patient-level bootstrap (out-of-fold predictions fixed, re-scored only). Separate try: a scoring error only records boot_error and does not affect the repeat's fit results
        if "error" not in out and n_sub >= len(delta) and n_boot > 0:
            try:
                rng = np.random.RandomState(BOOT_SEED0 + b)
                idxs = rng.randint(0, len(idx), (n_boot, len(idx)))
                levels = {"unrepaired": base["S"], **({"affine": S1, "spline": S2} if inner_fail == 0 else {})}
                for lv, Sl in levels.items():
                    for h in HORIZONS:
                        k = str(int(h))
                        bs, bi = np.full(n_boot, np.nan), np.full(n_boot, np.nan)
                        for ib in range(n_boot):
                            jj = idxs[ib]
                            try:
                                bs[ib], _c = calibration_slope_citl(ts[jj], ct[jj], Sl[h][jj], h)
                            except Exception:  # noqa: BLE001
                                pass
                            try:
                                bi[ib] = ici(ts[jj], ct[jj], Sl[h][jj], h)
                            except Exception:  # noqa: BLE001
                                pass
                        boot[f"{lv}_slope{k}|b{b}"] = bs
                        boot[f"{lv}_ici{k}|b{b}"] = bi
            except Exception as e:  # noqa: BLE001
                out["boot_error"] = f"{type(e).__name__}: {str(e)[:160]}"
    out["n_convergence_warnings"] = int(sum(1 for w in wlist if w.category.__name__ == "ConvergenceWarning"))
    return out, boot, pred


def _rng(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return v


def _fmt(v):
    if len(v) < 3:
        return None
    lo, hi = np.percentile(v, [2.5, 97.5])
    return f"median {np.median(v):.3f} range {lo:.3f}-{hi:.3f} (min {v.min():.2f} max {v.max():.2f}; n={len(v)})"


def summarize(rows, boot, n_boot):
    """rows: rows of this configuration; boot: {key: array}."""
    cfgs = sorted({r.get("cfg") for r in rows})
    res = {"cfgs": cfgs, "sizes": {}}
    last = {}
    for r in rows:                       # when one (n_sub, b) has several rows (errored retries), keep the last
        last[(r["n_sub"], r["b"])] = r
    rows = list(last.values())
    print("\n[cohort-size experiment, cross-fitted pooled judging]  (range = 2.5-97.5% across repeats, not a confidence interval)")
    max_n = max({r["n_sub"] for r in rows}, default=0)
    for n_sub in sorted({r["n_sub"] for r in rows}, reverse=True):
        allr = [r for r in rows if r["n_sub"] == n_sub]
        N = len(allr)
        rs = [r for r in allr if "error" not in r]
        failed = N - len(rs)
        deg = [r for r in rs if r.get("degenerate_24") or r.get("degenerate_60")]
        est = [r for r in rs if not (r.get("degenerate_24") or r.get("degenerate_60"))]
        inner_bad = [r for r in est if r.get("inner_fail")]
        full = [r for r in est if not r.get("inner_fail")]
        wf, wf2 = wilson(failed, N), wilson(failed + len(deg), N)
        tuned = sum(1 for r in rs if r.get("alpha_outer") == "tuned")
        ladder_vals = sorted({str(r.get("alpha_outer")) for r in rs})
        e = {"N": N, "failed": failed, "failed_wilson": wf, "degenerate": len(deg), "degenerate_wilson": wilson(len(deg), N),
             "failed_or_degenerate": failed + len(deg), "failed_or_degenerate_wilson": wf2,
             "inner_fail_replicates": len(inner_bad),
             "inner_fixed_total": int(sum(r.get("inner_ladder_fixed", 0) for r in rs)),
             "outer_tuned": tuned, "outer_ladder_values": ladder_vals,
             "ev60_median": float(np.median([r["ev60"] for r in rs])) if rs else None,
             "estimable": bool(N > 0 and (failed + len(deg)) / N < NOT_ESTIMABLE_FRAC)}
        inner_fail_folds = int(sum(r.get("inner_fail", 0) for r in rs))
        outer_total = int(sum(r.get("k_out", 0) for r in rs))
        print(f"\n== n={n_sub}: repeats {N} | fit failures {failed} ({wf[0]:.0%}-{wf[1]:.0%} Wilson) | numerically degenerate {len(deg)} "
              f"| failures + degenerate {failed + len(deg)}/{N} ({wf2[0]:.0%}-{wf2[1]:.0%})"
              f"| outer folds with inner failures {inner_fail_folds} / {outer_total}"
              f"| repeats with inner failures {len(inner_bad)} | median events within 60 months {e['ev60_median']}")
        if any(r.get("base") == "fixed_penalty" for r in allr):
            print(f"   outer penalty: fixed at the path 0.4 quantile (no tuning); median base clipping share @60 "
                  f"{np.median([r['sat_base_60'] for r in rs]) if rs else float('nan'):.3f}, "
                  f"median max inner-face clipping share @60 {np.median([r['sat_inner_60'] for r in rs]) if rs else float('nan'):.3f}")
        else:
            print(f"   outer ladder steps: tuned {tuned}, fixed {len(rs) - tuned} ({', '.join(ladder_vals) or '-'}); "
                  f"outer folds using the fixed step {e['inner_fixed_total']} / {sum(r.get('k_out', 0) for r in rs)}; "
                  f"median base clipping share @60 {np.median([r['sat_base_60'] for r in rs]) if rs else float('nan'):.3f}, "
                  f"median max inner-face clipping share @60 {np.median([r['sat_inner_60'] for r in rs]) if rs else float('nan'):.3f}")
        res["sizes"][str(n_sub)] = e
        if not e["estimable"]:
            print("   -> not estimable (failures + degenerate >= 1/3): failure and degeneracy shares only, no slopes.")
            continue
        for lv, src in (("unrepaired", est), ("r0same", full), ("affine", full), ("spline", full)):
            base_lv = "unrepaired" if lv == "r0same" else lv          # r0same = the unrepaired model on the same repeats where every inner fold succeeded (matched contrast with affine/spline)
            if lv == "r0same" and len(full) == len(est):
                continue
            for h in HORIZONS:
                k = str(int(h))
                sl = _rng([r[f"{base_lv}_slope{k}"] for r in src if f"{base_lv}_slope{k}" in r])
                ic = np.asarray([r[f"{base_lv}_ici{k}"] for r in src if f"{base_lv}_ici{k}" in r], float)
                if sl.size < 3:
                    print(f"   {lv}@{k}: too few evaluable repeats ({sl.size})")
                    continue
                lo, hi = np.percentile(sl, [2.5, 97.5])
                share = float(np.mean((sl > 0.6) & (sl < 1.5)))
                icm = float(np.nanmean(ic)) if np.isfinite(ic).any() else float("nan")
                line = f"   {lv}@{k:<3} slope {_fmt(sl)} | ICI mean {icm:.4f} " \
                       f"(nan {int(np.isnan(ic).sum())}) | slope in band {share:.0%}"
                if sl.size >= MIN_N_VERDICT:
                    inside = bool(lo > 0.6 and hi < 1.5)
                    line += f" | range within (0.6, 1.5): {'YES' if inside else 'no'}"
                    e[f"{lv}_slope{k}_range_inside_band"] = inside
                ic_ok = int(np.isfinite(ic).sum())
                if sl.size >= MIN_N_VERDICT and ic_ok >= MIN_N_VERDICT:
                    line += f" | mean ICI <= 0.05: {'YES' if icm <= 0.05 else 'no'}"
                e[f"{lv}_ici{k}_mean"] = icm
                e[f"{lv}_ici{k}_nan_share"] = float(np.isnan(ic).mean()) if len(ic) else None
                if n_sub == max_n:
                    src_b = {r["b"] for r in src if f"{base_lv}_slope{k}" in r}
                    qb = {}
                    for kk, v in boot.items():
                        if kk.startswith(f"{base_lv}_slope{k}|b") and int(kk.split("|b")[1]) in src_b:
                            z = np.asarray(v, float)
                            if np.isfinite(z).sum() >= 100:
                                qb[int(kk.split("|b")[1])] = np.percentile(z[np.isfinite(z)], [2.5, 97.5])
                    if qb:
                        b0 = min(qb)
                        lom = float(np.median([qb[b][0] for b in qb]))
                        him = float(np.median([qb[b][1] for b in qb]))
                        line += (f" | patient bootstrap: b={b0} interval {qb[b0][0]:.3f}-{qb[b0][1]:.3f}, "
                                 f"median bounds {lom:.3f}-{him:.3f} ({len(qb)} repeats)")
                        e[f"{lv}_slope{k}_boot"] = {"median_bounds": [lom, him], "repeats": len(qb),
                                                    "lowest_b": b0, "lowest_b_ci": [float(qb[b0][0]), float(qb[b0][1])]}
                print(line)
                e[f"{lv}_slope{k}"] = {"median": float(np.median(sl)), "range": [float(lo), float(hi)], "n": int(sl.size),
                                       "in_band_share": share}
    return res


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def read_jsonl(path):
    rows = []
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception:  # noqa: BLE001
                continue
    return rows


def savez_atomic(path, **arrays):
    """Write to a temp file, then replace - avoids a half-written npz after an interruption."""
    tmp = Path(str(path) + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def ensure_trailing_newline(path):
    """An interrupted run may leave a half-written line; append a newline first, otherwise the new line glues onto the half line."""
    p = Path(path)
    if p.exists() and p.stat().st_size > 0:
        with open(p, "rb+") as fh:
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n":
                fh.write(b"\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="reference", choices=("reference", "fixed_penalty"))
    ap.add_argument("--kout", type=int, default=10)
    ap.add_argument("--sizes", default="1129,800,500,300,200,150")
    ap.add_argument("--B", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=28)
    ap.add_argument("--boot", type=int, default=400)
    ap.add_argument("--out", default=None)
    ap.add_argument("--analyze-only", action="store_true", help="no tasks; re-aggregate existing outputs only (for re-issuing summaries after parallel runs)")
    a = ap.parse_args()
    cfg = f"{a.base}_k{a.kout}"
    out_path = Path(a.out) if a.out else Path(__file__).resolve().parents[1] / "results" / f"events_calibration_{cfg}.jsonl"
    boot_path = out_path.with_name(out_path.stem + "_boot.npz")
    pred_path = out_path.with_name(out_path.stem + "_predictions.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw = load_orn()
    cols = orn_columns(raw)
    rec = reconstruct_competing_risk(raw, cols)
    X, y, delta, t, names = build_features(raw)
    X = np.asarray(X, float)
    t_star = rec["cr_time"].to_numpy(float)
    cr_type = rec["cr_type"].map({"censor": 0, "ORN": 1, "death": 2}).to_numpy(int)
    N = len(delta)
    assert X.shape == (1129, 63) and int(delta.sum()) == 198, (X.shape, int(delta.sum()))

    sizes = [int(s) for s in a.sizes.split(",")]
    old = [r for r in read_jsonl(out_path) if r.get("cfg") == cfg]
    boot = dict(np.load(boot_path)) if boot_path.exists() else {}
    _last = {}
    for r in old:                                                    # when one (n_sub, b) has several rows, keep the last (same as the summary)
        _last[(r["n_sub"], r["b"])] = r
    done = {k for k, r in _last.items() if "error" not in r}         # only error-free rows count as done; errored rows are retried
    tasks = [(n, b) for n in sizes for b in range(a.B) if (n, b) not in done]
    print(f"cfg={cfg} sizes={sizes} B={a.B} jobs={a.jobs} boot={a.boot}; done={len(done)}, "
          f"to run={0 if a.analyze_only else len(tasks)}{' (analyze-only)' if a.analyze_only else ''}", flush=True)
    ensure_trailing_newline(out_path)
    preds = dict(np.load(pred_path)) if pred_path.exists() else {}
    t0 = time.time()
    n_new, last_save = 0, time.time()
    if a.analyze_only:
        tasks = []
    with open(out_path, "a") as fh:
        for (row, bt, pd_) in Parallel(n_jobs=a.jobs, return_as="generator_unordered")(
                delayed(one)(n, b, a.base, a.kout, X, y, delta, t, t_star, cr_type,
                             a.boot if n >= N else 0) for n, b in tasks):
            fh.write(json.dumps(_clean(row)) + "\n")
            fh.flush()
            if bt:
                boot.update(bt)
                savez_atomic(boot_path, **boot)
            if pd_:
                n_sub = row["n_sub"]
                for k2, v in pd_.items():
                    key = f"{k2}|n{n_sub}"
                    if key not in preds or preds[key].shape != (a.B, len(v)):
                        new = np.full((a.B, len(v)), np.nan)
                        if key in preds:
                            m0 = min(len(preds[key]), a.B)
                            new[:m0] = preds[key][:m0]
                        preds[key] = new
                    preds[key][row["b"]] = v
                n_new += 1
                if n_new % 5 == 0 or time.time() - last_save > 120:
                    savez_atomic(pred_path, **preds)
                    last_save = time.time()
    if preds:
        savez_atomic(pred_path, **preds)
    print(f"run finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    rows = [r for r in read_jsonl(out_path) if r.get("cfg") == cfg]
    summ = summarize(rows, boot, a.boot)
    meta = {"timestamp": datetime.now().isoformat(timespec="seconds"), "cfg": cfg,
            "B": a.B, "boot": a.boot,
            "subsample_seeds": f"{SEED0}+b", "boot_seeds": f"{BOOT_SEED0}+b", "degenerate_rule": f"clamped share >= {SAT_FRAC}",
            "not_estimable_rule": f"failed+degenerate share >= {NOT_ESTIMABLE_FRAC:.2f}"}
    spath = out_path.with_name(out_path.stem + "_summary.json")
    spath.write_text(json.dumps(_clean({"meta": meta, "summary": summ}), ensure_ascii=False, indent=1))
    print(f"-> {out_path}", flush=True)


if __name__ == "__main__":
    main()

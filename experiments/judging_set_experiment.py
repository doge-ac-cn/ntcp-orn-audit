#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
judging_set_experiment.py - the "number of judging events" experiment: one set of base models and recalibration maps from "70% training / 30% hold-out" splits, judged in three ways.

  (1) per-split hold-out judging (the repair-experiment design): each split is judged on its own ~338-patient hold-out part (~42-55 ORN events within 60 months),
      one calibration slope per split; the distribution and 2.5-97.5% range over 300 splits are reported;
  (2) pooled-over-splits judging (ensemble convention): each patient has a "never saw this patient" prediction in each of ~90 splits where it was held out; averaging per patient and judging on all 1,129 patients gives one slope.
      **The per-patient average is a linear average of ~90 single-model predictions - an ensemble (bagging), not the prediction of any fitted model**; the judged object changes between (1) and (2),
      so (2) is not used to decide whether a repaired model passes; it is reported only as the performance of pooled (ensemble) predictions; intervals use the patient-level bootstrap (predictions fixed, no refitting)
      (this interval excludes the variability from correlations among predictions that share training data; it is narrow - state this when reporting);
  (2b) single-draw pooled judging (single-model convention): each patient independently picks one of its held-out predictions at random (patients may pick from the same split;
      exactly one prediction per patient, always from a model that never saw that patient), and the slope is computed once on all 1,129 patients - the same kind of object as in (1), a single fitted model's out-of-fold predictions,
      differing only in the number of judging events (~168 vs ~50); R_draw draws, reporting the slope distribution and median; the reference draw additionally gets a patient-level bootstrap interval and point estimate
      (single_draw_ref_slope; do not confuse it with the ensemble slope).
  (3) the same pooled single-model predictions judged on random 30% subsets of the same size as the hold-out parts (event-stratified 70/30 splits), reporting the slope distribution -
      this shows whether the criterion "the 2.5-97.5% range of the slope falls inside (0.6, 1.5)" is attainable at ~50 events for a model whose pooled slope is near 1.
      (3) is run on the (2b) reference-draw predictions: the only difference from (2b) is the number of judging events (~50 vs ~168); the predictions are identical;
      the only difference from (1) is also the number of judging events. Running (3) on the ensemble predictions is a sensitivity only (key ensemble_subsets).


Base rules (--base):
  fixed_penalty = the repair-experiment's own base rule (calls repair_splits.refit_train_predict_holdout directly), b = 0..299, draw-by-draw identical to the released repair-splits run;
  reference    = the reference-pipeline rule: the base is fitted on the whole training part (CoxLasso, inner-CV alpha); the inner OOF face = 5-fold run_reference_model within the training part.
Repair levels: unrepaired; affine recalibration; spline recalibration (same functions, fitted on the training part's OOF face, applied to the hold-out part only).
Averaging scale when pooling: main convention = linear average of survival probabilities; logit-scale averaging as a sensitivity.
Reporting: the 2.5-97.5% range across splits / subsets is called a range, never a confidence interval; with fewer than 20 valid splits or subsets no in-band verdict is issued
  (the result field records null).
Output: per-split per-patient hold-out predictions (npz) + summary (JSON) + printed digest, written to results/ by default; nothing else is written,
      and no bytecode cache is produced (sys.dont_write_bytecode).
Usage: python3 judging_set_experiment.py [--bases fixed_penalty,reference] [--B 300] [--jobs 26] [--boot 2000] [--subsets 2000] [--outdir DIR]
"""
import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")   # loky workers do not inherit sys.dont_write_bytecode; only the env var works
sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ANALYSIS_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from src.endpoints import reconstruct_competing_risk  # noqa: E402
from src.features import build_features  # noqa: E402
from src.io import orn_columns, load_orn  # noqa: E402
from src.metrics import calibration_slope_citl, ici  # noqa: E402
from src.repair import affine_recalibration, spline_recalibration  # noqa: E402
from src.validation import split_7030  # noqa: E402
from events_calibration import HORIZONS  # noqa: E402

SPLIT_SEED0 = 90000          # same as repair_splits.one_b: split_7030(delta, 90000 + b)
SUBSET_SEED0 = 200000        # seeds for the (3) random subsets; disjoint from the split seeds
BOOT_SEED = 300000
SINGLE_DRAW_SEED0 = 310000   # (2b) sampling seed for each patient's random pick of one held-out prediction
R_SINGLE_DRAW = 200          # number of draws in (2b) (slope distribution reported); d=0 is the reference draw (patient-level bootstrap and (3))
LEVELS = ("unrepaired", "affine", "spline")
WILSON_Z = 1.959963984540054
MIN_N_VERDICT = 20              # no in-band verdict when there are fewer than 20 valid repeats / subsets


def wilson(k, n):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + WILSON_Z ** 2 / n
    centre = (p + WILSON_Z ** 2 / (2 * n)) / den
    half = WILSON_Z * np.sqrt(p * (1 - p) / n + WILSON_Z ** 2 / (4 * n ** 2)) / den
    return (float(centre - half), float(centre + half))


def load_e4():
    import importlib.util
    # repair_splits is loaded by file path under a fixed module name, so the dependency stays
    # explicit and importable from worker processes.
    spec = importlib.util.spec_from_file_location("repair_splits", ROOT / "experiments" / "repair_splits.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.refit_train_predict_holdout


def fit_cv_holdout(X, y, delta, t, tr, te, seed):
    """Reference-pipeline rule for the hold-out design: the base is fitted on the whole training part; the inner OOF face = 5-fold out-of-fold predictions within the training part. The hold-out part never enters a fit."""
    from src.models import CoxLasso
    from src.preprocess import preprocess_fold
    from src.pipeline import run_reference_model
    mask = np.zeros(len(delta), bool)
    mask[tr] = True
    _, Xp = preprocess_fold(X, mask)
    mdl = CoxLasso(seed=seed).fit(Xp[tr], y[tr])
    S_te = {h: mdl.predict_surv(Xp[te], h) for h in HORIZONS}
    inner = run_reference_model(X[tr], y[tr], delta[tr], t[tr], horizons=HORIZONS, k=5, seed=seed, n_jobs=1)
    return S_te, {h: inner["S"][h] for h in HORIZONS}


def one_split(b, base_kind, X, y, delta, t, t_star, cr_type, refit_e4):
    t0 = time.time()
    out = {"b": b}
    try:
        tr, te = split_7030(delta, SPLIT_SEED0 + b)
        if base_kind == "fixed_penalty":
            S_te, S_oof, _ = refit_e4(X, y, delta, tr, te, b)
        else:
            S_te, S_oof = fit_cv_holdout(X, y, delta, t, tr, te, b)
        out["te"] = te
        for h in HORIZONS:
            key = str(int(h))
            for lv, fn in (("unrepaired", None), ("affine", affine_recalibration), ("spline", spline_recalibration)):
                s_te = S_te[h] if fn is None else fn(S_oof[h], S_te[h], t_star[tr], cr_type[tr], h)
                out[f"{lv}_{key}"] = np.clip(np.asarray(s_te, float), 0.0, 1.0)
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {str(e)[:160]}"
    return out


def _slope(t_star, cr_type, s, h):
    return calibration_slope_citl(t_star, cr_type, s, h)


def analyse(pred, held, t_star, cr_type, delta, n_boot, n_sub):
    """pred[lv][h]: (B, n) hold-out predictions, NaN where not held out; held: (B, n) boolean. Returns the summary dict."""
    B, n = held.shape
    valid_splits = held.any(axis=1)                     # errored splits have no hold-out predictions and are excluded
    n_valid_splits = int(valid_splits.sum())
    ev60_all = (cr_type == 1) & (t_star <= 60.0)
    vb = [b for b in range(B) if valid_splits[b]]
    res = {"B": int(B), "n": int(n), "n_valid_splits": n_valid_splits, "n_errored_splits": int(B - n_valid_splits),
           "holdout_events60_per_split": [int(x) for x in np.percentile(
               [(held[b] & ev60_all).sum() for b in vb], [0, 50, 100])] if vb else [],
           "holdout_size": [int(x) for x in np.percentile([int(held[b].sum()) for b in vb], [0, 50, 100])] if vb else []}
    if n_valid_splits == 0:
        res["error"] = "no valid split"
        return res, {lv: {h: np.full(n, np.nan) for h in HORIZONS} for lv in LEVELS}, {}
    cnt = held.sum(axis=0)
    res["never_held_out_patients"] = int((cnt == 0).sum())
    res["holdout_count_per_patient"] = [float(x) for x in np.percentile(cnt, [0, 50, 100])]
    rng = np.random.RandomState(BOOT_SEED)

    def pooled_metrics(P, ts, ct):
        d = {}
        for h in HORIZONS:
            k = str(int(h))
            for lv in LEVELS:
                sl, citl = _slope(ts, ct, P[lv][h], h)
                d[f"{lv}_slope{k}"] = sl
                d[f"{lv}_citl{k}"] = citl
                d[f"{lv}_ici{k}"] = ici(ts, ct, P[lv][h], h)
        return d

    # (1) per-split hold-out judging
    per_split = {}
    for h in HORIZONS:
        k = str(int(h))
        for lv in LEVELS:
            sl = np.full(B, np.nan)
            ic = np.full(B, np.nan)
            for b in range(B):
                m = held[b]
                if not m.any():
                    continue
                s, _ = _slope(t_star[m], cr_type[m], pred[lv][h][b][m], h)
                sl[b] = s
                ic[b] = ici(t_star[m], cr_type[m], pred[lv][h][b][m], h)
            ok = np.isfinite(sl)
            if ok.sum() < 3:
                per_split[f"{lv}_slope{k}"] = {"n_valid": int(ok.sum())}
                continue
            lo, hi = np.percentile(sl[ok], [2.5, 97.5])
            per_split[f"{lv}_slope{k}"] = {
                "n_valid": int(ok.sum()), "mean": float(sl[ok].mean()), "median": float(np.median(sl[ok])),
                "range_2.5_97.5": [float(lo), float(hi)], "min": float(sl[ok].min()), "max": float(sl[ok].max()),
                "in_band_share": float(np.mean((sl[ok] > 0.6) & (sl[ok] < 1.5))),
                "range_inside_band": (bool(lo > 0.6 and hi < 1.5) if int(ok.sum()) >= MIN_N_VERDICT else None),
                "ici_mean": float(np.nanmean(ic))}
    res["per_split_holdout"] = per_split

    # (2) pooled judging (ensemble convention): per-patient average (linear scale); logit scale as a sensitivity. **The averaged predictions are an ensemble, not a single model**
    with np.errstate(all="ignore"):
        P_lin = {lv: {h: np.full(n, np.nan) for h in HORIZONS} for lv in LEVELS}
        P_logit = {lv: {h: np.full(n, np.nan) for h in HORIZONS} for lv in LEVELS}
        for lv in LEVELS:
            for h in HORIZONS:
                v = np.where(held, pred[lv][h], np.nan)
                P_lin[lv][h] = np.nanmean(v, axis=0)
                z = np.where(held, np.log(np.clip(1.0 - pred[lv][h], 1e-4, 1 - 1e-4)
                                          / np.clip(pred[lv][h], 1e-4, 1 - 1e-4)), np.nan)
                zm = np.nanmean(z, axis=0)
                P_logit[lv][h] = 1.0 / (1.0 + np.exp(zm))
    # patients never held out have no pooled prediction (expected 0 patients at B=300); pooled judging runs on the patients that have predictions
    valid = np.isfinite(P_lin["unrepaired"][HORIZONS[0]])
    ts_v, ct_v, delta_v = t_star[valid], cr_type[valid], delta[valid]
    Pv = {lv: {h: P_lin[lv][h][valid] for h in HORIZONS} for lv in LEVELS}
    res["pooled_n_valid"] = int(valid.sum())
    res["ensemble_pooled"] = pooled_metrics(Pv, ts_v, ct_v)
    res["ensemble_pooled_logit"] = {k: v for k, v in pooled_metrics(
        {lv: {h: P_logit[lv][h][valid] for h in HORIZONS} for lv in LEVELS}, ts_v, ct_v).items()}

    # (2b) single-draw pooled judging (single-model convention): each patient randomly picks one held-out prediction; R_SINGLE_DRAW draws
    #     exactly one prediction per patient, from one of the splits that held it out; the same kind of object as in (1), differing only in judging-event count.
    # which splits held out each patient with a prediction (lists), for the single draws
    held_cols = [np.where(held[:, i])[0] for i in range(n)]     # splits that held out patient i
    single = {lv: {h: np.full(R_SINGLE_DRAW, np.nan) for h in HORIZONS} for lv in LEVELS}
    P_ref = None
    for d in range(R_SINGLE_DRAW):
        rng_d = np.random.RandomState(SINGLE_DRAW_SEED0 + d)
        Pd = {lv: {h: np.full(n, np.nan) for h in HORIZONS} for lv in LEVELS}
        for i in range(n):
            cand = held_cols[i]
            if len(cand) == 0:
                continue
            b = cand[int(rng_d.randint(0, len(cand)))]                      # one of the splits that held this patient out
            for lv in LEVELS:
                for h in HORIZONS:
                    Pd[lv][h][i] = pred[lv][h][b, i]
        v_ok = np.isfinite(Pd["unrepaired"][HORIZONS[0]])
        for lv in LEVELS:
            for h in HORIZONS:
                sl, _c = _slope(t_star[v_ok], cr_type[v_ok], Pd[lv][h][v_ok], h)
                single[lv][h][d] = sl
        if d == 0:
            P_ref = {lv: {h: Pd[lv][h][v_ok] for h in HORIZONS} for lv in LEVELS}
            ref_ok = v_ok
    res["single_draw"] = {}
    ts_r, ct_r = t_star[ref_ok], cr_type[ref_ok]
    for lv in LEVELS:
        for h in HORIZONS:
            k = str(int(h))
            v = single[lv][h]
            v = v[np.isfinite(v)]
            if len(v) < 3:
                res["single_draw"][f"{lv}_slope{k}"] = {"n": int(len(v))}
                continue
            lo, hi = np.percentile(v, [2.5, 97.5])
            res["single_draw"][f"{lv}_slope{k}"] = {
                "n_draws": int(len(v)), "median": float(np.median(v)), "mean": float(np.mean(v)),
                "range_2.5_97.5": [float(lo), float(hi)], "min": float(v.min()), "max": float(v.max()),
                "in_band_share": float(np.mean((v > 0.6) & (v < 1.5))),
                "range_inside_band": (bool(lo > 0.6 and hi < 1.5) if int(len(v)) >= MIN_N_VERDICT else None)}
    # patient-level bootstrap interval of the reference draw (d=0) (predictions fixed, re-scored only)
    boot = {}
    rng_b = np.random.RandomState(BOOT_SEED)
    for h in HORIZONS:
        k = str(int(h))
        for lv in LEVELS:
            Pr = P_ref[lv][h]
            bs, bi = [], []
            for _ in range(max(int(n_boot), 0)):
                idx = rng_b.randint(0, len(ts_r), len(ts_r))
                try:
                    sl, _c = _slope(ts_r[idx], ct_r[idx], Pr[idx], h)
                except Exception:  # noqa: BLE001
                    sl = np.nan
                bs.append(sl)
                try:
                    bi.append(ici(ts_r[idx], ct_r[idx], Pr[idx], h))
                except Exception:  # noqa: BLE001
                    bi.append(np.nan)
            bs = np.asarray(bs, float)
            bi = np.asarray(bi, float)
            nb_ok = int(np.isfinite(bs).sum())
            # pass/fail gate: >= 20 valid bootstrap resamples and >= 20 valid splits; the judged object is "the single-model out-of-fold predictions of this draw"
            if nb_ok >= MIN_N_VERDICT and n_valid_splits >= MIN_N_VERDICT:
                lo, hi = np.percentile(bs[np.isfinite(bs)], [2.5, 97.5])
                boot[f"{lv}_slope{k}"] = {"ci95": [float(lo), float(hi)], "width": float(hi - lo), "n_boot_ok": nb_ok,
                                          "n_valid_splits": n_valid_splits, "inside_band": bool(lo > 0.6 and hi < 1.5),
                                          "judged_object": "single-draw pooled (one held-out prediction per patient)",
                                          "ici_median": float(np.nanmedian(bi))}
            else:
                boot[f"{lv}_slope{k}"] = {"ci95": None, "width": None, "n_boot_ok": nb_ok, "n_valid_splits": n_valid_splits,
                                          "inside_band": None, "ici_median": None,
                                          "judged_object": "single-draw pooled (one held-out prediction per patient)"}
    res["single_draw_bootstrap"] = boot
    res["single_draw_ref_n_valid"] = int(ref_ok.sum())
    # the reference draw's (d=0) own slope point estimate (same predictions as the bootstrap interval; not the ensemble slope)
    res["single_draw_ref_slope"] = {}
    for lv in LEVELS:
        for h in HORIZONS:
            k = str(int(h))
            try:
                sl_ref, _c = _slope(t_star[ref_ok], cr_type[ref_ok], P_ref[lv][h], h)
                res["single_draw_ref_slope"][f"{lv}_slope{k}"] = float(sl_ref)
            except Exception:  # noqa: BLE001
                pass
    # ensemble-convention bootstrap (descriptive only; no pass/fail)
    eboot = {}
    for h in HORIZONS:
        k = str(int(h))
        for lv in LEVELS:
            bs, bi = [], []
            for _ in range(max(int(n_boot), 0)):
                idx = rng_b.randint(0, len(ts_v), len(ts_v))
                try:
                    sl, _c = _slope(ts_v[idx], ct_v[idx], Pv[lv][h][idx], h)
                except Exception:  # noqa: BLE001
                    sl = np.nan
                bs.append(sl)
                try:
                    bi.append(ici(ts_v[idx], ct_v[idx], Pv[lv][h][idx], h))
                except Exception:  # noqa: BLE001
                    bi.append(np.nan)
            bs = np.asarray(bs, float)
            bi = np.asarray(bi, float)
            nb_ok = int(np.isfinite(bs).sum())
            if nb_ok >= MIN_N_VERDICT and n_valid_splits >= MIN_N_VERDICT:
                lo, hi = np.percentile(bs[np.isfinite(bs)], [2.5, 97.5])
                eboot[f"{lv}_slope{k}"] = {"ci95": [float(lo), float(hi)], "width": float(hi - lo), "n_boot_ok": nb_ok,
                                           "inside_band": bool(lo > 0.6 and hi < 1.5), "ici_median": float(np.nanmedian(bi)),
                                           "judged_object": "ensemble (per-patient mean over repeats) -- descriptive only"}
            else:
                eboot[f"{lv}_slope{k}"] = {"ci95": None, "width": None, "n_boot_ok": nb_ok, "inside_band": None,
                                           "ici_median": None, "n_valid_splits": n_valid_splits,
                                           "judged_object": "ensemble (per-patient mean over repeats) -- descriptive only"}
    res["ensemble_pooled_bootstrap"] = eboot

    # (3) the same (reference-draw) single-model pooled predictions judged on each 30% subset; subset judging of the ensemble predictions as a sensitivity
    subsets = {}
    ens_subsets = {}
    ev60 = (cr_type == 1) & (t_star <= 60.0)
    srcs = {"single": (P_ref, ref_ok), "ensemble": (Pv, valid)}
    for which, (Psrc, ok_v) in srcs.items():
        out = subsets if which == "single" else ens_subsets
        pos_v = np.where(ok_v)[0]                       # positions of valid patients in the full cohort
        lookup = np.full(len(ok_v), -1, int)
        lookup[pos_v] = np.arange(len(pos_v))           # full-cohort index -> position in the prediction arrays
        for h in HORIZONS:
            k = str(int(h))
            for lv in LEVELS:
                sl, ev = [], []
                for m in range(n_sub):
                    _, te = split_7030(delta, SUBSET_SEED0 + m)
                    te = te[ok_v[te]]
                    tp = lookup[te]
                    s_, _c = _slope(t_star[te], cr_type[te], Psrc[lv][h][tp], h)
                    sl.append(s_)
                    ev.append(int(ev60[te].sum()))
                sl = np.asarray(sl, float)
                ok = np.isfinite(sl)
                if ok.sum() < 3:
                    out[f"{lv}_slope{k}"] = {"n_subsets": int(ok.sum())}
                    continue
                lo, hi = np.percentile(sl[ok], [2.5, 97.5])
                out[f"{lv}_slope{k}"] = {
                    "n_subsets": int(ok.sum()), "median": float(np.median(sl[ok])),
                    "range_2.5_97.5": [float(lo), float(hi)], "in_band_share": float(np.mean((sl[ok] > 0.6) & (sl[ok] < 1.5))),
                    "range_inside_band": (bool(lo > 0.6 and hi < 1.5)
                                          if (int(ok.sum()) >= MIN_N_VERDICT and n_valid_splits >= MIN_N_VERDICT) else None),
                    "events60_in_subset": [int(x) for x in np.percentile(ev, [0, 50, 100])]}
    res["subset_judging_of_pooled"] = subsets
    res["ensemble_subsets_sensitivity"] = ens_subsets

    # ensemble diagnostics (descriptive): within/between-patient SD of single-model predictions; ensemble slope minus the mean/median per-split slope; median of single-draw pooled
    ens = {}
    with np.errstate(all="ignore"):
        for h in HORIZONS:
            k = str(int(h))
            for lv in LEVELS:
                single_all = np.where(held, pred[lv][h], np.nan)
                within = np.nanstd(single_all, axis=0)[valid]
                across_single = float(np.mean([np.nanstd(single_all[b][valid]) for b in vb]))
                ens[f"{lv}_{k}"] = {
                    "single_within_patient_sd_median": float(np.median(within)) if np.isfinite(within).any() else None,
                    "single_across_patient_sd_mean": across_single,
                    "pooled_across_patient_sd": float(np.std(Pv[lv][h]))}
    for h in HORIZONS:
        k = str(int(h))
        for lv in LEVELS:
            am = per_split.get(f"{lv}_slope{k}", {}).get("mean")
            amed = per_split.get(f"{lv}_slope{k}", {}).get("median")
            b = res["ensemble_pooled"].get(f"{lv}_slope{k}")
            sd_med = res.get("single_draw", {}).get(f"{lv}_slope{k}", {}).get("median")
            if am is not None and b is not None:
                ens[f"{lv}_{k}"]["ensemble_slope_minus_mean_single_slope"] = float(b - am)
            if amed is not None and b is not None:
                ens[f"{lv}_{k}"]["ensemble_slope_minus_median_single_slope"] = float(b - amed)
            if sd_med is not None:
                ens[f"{lv}_{k}"]["single_draw_pooled_median"] = float(sd_med)
    res["ensemble_diagnostic"] = ens
    extras = {f"single_draw_{lv}_{str(int(h))}": P_ref[lv][h] for lv in LEVELS for h in HORIZONS}
    for lv in LEVELS:
        for h in HORIZONS:
            extras[f"single_draw_valid_{str(int(h))}"] = ref_ok.astype(float)
    return res, P_lin, extras


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def print_summary(base, res):
    print(f"\n===== base={base}: B={res['B']} splits ({res.get('n_valid_splits', '?')} valid); holdout size {res['holdout_size']}, "
          f"ORN events within 60 mo per holdout {res['holdout_events60_per_split']} (min/median/max); "
          f"never-held-out patients {res['never_held_out_patients']} =====")
    def _flag(v):
        return "n/a (<20)" if v is None else ("YES" if v else "no")

    print("(1) per-split holdout judging  [existing repair-experiment design]  (range = 2.5-97.5% across splits; not a CI)")
    for key, d in res["per_split_holdout"].items():
        if "range_2.5_97.5" not in d:
            print(f"   {key:<11} valid splits {d['n_valid']}: too few")
            continue
        lo, hi = d["range_2.5_97.5"]
        print(f"   {key:<11} mean {d['mean']:.3f} median {d['median']:.3f} range {lo:.3f}-{hi:.3f} "
              f"(min {d['min']:.2f} max {d['max']:.2f}; n={d['n_valid']}) | in-band share {d['in_band_share']:.0%} "
              f"| range inside (0.6,1.5): {_flag(d['range_inside_band'])}")
    print("(2b) SINGLE-DRAW pooled judging -- one held-out prediction per patient (single fitted models), full cohort; "
          "this is the pass/fail arm for the repaired model. Patient-level bootstrap CI of the reference draw "
          "(predictions fixed; does not account for dependence between predictions induced by shared training data)")
    for key, d in res["single_draw_bootstrap"].items():
        lv, h = key.split("_slope")
        sd = res["single_draw"].get(key, {})
        lg = res["ensemble_pooled_logit"].get(f"{lv}_slope{h}")
        med = sd.get("median")
        rng = sd.get("range_2.5_97.5")
        base = (f"   {key:<11} median-of-draws {med:.3f}" if med is not None else f"   {key:<11} (no draws)")
        if rng:
            base += f" range {rng[0]:.3f}-{rng[1]:.3f} over {sd['n_draws']} draws (in-band {sd['in_band_share']:.0%})"
        if lg is not None:
            base += f" | ensemble mean {res['ensemble_pooled'][key]:.3f} (logit-mean {lg:.3f})"
        if d["ci95"] is None:
            print(base + f" | bootstrap CI not issued (valid resamples {d['n_boot_ok']}, valid splits {d['n_valid_splits']}; "
                          f"both must be >= {MIN_N_VERDICT})")
            continue
        lo, hi = d["ci95"]
        print(base)
        print(f"      ref-draw bootstrap 95% CI {lo:.3f}-{hi:.3f} (width {d['width']:.2f}) "
              f"| ICI {res['ensemble_pooled'].get(f'{lv}_ici{h}', float('nan')):.4f} "
              f"| CI inside (0.6,1.5): {_flag(d['inside_band'])}")
    print("(2)  ENSEMBLE pooled judging (per-patient mean over ~90 repeats) -- an ensemble, NOT a single fitted model; "
          "descriptive only, no pass/fail")
    for key, d in res["ensemble_pooled_bootstrap"].items():
        lv, h = key.split("_slope")
        if d["ci95"] is None:
            print(f"   {key:<11} slope {res['ensemble_pooled'][key]:.3f} | bootstrap not available "
                  f"(valid resamples {d['n_boot_ok']})")
            continue
        lo, hi = d["ci95"]
        print(f"   {key:<11} slope {res['ensemble_pooled'][key]:.3f} bootstrap 95% CI {lo:.3f}-{hi:.3f} "
              f"width {d['width']:.2f} | ICI {res['ensemble_pooled'][f'{lv}_ici{h}']:.4f} "
              f"| CI inside (0.6,1.5): {_flag(d['inside_band'])} (descriptive)")
    print("(ensemble) pooled prediction = linear mean of single hold-out models; SD of single-model predictions within a patient "
          "(median) vs across patients (single-model mean / pooled):")
    def _f4(v):
        return "-" if v is None else f"{v:.4f}"
    def _fs(v):
        return "-" if v is None else f"{v:+.3f}"
    for key, d in res.get("ensemble_diagnostic", {}).items():
        print(f"   {key:<11} within-patient {_f4(d['single_within_patient_sd_median'])} | across-patient single "
              f"{_f4(d['single_across_patient_sd_mean'])} / pooled {_f4(d['pooled_across_patient_sd'])} | "
              f"ensemble slope - median single slope {_fs(d.get('ensemble_slope_minus_median_single_slope'))} | "
              f"single-draw pooled median {_f4(d.get('single_draw_pooled_median'))}")
    print("(3) the SAME single-draw pooled predictions as (2b), judged on random 30% subsets  "
          "(range = 2.5-97.5% across subsets; not a CI)")
    for key, d in res["subset_judging_of_pooled"].items():
        if "range_2.5_97.5" not in d:
            print(f"   {key:<11} valid subsets {d['n_subsets']}: too few")
            continue
        lo, hi = d["range_2.5_97.5"]
        print(f"   {key:<11} median {d['median']:.3f} range {lo:.3f}-{hi:.3f} | in-band share {d['in_band_share']:.0%} "
              f"| range inside (0.6,1.5): {_flag(d['range_inside_band'])} "
              f"| events60 in subset {d['events60_in_subset']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bases", default="fixed_penalty,reference")
    ap.add_argument("--B", type=int, default=300)
    ap.add_argument("--jobs", type=int, default=26)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--subsets", type=int, default=2000)
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parents[1] / "results"), help="output directory (use a separate directory for trial runs)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    odir = Path(a.outdir)
    odir.mkdir(parents=True, exist_ok=True)
    a.out = a.out or str(odir / "judging_set_results.json")

    raw = load_orn()
    cols = orn_columns(raw)
    rec = reconstruct_competing_risk(raw, cols)
    X, y, delta, t, names = build_features(raw)
    X = np.asarray(X, float)
    t_star = rec["cr_time"].to_numpy(float)
    cr_type = rec["cr_type"].map({"censor": 0, "ORN": 1, "death": 2}).to_numpy(int)
    n = len(delta)
    assert X.shape == (1129, 63) and int(delta.sum()) == 198, (X.shape, int(delta.sum()))

    refit_e4 = load_e4()
    results = {}
    for base in a.bases.split(","):
        base = base.strip()
        if not base:
            continue
        t0 = time.time()
        outs = Parallel(n_jobs=a.jobs, return_as="generator_unordered")(
            delayed(one_split)(b, base, X, y, delta, t, t_star, cr_type, refit_e4) for b in range(a.B))
        held = np.zeros((a.B, n), bool)
        pred = {lv: {h: np.full((a.B, n), np.nan) for h in HORIZONS} for lv in LEVELS}
        errors = []
        for o in outs:
            if "error" in o:
                errors.append({"b": o["b"], "error": o["error"]})
                continue
            b, te = o["b"], o["te"]
            held[b, te] = True
            for h in HORIZONS:
                for lv in LEVELS:
                    pred[lv][h][b, te] = o[f"{lv}_{str(int(h))}"]
        print(f"[{base}] {a.B} splits done in {(time.time() - t0) / 60:.1f} min; errors {len(errors)}", flush=True)
        res, P_lin, extras = analyse(pred, held, t_star, cr_type, delta, a.boot, a.subsets)
        res["errors"] = errors
        results[base] = res
        np.savez_compressed(odir / f"judging_set_predictions_{base}.npz",
                            held=held, t_star=t_star, cr_type=cr_type, delta=delta,
                            **{f"{lv}_{str(int(h))}": pred[lv][h] for lv in LEVELS for h in HORIZONS},
                            **{f"pooled_{lv}_{str(int(h))}": P_lin[lv][h] for lv in LEVELS for h in HORIZONS},
                            **extras)
        print_summary(base, res)
    payload = {"meta": {"timestamp": datetime.now().isoformat(timespec="seconds"),
                        "B": a.B, "boot": a.boot, "subsets": a.subsets, "split_seeds": f"{SPLIT_SEED0}+b",
                        "subset_seeds": f"{SUBSET_SEED0}+m", "boot_seed": BOOT_SEED, "horizons": HORIZONS,
                        "pooling": "linear mean of S over splits in which the patient was held out; logit-mean as sensitivity"},
               "results": _clean(results)}
    Path(a.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    print(f"-> {a.out}", flush=True)


if __name__ == "__main__":
    main()

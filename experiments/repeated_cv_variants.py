#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
repeated_cv_variants.py - repeated 10-fold cross-validation of every model variant on the fixed cohort (no outcome resampling);
this replaces the earlier convention of bootstrap-resampling outcomes before splitting folds, in which copies of the same patient
could land in both the training and the test fold.

Design: repeat r uses fold seed SEED0+r to run a 10-fold stratified cross-fit on the full cohort (1,129 patients); metrics are computed on the pooled out-of-fold predictions; R repeats in total.
Two sources of uncertainty are reported separately:
  (a) fold-assignment range: with the same cohort and only the fold seeds changed, the 2.5-97.5% range of the point estimate over R repeats (not a confidence interval);
  (b) patient-level bootstrap interval: for the first R_BOOT repeats, with that repeat's out-of-fold predictions fixed, patients are resampled with replacement and only re-scored (no refitting),
      n_boot times, taking the 2.5-97.5 percentiles; all survival arms within one repeat share the resample indices, so arm differences are paired.
      (Predictions fixed => no refitting variability, intervals slightly narrow; every out-of-fold prediction comes from a model that never saw that patient.)
Arms:
  survival family: reference (63 covariates, Cox-LASSO with inner-CV alpha);
          selection_leakage (published-style workflow: univariate filter and LASSO support computed on the full cohort before folding, then cross-fitted - contains leakage and also changes the predictor set);
          selection_within_train (the same selection workflow as selection_leakage but with imputation, filtering and support computed inside the training folds only);
          preprocessing_leakage (preprocessing statistics from the full cohort); fixed_penalty (reference covariates, penalty fixed at the 40% quantile of the regularisation path, no inner selection);
          fixed_penalty_subgroup (reference covariates + three-way surgery x HPV x site interactions; penalty likewise fixed at the path 40% quantile - differs from fixed_penalty only in the interactions, from the reference only in the penalty rule);
          stepwise_selection (stepwise selection, discrimination only); composite_pipeline (selection_leakage + preprocessing_leakage combined; without stepwise selection it is numerically close to selection_leakage).
  fixed-window family: fixed_window_complete / fixed_window_censored / endpoint_ge2 / endpoint_ge3 (logistic, C=1.0; same parameters and flow as the pipeline's binary arm).
Paired differences (same fold seeds, same resample indices):
  selection_leakage-reference (whole-workflow replacement: leakage + changed predictor set), selection_leakage-selection_within_train (the leakage itself under one workflow), selection_within_train-reference (the same selection done within folds),
  preprocessing_leakage-reference (negative control), composite_pipeline-reference, fixed_penalty-reference (penalty rule: fixed quantile vs inner selection), fixed_penalty_subgroup-fixed_penalty (the interactions themselves).
Output (written to results/ by default; no bytecode cache):
  repeated_cv_variants.jsonl (per arm x r metrics), repeated_cv_predictions.npz (per arm x r out-of-fold predictions),
  repeated_cv_bootstrap.npz (bootstrap metrics of the first R_BOOT repeats), repeated_cv_summary.json (summary).
Usage: python3 repeated_cv_variants.py [--R 100] [--R_BOOT 10] [--boot 1000] [--jobs 28] [--arms a,b] [--analyze-only] [--outdir DIR]
"""
import argparse
import importlib.util
import json
import logging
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
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
logging.getLogger("lifelines").setLevel(logging.ERROR)   # univariate filtering on dummy columns with a single event spams warnings
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ANALYSIS_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(ROOT))
from src.endpoints import fixed_window_binary, reconstruct_competing_risk  # noqa: E402
from src.features import build_features  # noqa: E402
from src.io import orn_columns, load_orn  # noqa: E402
from src.metrics import calibration_slope_citl, ici, survival_dca, uno_c  # noqa: E402
from src.validation import stratified_folds  # noqa: E402

CFG = "repeated_cv"
SEED0 = 70000
BOOT_SEED0 = 400000
HORIZONS = (24.0, 60.0)
NB49 = tuple(round(0.02 + i * 0.01, 2) for i in range(49))
SURV = ("reference", "fixed_penalty", "selection_within_train", "selection_leakage", "preprocessing_leakage", "fixed_penalty_subgroup", "stepwise_selection", "composite_pipeline")
BINARY = ("fixed_window_complete", "fixed_window_censored", "endpoint_ge2", "endpoint_ge3")
PAIRS = (("selection_leakage", "reference"), ("selection_leakage", "selection_within_train"), ("selection_within_train", "reference"), ("preprocessing_leakage", "reference"), ("composite_pipeline", "reference"),
         ("fixed_penalty", "reference"), ("fixed_penalty_subgroup", "fixed_penalty"))
BOOT_KEYS_SURV = ("unoc24", "unoc60", "slope24", "citl24", "ici24", "slope60", "citl60", "ici60")
BOOT_KEYS_BIN = ("auc_24", "slope_24", "citl_24", "ici_24", "auc_60", "slope_60", "citl_60", "ici_60")
ROW_META = {"cfg", "arm", "r", "error", "n_uni_median", "n_selected_median"}


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# model_arms / binary_arm are loaded by file path under fixed module names, so the
# dependencies stay explicit and importable from worker processes.
e1 = _load("model_arms", "experiments/model_arms.py")
p2 = _load("binary_arm", "experiments/binary_arm.py")
metrics_binary = p2.metrics_binary


def run_sel_honest(X, y_struct, delta, time, names, horizons, k, seed):
    """The same "univariate p<0.05 filter -> LASSO support -> Cox-LASSO" workflow as the selection_leakage arm, but with imputation, filtering and support
    executed inside the training folds only (the leakage arm performs these three steps on the full data before folding)."""
    from src.models import CoxLasso
    from src.preprocess import apply_preprocess, fit_preprocess, preprocess_fold
    from src.selection import lasso_selected, univariate_filter
    n = len(delta)
    folds = stratified_folds(delta, k, seed)
    risk = np.zeros(n)
    S = {h: np.zeros(n) for h in horizons}
    n_sel, n_uni = [], []
    for fi, (tr, te) in enumerate(folds):
        X_imp = apply_preprocess(fit_preprocess(X, tr), X)              # median imputation: training fold only
        keep = univariate_filter(pd.DataFrame(X_imp[tr], columns=names), time[tr], delta[tr], alpha=0.05)
        if len(keep) < 2:
            keep = list(names)
        col = [names.index(c) for c in keep]
        m = CoxLasso(seed=seed).fit(X_imp[tr][:, col], y_struct[tr])    # alpha by inner CV: within the training fold
        nz = lasso_selected(X_imp[tr][:, col], y_struct[tr], m.alpha_)
        if nz.sum() < 2:
            nz = np.ones(len(col), bool)
        col = [c for c, z in zip(col, nz) if z]
        n_uni.append(len(keep))
        n_sel.append(len(col))
        _, Xp = preprocess_fold(X_imp[:, col], tr)                       # standardisation: training fold only
        mdl = CoxLasso(seed=seed * 100 + fi).fit(Xp[tr], y_struct[tr])
        risk[te] = mdl.predict_risk(Xp[te])
        for h in horizons:
            S[h][te] = mdl.predict_surv(Xp[te], h)
    return {"risk": risk, "S": S, "n_uni": n_uni, "n_sel": n_sel}


def window_label(arm, t, delta, grade, h):
    """In-window labels, same construction as the pipeline's binary arm."""
    if arm == "fixed_window_complete":
        yv, mask, _ = fixed_window_binary(t, delta, h, "fixed_window_complete")
        return yv, mask
    if arm == "fixed_window_censored":
        yv, mask, _ = fixed_window_binary(t, delta, h, "fixed_window_censored")
        return yv, mask
    thr = 2 if arm == "endpoint_ge2" else 3
    return ((grade >= thr) & (t <= h)).astype(int), ((grade >= thr) | (t >= h))


def run_binary_arm(arm, X, delta, t, grade, seed, k=10):
    """Same parameters and flow as the pipeline's binary arm; additionally returns pooled out-of-fold probabilities and in-window row ids."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from src.preprocess import preprocess_fold
    res = {}
    for h in HORIZONS:
        yv, mask = window_label(arm, t, delta, grade, h)
        idx = np.where(mask)[0]
        Xs, ys = X[idx], yv[idx]
        if ys.sum() < 5 or (1 - ys).sum() < 5:
            continue
        p = np.full(len(ys), np.nan)
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(Xs, ys):
            _, Xp = preprocess_fold(Xs, tr)
            clf = LogisticRegression(C=1.0, max_iter=2000, random_state=seed).fit(Xp[tr], ys[tr])
            p[te] = clf.predict_proba(Xp[te])[:, 1]
        if not np.isfinite(p).all() or np.ptp(p) < 1e-12:
            raise ValueError("DegeneratePredictions")
        res[str(int(h))] = (metrics_binary(p, ys), idx, p)
    return res


def one(arm, r, X, y, delta, t, names, grade, t_star, cr_type):
    t0 = time.time()
    seed = SEED0 + r
    out = {"cfg": CFG, "arm": arm, "r": r}
    pred = {}
    try:
        if arm == "selection_within_train":
            o = run_sel_honest(X, y, delta, t, names, HORIZONS, 10, seed)
            out.update(e1.score_arm(arm, o["risk"], o["S"], t_star, cr_type, y, delta))
            out["n_uni_median"] = float(np.median(o["n_uni"]))
            out["n_selected_median"] = float(np.median(o["n_sel"]))
        elif arm == "fixed_penalty":
            o = e1.run_arm_subgroup(X, y, delta, t, names, horizons=HORIZONS, k=10, seed=seed, mode="pooled")
            risk, S = o["risk"], o["S"]
            if not np.isfinite(risk).all() or np.ptp(risk) < 1e-12:
                raise ValueError("DegeneratePredictions")
            out.update(e1.score_arm(arm, risk, S, t_star, cr_type, y, delta))
        elif arm in SURV:
            risk, S = e1.run_arm(arm, X, y, delta, t, names, seed=seed, n_jobs=1)
            if not np.isfinite(risk).all() or np.ptp(risk) < 1e-12:
                raise ValueError("DegeneratePredictions")
            out.update(e1.score_arm(arm, risk, S, t_star, cr_type, y, delta))
            o = {"risk": risk, "S": S}
        else:
            o = None
            for h, (m, idx, p) in run_binary_arm(arm, X, delta, t, grade, seed).items():
                for k2, v in m.items():
                    out[f"{k2}_{h}"] = v
                full = np.full(len(delta), np.nan)
                full[idx] = p
                pred[f"p{h}"] = full
        if o is not None:
            pred["risk"] = np.asarray(o["risk"], float)
            for h in HORIZONS:
                if h in o["S"] and np.isfinite(o["S"][h]).all():
                    pred[f"S{str(int(h))}"] = np.asarray(o["S"][h], float)
                    d = survival_dca(o["S"][h], t_star, cr_type, h, thresholds=NB49)
                    out[f"nb49_{int(h)}"] = [float(d[pt]["model"]) for pt in NB49]
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {str(e)[:160]}"
        pred = {}
    return out, pred


def _quiet():
    """loky workers do not inherit the parent's warning filters: reset at the start of every task (stepwise Cox spams convergence warnings)."""
    warnings.filterwarnings("ignore")
    logging.getLogger("lifelines").setLevel(logging.ERROR)


def _task(arm, r, X, y, delta, t, names, grade, t_star, cr_type):
    _quiet()
    row, pred = one(arm, r, X, y, delta, t, names, grade, t_star, cr_type)
    return (arm, r), (row, pred)


def boot_surv(arm, r, P, y, t_star, cr_type, n_boot):
    """Survival arms: with repeat r's out-of-fold predictions fixed, resample patients with replacement n_boot times and re-score only. All survival arms within one repeat share the indices.
    Per-resample fallback: a scoring failure records NaN and a counter (printed warning), without interrupting or passing silently."""
    _quiet()
    t0 = time.time()
    rng = np.random.RandomState(BOOT_SEED0 + r)
    idxs = rng.randint(0, len(y), (n_boot, len(y)))
    has_s = "S24" in P and "S60" in P
    keys = BOOT_KEYS_SURV if has_s else ("unoc24", "unoc60")
    res = {k: np.full(n_boot, np.nan) for k in keys}
    n_err = 0
    for ib in range(n_boot):
        j = idxs[ib]
        try:
            res["unoc24"][ib] = uno_c(y[j], y[j], P["risk"][j], tau=24.0)
            res["unoc60"][ib] = uno_c(y[j], y[j], P["risk"][j], tau=60.0)
        except Exception:  # noqa: BLE001
            n_err += 1
            continue
        if has_s:
            for h in HORIZONS:
                kk = str(int(h))
                try:
                    sl, citl = calibration_slope_citl(t_star[j], cr_type[j], P[f"S{kk}"][j], h)
                    res[f"slope{kk}"][ib], res[f"citl{kk}"][ib] = sl, citl
                except Exception:  # noqa: BLE001
                    n_err += 1
                try:
                    res[f"ici{kk}"][ib] = ici(t_star[j], cr_type[j], P[f"S{kk}"][j], h)
                except Exception:  # noqa: BLE001
                    n_err += 1
    if n_err:
        print(f"   [warn] bootstrap {arm} r={r}: {n_err} scoring failures (NaN)", flush=True)
    return arm, r, res, round(time.time() - t0, 1)


def boot_binary(arm, r, P, delta, t, grade, n_boot):
    """Fixed-window arms: in-window patients resampled with replacement, re-scored only (binary metrics). Within one repeat the indices are drawn per fixed-window arm and horizon in sequence
    (arms have different in-window sizes; indices are not shared across arms; there are no fixed-window paired differences). Per-resample fallback as in boot_surv."""
    _quiet()
    t0 = time.time()
    rng = np.random.RandomState(BOOT_SEED0 + r)
    res = {k: np.full(n_boot, np.nan) for k in BOOT_KEYS_BIN}
    n_err = 0
    for h in HORIZONS:
        hh = str(int(h))
        p_full = P[f"p{hh}"]
        w = np.isfinite(p_full)
        idx2 = np.where(w)[0]
        p = p_full[w]
        yv, _ = window_label(arm, t[idx2], delta[idx2], grade[idx2], h)
        ys = np.asarray(yv, float)
        j = rng.randint(0, len(idx2), (n_boot, len(idx2)))
        for ib in range(n_boot):
            try:
                m = metrics_binary(p[j[ib]], ys[j[ib]])
            except Exception:  # noqa: BLE001
                n_err += 1
                continue
            for k in ("auc", "slope", "citl", "ici"):
                res[f"{k}_{hh}"][ib] = m[k]
    if n_err:
        print(f"   [warn] bootstrap {arm} r={r}: {n_err} scoring failures (NaN)", flush=True)
    return arm, r, res, round(time.time() - t0, 1)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def _boot_q(z):
    """One repeat's bootstrap samples -> 2.5-97.5 percentiles; None if fewer than 100 finite values."""
    z = np.asarray(z, float)
    z = z[np.isfinite(z)]
    return np.percentile(z, [2.5, 97.5]) if len(z) >= 100 else None


def summarize(rows, boot, R, R_BOOT, n_boot, pairs=PAIRS):
    by = {}
    last = {}
    for r in rows:                      # when one (arm, r) has several rows (errored retries), keep the last
        if r.get("cfg") == CFG:
            last[(r["arm"], r["r"])] = r
    for r in last.values():
        if "error" not in r:
            by.setdefault(r["arm"], {})[r["r"]] = r
    out = {"R": R, "R_BOOT": R_BOOT, "n_boot": n_boot, "arms": {}, "paired": {}}
    print("\n[repeated cross-validation on the fixed cohort] point estimate: the lowest-numbered repeat and the median over R; fold-assignment range: 2.5-97.5% of the R point estimates (not a confidence interval); "
          "bootstrap: patient-level resampling intervals with out-of-fold predictions fixed (lowest-numbered repeat with an interval / median bounds over the first R_BOOT repeats)")
    for arm in list(SURV) + list(BINARY):
        rs = by.get(arm, {})
        if not rs:
            continue
        rr = sorted(rs)
        keys = sorted(k for k in next(iter(rs.values())).keys() if k not in ROW_META and not k.startswith("nb49"))
        entry = {"n_repeats": len(rr), "metrics": {}}
        print(f"\n== {arm}: repeats {len(rr)}")
        for k in keys:
            v = np.array([rs[x][k] for x in rr if isinstance(rs[x].get(k), (int, float))], float)
            v = v[np.isfinite(v)]
            if len(v) < 3:
                continue
            lo, hi = np.percentile(v, [2.5, 97.5])
            v0 = rs[rr[0]].get(k)
            d = {"point_lowest_repeat": float(v0) if v0 is not None and np.isfinite(v0) else None,
                 "median": float(np.median(v)), "fold_range": [float(lo), float(hi)], "n": int(len(v))}
            q = [(x, _boot_q(boot[f"{arm}|{k}|r{x}"])) for x in rr
                 if x < R_BOOT and f"{arm}|{k}|r{x}" in boot]
            q = [(x, c) for x, c in q if c is not None]
            if q:
                x0, (lo0, hi0) = q[0]
                d["boot_lowest_repeat"] = [float(lo0), float(hi0)]
                d["boot_lowest_r"] = int(x0)
                d["boot_median_bounds"] = [float(np.median([c[0] for _x, c in q])), float(np.median([c[1] for _x, c in q]))]
                d["boot_repeats"] = len(q)
            entry["metrics"][k] = d
            extra = ""
            if "boot_lowest_repeat" in d:
                extra = (f" | bootstrap (repeat r={d['boot_lowest_r']}) {d['boot_lowest_repeat'][0]:.4f}-{d['boot_lowest_repeat'][1]:.4f} "
                         f"(median bounds over the first {d['boot_repeats']} repeats {d['boot_median_bounds'][0]:.4f}-{d['boot_median_bounds'][1]:.4f})")
            p0 = "-" if d["point_lowest_repeat"] is None else f"{d['point_lowest_repeat']:.4f}"
            print(f"   {k:<10} repeat r={rr[0]}: {p0} | median {d['median']:.4f} | fold-assignment range {lo:.4f}-{hi:.4f} (n={len(v)}){extra}")
        out["arms"][arm] = entry
    print("\n[paired differences: same fold seeds, same resample indices]")
    for a, b in pairs:
        if a not in by or b not in by:
            continue
        common = sorted(set(by[a]) & set(by[b]))
        for k in BOOT_KEYS_SURV if a in SURV else BOOT_KEYS_BIN:
            dv, xs = [], []                                  # repeats missing a value on either side (e.g. null ICI) are excluded
            for x in common:
                va, vb = by[a][x].get(k), by[b][x].get(k)
                if not (isinstance(va, (int, float)) and isinstance(vb, (int, float))):
                    continue
                z = va - vb
                if np.isfinite(z):
                    dv.append(z)
                    xs.append(x)
            if len(dv) < 3:
                continue
            dv = np.asarray(dv)
            lo, hi = np.percentile(dv, [2.5, 97.5])
            entry = {"mean_same_fold": float(dv.mean()), "median_same_fold": float(np.median(dv)),
                     "fold_range_of_difference": [float(lo), float(hi)], "n": len(dv)}
            print(f"   {a}-{b:<8} {k:<8} same-fold mean {dv.mean():+.4f}  range {lo:+.4f}-{hi:+.4f} (n={len(dv)})", end="")
            cis = []
            for x in xs:
                ka, kb = f"{a}|{k}|r{x}", f"{b}|{k}|r{x}"
                if ka in boot and kb in boot and x < R_BOOT:
                    za, zb = np.asarray(boot[ka], float), np.asarray(boot[kb], float)
                    if za.shape != zb.shape:                     # resuming with a different --boot leaves arrays of unequal length
                        m = min(za.shape[0], zb.shape[0])
                        print(f"   [warn] bootstrap {a}/{b} {k} r={x}: lengths {za.shape[0]} vs {zb.shape[0]}, truncated to common length {m}", flush=True)
                        za, zb = za[:m], zb[:m]
                    ok = np.isfinite(za) & np.isfinite(zb)
                    if ok.sum() >= 100:
                        cis.append((x, np.percentile(za[ok] - zb[ok], [2.5, 97.5])))
            if cis:
                x0, c0 = cis[0]
                los = [c[0] for _x, c in cis]
                his = [c[1] for _x, c in cis]
                entry["boot_lowest_repeat"] = [float(c0[0]), float(c0[1])]
                entry["boot_lowest_r"] = int(x0)
                entry["boot_median_bounds"] = [float(np.median(los)), float(np.median(his))]
                print(f" | bootstrap (repeat r={x0}) {c0[0]:+.4f}-{c0[1]:+.4f} (median bounds {np.median(los):+.4f}-{np.median(his):+.4f})")
            else:
                print()
            out["paired"][f"{a}-{b}|{k}"] = entry
    return _clean(out)


def read_jsonl(path):
    rows = []
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception:  # noqa: BLE001
                continue      # tolerate a half-written line left by an interruption
    return rows


def ensure_trailing_newline(path):
    """An interrupted run may leave a half-written line; append a newline first, otherwise the new line glues onto the half line."""
    p = Path(path)
    if p.exists() and p.stat().st_size > 0:
        with open(p, "rb+") as fh:
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n":
                fh.write(b"\n")


def savez_atomic(path, **arrays):
    """Write to a temp file, then replace - avoids a half-written npz after an interruption."""
    tmp = Path(str(path) + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, default=100)
    ap.add_argument("--R_BOOT", type=int, default=10)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=28)
    ap.add_argument("--arms", default=",".join(SURV + BINARY))
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parents[1] / "results"), help="output directory (use a separate directory for trial runs)")
    a = ap.parse_args()
    odir = Path(a.outdir)
    odir.mkdir(parents=True, exist_ok=True)
    jpath = odir / "repeated_cv_variants.jsonl"
    ppath = odir / "repeated_cv_predictions.npz"
    bpath = odir / "repeated_cv_bootstrap.npz"
    spath = odir / "repeated_cv_summary.json"

    raw = load_orn()
    cols = orn_columns(raw)
    rec = reconstruct_competing_risk(raw, cols)
    X, y, delta, t, names = build_features(raw)
    X = np.asarray(X, float)
    grade = raw["ORN Grade (Tsai)"].to_numpy(int)
    t_star = rec["cr_time"].to_numpy(float)
    cr_type = rec["cr_type"].map({"censor": 0, "ORN": 1, "death": 2}).to_numpy(int)
    n = len(delta)
    assert X.shape == (1129, 63) and int(delta.sum()) == 198, (X.shape, len(names))

    arms = [s for s in a.arms.split(",") if s]
    old_rows = [r for r in read_jsonl(jpath) if r.get("cfg") == CFG]
    preds = dict(np.load(ppath)) if ppath.exists() else {}
    boot = dict(np.load(bpath)) if bpath.exists() else {}
    # only error-free rows count as done; errored rows are retried
    done = {(r["arm"], r["r"]) for r in old_rows if "error" not in r}
    tasks = [(arm, r) for arm in arms for r in range(a.R) if (arm, r) not in done]
    print(f"clean CV: arms={arms} R={a.R} R_BOOT={a.R_BOOT} boot={a.boot} jobs={a.jobs}; "
          f"done={len(done)}, to run={len(tasks)}, analyze_only={a.analyze_only}", flush=True)
    t0 = time.time()
    if tasks and not a.analyze_only:
        n_new, last_save = 0, time.time()
        ensure_trailing_newline(jpath)
        with open(jpath, "a") as fh:
            for (arm, r), (row, pd_) in Parallel(n_jobs=a.jobs, return_as="generator_unordered")(
                    delayed(_task)(arm, r, X, y, delta, t, names, grade, t_star, cr_type) for arm, r in tasks):
                fh.write(json.dumps(_clean(row)) + "\n")
                fh.flush()
                for k, v in pd_.items():
                    key = f"{arm}|{k}"
                    if key not in preds or preds[key].shape != (a.R, n):
                        new = np.full((a.R, n), np.nan)
                        if key in preds:
                            m0 = min(len(preds[key]), a.R)
                            new[:m0] = preds[key][:m0]
                        preds[key] = new
                    preds[key][r] = v
                n_new += 1
                if n_new % 25 == 0 or time.time() - last_save > 120:
                    savez_atomic(ppath, **preds)
                    last_save = time.time()
        savez_atomic(ppath, **preds)
        print(f"CV done in {(time.time() - t0) / 60:.1f} min", flush=True)
    else:
        if not preds and ppath.exists():
            preds = dict(np.load(ppath))

    rows = [r for r in read_jsonl(jpath) if r.get("cfg") == CFG]
    last = {}
    for r in rows:
        last[(r["arm"], r["r"])] = r
    ok = {k for k, r in last.items() if "error" not in r}
    btasks = [(arm, r) for arm in arms for r in range(min(a.R_BOOT, a.R))
              if (arm, r) in ok and f"{arm}|{'unoc24' if arm in SURV else 'auc_24'}|r{r}" not in boot]

    def _has_pred(arm, r):
        ks = [k.split("|", 1)[1] for k in preds if k.startswith(f"{arm}|")]
        if arm in SURV:
            return "risk" in ks and (arm == "stepwise_selection" or ("S24" in ks and "S60" in ks))
        return "p24" in ks and "p60" in ks
    n_missing = sum(1 for arm, r in btasks if not _has_pred(arm, r))
    if n_missing:
        print(f"[warn] out-of-fold predictions missing for {n_missing} (arm, repeat) pairs (npz lost or from an older run); their bootstrap is skipped; "
              f"the bootstrap intervals of these rows will be empty.", flush=True)
    btasks = [(arm, r) for arm, r in btasks if _has_pred(arm, r)]
    if btasks and not a.analyze_only:
        tb = time.time()
        calls = []
        for arm, r in btasks:
            P = {k.split("|", 1)[1]: preds[f"{arm}|{k.split('|', 1)[1]}"][r] for k in preds
                 if k.split("|", 1)[0] == arm}
            if arm in SURV:
                calls.append(delayed(boot_surv)(arm, r, P, y, t_star, cr_type, a.boot))
            else:
                calls.append(delayed(boot_binary)(arm, r, P, delta, t, grade, a.boot))
        n_new = 0
        with Parallel(n_jobs=a.jobs, return_as="generator_unordered") as parallel:
            for arm, r, res, sec in parallel(calls):
              for k, v in res.items():
                  boot[f"{arm}|{k}|r{r}"] = v
              n_new += 1
              if n_new % 10 == 0:
                  savez_atomic(bpath, **boot)
                  print(f"   bootstrap {n_new}/{len(calls)}: {(time.time() - tb) / 60:.1f} min", flush=True)
        savez_atomic(bpath, **boot)
        print(f"bootstrap done in {(time.time() - tb) / 60:.1f} min", flush=True)

    summ = summarize(rows, boot, a.R, a.R_BOOT, a.boot)
    summ["meta"] = {"timestamp": datetime.now().isoformat(timespec="seconds"),
                    "cfg": CFG,
                    "fold_seeds": f"{SEED0}+r", "boot_seeds": f"{BOOT_SEED0}+r"}
    spath.write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print(f"-> {spath}", flush=True)


if __name__ == "__main__":
    main()

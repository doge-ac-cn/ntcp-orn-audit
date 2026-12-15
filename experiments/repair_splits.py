#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Repair ladder over all variants, under single hold-out judging.
Convention (matching the judging layer):
  - each b: an event-stratified 70/30 split first (split_7030; hold-out ~30%, training the remaining ~70%);
  - the base model is refitted on the training part only, with k=10 within-training selection, and predicts the held-out part (predictions come from a model that never saw it);
  - the repair operators affine/spline/stepwise are fitted on the training part (calibrated on inner out-of-fold predictions) and only transform the held-out part; every metric is computed on the held-out part (T* scale);
  - unrepaired = reporting baseline (no repair); the stepwise level choice uses the training part only. ridge_update/nested_retrain form a second tier (interfaces in repair.py); this script runs unrepaired-stepwise.

Variants: five arms {selection_leakage, preprocessing_leakage, fixed_penalty_subgroup, stepwise_selection, composite_pipeline}; the reference pipeline is the repair baseline and goes through all levels itself;
  stepwise_selection has no S(h), so it only contributes unrepaired rows with the 60-month discrimination.
Parallelism: chunked over b with Parallel(n_jobs=20); the checkpoint key is (b), whole-block idempotent.
Output: results/repair_splits.jsonl.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sksurv.linear_model import CoxnetSurvivalAnalysis

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.arms import run_arm_subgroup, run_arm_stepwise
from src.endpoints import reconstruct_competing_risk
from src.features import build_features
from src.io import orn_columns, load_orn
from src.metrics import calibration_slope_citl, ici, survival_dca, uno_c
from src.pipeline import run_reference_model
from src.repair import identity_repair, affine_recalibration, spline_recalibration, stepwise_recalibration
from src.validation import stratified_folds

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
B = 300
ARMS = ["reference", "selection_leakage", "preprocessing_leakage", "fixed_penalty_subgroup", "stepwise_selection", "composite_pipeline"]
HORIZONS = (24.0, 60.0)
NB_THR = tuple(round(0.02 + i * 0.01, 2) for i in range(49))  # [0.02, 0.50] step 0.01 = 49 points
K_IN = 10


def refit_train_predict_holdout(X, y, delta, tr_idx, te_idx, seed):
    """Base = pipeline refit: training part only (alpha = fixed-penalty path-quantile rule) -> predict the held-out part.
    Preprocessing = training-part spec (within-fold discipline; the preprocessing-leakage semantics do not apply to the base).
    The calibration maps for affine/spline/stepwise are fitted on the training part's 5-fold out-of-fold
    predictions: each fold refits the base without that fold (same coxnet settings, same alpha rule) and
    predicts it, assembling the full training-part OOF face. The held-out part never enters any fit."""
    from src.preprocess import apply_preprocess, fit_preprocess
    folds = stratified_folds(delta[tr_idx], 5, seed)
    spec = fit_preprocess(X, tr_idx)
    Xp = apply_preprocess(spec, X)
    base = CoxnetSurvivalAnalysis(l1_ratio=1.0, n_alphas=100, max_iter=200000).fit(Xp[tr_idx], y[tr_idx])
    a_ref = float(np.quantile(base.alphas_, 0.4))
    final = CoxnetSurvivalAnalysis(l1_ratio=1.0, n_alphas=100, max_iter=200000,
                                   fit_baseline_model=True).fit(Xp[tr_idx], y[tr_idx])
    a_use = final.alphas_[int(np.argmin(np.abs(final.alphas_ - a_ref)))]
    sf_te = final.predict_survival_function(Xp[te_idx], alpha=a_use)
    S_te = {h: np.array([min(max(f(h), 1e-4), 1.0) for f in sf_te]) for h in HORIZONS}
    # within-training OOF prediction face: 5 folds, refit-and-predict per fold, assembled over the whole training part; honest within-fold spec
    S_oof = {h: np.full(len(tr_idx), np.nan) for h in HORIZONS}
    for tr_i, te_i in folds:
        spec_i = fit_preprocess(X, tr_idx[tr_i])
        Xp_i = apply_preprocess(spec_i, X)
        m = CoxnetSurvivalAnalysis(l1_ratio=1.0, n_alphas=100, max_iter=200000,
                                   fit_baseline_model=True).fit(Xp_i[tr_idx][tr_i], y[tr_idx][tr_i])
        a_oof = m.alphas_[int(np.argmin(np.abs(m.alphas_ - float(np.quantile(m.alphas_, 0.4)))))]
        sf_oof = m.predict_survival_function(Xp_i[tr_idx][te_i], alpha=a_oof)
        for h in HORIZONS:
            S_oof[h][te_i] = np.array([min(max(f(h), 1e-4), 1.0) for f in sf_oof])
    assert not any(np.isnan(S_oof[h]).any() for h in HORIZONS), "OOF face has unfilled folds (incomplete inner-fold coverage)"
    return S_te, S_oof, tr_idx


def one_b(b, X, y, delta, t, t_star, cr_type, names):
    from src.validation import split_7030
    tr_idx, te_idx = split_7030(delta, 90000 + b)  # disjoint 70/30; the ridge_update grouping axis is handled inside ridge_update
    rows = []
    S_te, S_oof, fit_idx = refit_train_predict_holdout(X, y, delta, tr_idx, te_idx, b)
    for arm in ARMS:
        base = {"b": b, "arm": arm}
        if arm == "stepwise_selection":
            # stepwise_selection has no S(h): the unrepaired level contributes a discrimination-only row
            try:
                out8 = run_arm_stepwise(X, y, delta, t, names, k=10, seed=b)
                rows.append({**base, "h": "60", "level": "unrepaired",
                             "unoc60_holdout": uno_c(y[tr_idx], y[te_idx],
                                                     out8["risk"][te_idx], tau=60.0),
                             "note": "stepwise_selection_disc_only"})
            except Exception as e:
                rows.append({**base, "error": str(e)[:150]})
            continue
        # per-arm held-out S(h): the main convention is the refitted base's S_te (paired across arms within b); the leakage effect per arm was quantified in the defect-variant experiment,
        # so the repair experiment uses one common base (avoiding compounding repair with diverging arm predictions); the arm is a starting-point label.
        # for selection_leakage/preprocessing_leakage/composite_pipeline the defect-arm S uses its own pipeline's out-of-fold predictions over the whole cohort (same seeds as the defect experiment;
        # that slice's base has seen part of the held-out outcomes, so it is recorded as such: the main verdict uses the refitted base S_te and the defect-arm S is a sensitivity only).
        try:
            if arm == "reference":
                s_src = {h: S_te[h] for h in HORIZONS}
                tag = "refit_base"
            elif arm == "fixed_penalty_subgroup":
                from src.arms import run_arm_subgroup
                out6 = run_arm_subgroup(X, y, delta, t, names, horizons=HORIZONS, k=10, seed=b, mode="adjusted")
                s_src = {h: out6["S"][h][te_idx] for h in HORIZONS}
                tag = "pipeline_slice_subgroup_sens"
            else:
                kw = {"s3_on": arm in ("selection_leakage", "composite_pipeline"), "s4_on": arm in ("preprocessing_leakage", "composite_pipeline")}
                out_v = run_reference_model(X, y, delta, t, horizons=HORIZONS, k=10, seed=b,
                                   feature_names=names, n_jobs=1, **kw)
                s_src = {h: out_v["S"][h][te_idx] for h in HORIZONS}
                tag = "pipeline_slice_sens"
        except Exception as e:
            rows.append({**base, "error": f"pred:{str(e)[:150]}"})
            continue
        for h in HORIZONS:
            key = str(int(h))
            s_full = s_src[h]
            for level in ("unrepaired", "affine", "spline", "stepwise"):
                try:
                    if level == "unrepaired":
                        s_te = identity_repair(s_full, s_full)
                    elif level == "affine":
                        s_te = affine_recalibration(S_oof[h], s_full, t_star[fit_idx], cr_type[fit_idx], h)
                    elif level == "spline":
                        s_te = spline_recalibration(S_oof[h], s_full, t_star[fit_idx], cr_type[fit_idx], h)
                    else:
                        s_te, used = stepwise_recalibration(S_oof[h], s_full, t_star[fit_idx], cr_type[fit_idx], h)
                    slope, citl = calibration_slope_citl(t_star[te_idx], cr_type[te_idx], s_te, h)
                    i_ = ici(t_star[te_idx], cr_type[te_idx], s_te, h)
                    d = survival_dca(s_te, t_star[te_idx], cr_type[te_idx], h, thresholds=NB_THR)
                    row = {**base, "h": key, "level": level, "tag": tag,
                           "slope": round(slope, 5), "citl": round(citl, 5), "ici": (round(i_, 5) if i_ == i_ else None), "ici_nan": bool(i_ != i_)}
                    for pt in NB_THR:
                        row[f"nb{round(pt*100)}"] = round(d[pt]["model"], 5)
                    if level == "stepwise":
                        row["used"] = used
                    rows.append(row)
                except Exception as e:
                    rows.append({**base, "h": key, "level": level, "error": str(e)[:150]})
    return rows


def main(b_start: int, b_end: int):
    raw = load_orn()
    cols = orn_columns(raw)
    rec = reconstruct_competing_risk(raw, cols)
    X, y, delta, t, names = build_features(raw)
    X = np.asarray(X, float)
    t_star = rec["cr_time"].to_numpy(float)
    cr_type = rec["cr_type"].map({"censor": 0, "ORN": 1, "death": 2}).to_numpy(int)
    out_path = OUT / "repair_splits.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            try:
                j = json.loads(line)
                if "error" not in j:
                    done.add(j["b"])  # whole-b idempotent
            except Exception:
                pass
    todo_bs = [b for b in range(b_start, b_end) if b not in done]
    print(f"repair-splits: {len(ARMS)} arms x B={B} x unrepaired-stepwise; todo b={len(todo_bs)}", flush=True)
    t0 = time.time()
    with out_path.open("a") as fh:
        CHUNK = 4
        for i in range(0, len(todo_bs), CHUNK):
            chunk = todo_bs[i:i + CHUNK]
            res = Parallel(n_jobs=20)(delayed(one_b)(b, X, y, delta, t, t_star, cr_type, names)
                                      for b in chunk)
            for rows in res:
                for row in rows:
                    fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(f"  chunk {chunk[0]}-{chunk[-1]}; {(time.time()-t0)/60:.1f} min", flush=True)
    print(f"repair-splits chunk [{b_start},{b_end}) done; {(time.time()-t0)/60:.0f} min", flush=True)


if __name__ == "__main__":
    a = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    b = int(sys.argv[2]) if len(sys.argv) > 2 else B
    main(a, b)

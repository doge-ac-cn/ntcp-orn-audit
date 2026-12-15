#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Repair ladder, second tier: ridge_update (inner-CV ridge refit) and nested_retrain (nested full refit) under single hold-out judging.
Per b (event-stratified 70/30 split, same split_7030 seeds as repair_splits): five arms (reference/selection_leakage/preprocessing_leakage/fixed_penalty_subgroup/composite_pipeline), each getting -
  ridge_update = ridge (L2) refit on the arm's feature set, alpha chosen by 4-fold inner CV inside the training part;
  nested_retrain = nested full refit of the arm pipeline (run_reference_model, same seeds, k=10 inner selection).
Metrics: held-out slope/CITL/ICI (T* scale) + net benefit at {0.1, 0.2, 0.3}. B=300, chunked parallel.
Output: results/repair_update.jsonl (checkpoint key (b); errored rows can be retried).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.endpoints import reconstruct_competing_risk
from src.features import build_features
from src.io import orn_columns, load_orn
from src.metrics import calibration_slope_citl, ici, survival_dca
from src.pipeline import run_reference_model
from src.preprocess import apply_preprocess, fit_preprocess
from src.validation import stratified_folds

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
B = 300
ARMS = ["reference", "selection_leakage", "preprocessing_leakage", "fixed_penalty_subgroup", "composite_pipeline"]
HORIZONS = (24.0, 60.0)
NB_THR = tuple(round(0.02 + i * 0.01, 2) for i in range(49))  # [0.02, 0.50] step 0.01 = 49 points


def ridge_iecv_fit_predict(Xtr, ytr, Xte, seed, n_splits=4):
    """ridge_update: ridge (L2), alpha chosen by 4-fold inner CV within the training part -> held-out S(h)."""
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    folds = stratified_folds(ytr["event"], n_splits, seed)
    grid = [float(a) for a in np.logspace(-3, 1, 13)][::3]
    scored = {}
    for a in grid:
        oof = np.zeros(len(ytr))
        ok = True
        for tr, te in folds:
            try:
                m = CoxPHSurvivalAnalysis(alpha=a).fit(Xtr[tr], ytr[tr])
                oof[te] = m.predict(Xtr[te])
            except Exception:
                ok = False
                break
        if ok:
            scored[a] = float(concordance_index_censored(ytr["event"], ytr["time"], oof)[0])
    a_star = max(scored, key=scored.get) if scored else float(grid[len(grid) // 2])
    final = CoxPHSurvivalAnalysis(alpha=a_star).fit(Xtr, ytr)
    sf = final.predict_survival_function(Xte)
    return {h: np.array([min(max(f(h), 1e-4), 1.0) for f in sf]) for h in HORIZONS}


def arm_features(X, names, s3_on, time=None, delta=None):
    """Selection-leakage arm feature set = top-10 full-data univariate (same defect-arm convention as the defect experiment); all features otherwise."""
    if not s3_on:
        return list(range(X.shape[1]))
    import pandas as pd
    from src.selection import cox_univariate_pvalues
    dfx = pd.DataFrame(X, columns=names)
    keep = set(cox_univariate_pvalues(dfx, time, delta).nsmallest(10).index)
    cols = [names.index(c) for c in names if c in keep]
    return cols or list(range(X.shape[1]))


def one_b(b, X, y, delta, t, t_star, cr_type, names):
    from src.validation import split_7030
    tr_idx, te_idx = split_7030(delta, 90000 + b)  # shared, correct split; disjoint 70/30
    rows = []
    spec = fit_preprocess(X, tr_idx)
    Xp = apply_preprocess(spec, X)
    from src.selection import cox_univariate_pvalues
    for arm in ARMS:
        base = {"b": b, "arm": arm}
        # arm configurations (genuinely divergent): selection_leakage/composite = training-part univariate top-10; preprocessing_leakage/composite = full-data spec (preprocessing-leakage semantics); fixed_penalty_subgroup/composite = interaction columns
        s3_on = arm in ("selection_leakage", "composite_pipeline")
        leak = arm in ("preprocessing_leakage", "composite_pipeline")
        s6 = arm in ("fixed_penalty_subgroup", "composite_pipeline")
        spec_arm = fit_preprocess(X) if leak else fit_preprocess(X, tr_idx)
        Xp_a = apply_preprocess(spec_arm, X)
        cols = list(range(Xp_a.shape[1]))
        if s3_on:
            dfx = pd.DataFrame(Xp_a[tr_idx], columns=names)
            keep = set(cox_univariate_pvalues(dfx, t[tr_idx], delta[tr_idx]).nsmallest(10).index)
            cols = [names.index(c) for c in names if c in keep] or cols
        Xtr = Xp_a[tr_idx][:, cols]
        Xte = Xp_a[te_idx][:, cols]
        if s6:
            itr = (Xp_a[tr_idx][:, names.index("postop")] * Xp_a[tr_idx][:, names.index("chemo")])[:, None]
            ite = (Xp_a[te_idx][:, names.index("postop")] * Xp_a[te_idx][:, names.index("chemo")])[:, None]
            Xtr = np.column_stack([Xtr, itr])
            Xte = np.column_stack([Xte, ite])
        try:
            from src.repair import ridge_update
            strata = np.zeros(len(tr_idx), int)
            if "postop" in names:
                strata = strata + 2 * X[tr_idx][:, names.index("postop")].astype(int)
            if "chemo" in names:
                strata = strata + X[tr_idx][:, names.index("chemo")].astype(int)
            S_update = ridge_update(Xtr, y[tr_idx], Xte, groups=strata[:len(Xtr)] if len(strata) >= len(Xtr) else strata, seed=b)
        except Exception as e:
            rows.append({**base, "level": "ridge_update", "error": str(e)[:150]})
            S_update = None
        try:
            from src.repair import nested_retrain  # genuinely nested: alpha chosen in the training part -> full training-part refit -> held-out S (the held-out part never enters a fit)
            S_retrain = nested_retrain(Xtr, y[tr_idx], Xte, b)
        except Exception as e:
            rows.append({**base, "level": "nested_retrain", "error": str(e)[:150]})
            S_retrain = None
        for level, S in (("ridge_update", S_update), ("nested_retrain", S_retrain)):
            if S is None:
                continue
            for h in HORIZONS:
                key = str(int(h))
                try:
                    slope, citl = calibration_slope_citl(t_star[te_idx], cr_type[te_idx], S[h], h)
                    i_ = ici(t_star[te_idx], cr_type[te_idx], S[h], h)
                    d = survival_dca(S[h], t_star[te_idx], cr_type[te_idx], h, thresholds=NB_THR)
                    row = {**base, "level": level, "h": key,
                           "slope": round(slope, 5), "citl": round(citl, 5),
                           "ici": (round(i_, 5) if i_ == i_ else None),
                           "ici_nan": bool(i_ != i_)}
                    for pt in NB_THR:
                        row[f"nb{round(pt*100)}"] = round(d[pt]["model"], 5)
                    rows.append(row)
                except Exception as e:
                    rows.append({**base, "level": level, "h": key, "error": str(e)[:150]})
    return rows


def main(b_start: int, b_end: int):
    raw = load_orn()
    cols = orn_columns(raw)
    rec = reconstruct_competing_risk(raw, cols)
    X, y, delta, t, names = build_features(raw)
    X = np.asarray(X, float)
    t_star = rec["cr_time"].to_numpy(float)
    cr_type = rec["cr_type"].map({"censor": 0, "ORN": 1, "death": 2}).to_numpy(int)
    out_path = OUT / "repair_update.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            try:
                j = json.loads(line)
                if "error" not in j:
                    done.add(j["b"])
            except Exception:
                pass
    todo = [b for b in range(b_start, b_end) if b not in done]
    print(f"repair-update: {len(ARMS)} arms x ridge_update/nested_retrain x B={B}; todo b={len(todo)}", flush=True)
    t0 = time.time()
    with out_path.open("a") as fh:
        CHUNK = 20
        for i in range(0, len(todo), CHUNK):
            chunk = todo[i:i + CHUNK]
            res = Parallel(n_jobs=20)(delayed(one_b)(b, X, y, delta, t, t_star, cr_type, names)
                                      for b in chunk)
            for rows in res:
                for row in rows:
                    fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(f"  chunk {chunk[0]}-{chunk[-1]}; {(time.time()-t0)/60:.1f} min", flush=True)
    print(f"repair-update chunk [{b_start},{b_end}) done; {(time.time()-t0)/60:.0f} min", flush=True)


if __name__ == "__main__":
    a = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    b = int(sys.argv[2]) if len(sys.argv) > 2 else B
    main(a, b)

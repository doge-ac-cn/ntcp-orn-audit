#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
events_calibration_binary.py - fixed-window logistic models under cross-fitted pooled judging as the subcohort size changes
(same subsampling and judging ideas as events_calibration.py).

Model: logistic regression for ORN within the 24 / 60-month window (complete-case semantics: window ORN = 1, censored before the window excluded), 63 covariates.
  --C <value>  fixed L2 penalty strength (LogisticRegression C; C = 1.0 is the setting used in the main pipeline);
  --C tuned    each fit picks C within the training part by 5-fold CV on log loss from the grid {0.003, 0.01, 0.03, 0.1, 0.3, 1.0}.
  Note: the low calibration slopes are a property of this "weak penalty + 63 covariates" setting and do not generalise to fixed-window models as a class.
Design: event-stratified sampling without replacement -> 10-fold cross-fitting -> pooled out-of-fold probabilities -> AUC, calibration slope / CITL (unweighted logistic on logit(p)),
  ICI (spline); affine / spline recalibration fitted on the training part's within-training 5-fold out-of-fold probabilities.
  At n_sub = full cohort there is no subsampling and repeats differ only in fold seeds (that size's range reflects fold-assignment stability only).
Reporting: the 2.5-97.5% range across repeats is a range, not a confidence interval; with fewer than 20 repeats no in-band verdict is issued;
  each repeat also gets a patient-level bootstrap interval (out-of-fold probabilities fixed, re-scored only); repeats with too few in-window events are listed separately and excluded from slope statistics.
Output: JSONL (per n_sub x b x h) + bootstrap npz, written to results/ by default; no bytecode cache.
Usage: python3 events_calibration_binary.py [--C 1.0|tuned] [--sizes ...] [--B 100] [--jobs 28] [--boot 400] [--out FILE]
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
from src.endpoints import fixed_window_binary  # noqa: E402
from src.features import build_features  # noqa: E402
from src.io import load_orn  # noqa: E402
from src.metrics import _wlogistic  # noqa: E402
from src.validation import stratified_folds  # noqa: E402
from events_calibration import HORIZONS, SEED0, draw  # noqa: E402

import importlib.util  # noqa: E402

# binary_arm.py is loaded by file path under a fixed module name, so the dependency stays
# explicit and importable from worker processes regardless of how this script is invoked.
_spec = importlib.util.spec_from_file_location("binary_arm", ROOT / "experiments" / "binary_arm.py")
_p2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_p2)
metrics_binary = _p2.metrics_binary

K_OUT, K_IN = 10, 5
EPS = 1e-4
MIN_EVENTS = 12
MIN_N_VERDICT = 20
NOT_ESTIMABLE_FRAC = 1.0 / 3.0      # same rule as events_calibration.py: a size with failed+degenerate share >= 1/3 reports failures only, no slopes
BETA_SEP = 1e3                      # spline max|beta| above this = near-complete separation regime (observed |beta| >= 8e2 when separated)
BOOT_SEED0 = 600000
C_GRID = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
WILSON_Z = 1.959963984540054


def wilson(k, n):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + WILSON_Z ** 2 / n
    centre = (p + WILSON_Z ** 2 / (2 * n)) / den
    half = WILSON_Z * np.sqrt(p * (1 - p) / n + WILSON_Z ** 2 / (4 * n ** 2)) / den
    return (float(centre - half), float(centre + half))


def _logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def select_C(Xp_tr, y_tr, seed):
    """Pick C within the training part by 5-fold CV on log loss."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    y_tr = np.asarray(y_tr, int)
    if min(y_tr.sum(), (1 - y_tr).sum()) < 5:
        return C_GRID[len(C_GRID) // 2]
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    best = (np.inf, C_GRID[len(C_GRID) // 2])
    for C in C_GRID:
        ll = []
        for a, b in skf.split(Xp_tr, y_tr):
            clf = LogisticRegression(C=C, max_iter=5000).fit(Xp_tr[a], y_tr[a])
            p = np.clip(clf.predict_proba(Xp_tr[b])[:, 1], 1e-6, 1 - 1e-6)
            ll.append(-np.mean(y_tr[b] * np.log(p) + (1 - y_tr[b]) * np.log(1 - p)))
        m = float(np.mean(ll))
        if m < best[0] - 1e-12:
            best = (m, C)
    return best[1]


def fit_logit_oof(X2, y2, k, seed, C):
    """k-fold cross-fitted logistic (C numeric or "tuned"); returns (pooled out-of-fold probabilities, per-fold chosen C)."""
    from sklearn.linear_model import LogisticRegression
    from src.preprocess import preprocess_fold
    folds = stratified_folds(y2, k, seed)
    p = np.zeros(len(y2))
    cs = []
    for tr, te in folds:
        _, Xp = preprocess_fold(X2, tr)
        c = float(C) if C != "tuned" else select_C(Xp[tr], y2[tr], seed + 7)
        clf = LogisticRegression(C=c, max_iter=5000, random_state=seed).fit(Xp[tr], y2[tr])
        p[te] = clf.predict_proba(Xp[te])[:, 1]
        cs.append(c)
    return p, cs


def recal_affine(p_train_oof, y_train, p_test):
    """logit(p') = a + b*logit(p); fitted on the training part's out-of-fold probabilities only."""
    a, b = _wlogistic(_logit(p_train_oof), np.asarray(y_train, float), np.ones(len(y_train)))
    return _sigmoid(a + b * _logit(p_test))


def _spline_design(z_tr, z_te, n_knots=4):
    from sklearn.preprocessing import SplineTransformer
    st = SplineTransformer(n_knots=n_knots, degree=3, include_bias=False)
    Zs = st.fit_transform(np.asarray(z_tr, float).reshape(-1, 1))
    Zt = st.transform(np.asarray(z_te, float).reshape(-1, 1))
    return np.column_stack([np.ones(len(Zs)), Zs]), np.column_stack([np.ones(len(Zt)), Zt])


def recal_spline(p_train_oof, y_train, p_test, n_knots=4):
    z = _logit(p_train_oof)
    Xd, Xt = _spline_design(z, _logit(p_test), n_knots)
    bs = _wlogistic(Xd[:, 1:], np.asarray(y_train, float), np.ones(len(y_train)))
    return _sigmoid(Xt @ bs)


def recal_spline_ridge(p_train_oof, y_train, p_test, lam=1.0, n_knots=4):
    """Ridge-penalised spline recalibration (sensitivity, lambda=1): same design, logistic IRLS with an L2 penalty (unweighted, intercept unpenalised; same solver as the survival arm)."""
    from events_calibration import _wlogistic_ridge
    Xd, Xt = _spline_design(_logit(p_train_oof), _logit(p_test), n_knots)
    beta = _wlogistic_ridge(Xd, np.asarray(y_train, float), np.ones(len(y_train)), lam)
    return _sigmoid(Xt @ beta)


def one(n_sub, b, h, C, X, delta, t, n_boot):
    t0 = time.time()
    seed = SEED0 + b
    out = {"cfg": f"binary_C{C}", "n_sub": n_sub, "b": b, "h": h}
    boot = {}
    try:
        idx = draw(delta, n_sub, seed)
        yv, mask, _ = fixed_window_binary(t[idx], delta[idx], h, "fixed_window_complete")
        idx2 = np.where(mask)[0]
        X2, y2 = X[idx][idx2], yv[idx2].astype(int)
        n_ev = int(y2.sum())
        out.update(n=len(idx), n_window=int(len(idx2)), events=n_ev)
        if n_ev < MIN_EVENTS or (len(y2) - n_ev) < MIN_EVENTS:
            raise ValueError(f"TooFewEvents: events={n_ev}, non-events={len(y2) - n_ev}")
        p, cs = fit_logit_oof(X2, y2, K_OUT, seed, C)
        if not np.isfinite(p).all() or np.ptp(p) < 1e-12:
            raise ValueError("DegeneratePredictions")
        out["C_selected_median"] = float(np.median(cs))
        out.update({f"unrepaired_{k}": v for k, v in metrics_binary(p, y2).items()})

        folds = stratified_folds(y2, K_OUT, seed)      # same folds as fit_logit_oof's inner folds (same function, same seeds)
        p1, p2 = np.zeros(len(y2)), np.zeros(len(y2))
        inner_fail = 0
        beta_max = 0.0
        n_sep = 0
        inner_p = np.full((len(folds), len(y2)), np.nan)
        for j, (tr, te) in enumerate(folds):
            try:
                pi, _ = fit_logit_oof(X2[tr], y2[tr], K_IN, seed * 100 + j, C)
                inner_p[j, tr] = pi
                p1[te] = recal_affine(pi, y2[tr], p[te])
                # spline separation diagnostic: max|beta| from the same solver and inputs as recal_spline
                Xd, _Xt = _spline_design(_logit(pi), _logit(pi))
                bm = float(np.max(np.abs(_wlogistic(Xd[:, 1:], np.asarray(y2[tr], float), np.ones(len(tr))))))
                beta_max = max(beta_max, bm)
                n_sep += int(bm > BETA_SEP)
                p2[te] = recal_spline(pi, y2[tr], p[te])
            except Exception as e:  # noqa: BLE001
                inner_fail += 1
                out.setdefault("inner_errors", []).append(f"fold{j}:{type(e).__name__}: {str(e)[:60]}")
        out["inner_fail"] = inner_fail
        out["spline_beta_max"] = beta_max
        out["spline_separated_folds"] = n_sep
        if inner_fail == 0:
            out.update({f"affine_{k}": v for k, v in metrics_binary(p1, y2).items()})
            out.update({f"spline_{k}": v for k, v in metrics_binary(p2, y2).items()})
            # ridge-penalised spline recalibration (sensitivity, lambda=1)
            p2r = np.zeros(len(y2))
            r2r_ok = True
            for j, (tr, te) in enumerate(folds):
                pi_j = inner_p[j, tr]
                if np.isnan(pi_j).any():
                    r2r_ok = False
                    break
                p2r[te] = recal_spline_ridge(pi_j, y2[tr], p[te])
            if r2r_ok:
                out.update({f"r2r_{k}": v for k, v in metrics_binary(p2r, y2).items()})

    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {str(e)[:160]}"
    # patient-level bootstrap (out-of-fold probabilities fixed, re-scored only). Separate try with per-resample fallback: if one resample fails to score (e.g. a single class after resampling),
    # the whole repeat must NOT be marked as an error (that would be a deterministic event and retried forever); the resample is NaN instead
    if "error" not in out and n_boot > 0:
        try:
            rng = np.random.RandomState(BOOT_SEED0 + b + int(h) * 100000)
            j = rng.randint(0, len(y2), (n_boot, len(y2)))
            levels = {"unrepaired": p}
            if inner_fail == 0:
                levels["affine"], levels["spline"] = p1, p2
                if "r2r_slope" in out:
                    levels["r2r"] = p2r
            for lv, pv in levels.items():
                bs, bi, ba = np.full(n_boot, np.nan), np.full(n_boot, np.nan), np.full(n_boot, np.nan)
                for ib in range(n_boot):
                    try:
                        m = metrics_binary(pv[j[ib]], y2[j[ib]])
                    except Exception:  # noqa: BLE001
                        continue
                    bs[ib], bi[ib], ba[ib] = m["slope"], m["ici"], m["auc"]
                boot[f"{lv}_slope|n{n_sub}_b{b}_h{int(h)}"] = bs
                boot[f"{lv}_ici|n{n_sub}_b{b}_h{int(h)}"] = bi
                boot[f"{lv}_auc|n{n_sub}_b{b}_h{int(h)}"] = ba
        except Exception as e:  # noqa: BLE001
            out["boot_error"] = f"{type(e).__name__}: {str(e)[:160]}"
    return out, boot


def _rng(v):
    v = np.asarray(v, float)
    return v[np.isfinite(v)]


def _boot_bounds(boot, prefix, suffix, b_done):
    """Bootstrap intervals across repeats for one (level, n_sub, h): returns (median bounds, n repeats, bounds of the smallest b)."""
    arrs = {int(k[len(prefix):-len(suffix)]): np.asarray(v, float) for k, v in boot.items()
            if k.startswith(prefix) and k.endswith(suffix)}
    arrs = {b: z for b, z in arrs.items() if b in b_done and np.isfinite(z).sum() >= 100}
    if not arrs:
        return None
    q = {b: np.percentile(z[np.isfinite(z)], [2.5, 97.5]) for b, z in arrs.items()}
    b0 = min(q)
    return (float(np.median([q[b][0] for b in q])), float(np.median([q[b][1] for b in q])),
            len(q), [float(q[b0][0]), float(q[b0][1])], b0)


def summarize(rows, boot):
    print("\n[fixed-window logistic, cross-fitted pooled judging]  (range = 2.5-97.5% across repeats, not a confidence interval)")
    res = {}
    last = {}
    for r in rows:                       # when one (n_sub, b, h) has several rows (retries), keep the last
        last[(r["n_sub"], r["b"], r["h"])] = r
    rows = list(last.values())
    for h in HORIZONS:
        for n_sub in sorted({r["n_sub"] for r in rows}, reverse=True):
            allr = [r for r in rows if r["n_sub"] == n_sub and r["h"] == h]
            if not allr:
                continue
            rs = [r for r in allr if "error" not in r]
            few = [r for r in allr if "TooFewEvents" in r.get("error", "")]
            fit_err = len(allr) - len(rs) - len(few)
            full = [r for r in rs if not r.get("inner_fail")]
            ev_all = [r["events"] for r in allr if "events" in r]
            wf = wilson(len(few) + fit_err, len(allr))
            print(f"\n== h={int(h)} n={n_sub}: repeats {len(allr)} | fits ok {len(rs)} | fit errors {fit_err} | too few in-window events {len(few)}"
                  f" | not estimable {len(few) + fit_err}/{len(allr)} ({wf[0]:.0%}-{wf[1]:.0%} Wilson)"
                  f" | median in-window events {np.median(ev_all) if ev_all else float('nan'):.0f} (all repeats) | all inner folds ok {len(full)}")
            key = f"h{int(h)}_n{n_sub}"
            n_bad = len(few) + fit_err
            estimable = bool(len(allr) > 0 and n_bad / len(allr) < NOT_ESTIMABLE_FRAC)
            res[key] = {"N": len(allr), "fitted": len(rs), "fit_errors": fit_err, "too_few": len(few),
                        "fully_valid": len(full), "events_median_all": float(np.median(ev_all)) if ev_all else None,
                        "estimable": estimable, "bad_wilson": [float(wf[0]), float(wf[1])] if wf[0] == wf[0] else None}
            if not estimable:
                print("   -> not estimable (not-estimable share >= 1/3): failure shares only, no slopes.")
                continue
            for lv, src in (("unrepaired", rs), ("r0full", full), ("affine", full), ("spline", full)):
                if lv == "r0full" and len(full) == len(rs):
                    continue
                base = "unrepaired" if lv == "r0full" else lv
                sl = _rng([r[f"{base}_slope"] for r in src])
                ic = np.asarray([r[f"{base}_ici"] for r in src], float)
                if sl.size < 3:
                    print(f"   {lv.upper()}: too few evaluable repeats ({sl.size})")
                    continue
                lo, hi = np.percentile(sl, [2.5, 97.5])
                share = float(np.mean((sl > 0.6) & (sl < 1.5)))
                line = (f"   {lv.upper():<7} slope median {np.median(sl):.3f} range {lo:.3f}-{hi:.3f} "
                        f"(min {sl.min():.2f} max {sl.max():.2f}; n={sl.size}) | ICI mean "
                        f"{np.nanmean(ic) if np.isfinite(ic).any() else float('nan'):.4f} (nan {int(np.isnan(ic).sum())}) "
                        f"| slope in band {share:.0%}")
                if sl.size >= MIN_N_VERDICT:
                    line += f" | range within (0.6, 1.5): {'YES' if (lo > 0.6 and hi < 1.5) else 'no'}"
                icm = float(np.nanmean(ic)) if np.isfinite(ic).any() else float("nan")
                if sl.size >= MIN_N_VERDICT and int(np.isfinite(ic).sum()) >= MIN_N_VERDICT:
                    line += f" | mean ICI <= 0.05: {'YES' if icm <= 0.05 else 'no'}"
                bb = _boot_bounds(boot, f"{base}_slope|n{n_sub}_b", f"_h{int(h)}", set(x["b"] for x in src))
                if bb:
                    line += (f" | patient-bootstrap median bounds {bb[0]:.3f}-{bb[1]:.3f} ({bb[2]} repeats; "
                             f"b={bb[4]} interval {bb[3][0]:.3f}-{bb[3][1]:.3f})")
                    res[key][f"{lv}_slope_boot"] = {"median_bounds": [bb[0], bb[1]], "repeats": bb[2],
                                                    "lowest_b": bb[4], "lowest_b_ci": bb[3]}
                print(line)
                res[key][f"{lv}_slope"] = {"median": float(np.median(sl)), "range": [float(lo), float(hi)], "n": int(sl.size),
                                           "ici_mean": icm, "ici_nan_share": float(np.isnan(ic).mean()) if len(ic) else None}
            if rs:
                au = _rng([r["unrepaired_auc"] for r in rs])
                if au.size >= 3:
                    lo, hi = np.percentile(au, [2.5, 97.5])
                    print(f"   unrepaired AUC median {np.median(au):.3f} range {lo:.3f}-{hi:.3f} (n={au.size})")
                    res[key]["unrepaired_auc"] = {"median": float(np.median(au)), "range": [float(lo), float(hi)]}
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
    ap.add_argument("--C", default="1.0")
    ap.add_argument("--sizes", default="1129,800,500,300,200,150")
    ap.add_argument("--B", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=28)
    ap.add_argument("--boot", type=int, default=400)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = f"binary_C{a.C}"
    out_path = Path(a.out) if a.out else Path(__file__).resolve().parents[1] / "results" / f"events_calibration_binary_C{a.C}.jsonl"
    boot_path = out_path.with_name(out_path.stem + "_boot.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw = load_orn()
    X, y, delta, t, names = build_features(raw)
    X = np.asarray(X, float)
    assert X.shape == (1129, 63) and int(delta.sum()) == 198, (X.shape, int(delta.sum()))

    sizes = [int(s) for s in a.sizes.split(",")]
    old = [r for r in read_jsonl(out_path) if r.get("cfg") == cfg]
    boot = dict(np.load(boot_path)) if boot_path.exists() else {}
    # error-free rows and "too few in-window events" rows (deterministic for a given seed) count as done; other errored rows are retried
    _last = {}
    for r in old:                                    # when one (n_sub, b, h) has several rows, keep the last (same as the summary)
        _last[(r["n_sub"], r["b"], r["h"])] = r
    # error-free rows and "too few in-window events" rows (deterministic for a given seed) count as done; other errored rows are retried
    done = {k for k, r in _last.items() if "error" not in r or "TooFewEvents" in r["error"]}
    tasks = [(n, b, h) for n in sizes for b in range(a.B) for h in HORIZONS if (n, b, h) not in done]
    print(f"cfg={cfg} sizes={sizes} B={a.B} jobs={a.jobs} boot={a.boot}; done={len(done)}, to run={len(tasks)}", flush=True)
    ensure_trailing_newline(out_path)
    t0 = time.time()
    with open(out_path, "a") as fh:
        for (row, bt) in Parallel(n_jobs=a.jobs, return_as="generator_unordered")(
                delayed(one)(n, b, h, a.C, X, delta, t, a.boot) for n, b, h in tasks):
            fh.write(json.dumps(_clean(row)) + "\n")
            fh.flush()
            if bt:
                boot.update(bt)
                savez_atomic(boot_path, **boot)
    print(f"run finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    rows = [r for r in read_jsonl(out_path) if r.get("cfg") == cfg]
    summ = summarize(rows, boot)
    meta = {"timestamp": datetime.now().isoformat(timespec="seconds"), "cfg": cfg,
            "C": a.C, "B": a.B,
            "boot": a.boot, "subsample_seeds": f"{SEED0}+b", "min_events": MIN_EVENTS, "c_grid": list(C_GRID)}
    out_path.with_name(out_path.stem + "_summary.json").write_text(
        json.dumps(_clean({"meta": meta, "summary": summ}), ensure_ascii=False, indent=1))
    print(f"-> {out_path}", flush=True)


if __name__ == "__main__":
    main()

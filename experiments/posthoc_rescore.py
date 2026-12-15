"""Post-hoc rescoring: uses stored predictions only, refits no model.

Purpose: every pass/fail statement in the manuscript uses one rule, applied to the released
predictions:

  pass = the patient-level bootstrap slope interval lies entirely within (0.6, 1.5) AND the point ICI of the same predictions <= 0.05
  (the same rule as the per-size pass shares of the cohort-size experiment; predictions fixed, re-scored only)

(a) Draw level (single-draw pooled judging, ~168 judging events on the full cohort):
    the 200 shipped single draws are reproduced from the stored split predictions under the same seeds (SINGLE_DRAW_SEED0 + d; each patient picks one of the splits it was held out in with equal probability;
    the d=0 pooled predictions are compared bit-for-bit against the npz single_draw_{lv}_{h} arrays; a mismatch exits).
    Per draw: point slope + point ICI + the slope's 95% interval from 2,000 patient-level bootstrap resamples.
    Reported: share of passing draws (Wilson 95% interval) and the median interval width.
(b) Split level (single hold-out judging, ~50 judging events per held-out part):
    the same point estimate + bootstrap interval for each of the 300 splits (same pass rule as (a)).
    Reported: share of passing splits (Wilson 95% interval) and the median interval width.
    Check: the share of splits whose point slope lies inside the band must match judging_set_results.json
    per_split_holdout.in_band_share (cross-check by reimplementation on the same predictions).

Determinism: each task's bootstrap uses its own fixed seed (draw level BOOT_SEED + d, split level BOOT_SEED + 500000 + b),
independent of task scheduling; results are bit-for-bit reproducible.
Outputs: posthoc_rescore_{base}.json / .npz (per-draw and per-split slopes and interval bounds) / printed markdown summary.
Products are written to results/ by default (override with --outdir)."""
import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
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
from judging_set_experiment import (BOOT_SEED, LEVELS, MIN_N_VERDICT, R_SINGLE_DRAW,  # noqa: E402
                                   SINGLE_DRAW_SEED0, SUBSET_SEED0, _slope, HORIZONS)
from src.metrics import ici  # noqa: E402  (same implementation as the judging-set experiment)
from src.validation import split_7030  # noqa: E402

WILSON_Z = 1.959963984540054
BAND_LO, BAND_HI = 0.6, 1.5
ICI_MAX = 0.05


def wilson(k, n):
    if n <= 0:
        return [None, None]
    p = k / n
    d = 1.0 + WILSON_Z * WILSON_Z / n
    c = p + WILSON_Z * WILSON_Z / (2 * n)
    h = WILSON_Z * np.sqrt(p * (1 - p) / n + WILSON_Z * WILSON_Z / (4 * n * n))
    return [float(max(0.0, (c - h) / d)), float(min(1.0, (c + h) / d))]


def boot_ci_task(ts, ct, s, h, seed, n_boot):
    """Fixed predictions s; resample patients with replacement n_boot times; return (point slope, point ICI, interval bounds, valid resamples).

    The six (level, horizon) tasks of one draw/split share the same resample indices (seed depends only on d or b) - paired across levels,
    matching the "arms share resample indices within a repeat" convention of repeated_cv_variants; unbiased per item and bit-for-bit reproducible."""
    sl0, _c0 = _slope(ts, ct, s, h)
    try:
        ic0 = ici(ts, ct, s, h)
    except Exception:  # noqa: BLE001
        ic0 = np.nan
    rng = np.random.RandomState(int(seed))
    bs = np.full(int(n_boot), np.nan)
    m = len(ts)
    for j in range(int(n_boot)):
        idx = rng.randint(0, m, m)
        try:
            bs[j], _c = _slope(ts[idx], ct[idx], s[idx], h)
        except Exception:  # noqa: BLE001
            pass
    ok = np.isfinite(bs)
    n_ok = int(ok.sum())
    if n_ok >= MIN_N_VERDICT:
        lo, hi = np.percentile(bs[ok], [2.5, 97.5])
        lo, hi = float(lo), float(hi)
    else:
        lo = hi = None
    return float(sl0) if np.isfinite(sl0) else None, (float(ic0) if np.isfinite(ic0) else None), lo, hi, n_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bases", default="fixed_penalty,reference")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=28)
    ap.add_argument("--draws", type=int, default=R_SINGLE_DRAW)
    ap.add_argument("--subsets", type=int, default=2000)
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parents[1] / "results"))
    a = ap.parse_args()
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for base in [b.strip() for b in a.bases.split(",") if b.strip()]:
        t_start = time.time()
        npz_path = ROOT / "results" / f"judging_set_predictions_{base}.npz"
        res_path = ROOT / "results" / "judging_set_results.json"
        z = np.load(npz_path, allow_pickle=True)
        held = z["held"].astype(bool)          # (n_splits, n_patients)
        t_star = z["t_star"].astype(float)
        cr_type = z["cr_type"].astype(float)
        B, n = held.shape
        pred = {lv: {int(h): z[f"{lv}_{int(h)}"].astype(float) for h in HORIZONS} for lv in LEVELS}

        # ---- reproduce the 200 single draws (same loop as judging_set_experiment.analyse) ----
        held_cols = [np.where(held[:, i])[0] for i in range(n)]
        b_choice = np.full((a.draws, n), -1, dtype=np.int64)
        for d in range(a.draws):
            rng_d = np.random.RandomState(SINGLE_DRAW_SEED0 + d)
            for i in range(n):
                cand = held_cols[i]
                if len(cand) == 0:
                    continue
                b_choice[d, i] = cand[int(rng_d.randint(0, len(cand)))]
        v_ok = b_choice[0] >= 0
        # assertion 1: the d=0 valid-patient set matches the npz single_draw_valid
        for h in HORIZONS:
            assert np.array_equal(v_ok.astype(float), z[f"single_draw_valid_{int(h)}"].astype(float)), \
                f"verify: single_draw_valid mismatch @h={h}"
        # assertion 2: the d=0 pooled predictions match the npz single_draw_{lv}_{h} bit-for-bit
        rows = np.arange(n)
        P_draw = {}   # (lv, h, d) -> full-cohort vector (NaN = invalid)
        for d in range(a.draws):
            bc = b_choice[d]
            for lv in LEVELS:
                for h in HORIZONS:
                    P = np.where(bc >= 0, pred[lv][int(h)][bc.clip(0), rows], np.nan)
                    P_draw[(lv, int(h), d)] = P
        for lv in LEVELS:
            for h in HORIZONS:
                ref = z[f"single_draw_{lv}_{int(h)}"].astype(float)
                mine = P_draw[(lv, int(h), 0)][v_ok]
                assert np.array_equal(mine, ref), \
                    f"verify: draw-0 reproduction mismatch for {lv}@{h}"

        # ---- (a) draw level: bootstrap interval + point estimate per draw ----
        tasks_a = [(lv, int(h), d) for lv in LEVELS for h in HORIZONS for d in range(a.draws)]
        ts_v, ct_v = t_star[v_ok], cr_type[v_ok]
        out_a = Parallel(n_jobs=a.jobs, verbose=0)(
            delayed(boot_ci_task)(ts_v, ct_v, P_draw[(lv, h, d)][v_ok], h, BOOT_SEED + d, a.boot)
            for lv, h, d in tasks_a)
        # ---- (b) split level: bootstrap interval + point estimate per hold-out split ----
        vb = [b for b in range(B) if held[b].any()]
        tasks_b = [(lv, int(h), b) for lv in LEVELS for h in HORIZONS for b in vb]
        out_b = Parallel(n_jobs=a.jobs, verbose=0)(
            delayed(boot_ci_task)(t_star[held[b]], cr_type[held[b]], pred[lv][int(h)][b][held[b]], h,
                                  BOOT_SEED + 500000 + b, a.boot)
            for lv, h, b in tasks_b)

        # ---- (c) subset level: the reference draw's (d=0) pooled predictions judged on a.subsets random 30% subsets ----
        #     subset masks built by the same construction as the released subsets: hold-out parts of split_7030(delta, SUBSET_SEED0 + m) (~30%);
     #     the share of subsets whose point estimate is inside the band is cross-checked against judging_set_results.json subset_judging_of_pooled.
        ref = {lv: {int(h): z[f"single_draw_{lv}_{int(h)}"].astype(float) for h in HORIZONS} for lv in LEVELS}
        delta = z["delta"].astype(float)
        sub_masks = []
        for m in range(a.subsets):
            _, te = split_7030(delta, SUBSET_SEED0 + m)
            sub_masks.append(np.asarray(te).astype(bool))
        tasks_c = [(lv, int(h), m) for lv in LEVELS for h in HORIZONS for m in range(a.subsets)]
        out_c = Parallel(n_jobs=a.jobs, verbose=0)(
            delayed(boot_ci_task)(t_star[sub_masks[m]], cr_type[sub_masks[m]], ref[lv][int(h)][sub_masks[m]], h,
                                  BOOT_SEED + 1000000 + m, a.boot)
            for lv, h, m in tasks_c)

        # ---- aggregate ----
        def agg(tasks, outs):
            res = {}
            for lv in LEVELS:
                for h in HORIZONS:
                    sel = [o for t, o in zip(tasks, outs) if t[0] == lv and t[1] == int(h)]
                    pts = np.array([o[0] if o[0] is not None else np.nan for o in sel], float)
                    ics = np.array([o[1] if o[1] is not None else np.nan for o in sel], float)
                    los = np.array([o[2] if o[2] is not None else np.nan for o in sel], float)
                    his = np.array([o[3] if o[3] is not None else np.nan for o in sel], float)
                    ci_ok = np.isfinite(los) & np.isfinite(his)
                    pt_ok = np.isfinite(pts) & np.isfinite(ics)
                    evaluable = ci_ok & pt_ok
                    n_excluded = len(sel) - int(evaluable.sum())
                    k = int(np.sum(evaluable & (los > BAND_LO) & (his < BAND_HI) & (ics <= ICI_MAX)))
                    n_e = int(evaluable.sum())
                    widths = (his - los)[ci_ok]
                    res[f"{lv}_slope{int(h)}"] = {
                        "n": len(sel), "n_evaluable": n_e, "n_excluded": n_excluded,
                        "pass_share": (float(k / n_e) if n_e >= MIN_N_VERDICT else None),
                        "pass_k": k, "wilson95": (wilson(k, n_e) if n_e >= MIN_N_VERDICT else None),
                        "median_ci_width": (float(np.median(widths)) if ci_ok.any() else None),
                        "point_slope_median": (float(np.median(pts[pt_ok])) if pt_ok.any() else None),
                        "point_ici_median": (float(np.median(ics[pt_ok])) if pt_ok.any() else None)}
            return res

        res_a = agg(tasks_a, out_a)
        res_b = agg(tasks_b, out_b)
        res_c = agg(tasks_c, out_c)

        # check 3: the split-level point-in-band share matches the released judging_set_results.json (cross-check on the same predictions)
        formal = json.loads(res_path.read_text())
        xcheck = {}
        for lv in LEVELS:
            for h in HORIZONS:
                ps = formal["results"][base]["per_split_holdout"].get(f"{lv}_slope{int(h)}", {})
                if "in_band_share" in ps:
                    pts = np.array([o[0] for t, o in zip(tasks_b, out_b) if t[0] == lv and t[1] == int(h)], float)
                    mine = float(np.mean((pts[np.isfinite(pts)] > BAND_LO) & (pts[np.isfinite(pts)] < BAND_HI)))
                    xcheck[f"{lv}_slope{int(h)}"] = {"formal": ps["in_band_share"], "rescore": mine,
                                                     "match": bool(abs(mine - ps["in_band_share"]) < 1e-9)}
        all_match = all(v["match"] for v in xcheck.values()) if xcheck else False
        if not xcheck:
            raise RuntimeError("xcheck produced no comparisons - judging_set_results.json structure changed?")

        # subset-level cross-check: the per-subset point-in-band share must match the released result file's subset_judging_of_pooled
        scheck = {}
        for lv in LEVELS:
            for h in HORIZONS:
                ps = formal["results"][base].get("subset_judging_of_pooled", {}).get(f"{lv}_slope{int(h)}", {})
                if "in_band_share" in ps:
                    pts = np.array([o[0] if o[0] is not None else np.nan
                                    for t, o in zip(tasks_c, out_c) if t[0] == lv and t[1] == int(h)], float)
                    mine = float(np.mean((pts[np.isfinite(pts)] > BAND_LO) & (pts[np.isfinite(pts)] < BAND_HI)))
                    scheck[f"{lv}_slope{int(h)}"] = {"formal": ps["in_band_share"], "rescore": mine,
                                                     "match": bool(abs(mine - ps["in_band_share"]) < 1e-9)}
        sub_match = all(v["match"] for v in scheck.values()) if scheck else False
        if not scheck:
            raise RuntimeError("subset xcheck produced no comparisons")

        summary = {
            "meta": {"generated": datetime.now().isoformat(timespec="seconds"), "base": base,
                     "n": int(n), "n_splits_valid": len(vb), "valid_splits": [int(b) for b in vb],
                     "n_draws": int(a.draws), "n_subsets": int(a.subsets), "boot": int(a.boot),
                     "rule": "pass = patient-bootstrap slope CI strictly within (0.6,1.5) AND point ICI <= 0.05 "
                             "(per-replicate rule of the cohort-size experiment, postprocess_figures._pass_share); "
                             "differs from judging_set single_draw_bootstrap, which used no ICI gate and reported "
                             "the bootstrap-median ICI",
                     "seeds": {"draw": "BOOT_SEED + d", "split": "BOOT_SEED + 500000 + b",
                               "subset": "BOOT_SEED + 1000000 + m",
                               "note": "same resample indices shared across the 6 (lv,h) tasks of one draw/split/subset (paired)"},
                     "verify_draw0_bitwise": True,
                     "xcheck_point_in_band_share_match": bool(all_match),
                     "xcheck_subset_point_in_band_share_match": bool(sub_match),
                     "xcheck_subset_detail": scheck},
            "draw_level_single_draw_pooled": res_a,
            "split_level_single_holdout": res_b,
            "subset_level_30pct_of_reference_draw": res_c}
        (outdir / f"posthoc_rescore_{base}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
        np.savez(outdir / f"posthoc_rescore_{base}.npz",
                 **{f"draw_{lv}_{int(h)}": np.array([ (o[0] if o[0] is not None else np.nan) for t, o in zip(tasks_a, out_a) if t[0]==lv and t[1]==int(h)]) for lv in LEVELS for h in HORIZONS},
                 **{f"drawlo_{lv}_{int(h)}": np.array([ (o[2] if o[2] is not None else np.nan) for t, o in zip(tasks_a, out_a) if t[0]==lv and t[1]==int(h)]) for lv in LEVELS for h in HORIZONS},
                 **{f"drawhi_{lv}_{int(h)}": np.array([ (o[3] if o[3] is not None else np.nan) for t, o in zip(tasks_a, out_a) if t[0]==lv and t[1]==int(h)]) for lv in LEVELS for h in HORIZONS},
                 **{f"split_{lv}_{int(h)}": np.array([ (o[0] if o[0] is not None else np.nan) for t, o in zip(tasks_b, out_b) if t[0]==lv and t[1]==int(h)]) for lv in LEVELS for h in HORIZONS},
                 **{f"splitlo_{lv}_{int(h)}": np.array([ (o[2] if o[2] is not None else np.nan) for t, o in zip(tasks_b, out_b) if t[0]==lv and t[1]==int(h)]) for lv in LEVELS for h in HORIZONS},
                 **{f"splithi_{lv}_{int(h)}": np.array([ (o[3] if o[3] is not None else np.nan) for t, o in zip(tasks_b, out_b) if t[0]==lv and t[1]==int(h)]) for lv in LEVELS for h in HORIZONS},
                 **{f"subset_{lv}_{int(h)}": np.array([ (o[0] if o[0] is not None else np.nan) for t, o in zip(tasks_c, out_c) if t[0]==lv and t[1]==int(h)]) for lv in LEVELS for h in HORIZONS},
                 **{f"subsetlo_{lv}_{int(h)}": np.array([ (o[2] if o[2] is not None else np.nan) for t, o in zip(tasks_c, out_c) if t[0]==lv and t[1]==int(h)]) for lv in LEVELS for h in HORIZONS},
                 **{f"subsethi_{lv}_{int(h)}": np.array([ (o[3] if o[3] is not None else np.nan) for t, o in zip(tasks_c, out_c) if t[0]==lv and t[1]==int(h)]) for lv in LEVELS for h in HORIZONS})

        print(f"\n== posthoc rescore: base={base}  (draw-0 bitwise verify OK; split xcheck {'OK' if all_match else 'MISMATCH'}; "
              f"subset xcheck {'OK' if sub_match else 'MISMATCH'}) ==")
        print(f"{'':16} | {'draws pass (168 ev)':>26} | {'splits pass (~50 ev)':>26} | {'subsets pass (~50 ev)':>26}")
        for lv in LEVELS:
            for h in HORIZONS:
                ra, rb, rc = res_a[f"{lv}_slope{int(h)}"], res_b[f"{lv}_slope{int(h)}"], res_c[f"{lv}_slope{int(h)}"]
                fa = f"{ra['pass_k']}/{ra['n_evaluable']} = {ra['pass_share']:.0%} [w {ra['median_ci_width']:.2f}]" \
                    if ra["pass_share"] is not None else "(n<20)"
                fb = f"{rb['pass_k']}/{rb['n_evaluable']} = {rb['pass_share']:.0%} [w {rb['median_ci_width']:.2f}]" \
                    if rb["pass_share"] is not None else "(n<20)"
                fc = f"{rc['pass_k']}/{rc['n_evaluable']} = {rc['pass_share']:.0%} [w {rc['median_ci_width']:.2f}]" \
                    if rc["pass_share"] is not None else "(n<20)"
                print(f"{lv+' @'+str(int(h)):16} | {fa:>26} | {fb:>26} | {fc:>26}")
        print(f"elapsed {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()

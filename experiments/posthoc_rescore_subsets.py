"""Post-hoc rescoring - subset level (same pass rule as posthoc_rescore.py; runs only the 30% subset level).

The pooled predictions of the reference draw (draw 0, already verified bit-for-bit by posthoc_rescore.py) are judged on
2,000 random 30% subsets built by the same construction as the released ones (hold-out parts of split_7030(delta, SUBSET_SEED0 + m)):
pass = the subset predictions have a patient-level bootstrap slope interval strictly inside (0.6, 1.5) and a point ICI <= 0.05
(seed BOOT_SEED + 1000000 + m; each task independent, parallel-deterministic).
Check: the share of subsets whose point estimate lies inside the band must match judging_set_results.json
subset_judging_of_pooled.in_band_share (cross-check of mask and metric reproduction); a mismatch raises.
Outputs: posthoc_rescore_subsets_{base}.json / .npz.
"""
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
from judging_set_experiment import BOOT_SEED, LEVELS, MIN_N_VERDICT, SUBSET_SEED0, HORIZONS  # noqa: E402
from posthoc_rescore import BAND_LO, BAND_HI, ICI_MAX, boot_ci_task, wilson  # noqa: E402
from src.validation import split_7030  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bases", default="fixed_penalty,reference")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=28)
    ap.add_argument("--subsets", type=int, default=2000)
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parents[1] / "results"))
    a = ap.parse_args()
    outdir = Path(a.outdir)

    for base in [b.strip() for b in a.bases.split(",") if b.strip()]:
        t0 = time.time()
        z = np.load(ROOT / "results" / f"judging_set_predictions_{base}.npz", allow_pickle=True)
        t_star = z["t_star"].astype(float)
        cr_type = z["cr_type"].astype(float)
        delta = z["delta"].astype(float)
        ref = {lv: {int(h): z[f"single_draw_{lv}_{int(h)}"].astype(float) for h in HORIZONS} for lv in LEVELS}

        masks = []
        ok_v = np.isfinite(ref[LEVELS[0]][int(HORIZONS[0])])   # as in the released runs: judge only on valid patients
        for m in range(a.subsets):
            _, te = split_7030(delta, SUBSET_SEED0 + m)        # te is an index array (~30%)
            te = te[ok_v[te]]
            mk = np.zeros(len(t_star), bool)
            mk[te] = True
            masks.append(mk)

        tasks = [(lv, int(h), m) for lv in LEVELS for h in HORIZONS for m in range(a.subsets)]
        outs = Parallel(n_jobs=a.jobs, verbose=0)(
            delayed(boot_ci_task)(t_star[masks[m]], cr_type[masks[m]], ref[lv][int(h)][masks[m]], h,
                                  BOOT_SEED + 1000000 + m, a.boot)
            for lv, h, m in tasks)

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
                ev = ci_ok & pt_ok
                k = int(np.sum(ev & (los > BAND_LO) & (his < BAND_HI) & (ics <= ICI_MAX)))
                n_e = int(ev.sum())
                res[f"{lv}_slope{int(h)}"] = {
                    "n": len(sel), "n_evaluable": n_e, "n_excluded": len(sel) - n_e,
                    "pass_share": (float(k / n_e) if n_e >= MIN_N_VERDICT else None),
                    "pass_k": k, "wilson95": (wilson(k, n_e) if n_e >= MIN_N_VERDICT else None),
                    "median_ci_width": (float(np.median((his - los)[ci_ok])) if ci_ok.any() else None),
                    "point_slope_median": (float(np.median(pts[pt_ok])) if pt_ok.any() else None),
                    "point_ici_median": (float(np.median(ics[pt_ok])) if pt_ok.any() else None)}

        # check: point-in-band share matches the released judging_set_results.json
        formal = json.loads((ROOT / "results" / "judging_set_results.json").read_text())
        scheck = {}
        for lv in LEVELS:
            for h in HORIZONS:
                ps = formal["results"][base]["subset_judging_of_pooled"][f"{lv}_slope{int(h)}"]
                pts = np.array([o[0] if o[0] is not None else np.nan
                                for t, o in zip(tasks, outs) if t[0] == lv and t[1] == int(h)], float)
                mine = float(np.mean((pts[np.isfinite(pts)] > BAND_LO) & (pts[np.isfinite(pts)] < BAND_HI)))
                scheck[f"{lv}_slope{int(h)}"] = {"formal": ps["in_band_share"], "rescore": mine,
                                                 "match": bool(abs(mine - ps["in_band_share"]) < 1e-9)}
        sub_match = all(v["match"] for v in scheck.values())
        assert sub_match, f"subset xcheck MISMATCH: {scheck}"

        summary = {"meta": {"generated": datetime.now().isoformat(timespec="seconds"), "base": base,
                            "n_subsets": int(a.subsets), "boot": int(a.boot),
                            "seed_mask": "SUBSET_SEED0 + m (same construction as the released single-draw pooled predictions)",
                            "seed_boot": "BOOT_SEED + 1000000 + m",
                            "rule": "pass = patient-bootstrap slope CI strictly within (0.6,1.5) AND point ICI <= 0.05",
                            "xcheck_subset_point_in_band_share_match": bool(sub_match)},
                   "subset_level_30pct_of_reference_draw": res}
        (outdir / f"posthoc_rescore_subsets_{base}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
        np.savez(outdir / f"posthoc_rescore_subsets_{base}.npz",
                 **{f"subset_{lv}_{int(h)}": np.array([(o[0] if o[0] is not None else np.nan) for t, o in zip(tasks, outs) if t[0] == lv and t[1] == int(h)]) for lv in LEVELS for h in HORIZONS},
                 **{f"subsetlo_{lv}_{int(h)}": np.array([(o[2] if o[2] is not None else np.nan) for t, o in zip(tasks, outs) if t[0] == lv and t[1] == int(h)]) for lv in LEVELS for h in HORIZONS},
                 **{f"subsethi_{lv}_{int(h)}": np.array([(o[3] if o[3] is not None else np.nan) for t, o in zip(tasks, outs) if t[0] == lv and t[1] == int(h)]) for lv in LEVELS for h in HORIZONS})

        print(f"\n== subsets: base={base} (subset-xcheck {'OK' if sub_match else 'MISMATCH'}) ==")
        for lv in LEVELS:
            for h in HORIZONS:
                v = res[f"{lv}_slope{int(h)}"]
                ps = v["pass_share"]
                print(f"  {lv+' @'+str(int(h)):12} {v['pass_k']:>4}/{v['n_evaluable']:<4}"
                      + (f" = {ps:.0%}  w={v['median_ci_width']:.2f}" if ps is not None else "  (n<20)"))
        print(f"elapsed {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

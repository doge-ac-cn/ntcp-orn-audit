#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bootstrap_events.py - post-hoc patient-level bootstrap for the cohort-size experiment (re-scoring only, no refitting),
run for every cohort size so that "does the slope interval fall inside the acceptance band" uses one convention across sizes
(the bootstrap built into the run covers the full-cohort size only).
Input: out-of-fold prediction npz files saved by events_calibration.py (keys idx|n{n}, unrepaired_24|n{n}, unrepaired_60|n{n}, affine_*, spline_*; shape (B, n)),
plus T* and event types rebuilt from the repository data with the same functions that events_calibration.py uses.
Per (size, repeat, level, horizon): patients are resampled with replacement n_boot times; each resample recomputes the IPCW slope and ICI; failed resamples are NaN.
Output: <stem>_bootall.npz with keys {lv}_slope{h}|n{n}_b{b} and {lv}_ici{h}|n{n}_b{b} (same naming as the in-run bootstrap); atomic write.
"""
import argparse
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
ROOT = Path(os.environ.get("ANALYSIS_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(ROOT))
from src.endpoints import reconstruct_competing_risk  # noqa: E402
from src.io import orn_columns, load_orn  # noqa: E402
from src.metrics import calibration_slope_citl, ici  # noqa: E402

SEED0 = 700000
LEVELS = ("unrepaired", "affine", "spline")
HORIZONS = ("24", "60")


def one(args):
    n_sub, b, idx, P, t_star, cr_type, n_boot = args
    warnings.filterwarnings("ignore")
    t0 = time.time()
    rng = np.random.RandomState(SEED0 + b + n_sub)
    j = rng.randint(0, len(idx), (n_boot, len(idx)))
    ts, ct = t_star[idx], cr_type[idx]
    out = {}
    for lv in LEVELS:
        for h in HORIZONS:
            p = P.get(f"{lv}_{h}")
            if p is None:
                continue
            risk = 1.0 - p                      # predicted event probability -> survival probability (same scoring as events_calibration.py)
            bs, bi = np.full(n_boot, np.nan), np.full(n_boot, np.nan)
            for ib in range(n_boot):
                jj = j[ib]
                try:
                    bs[ib], _c = calibration_slope_citl(ts[jj], ct[jj], risk[jj], float(h))
                except Exception:  # noqa: BLE001
                    pass
                try:
                    bi[ib] = ici(ts[jj], ct[jj], risk[jj], float(h))
                except Exception:  # noqa: BLE001
                    pass
            out[f"{lv}_slope{h}|n{n_sub}_b{b}"] = bs
            out[f"{lv}_ici{h}|n{n_sub}_b{b}"] = bi
    return out, round(time.time() - t0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", nargs="*", default=None, help="out-of-fold prediction npz (several allowed); default globs results/events_calibration_reference_k10*_predictions.npz")
    ap.add_argument("--nboot", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    here = Path(__file__).resolve().parents[1] / "results"
    files = [Path(f) for f in a.pred] if a.pred else sorted(here.glob("events_calibration_reference_k10*_predictions.npz"))
    if not files:
        print("no out-of-fold prediction npz found"); return
    raw = load_orn()
    rec = reconstruct_competing_risk(raw, orn_columns(raw))
    t_star = rec["cr_time"].to_numpy(float)
    cr_type = rec["cr_type"].map({"censor": 0, "ORN": 1, "death": 2}).to_numpy(int)

    out_path = files[0].with_name(files[0].name.replace("_predictions.npz", "_bootall.npz"))
    res = dict(np.load(out_path)) if out_path.exists() else {}
    done = {(int(k.split("|n")[1].split("_")[0]), int(k.split("_b")[1])) for k in res if k.startswith("unrepaired_slope60|")}
    tasks = []
    for f in files:
        z = np.load(f)
        sizes = sorted({int(k.split("|n")[1]) for k in z.files if k.startswith("idx|n")}, reverse=True)
        for n in sizes:
            idx_all = z[f"idx|n{n}"]
            B = idx_all.shape[0]
            for b in range(B):
                idx = idx_all[b]
                if (n, b) in done or not np.isfinite(idx).all():
                    continue
                P = {}
                for lv in LEVELS:
                    for h in HORIZONS:
                        key = f"{lv}_{h}|n{n}"
                        if key in z.files:
                            p = z[key][b]
                            if np.isfinite(p).all():
                                P[f"{lv}_{h}"] = p
                if "unrepaired_24" not in P and "unrepaired_60" not in P:
                    continue
                tasks.append((n, b, idx.astype(int), P, t_star, cr_type, a.nboot))
        print(f"{f.name}: sizes {sizes}", flush=True)
    print(f"bootstrap tasks: {len(tasks)}; n_boot {a.nboot}; jobs {a.jobs}", flush=True)
    t0 = time.time()
    n_done = 0
    with Parallel(n_jobs=a.jobs, return_as="generator_unordered") as parallel:
        for out, sec in parallel(delayed(one)(t) for t in tasks):
            if not res or any(k not in res for k in out):
                res.update(out)
            n_done += 1
            if n_done % 20 == 0 or n_done == len(tasks):
                tmp = Path(str(out_path) + ".tmp.npz")
                np.savez_compressed(tmp, **res)
                os.replace(tmp, out_path)
                print(f"   {n_done}/{len(tasks)}: {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"-> {out_path} ({len(res)} arrays)", flush=True)


if __name__ == "__main__":
    main()

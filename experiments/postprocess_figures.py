#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
postprocess_figures.py - aggregates the released result files into the manuscript figures 2-5, tables 3-4, and the numbers digest (numbers_digest.md).
Read-only inputs; no experiment output is modified; no bytecode cache.

Inputs (default directory --dir, i.e. next to this script):
  repeated_cv_variants.jsonl / repeated_cv_bootstrap.npz / repeated_cv_summary.json   repeated cross-validation of every variant on the fixed cohort
  events_calibration_reference_k10.jsonl                                      cohort-size experiment (reference survival model)
  events_calibration_binary_C1.0.jsonl / events_calibration_binary_Ctuned.jsonl  cohort-size experiment (fixed-window logistic; fixed penalty / tuned penalty)
  judging_set_results.json / judging_set_predictions_{base}.npz              judging-set experiment
Outputs (default --outdir = the repository figures/ directory):
  fig2_variants / fig3_leakage / fig4_cohort_size / fig5_judging (.png and .pdf)
  table3_variants.md, table4_repair.md, numbers_digest.md
  (the copies released with the repository live in results/supplementary/)

Interval conventions (same as the experiment scripts):
  - "fold-assignment range" = 2.5-97.5% of the point estimate when only the fold seeds change on the same cohort; not a confidence interval;
  - "patient bootstrap interval" = 2.5-97.5% of patient-level resamples with one repeat's out-of-fold predictions fixed; the bounds reported are the medians of the first repeats' interval bounds
    (excludes refitting variability and the variability from predictions sharing training data);
  - with fewer than 20 valid repeats no pass/fail is issued.
"""
import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(os.environ.get("ANALYSIS_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(ROOT))
from src.metrics import calibration_slope_citl  # noqa: E402

BAND = (0.6, 1.5)
ICI_MAX = 0.05
MIN_N_VERDICT = 20
R_BOOT = 10
SURV = ["reference", "fixed_penalty", "selection_within_train", "selection_leakage", "preprocessing_leakage", "fixed_penalty_subgroup", "stepwise_selection", "composite_pipeline"]
BIN = ["fixed_window_complete", "fixed_window_censored", "endpoint_ge2", "endpoint_ge3"]
LABEL = {
    "reference": "Reference model (Cox, lasso penalty)",
    "selection_within_train": "Selection within training sets",
    "selection_leakage": "Selection leakage",
    "preprocessing_leakage": "Preprocessing leakage",
    "fixed_penalty": "Fixed-penalty control (penalty at 0.4 quantile)",
    "fixed_penalty_subgroup": "Fixed-penalty control + subgroup terms",
    "stepwise_selection": "Stepwise selection",
    "composite_pipeline": "Composite pipeline",
    "fixed_window_complete": "Fixed window, complete case",
    "fixed_window_censored": "Fixed window, censored as event-free",
    "endpoint_ge2": "Endpoint threshold ≥ 2",
    "endpoint_ge3": "Endpoint threshold ≥ 3",
}
PAIRS = [("selection_leakage", "selection_within_train", "Selection leakage vs selection within training sets"),
         ("selection_leakage", "reference", "Selection leakage vs reference model"),
         ("selection_within_train", "reference", "Selection within training sets vs reference model"),
         ("preprocessing_leakage", "reference", "Preprocessing leakage vs reference model"),
         ("fixed_penalty", "reference", "Fixed-penalty control vs reference model"),
         ("fixed_penalty_subgroup", "fixed_penalty", "With vs without subgroup interaction terms"),
         ("composite_pipeline", "reference", "Composite pipeline vs reference model")]
C_SURV, C_BIN, C_ALT, C_GREY = "#1f4e79", "#c0504d", "#e8a040", "#777777"
SIZES = [1129, 800, 500, 300, 200, 150]
LEVELS = ("unrepaired", "affine", "spline")
LEVEL_LABEL = {"unrepaired": "Unrepaired", "affine": "Affine recalibration", "spline": "Spline recalibration"}
BASE_LABEL = {"fixed_penalty": "Fixed-penalty control (penalty at 0.4 quantile)",
              "reference": "Reference model"}
RC = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
      "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
      "xtick.labelsize": 6.8, "ytick.labelsize": 7}


# ----------------------------------------------------------------------------- utilities
def read_jsonl(path):
    rows = []
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except Exception:  # noqa: BLE001
                    continue
    return rows


def dedupe(rows, key):
    last = {}
    for r in rows:
        last[key(r)] = r
    return list(last.values())


def q(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return None
    a, b = np.percentile(v, [2.5, 97.5])
    return {"median": float(np.median(v)), "lo": float(a), "hi": float(b), "min": float(v.min()),
            "max": float(v.max()), "n": int(len(v))}


def mean_or_none(v):
    v = np.asarray(v, float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else None


def boot_summary(arrs):
    """Per-repeat bootstrap samples -> three summaries of the interval: median bounds / pooled percentiles / the lowest-numbered repeat's interval."""
    arrs = [np.asarray(a, float) for a in arrs]
    arrs = [a[np.isfinite(a)] for a in arrs]
    arrs = [a for a in arrs if len(a) >= 100]
    if not arrs:
        return None
    per = [np.percentile(a, [2.5, 97.5]) for a in arrs]
    pooled = np.concatenate(arrs)
    p = np.percentile(pooled, [2.5, 97.5])
    return {"median_bounds": [float(np.median([x[0] for x in per])), float(np.median([x[1] for x in per]))],
            "pooled": [float(p[0]), float(p[1])], "lowest_repeat": [float(per[0][0]), float(per[0][1])],
            "repeats": len(arrs), "resamples": int(len(pooled))}


def wilson(k, n):
    if n == 0:
        return None
    z = 1.959963984540054
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(c - hw), float(c + hw)]


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def f2(x):
    return "–" if x is None else f"{x:.2f}"


def fmt_ci(ci, nd=2):
    return "–" if ci is None else f"[{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def ci_of(s):
    return s["boot"]["median_bounds"] if (s and s.get("boot")) else None


def rng(s):
    return "–" if s is None else f"{s['lo']:.3f}–{s['hi']:.3f}"


def yes_no(flag, n):
    if flag is None or n < MIN_N_VERDICT:
        return "not assessed"
    return "yes" if flag else "no"


def ev_ok(n):
    return n >= MIN_N_VERDICT


# ----------------------------------------------------------------------------- repeated cross-validation of the variants
def metric_key(arm, kind, h):
    if arm in SURV:
        return {"disc": "unoc", "slope": "slope", "citl": "citl", "ici": "ici"}[kind] + h
    return {"disc": "auc_", "slope": "slope_", "citl": "citl_", "ici": "ici_"}[kind] + h


def load_cv(d):
    rows = dedupe([r for r in read_jsonl(d / "repeated_cv_variants.jsonl") if r.get("cfg") == "repeated_cv"],
                  lambda r: (r["arm"], r["r"]))
    by = {}
    for r in rows:
        if "error" not in r:
            by.setdefault(r["arm"], {})[r["r"]] = r
    bp = d / "repeated_cv_bootstrap.npz"
    boot = dict(np.load(bp)) if bp.exists() else {}
    meta = {}
    sp = d / "repeated_cv_summary.json"
    if sp.exists():
        meta = json.loads(sp.read_text()).get("meta", {})
    return by, boot, meta


def cv_stat(by, boot, arm, kind, h):
    key = metric_key(arm, kind, h)
    vals = [v[key] for v in by.get(arm, {}).values() if isinstance(v.get(key), (int, float))]
    s = q(vals)
    if s is None:
        return None
    s["mean"] = float(np.mean(np.asarray(vals, float)[np.isfinite(vals)]))
    arrs = [boot[f"{arm}|{key}|r{r}"] for r in sorted(by[arm]) if r < R_BOOT and f"{arm}|{key}|r{r}" in boot]
    s["boot"] = boot_summary(arrs)
    return s


def paired_stat(by, boot, a, b, kind, h):
    common = sorted(set(by.get(a, {})) & set(by.get(b, {})))
    key = metric_key(a, kind, h)
    common = [r for r in common if isinstance(by[a][r].get(key), (int, float)) and isinstance(by[b][r].get(key), (int, float))]
    dv = [by[a][r][key] - by[b][r][key] for r in common]
    dv = [z for z in dv if np.isfinite(z)]
    s = q(dv)
    if s is None:
        return None
    arrs = []
    for r in common:
        ka, kb = f"{a}|{key}|r{r}", f"{b}|{key}|r{r}"
        if r < R_BOOT and ka in boot and kb in boot:
            arrs.append(np.asarray(boot[ka], float) - np.asarray(boot[kb], float))
    s["boot"] = boot_summary(arrs)      # boot_summary gives median_bounds / pooled / lowest_repeat after filtering NaN
    s["mean"] = float(np.mean(dv))
    return s


def table3(by, boot):
    head = ("| Model | Horizon (months) | Discrimination [95% interval] | Slope [95% interval] | Calibration intercept | ICI [95% interval] |\n"
            "|---|---|---|---|---|---|\n"
            "| *(interval = patient-level bootstrap of fixed out-of-fold predictions, rescoring only; median of interval bounds over repeats)* | | | | | |\n")
    lines, data = [head], {}
    for arm in SURV + BIN:
        if arm not in by:
            continue
        disc = "Uno's C" if arm in SURV else "AUC"
        for h in ("24", "60"):
            d, s, c, i = (cv_stat(by, boot, arm, k, h) for k in ("disc", "slope", "citl", "ici"))
            if d is None:
                continue
            data[(arm, h)] = {"disc": d, "slope": s, "citl": c, "ici": i}
            if s is None:                                  # stepwise selection produces discrimination only
                lines.append(f"| {LABEL[arm]} | {h} | {f3(d['median'])} ({disc}) | - | - | - |")
                continue
            lines.append(f"| {LABEL[arm]} | {h} | {f3(d['median'])} ({disc}) {fmt_ci(ci_of(d))} "
                         f"| {f3(s['median'])} {fmt_ci(ci_of(s))} | {c['median']:+.2f} | {f3(i['median'])} {fmt_ci(ci_of(i), 3)} |")
    return "\n".join(lines), data


def fig2(by, boot, outdir):
    plt.rcParams.update(RC)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.1), gridspec_kw={"width_ratios": [1.0, 1.05]})
    ax = axes[0]
    arms = [a for a in SURV + BIN if a in by and a != "stepwise_selection"]
    pts_xy = {}
    id_off = {"fixed_penalty_subgroup": (4, -9), "endpoint_ge3": (5, -9)}      # per-arm nudges to avoid overlapping markers
    dup = {"preprocessing_leakage", "composite_pipeline"}                             # coincides with the reference / selection-leakage; merged into the "≈" labels
    for k, arm in enumerate(arms, 1):
        d, s = cv_stat(by, boot, arm, "disc", "60"), cv_stat(by, boot, arm, "slope", "60")
        if d is None or s is None:
            continue
        col, mk = (C_SURV, "o") if arm in SURV else (C_BIN, "s")
        xd, yd = ci_of(d) or [d["median"]] * 2, ci_of(s) or [s["median"]] * 2
        ax.plot(xd, [s["median"]] * 2, color=col, lw=1, alpha=0.45)
        ax.plot([d["median"]] * 2, yd, color=col, lw=1, alpha=0.45)
        ax.plot(d["median"], s["median"], mk, color=col, ms=5.5, label=f"{k}  {LABEL[arm]}")
        pts_xy[arm] = (d["median"], s["median"], k)
    ax.axhspan(BAND[0], BAND[1], color="grey", alpha=0.10, lw=0)
    ax.axhline(1.0, color="black", lw=0.8, ls=":")
    for arm, (x0, y0, k) in pts_xy.items():
        if arm in dup:
            continue
        ax.annotate(str(k), (x0, y0), xytext=id_off.get(arm, (4, 3)), textcoords="offset points",
                    fontsize=5.6, color="#1a1a1a")
    for tag, a1, a2, dx, dy, ha in (("1 ≈ 5", "reference", "preprocessing_leakage", -34, -12, "right"),
                                    ("4 ≈ 7", "selection_leakage", "composite_pipeline", 9, 6, "left")):
        if a1 in pts_xy and a2 in pts_xy:
            x0, y0 = pts_xy[a1][0], pts_xy[a1][1]
            ax.annotate(tag, (x0, y0), xytext=(dx, dy), textcoords="offset points", ha=ha,
                        fontsize=5.6, color="#5a5a5a", style="italic")
    ax.set_xlabel("Discrimination at 60 months (Uno's C or AUC)")
    ax.set_ylabel("Calibration slope at 60 months")
    ax.set_title("(a) Discrimination versus calibration slope")
    ax = axes[1]
    for j, h in enumerate(("24", "60")):
        off = (j - 0.5) * 0.36
        for k, arm in enumerate(arms):
            i = cv_stat(by, boot, arm, "ici", h)
            if i is None:
                continue
            col = C_SURV if arm in SURV else C_BIN
            ci = ci_of(i) or [i["median"]] * 2
            ax.plot(ci, [k + off] * 2, color=col, lw=1.2, alpha=0.4 + 0.6 * j)
            ax.plot(i["median"], k + off, "o" if j == 0 else "s", color=col, ms=4, mfc="white" if j == 0 else col)
    ax.axvline(ICI_MAX, color="grey", lw=0.8, ls="--")
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([LABEL[a] for a in arms], fontsize=6.8)
    ax.invert_yaxis()
    ax.set_xlabel("Integrated calibration index")
    ax.set_title("(b) Integrated calibration index by model")
    hs = [ax.plot([], [], "o", mfc="white", color="black", ms=4, label="24 months")[0],
          ax.plot([], [], "s", color="black", ms=4, label="60 months")[0]]
    fig.legend(hs, ["24 months", "60 months"], frameon=False, loc="lower left", bbox_to_anchor=(0.5, 0.0), ncol=2)
    h1, l1 = axes[0].get_legend_handles_labels()
    h1 = h1[:len(arms)]
    fig.legend(h1, l1, frameon=False, loc="lower left", bbox_to_anchor=(0.0, -0.005), ncol=2, fontsize=6.3)
    fig.tight_layout(w_pad=2.5, rect=(0, 0.2, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"fig2_variants.{ext}", dpi=400, bbox_inches="tight")
    plt.close(fig)


def fig3(by, boot, outdir):
    plt.rcParams.update(RC)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.5), sharey=True)
    specs = [("disc", "(a) Uno's C"), ("slope", "(b) Calibration slope"), ("ici", "(c) Integrated calibration index")]
    stats = {}
    for ax, (kind, title) in zip(axes, specs):
        for y, (a, b, lab) in enumerate(PAIRS):
            s = paired_stat(by, boot, a, b, kind, "60")
            stats[(a, b, lab, kind)] = s
            if s is None:
                continue
            ax.plot([s["lo"], s["hi"]], [y, y], color="grey", lw=3.5, alpha=0.35, solid_capstyle="butt")
            if s["boot"]:
                ax.plot(s["boot"]["median_bounds"], [y, y], color=C_SURV, lw=1.4)
            ax.plot(s["mean"], y, "D", color=C_SURV, ms=4.5)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(title)
    axes[0].set_yticks(range(len(PAIRS)))
    axes[0].set_yticklabels([p[2] for p in PAIRS], fontsize=6.8)
    axes[0].invert_yaxis()
    fig.text(0.5, -0.01, "Paired difference at 60 months (first model minus second model); diamond = mean over repeats, "
             "line = 95% patient-level bootstrap interval, grey band = 2.5–97.5% across fold assignments",
             ha="center", fontsize=7)
    fig.tight_layout(w_pad=1.0)
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"fig3_leakage.{ext}", dpi=400, bbox_inches="tight")
    plt.close(fig)
    return stats


# ----------------------------------------------------------------------------- cohort-size experiment
def _boot_read(path, prefix, b_ok, suffix=""):
    """Per-repeat 2.5-97.5% intervals from a bootstrap npz: returns {b: (lo, hi)}; repeats with fewer than 100 finite resamples are excluded. Key = prefix + str(b) + suffix."""
    if not Path(path).exists():
        return {}
    z = np.load(path)
    out = {}
    for k in z.files:
        if k.startswith(prefix) and k.endswith(suffix):
            b = int(k[len(prefix):len(k) - len(suffix) if suffix else None])
            if b in b_ok:
                v = np.asarray(z[k], float)
                v = v[np.isfinite(v)]
                if len(v) >= 100:
                    out[b] = (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return out


def _boot_summary(per):
    """Summary of per-repeat intervals: median bounds, the smallest-b interval, number of repeats."""
    if not per:
        return None
    b0 = min(per)
    return {"median_bounds": [float(np.median([c[0] for c in per.values()])), float(np.median([c[1] for c in per.values()]))],
            "lowest_b": b0, "lowest_b_ci": [per[b0][0], per[b0][1]], "repeats": len(per)}


def _pass_share(per, ici_pt):
    """Applies the acceptance rule per repeat: the patient-bootstrap 95% slope interval inside (0.6, 1.5), and that repeat's point ICI <= 0.05.
    Returns the number of judgeable repeats, the share with the slope interval inside the band, and the share meeting both; shares are None when judgeable < 20 (the caller lists counts without a conclusion)."""
    keys = [b for b in per if isinstance(ici_pt.get(b), (int, float)) and np.isfinite(ici_pt[b])]
    if not keys:
        return None
    s_in = [bool(per[b][0] > BAND[0] and per[b][1] < BAND[1]) for b in keys]
    ok = [s and ici_pt[b] <= ICI_MAX for s, b in zip(s_in, keys)]
    enough = len(keys) >= MIN_N_VERDICT
    return {"n": len(keys), "slope_inside": float(np.mean(s_in)) if enough else None,
            "pass": float(np.mean(ok)) if enough else None}


def load_events(d):
    p = d / "events_calibration_reference_k10.jsonl"
    rows = dedupe([r for r in read_jsonl(p) if r.get("cfg") == "reference_k10"], lambda r: (r["n_sub"], r["b"])) if p.exists() else []
    ball = d / "events_calibration_reference_k10_bootall.npz"       # post-hoc per-size patient-level bootstrap (bootstrap_events.py)
    bfull = d / "events_calibration_reference_k10_boot.npz"         # the in-run bootstrap (full-cohort size only)
    out = {}
    for n in sorted({r["n_sub"] for r in rows}, reverse=True):
        allr = [r for r in rows if r["n_sub"] == n]
        ok = [r for r in allr if "error" not in r]
        est = [r for r in ok if not (r.get("degenerate_24") or r.get("degenerate_60"))]
        full = [r for r in est if not r.get("inner_fail")]
        N = len(allr)
        bad = N - len(est)
        src = {"unrepaired": est, "r0same": full, "affine": full, "spline": full}
        lv_key = {"unrepaired": "unrepaired", "r0same": "unrepaired", "affine": "affine", "spline": "spline"}     # r0same = the unrepaired model on the repeats where every inner fold succeeded
        LVS = ("unrepaired", "r0same", "affine", "spline")
        bset = {lv: {r["b"] for r in src[lv]} for lv in LEVELS}
        ici_pt = {lv: {h: {r["b"]: r.get(f"{lv}_ici{h}") for r in src[lv]} for h in ("24", "60")} for lv in LEVELS}
        per = {lv: {h: (_boot_read(ball, f"{lv}_slope{h}|n{n}_b", bset[lv]) or
                         (_boot_read(bfull, f"{lv}_slope{h}|b", bset[lv]) if n == 1129 else {})) for h in ("24", "60")}
               for lv in LEVELS}
        out[n] = {
            "N": N, "failed": N - len(ok), "degenerate": len(ok) - len(est), "bad": bad, "bad_wilson": wilson(bad, N),
            "estimable": bool(N > 0 and bad / N < 1 / 3),
            "ev60_median": float(np.median([r["ev60"] for r in ok])) if ok else None,
            "disc": q([r["unrepaired_unoc60"] for r in est if "unrepaired_unoc60" in r]),
            "slope": {lv: {h: q([r[f"{lv_key[lv]}_slope{h}"] for r in src[lv] if f"{lv_key[lv]}_slope{h}" in r]) for h in ("24", "60")}
                      for lv in LVS},
            "ici": {lv: {h: q([r[f"{lv_key[lv]}_ici{h}"] for r in src[lv] if f"{lv_key[lv]}_ici{h}" in r]) for h in ("24", "60")}
                    for lv in LVS},
            "ici_mean": {lv: {h: mean_or_none([r[f"{lv}_ici{h}"] for r in src[lv] if f"{lv}_ici{h}" in r]) for h in ("24", "60")}
                         for lv in LEVELS},
            "ici_nan_share": {lv: {h: (float(np.mean([0.0 if isinstance(r.get(f"{lv}_ici{h}"), (int, float)) and np.isfinite(r[f"{lv}_ici{h}"]) else 1.0
                                                      for r in src[lv]])) if src[lv] else None)
                               for h in ("24", "60")} for lv in LEVELS},
            "boot": {lv: {h: _boot_summary(per[lv][h]) for h in ("24", "60")} for lv in LEVELS},
            "pass": {lv: {h: _pass_share(per[lv][h], ici_pt[lv][h]) for h in ("24", "60")} for lv in LEVELS},
            "n_est": len(est), "n_full": len(full),
            "spline_diag": ({"beta_max_median_60": float(np.median([r["spline_beta_max_60"] for r in ok if isinstance(r.get("spline_beta_max_60"), (int, float))])),
                         "separated_share": float(np.mean([((r.get("spline_separated_folds_60") or 0) + (r.get("spline_separated_folds_24") or 0)) > 0
                                                           for r in ok if isinstance(r.get("spline_beta_max_60"), (int, float))])),
                         "n_with_diag": int(sum(1 for r in ok if isinstance(r.get("spline_beta_max_60"), (int, float)))),
                         "r2r_slope60_median": (float(np.median([r["r2r_slope60"] for r in ok if isinstance(r.get("r2r_slope60"), (int, float))]))
                                                if any(isinstance(r.get("r2r_slope60"), (int, float)) for r in ok) else None)})
                        if any(isinstance(r.get("spline_beta_max_60"), (int, float)) for r in ok) else None,
            "outer_tuned": sum(1 for r in ok if r.get("alpha_outer") == "tuned"),
            "outer_ladder": sorted({str(r.get("alpha_outer")) for r in ok}),
            "inner_failed_folds": int(sum(r.get("inner_fail", 0) for r in ok)),
            "sat60_median": float(np.median([r["sat_base_60"] for r in ok])) if ok else None,
        }
        if n == 1129 and len(full) == len(est):
            out[n]["slope"]["r0same"] = None
    return out


def load_binary(d, tag):
    """tag: 'C1.0' or 'Ctuned'. Keys = (horizon, cohort size)."""
    p = d / f"events_calibration_binary_{tag}.jsonl"
    bpath = d / f"events_calibration_binary_{tag}_boot.npz"
    rows = dedupe([r for r in read_jsonl(p) if r.get("cfg") == f"binary_{tag}"], lambda r: (r["n_sub"], r["b"], r["h"])) if p.exists() else []
    out = {}
    for h in ("24", "60"):
        sel = [r for r in rows if r["h"] == float(h)]
        for n in sorted({r["n_sub"] for r in sel}, reverse=True):
            allr = [r for r in sel if r["n_sub"] == n]
            ok = [r for r in allr if "error" not in r]
            full = [r for r in ok if not r.get("inner_fail")]
            N = len(allr)
            src = {"unrepaired": ok, "affine": full, "spline": full}
            evs = [r["events"] for r in allr if "events" in r]
            per = {lv: _boot_read(bpath, f"{lv}_slope|n{n}_b", {r["b"] for r in src[lv]}, f"_h{h}") for lv in LEVELS}
            ici_pt = {lv: {r["b"]: r.get(f"{lv}_ici") for r in src[lv]} for lv in LEVELS}
            out[(h, n)] = {
                "N": N, "fitted": len(ok),
                "too_few": sum(1 for r in allr if "TooFewEvents" in r.get("error", "")), "bad": N - len(ok),
                "bad_wilson": wilson(N - len(ok), N),
                "events_median": float(np.median(evs)) if evs else None,
                "disc": q([r["unrepaired_auc"] for r in ok if "unrepaired_auc" in r]),
                "slope": {lv: q([r[f"{lv}_slope"] for r in src[lv] if f"{lv}_slope" in r]) for lv in LEVELS},
                "ici": {lv: q([r[f"{lv}_ici"] for r in src[lv] if f"{lv}_ici" in r]) for lv in LEVELS},
                "ici_mean": {lv: mean_or_none([r[f"{lv}_ici"] for r in src[lv] if f"{lv}_ici" in r]) for lv in LEVELS},
                "n_full": len(full), "C_median": float(np.median([r["C_selected_median"] for r in ok if "C_selected_median" in r]))
                if any("C_selected_median" in r for r in ok) else None,
                "estimable": bool(N > 0 and (N - len(ok)) / N < 1 / 3),
                "ici_nan_share": float(np.mean([0.0 if isinstance(r.get("unrepaired_ici"), (int, float)) and np.isfinite(r["unrepaired_ici"]) else 1.0
                                                for r in ok])) if ok else None,
                "boot": {lv: _boot_summary(per[lv]) for lv in LEVELS},
                "pass": {lv: _pass_share(per[lv], ici_pt[lv]) for lv in LEVELS},
            }
    return out


def _series(src, n, kind, what, h="60", lv="unrepaired"):
    """One statistic of one cohort size; None = that size has no reportable value.
    what = 'bad' (not-estimable share, Wilson interval) / 'disc' (discrimination, range across repeats) / 'slope' (slope: patient-level bootstrap interval
    plus the range across repeats; lv selects the repair level) / 'pass' (share of repeats judged acceptable; lv selects the repair level). Not-estimable sizes report only bad and disc."""
    e = src.get(n) if kind == "surv" else src.get((h, n))
    if e is None:
        return None
    if what == "bad":
        return None if e["bad_wilson"] is None else {"m": e["bad"] / e["N"], "lo": e["bad_wilson"][0], "hi": e["bad_wilson"][1]}
    if what == "pass":
        pv = e.get("pass", {}).get(lv)
        pv = pv.get(h) if (kind == "surv" and pv) else pv
        return {"m": pv["pass"], "n": pv["n"]} if (pv and pv["pass"] is not None) else None
    if not e.get("estimable", True) and what != "disc":
        return None
    if what == "disc":
        s = e["disc"]
    else:
        s = e[what][lv][h] if kind == "surv" else e[what][lv]
    if s is None:
        return None
    b = (e.get("boot") or {}).get(lv)
    b = b.get(h) if (kind == "surv" and b) else b
    if b and what == "slope":
        return {"m": s["median"], "lo": b["median_bounds"][0], "hi": b["median_bounds"][1], "rlo": s["lo"], "rhi": s["hi"], "from_boot": True}
    return {"m": s["median"], "lo": s["lo"], "hi": s["hi"], "rlo": s["lo"], "rhi": s["hi"], "from_boot": False}


def fig4(ev, b10, bcv, outdir, h="60"):
    plt.rcParams.update(RC)
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.9), sharex=True)
    xs = np.arange(len(SIZES))
    C_AFF = "#7b5aa6"   # reference model + affine recalibration ((c) only)
    series = [("Reference model (Cox, lasso penalty)", ev, "surv", C_SURV, "o", "-", "unrepaired"),
              ("Fixed-window logistic, fixed penalty (C = 1)", b10, "bin", C_BIN, "s", "-", "unrepaired"),
              ("Fixed-window logistic, penalty by inner cross-validation", bcv, "bin", C_ALT, "^", "--", "unrepaired"),
              ("Reference model after affine recalibration", ev, "surv", C_AFF, "D", "--", "affine")]
    not_est = [i for i, n in enumerate(SIZES) if n in ev and not ev[n]["estimable"]]
    not_est_bin = [i for i, n in enumerate(SIZES)
                   if any((h, n) in src and not src[(h, n)].get("estimable", True) for src in (b10, bcv))]
    specs = [("disc", "(a) Discrimination"), ("slope", "(b) Calibration slope"),
             ("pass", "(c) Meeting the acceptance criterion"), ("bad", "(d) Could not be evaluated")]
    for ax, (what, title) in zip(axes, specs):
        for lab, src, kind, col, mk, ls, lv in series:
            if not src:
                continue
            if lv != "unrepaired" and what != "pass":
                continue                     # recalibration curves appear in (c) only
            pts = [(i, _series(src, n, kind, what, h, lv=lv)) for i, n in enumerate(SIZES)]
            pts = [(i, v) for i, v in pts if v is not None]
            if not pts:
                continue
            i = np.array([p[0] for p in pts])
            m = np.array([p[1]["m"] for p in pts])
            if what == "pass":
                ax.plot(i, m, mk, color=col, ls=ls, lw=1.1, ms=4, label=lab)
                continue
            lo = np.array([p[1]["lo"] for p in pts])
            hi = np.array([p[1]["hi"] for p in pts])
            if what == "slope":
                rlo = np.array([p[1]["rlo"] for p in pts])          # range across repeats: thin light line
                rhi = np.array([p[1]["rhi"] for p in pts])
                for a0, b0, c0, d0 in zip(i, rlo, rhi, i):
                    ax.plot([a0, a0], [b0, c0], color=col, lw=0.6, alpha=0.28)
            ax.errorbar(i, m, yerr=[np.clip(m - lo, 0, None), np.clip(hi - m, 0, None)], fmt=mk, color=col, ls=ls, lw=1.1, ms=4,
                        capsize=2, label=lab)
            if what == "slope" and kind == "surv":
                for i0 in not_est:           # not-estimable sizes: x drawn at the bottom of (b), white core avoids confusion with whiskers
                    ax.plot(i0, 0.06, "x", color="white", ms=8, mew=4)
                    ax.plot(i0, 0.06, "x", color=C_SURV, ms=8, mew=1.6)
        if what == "slope":
            ax.axhspan(BAND[0], BAND[1], color="grey", alpha=0.10, lw=0)
            ax.axhline(1.0, color="black", lw=0.8, ls=":")
            ax.set_ylim(0, 1.6)
        if what == "pass":
            ax.set_ylim(-0.03, 1.03)
            ax.set_yticks([0, 0.5, 1.0])
        if what == "bad":
            ax.set_ylim(0, 1.02)
            ax.set_yticks([0, 0.5, 1.0])
        if what == "disc":
            ax.set_ylim(0.5, 0.85)
        for i0 in sorted(set(not_est) | set(not_est_bin)):
            ax.axvspan(i0 - 0.5, i0 + 0.5, color="grey", alpha=0.08, lw=0)
        ax.set_title(title)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(n) for n in SIZES], rotation=40, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.5, len(SIZES) - 0.5)
        ax.set_xlabel("Cohort size (patients)")
    from matplotlib.lines import Line2D
    hs4 = [Line2D([], [], color=col, marker=mk, ls=ls, ms=4, label=lab)
           for lab, src, kind, col, mk, ls, lv in series if lv == "unrepaired" or True]
    fig.legend(hs4, [h.get_label() for h in hs4], frameon=False, fontsize=5.9,
               loc="lower left", bbox_to_anchor=(0.0, -0.02), ncol=2)
    fig.tight_layout(w_pad=0.6, rect=(0, 0.10, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"fig4_cohort_size.{ext}", dpi=400, bbox_inches="tight")
    plt.close(fig)


def per_split_slopes(z):
    """Recomputes each split's slope from the per-patient hold-out predictions (cross-checks judging_set_results.json's per_split_holdout)."""
    held = z["held"]
    t_star, cr_type = z["t_star"], z["cr_type"]
    out = {}
    for h in ("24", "60"):
        for lv in LEVELS:
            sl = np.full(held.shape[0], np.nan)
            P = z[f"{lv}_{h}"]
            for b in range(held.shape[0]):
                m = held[b]
                if m.any():
                    sl[b] = calibration_slope_citl(t_star[m], cr_type[m], P[b][m], float(h))[0]
            out[(lv, h)] = sl
    return out


def fig5(res, persplit, ev, outdir, h="60", suffix=""):
    """Figure 5: (a)(b) two judging designs of the same models + (c) recalibration slopes across cohort sizes."""
    plt.rcParams.update(RC)
    bases = [b for b in ("fixed_penalty", "reference") if b in res]
    if not bases:
        return
    fig, axes = plt.subplots(1, len(bases) + 1, figsize=(7.2, 3.5),
                             gridspec_kw={"width_ratios": [1.0] * len(bases) + [1.5]})
    axes = np.atleast_1d(axes)
    for bi, base in enumerate(bases):
        ax, r = axes[bi], res[base]
        col = C_SURV if base == "fixed_penalty" else C_ALT
        for li, lv in enumerate(LEVELS):
            y = li
            sl = np.asarray(persplit.get(base, {}).get((lv, h), []), float)
            sl = sl[np.isfinite(sl)]
            if len(sl) >= 3:
                lo, hi = np.percentile(sl, [2.5, 97.5])
                ax.plot([sl.min(), sl.max()], [y, y], color=col, lw=0.7, alpha=0.35)
                ax.plot([lo, hi], [y, y], color=col, lw=1.4)
                ax.plot(np.median(sl), y, "|", color=col, ms=11, mew=2.2)
            sd = (r.get("single_draw") or {}).get(f"{lv}_slope{h}") or {}
            if sd.get("range_2.5_97.5"):
                ax.plot(sd["range_2.5_97.5"], [y + 0.16, y + 0.16], color=col, lw=1.0, ls=":")
            pb = (r.get("single_draw_bootstrap") or {}).get(f"{lv}_slope{h}") or {}
            if pb.get("ci95"):
                ax.plot(pb["ci95"], [y, y], color=col, lw=5, alpha=0.28, solid_capstyle="butt")
            ax.plot(r["ensemble_pooled"][f"{lv}_slope{h}"], y, "D", mfc="white", mec=col, mew=1.1, ms=5, color=col)
            sb = (r.get("subset_judging_of_pooled") or {}).get(f"{lv}_slope{h}") or {}
            if sb.get("range_2.5_97.5"):
                ax.plot(sb["range_2.5_97.5"], [y - 0.16, y - 0.16], color=col, lw=1.1, ls="--")
        ax.axvspan(BAND[0], BAND[1], color="grey", alpha=0.12, lw=0)
        ax.axvline(1.0, color="black", lw=0.8, ls=":")
        ax.set_yticks(range(len(LEVELS)))
        ax.set_yticklabels([LEVEL_LABEL[l] for l in LEVELS] if bi == 0 else [])
        ax.set_ylim(len(LEVELS) - 0.5, -0.5)
        ax.set_xlim(0, 2.4)
        ax.set_xlabel(f"Calibration slope at {h} months")
        ax.set_title("(a) Fixed-penalty control" if base == "fixed_penalty" else "(b) Reference model")
    ax = axes[-1]
    if ev:
        ns = [n for n in SIZES if n in ev]
        for lv, col, lab in (("unrepaired", C_GREY, "Unrepaired"), ("affine", C_SURV, "Affine recalibration"),
                             ("spline", C_BIN, "Spline recalibration")):
            pts = []
            for i, n in enumerate(ns):
                s = ev[n]["slope"][lv][h]
                if s is None or (lv != "unrepaired" and not ev[n]["estimable"]):
                    continue
                lo, hi = s["lo"], s["hi"]
                if ev[n].get("boot") and ev[n]["boot"].get(lv, {}).get(h):
                    lo, hi = ev[n]["boot"][lv][h]["median_bounds"]      # patient bootstrap interval (out-of-fold predictions fixed, re-scored only)
                pts.append((i, (s["median"], lo, hi), not ev[n]["estimable"]))
            if not pts:
                continue
            i = np.array([x[0] for x in pts])
            m, lo, hi = (np.array([x[1][k] for x in pts]) for k in range(3))
            ax.errorbar(i, m, yerr=[np.clip(m - lo, 0, None), np.clip(hi - m, 0, None)], fmt="o", color=col, lw=0, ms=4,
                        capsize=2, label=lab)
            hv = np.array([x[2] for x in pts])
            if hv.any():
                ax.plot(i[hv], m[hv], "x", color=col, ms=9, mew=1.6)
        ax.set_xticks(np.arange(len(ns)))
        ax.set_xticklabels([str(n) for n in ns], rotation=40, ha="right", rotation_mode="anchor")
        ax.axhspan(BAND[0], BAND[1], color="grey", alpha=0.10, lw=0)
        ax.axhline(1.0, color="black", lw=0.8, ls=":")
        ax.set_ylim(0, 1.75)
        ax.set_xlim(-0.5, len(ns) - 0.5)
        ax.set_xlabel("Cohort size (patients)")
        ax.set_title("(c) Cross-fitted pooled judging")
        ax.legend(frameon=False, loc="upper right", ncol=1, fontsize=6.2, handlelength=1.2)
    hs = [axes[0].plot([], [], color="black", lw=1.4)[0], axes[0].plot([], [], color="black", lw=5, alpha=0.28)[0],
          axes[0].plot([], [], "D", mfc="white", color="black", ms=5)[0],
          axes[0].plot([], [], color="black", lw=1.0, ls=":")[0],
          axes[0].plot([], [], color="black", lw=1.1, ls="--")[0],
          axes[0].plot([], [], "|", color="black", ms=10, mew=2)[0], axes[0].plot([], [], color="black", lw=0.7, alpha=0.35)[0]]
    fig.legend(hs, ["Single hold-out: 2.5–97.5% range of slope over splits",
                    "Single-draw pooled (first draw): 95% bootstrap interval",
                    "Ensemble pooled slope (per-patient mean; descriptive only)",
                    "Single-draw pooled: 2.5–97.5% range over 200 draws",
                    "Same pooled predictions on 30% subsets: range",
                    "Single hold-out: median", "Single hold-out: full span"],
               frameon=False, loc="lower left", bbox_to_anchor=(0.0, -0.01), ncol=2, fontsize=6.2)
    fig.tight_layout(w_pad=1.2, rect=(0, 0.17, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"fig5_judging{suffix}.{ext}", dpi=400, bbox_inches="tight")
    plt.close(fig)


def table4(res, persplit):
    head = ("| Base rule | Horizon (months) | Repair | Single hold-out: median [2.5–97.5% range] | splits with slope in band | "
            "Single-draw pooled: median of draws [range] | ref-draw slope [95% interval] | pooled pass | "
            "Same predictions on 30% subsets: median [range] | subsets with slope in band |\n"
            "|---|---|---|---|---|---|---|---|---|---|\n"
            "| *(single-draw pooled = one held-out prediction per patient, each from a different split - single fitted models, "
            "full cohort; pass = the 95% patient-bootstrap interval of the reference draw lies within (0.6, 1.5). "
            "Ensemble pooled = per-patient mean over repeats (an ensemble); descriptive, reported in the numbers sheet.)* | | | | | | | | | |")
    lines, data = [head], {}
    for base in res:
        r = res[base]
        for h in ("24", "60"):
            for lv in LEVELS:
                pb = (r.get("single_draw_bootstrap") or {}).get(f"{lv}_slope{h}") or {}
                sb = (r.get("subset_judging_of_pooled") or {}).get(f"{lv}_slope{h}") or {}
                sd = (r.get("single_draw") or {}).get(f"{lv}_slope{h}") or {}
                sl = np.asarray(persplit.get(base, {}).get((lv, h), []), float)
                sl = sl[np.isfinite(sl)]
                n = int(len(sl))
                d = {"n_splits": n,
                     "single_median": float(np.median(sl)) if n else None,
                     "single_min": float(sl.min()) if n else None,
                     "single_max": float(sl.max()) if n else None,
                     "single_in_band": float(np.mean((sl > BAND[0]) & (sl < BAND[1]))) if n else None,
                     "single_range": None, "single_range_inside": None}
                if n >= MIN_N_VERDICT:
                    lo, hi = np.percentile(sl, [2.5, 97.5])
                    d["single_range"] = [float(lo), float(hi)]
                    d["single_range_inside"] = bool(lo > BAND[0] and hi < BAND[1])
                d.update({"draws_median": sd.get("median"), "draws_range": sd.get("range_2.5_97.5"),
                          "draws_n": sd.get("n_draws"),
                          "pooled": (r.get("single_draw_ref_slope") or {}).get(f"{lv}_slope{h}"),
                          "pooled_ci": pb.get("ci95"), "pooled_n_boot": pb.get("n_boot_ok", 0),
                          "n_valid_splits": r.get("n_valid_splits", r.get("B", 0)),
                          "pooled_inside": pb.get("inside_band"),
                          "subsets_median": sb.get("median"), "subsets_range": sb.get("range_2.5_97.5"),
                          "subsets_in_band": sb.get("in_band_share"), "subsets_n": sb.get("n_subsets", 0),
                          "subsets_range_inside": sb.get("range_inside_band")})
                data[(base, h, lv)] = d
                single = "not assessed" if n < MIN_N_VERDICT else pct(d["single_in_band"])
                subs = "not assessed" if sb.get("n_subsets", 0) < MIN_N_VERDICT else pct(d["subsets_in_band"])
                lines.append(f"| {BASE_LABEL[base]} | {h} | {LEVEL_LABEL[lv]} | {f3(d['single_median'])} {fmt_ci(d['single_range'])} "
                             f"| {single} | {f3(d['draws_median'])} {fmt_ci(d['draws_range'])} (n={d['draws_n'] or 0}) "
                             f"| {f3(d['pooled'])} {fmt_ci(d['pooled_ci'])} | "
                             f"{yes_no(d['pooled_inside'], min(d['pooled_n_boot'], d['n_valid_splits']))} "
                             f"| {f3(d['subsets_median'])} {fmt_ci(d['subsets_range'])} | {subs} |")
    return "\n".join(lines), data


# ----------------------------------------------------------------------------- numbers digest
def pct(x):
    return "–" if x is None else f"{x:.0%}"


def f4(x):
    return "–" if x is None else f"{x:.4f}"


def stat_str(s):
    if s is None:
        return "-"
    return (f"{s['median']:.3f} (range {s['lo']:.3f}–{s['hi']:.3f}; min {s['min']:.2f} max {s['max']:.2f}; n={s['n']})")


def numbers_sheet(t3d, pstats, ev, b10, bcv, t4d, meta, res=None):
    res = res or {}
    L = ["# Numbers digest (numbers_digest)", "",
         "Conventions: median = median of the per-repeat point estimates; [ ] = a patient-level bootstrap 95% interval with the out-of-fold predictions fixed and re-scored only"
         "(medians of the first repeats' interval bounds; excludes refitting variability, so intervals are slightly narrow);"
         '"range" = 2.5–97.5% across repeats, not a confidence interval; **the full-cohort size (n=1,129) is not subsampled, so its "range" only reflects fold-assignment noise (about 0.03 wide),'
         "the main text uses that size's patient bootstrap interval**; with fewer than 20 valid repeats no pass/fail is issued.", "",
         "## Manuscript Table 3 / Figure 2: all models (repeated cross-validation on the fixed cohort)", ""]
    for (arm, h), s in t3d.items():
        d, sl, c, i = s["disc"], s["slope"], s["citl"], s["ici"]
        if sl is None:
            L.append(f"- {LABEL[arm]} @{h}: discrimination {d['median']:.3f} {fmt_ci(ci_of(d))} (fold-assignment range {rng(d)}, n={d['n']}); no calibration metrics")
            continue
        ci = ci_of(sl)
        verdict = ("-" if (ci is None or not ev_ok(d['n'])) else
                   ("pass" if (ci[0] > BAND[0] and ci[1] < BAND[1] and i['mean'] <= ICI_MAX) else "fail"))
        why = ("-" if ci is None else
               (("slope interval inside the band" if (ci[0] > BAND[0] and ci[1] < BAND[1]) else "slope interval outside the band") +
                ("" if i['mean'] <= ICI_MAX else "; mean ICI > 0.05")))
        L.append(f"- {LABEL[arm]} @{h}: discrimination {d['median']:.3f} {fmt_ci(ci_of(d))} (fold-assignment range {rng(d)}, n={d['n']}); "
                 f"slope {sl['median']:.3f} {fmt_ci(ci_of(sl))} (range {rng(sl)}); intercept {c['median']:+.2f} (intercept of the same weighted logistic fit as the slope); "
                 f"ICI median {i['median']:.3f}, mean {i['mean']:.3f} {fmt_ci(ci_of(i), 3)} (range {rng(i)}); "
                 f"acceptance rule (slope bootstrap interval inside 0.6-1.5 and mean ICI <= 0.05): {verdict} ({why})")
    L += ["", "## Manuscript Figure 3: paired same-fold differences of the contrasts (60 months; first minus second)", ""]
    for (a, b, lab, kind), s in pstats.items():
        if s is None:
            continue
        name = {"disc": "C", "slope": "slope", "ici": "ICI"}[kind]
        L.append(f"- {lab} - {name}: same-fold mean {s['mean']:+.4f} {fmt_ci(ci_of(s), 3)} "
                 f"(fold-assignment range of the difference {s['lo']:+.4f}-{s['hi']:+.4f}, n={s['n']})")
    if ev:
        L += ["", "## Manuscript Figure 4 / Figure 5c: cohort-size experiment (reference survival model, cross-fitted pooled judging; 60 months)", ""]
        for n in SIZES:
            if n not in ev:
                continue
            e = ev[n]
            disc = f"{e['disc']['median']:.3f} (range {rng(e['disc'])})" if e["disc"] else "-"
            ici = ", ".join(f"{lab} {f4(e['ici_mean'][lv]['60'])}" for lv, lab in
                            (("unrepaired", "unrepaired"), ("affine", "after affine recalibration"), ("spline", "after spline recalibration")))
            boot_s = ""
            if e.get("boot") and e["boot"].get("unrepaired", {}).get("60"):
                boot_s = "; patient bootstrap interval @60: " + "; ".join(
                    f"{lab} {fmt_ci(e['boot'][lv]['60']['median_bounds'])}" for lv, lab in
                    (("unrepaired", "unrepaired"), ("affine", "after affine"), ("spline", "after spline")) if e["boot"].get(lv, {}).get("60"))
            same = ""
            if e["slope"].get("r0same"):
                same = f"; unrepaired model on the same repeats (all inner folds successful) {stat_str(e['slope']['r0same']['60'])}"
            # spline separation diagnostics and ridge sensitivity
            rd = e.get("spline_diag")
            spline_diag = ""
            if rd:
                spline_diag = (f"; spline map coefficient max|beta| median {f4(rd['beta_max_median_60'])} (60 months), "
                           f"repeats in the separation regime {rd['separated_share']:.0%} (repeats with diagnostics {rd['n_with_diag']})"
                           + (f"; ridge sensitivity (lambda=1) spline slope@60 median {f3(rd['r2r_slope60_median'])}"
                              if rd.get("r2r_slope60_median") is not None else ""))
            L.append(f"- n={n} (median events within 60 months {e['ev60_median']:.0f}; repeats {e['N']}): not estimable {e['bad']}/{e['N']} = {e['bad'] / max(e['N'], 1):.0%} "
                     f"(Wilson {fmt_ci(e['bad_wilson'])}; fit failures {e['failed']}, numerically degenerate {e['degenerate']}); "
                     f"{'estimable' if e['estimable'] else 'not estimable'}; outer tuned step used in {e['outer_tuned']}/{e['N']}, outer folds with inner failures {e['inner_failed_folds']}; "
                     f"C@60 median {disc}; slope@60 unrepaired {stat_str(e['slope']['unrepaired']['60'])}{same}; affine recalibration {stat_str(e['slope']['affine']['60'])}; "
                     f"spline recalibration {stat_str(e['slope']['spline']['60'])}; ICI@60 mean: {ici}; "
                     f"share of NaN ICI @60: " + ", ".join(f"{lab} {e['ici_nan_share'][lv]['60']:.0%}" for lv, lab in
                                                                   (("unrepaired", "unrepaired"), ("affine", "after affine"), ("spline", "after spline")) if e['ici_nan_share'][lv]['60'] is not None)
                     + spline_diag + boot_s)
    if b10 or bcv:
        L += ["", "## Manuscript Figure 4: cohort-size experiment (fixed-window logistic; 60 months)", ""]
        for tag, src in (("C = 1.0", b10), ("C chosen by inner CV", bcv)):
            for (h, n), e in sorted(src.items(), reverse=True):
                disc = f"{e['disc']['median']:.3f} (range {rng(e['disc'])})" if e["disc"] else "-"
                L.append(f"- {tag}, h={h}, n={n} (median in-window events {f2(e['events_median'])}): not estimable {e['bad']}/{e['N']} "
                         f"(Wilson {fmt_ci(e['bad_wilson'])}); {'estimable' if e['estimable'] else 'not estimable (share >= 1/3)'}; "
                         f"AUC median {disc}; slope {stat_str(e['slope']['unrepaired'])}; "
                         f"affine recalibration {stat_str(e['slope']['affine'])}; ICI mean: unrepaired {f4(e['ici_mean']['unrepaired'])}, after affine {f4(e['ici_mean']['affine'])}"
                         + (f"; share of NaN ICI {e['ici_nan_share']:.0%}" if e.get('ici_nan_share') is not None else ""))
    L += ["", "## Manuscript Figure 4: per-size patient bootstrap intervals and the share of repeats judged to have acceptable calibration (60 months)", "",
          "Conventions: each repeat holds its out-of-fold predictions fixed and resamples patients with replacement; the slope 95% interval is taken; the interval shown = median of the repeats interval bounds (excludes refitting variability);"
          "pass share = share of repeats whose slope interval lies in (0.6, 1.5) and whose point ICI <= 0.05 (counts only, no conclusion, when judgeable repeats < 20).", ""]
    LVA = (("unrepaired", "unrepaired"), ("affine", "after affine recalibration"), ("spline", "after spline recalibration"))
    if ev:
        for n in SIZES:
            if n not in ev or not ev[n]["estimable"]:
                continue
            parts = []
            for lv, lab in LVA:
                b, pv = ev[n]["boot"].get(lv, {}).get("60"), ev[n]["pass"].get(lv, {}).get("60")
                if not b:
                    continue
                parts.append(f"{lab}: slope {f3(ev[n]['slope'][lv]['60']['median'] if ev[n]['slope'][lv]['60'] else None)} "
                             f"{fmt_ci(b['median_bounds'])}" + (", no point ICI" if pv is None else
                             (f", no pass conclusion (judgeable {pv['n']} < {MIN_N_VERDICT})" if pv["pass"] is None else
                              f", pass {pct(pv['pass'])} (slope interval inside band {pct(pv['slope_inside'])}; judgeable {pv['n']})")))
            if parts:
                L.append(f"- reference survival model n={n}: " + "; ".join(parts))
    for tag, src in (("fixed-window logistic C = 1.0", b10), ("fixed-window logistic, C chosen by inner CV", bcv)):
        for (h, n), e in sorted(src.items(), reverse=True):
            if h != "60" or not e.get("estimable", True):
                continue
            parts = []
            for lv, lab in LVA:
                b, pv = e["boot"].get(lv), e["pass"].get(lv)
                if not b:
                    continue
                parts.append(f"{lab}: slope {f3(e['slope'][lv]['median'] if e['slope'][lv] else None)} {fmt_ci(b['median_bounds'])}"
                             + ("" if pv is None else
                                (f", no pass conclusion (judgeable {pv['n']} < {MIN_N_VERDICT})" if pv["pass"] is None else
                                 f", pass {pct(pv['pass'])} (judgeable {pv['n']})")))
            if parts:
                L.append(f"- {tag} n={n}: " + "; ".join(parts))
    L += ["", "## Manuscript Figure 5 / Table 4: three judging designs of the same models", "",
          "Judged objects and conventions: (1) single hold-out = one single model on about 50 judging events; (2b) single-draw pooled = each patient randomly picks one held-out prediction"
          "(single models, about 168 judging events on the full cohort) = the main pass/fail convention; (2) ensemble = the linear average of about 90 predictions per patient,"
          "**an ensemble, not any single model**; descriptive only, no pass/fail; (3) identical predictions to (2b), differing only in the number of judging events.", ""]
    for (base, h, lv), d in t4d.items():
        r = res.get(base, {})
        ens = r.get("ensemble_pooled", {})
        epb = (r.get("ensemble_pooled_bootstrap") or {}).get(f"{lv}_slope{h}") or {}
        L.append(f"- {BASE_LABEL[base]} @{h} {LEVEL_LABEL[lv]}: "
                 f"single hold-out (single model, about 50 judging events) median {f3(d['single_median'])}, range {fmt_ci(d['single_range'])} "
                 f"(min {f2(d['single_min'])} max {f2(d['single_max'])}; share of single slopes inside the band {pct(d['single_in_band'])}; n={d['n_splits']}); "
                 f"single-draw pooled (single models, full cohort; the main pass/fail convention) median slope over 200 draws {f3(d['draws_median'])} "
                 f"range {fmt_ci(d['draws_range'])}; reference draw (d=0) slope {f3(d['pooled'])} 95% interval {fmt_ci(d['pooled_ci'])} (ICI "
                 f"{f4((r.get('single_draw_bootstrap') or {}).get(f'{lv}_slope{h}', {}).get('ici_median'))}; interval inside band: "
                 f"{yes_no(d['pooled_inside'], min(d['pooled_n_boot'], d['n_valid_splits']))}); "
                 f"the same predictions on 30% subsets median {f3(d['subsets_median'])}, "
                 f"range {fmt_ci(d['subsets_range'])} (share of single slopes inside the band {pct(d['subsets_in_band'])}; n={d['subsets_n']}); "
                 f"ensemble convention (descriptive, no verdict) slope {f3(ens.get(f'{lv}_slope{h}'))} {fmt_ci(epb.get('ci95'))}")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path(__file__).resolve().parents[1] / "results"))
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    d = Path(a.dir)
    outdir = Path(a.outdir) if a.outdir else Path(__file__).resolve().parents[1] / "figures"
    outdir.mkdir(parents=True, exist_ok=True)

    by, boot, meta = load_cv(d)
    t3, t3d = table3(by, boot)
    GEN = "<!-- Generated by experiments/postprocess_figures.py from the released result files. -->\n\n"
    (outdir / "table3_variants.md").write_text(GEN + t3 + "\n")
    fig2(by, boot, outdir)
    pstats = fig3(by, boot, outdir)
    ev = load_events(d)
    b10, bcv = load_binary(d, "C1.0"), load_binary(d, "Ctuned")
    fig4(ev, b10, bcv, outdir)
    res, persplit = {}, {}
    jp = d / "judging_set_results.json"
    if jp.exists():
        res = json.loads(jp.read_text()).get("results", {})
        for base in res:
            pz = d / f"judging_set_predictions_{base}.npz"
            if pz.exists():
                persplit[base] = per_split_slopes(np.load(pz))
    t4, t4d = table4(res, persplit)
    (outdir / "table4_repair.md").write_text(GEN + t4 + "\n")
    fig5(res, persplit, ev, outdir)
    fig5(res, persplit, ev, outdir, h="24", suffix="_24mo")
    sheet = numbers_sheet(t3d, pstats, ev, b10, bcv, t4d, meta, res)
    ens_lines = ["", "## Ensemble effect of pooled predictions (judging-set experiment; descriptive only)", ""]
    for base, r in res.items():
        for key, dd in (r.get("ensemble_diagnostic") or {}).items():
            ens_lines.append(f"- {BASE_LABEL[base]} {key}: within-patient SD of single-model predictions (median) {f4(dd.get('single_within_patient_sd_median'))}; "
                             f"across-patient SD: single-model mean {f4(dd.get('single_across_patient_sd_mean'))} / pooled {f4(dd.get('pooled_across_patient_sd'))}; "
                             f"pooled slope - mean per-split slope {f3(dd.get('pooled_slope_minus_mean_single_slope'))}; "
                             f"valid splits {r.get('n_valid_splits')}")
    (outdir / "numbers_digest.md").write_text(GEN + sheet + "\n".join(ens_lines) + "\n")
    print(t3)
    print()
    print(t4)
    print(f"-> {outdir}")


if __name__ == "__main__":
    main()

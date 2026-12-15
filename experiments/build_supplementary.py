"""build_supplementary.py - assemble the supplementary-materials package.

Products (written to --outdir, default: the repository figures/ directory):
  figS1_judging_24mo.png/.pdf      the 24-month judging figure (a copy of fig5_judging_24mo.png, recomputed by postprocess_figures)
  figS2_calibration_curves.png/pdf 60-month calibration curves (reference model, fixed-penalty control, complete-case fixed window;
                                   same spline recipe as src.metrics.ipcw_case_control and ici, returning the curve instead of a scalar;
                                   degenerate separation fits raise and are skipped with a warning, the same semantics as ici's NaN discard)
  figS3_net_benefit.png/pdf        decision curves: reference model at 24 / 60 months (survival_dca over the full threshold grid;
                                   "Treat all" is normalised on the same evaluable n_eff as the model curves - one common scale),
                                   both panels draw the other six time-to-event arms as thin grey lines (stepwise_selection is discrimination-only and is not drawn)
  supplementary_tables.json        machine-readable: missing data per covariate (S1), net benefit (S2), band sensitivity (S3), migration (S4), per-size (S5)
  supplementary_tables.md          markdown rendering of the same (as referenced by the manuscript's supplementary materials)

All inputs are existing data / products; no model is refitted:
  raw data (src.io.load_orn) -> S1 missing data per covariate
  repeated_cv_predictions.npz (pooled out-of-fold predictions of the first repeat) + judging_set_predictions_fixed_penalty.npz (t_star/cr_type) -> S2/S3
  repeated_cv_summary.json -> S2 net benefit at the three thresholds
  repeated_cv_bootstrap.npz (bootstrap slope arrays of the first 10 repeats) -> S3, manuscript-Table-3 side
  posthoc_rescore_{fixed_penalty,reference}.npz, posthoc_rescore_subsets_{fixed_penalty,reference}.npz -> S3, manuscript-Table-4 side
  results/second_cohort_migration.json -> S4 migration
  events_calibration_reference_k10.jsonl (via postprocess_figures.load_events) -> S5 per-size
Determinism: only RandomState (fixed seeds) for sampling order; bit-for-bit reproducible; no network; writes only its output directory."""
import argparse
import json
import os
import shutil
import sys
import warnings
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parents[1] / "results"   # result files directory
ROOT = Path(os.environ.get("ANALYSIS_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from src.io import load_orn, orn_columns  # noqa: E402
from src.metrics import ipcw_case_control  # noqa: E402
from sklearn.preprocessing import SplineTransformer  # noqa: E402
from src.metrics import _wlogistic, survival_dca  # noqa: E402
from postprocess_figures import load_events  # noqa: E402

RC = {"font.family": "DejaVu Sans", "font.size": 7}
C_SURV, C_BIN, C_ALT, C_GREY = "#1f4e79", "#c0504d", "#e08214", "#7a7a7a"
ARMS12 = ["reference", "fixed_penalty", "selection_within_train", "selection_leakage", "preprocessing_leakage", "fixed_penalty_subgroup", "composite_pipeline",
          "fixed_window_complete", "fixed_window_censored", "endpoint_ge2", "endpoint_ge3"]            # stepwise_selection is discrimination-only; no net benefit / calibration
ARMLAB = {"reference": "Reference model", "fixed_penalty": "Fixed-penalty control",
          "selection_within_train": "Selection within training sets", "selection_leakage": "Selection leakage",
          "preprocessing_leakage": "Preprocessing leakage", "fixed_penalty_subgroup": "Fixed-penalty control + subgroup terms",
          "composite_pipeline": "Composite pipeline", "fixed_window_complete": "Fixed window, complete case",
          "fixed_window_censored": "Fixed window, censored as event-free",
          "endpoint_ge2": "Endpoint threshold ≥ 2", "endpoint_ge3": "Endpoint threshold ≥ 3"}


def cal_curve(t_star, cr_type, s_surv, h, n_knots=4, n_grid=200, already_p=False):
    """Same recipe as src.metrics.ici, returning (p_pred_grid, p_cal_grid); used for the calibration-curve figure.
    s_surv: survival arms pass survival probabilities S(h) (1-S taken as the predicted event probability); binary arms pass event probabilities (already_p=True).
    Difference from ici: ici returns NaN (verdict discarded) when var(p_cal)<1e-8 or ICI>0.5; this function raises ValueError on the same degeneracy, and the caller skips and logs the skip."""
    keep, yv, w = ipcw_case_control(t_star, cr_type, h)
    arr = np.asarray(s_surv, float)[keep]
    p_pred = np.clip(arr if already_p else 1.0 - arr, 1e-4, 1 - 1e-4)
    fin = np.isfinite(p_pred) & np.isfinite(yv.astype(float)) & np.isfinite(w)
    if fin.sum() < 50:
        raise ValueError(f"cal_curve: only {int(fin.sum())} evaluable patients at h={h}")
    p_pred, yv2, w2 = p_pred[fin], yv[fin], w[fin]
    z = np.log(p_pred / (1 - p_pred))
    st = SplineTransformer(n_knots=n_knots, degree=3, include_bias=False)
    Zs = st.fit_transform(z.reshape(-1, 1))
    bs = _wlogistic(Zs, yv2, w2)
    zg = np.linspace(np.percentile(z, 1), np.percentile(z, 99), n_grid)
    Zg = st.transform(zg.reshape(-1, 1))
    pg = 1.0 / (1.0 + np.exp(-np.clip(np.column_stack([np.ones(len(Zg)), Zg]) @ bs, -30, 30)))
    pg = np.clip(pg, 0, 1)
    if float(np.var(pg)) < 1e-8 or float(np.mean(np.abs(pg - 1/(1+np.exp(-zg)))) ) > 0.5:
        raise ValueError("cal_curve: degenerate calibration curve (separation regime)")
    return 1.0 / (1.0 + np.exp(-zg)), pg          # x = predicted event probability, y = calibrated probability


def s1_missing():
    """Missing data per raw source column of the 63 modelling covariates; Unknown counts as missing."""
    df = load_orn()
    cols = ["Age", "Gender", "Smoking status", "Smoking Pack-Years", "HPV/P16 +Ve",
            "Tumor site group", "T Stage", "N Stage", "Chemotherapy",
            "Postop RT vs. Definitive RT", "Pre-RT dental extractions", "Mandible volume (cc)",
            "V5Gy", "D99.5%"] + [c for c in df.columns if c.startswith("V") or c.startswith("D")]
    cols = list(dict.fromkeys(c for c in cols if c in df.columns))
    rows = []
    for c in cols:
        v = df[c]
        n_miss = int(v.isna().sum())
        if v.dtype == object:
            n_miss += int((v.astype(str).str.strip().str.lower() == "unknown").sum())
        rows.append({"covariate": c, "n_missing": n_miss,
                     "pct_missing": round(100.0 * n_miss / len(df), 1)})
    rows.sort(key=lambda r: -r["n_missing"])
    return rows


def calibration_curves_s2(pred_base, t_star, cr_type, outdir):
    arms = [("reference", C_SURV, False), ("fixed_penalty", C_BIN, False), ("fixed_window_complete", C_ALT, True)]
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    plt.rcParams.update(RC)
    for arm, col, already_p in arms:
        key = f"{arm}|p60" if already_p else f"{arm}|S60"
        s60 = np.asarray(pred_base[key], float)              # main already took the first repeat
        try:
            zg, pg = cal_curve(t_star, cr_type, s60, 60, already_p=already_p)
        except ValueError as e:
            print(f"  [warn] figS2: {arm} skipped ({e})")
            continue
        ax.plot(zg, pg, color=col, lw=1.2, label=ARMLAB[arm])
    ax.plot([0, 1], [0, 1], color="black", lw=0.8, ls=":")
    ax.set_xlabel("Predicted probability of ORN by 60 months")
    ax.set_ylabel("Calibrated probability (IPCW-weighted spline)")
    ax.set_xlim(0, 0.8); ax.set_ylim(0, 0.8)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax.set_title("Calibration curves at 60 months (cross-fitted pooled predictions, first repeat)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"figS2_calibration_curves.{ext}", dpi=400, bbox_inches="tight")
    plt.close(fig)


def net_benefit_s3(pred_base, t_star, cr_type, summary, outdir):
    thr = np.arange(0.02, 0.51, 0.01)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, h, key in zip(axes, ("24", "60"), ("S24", "S60")):
        s60 = np.asarray(pred_base["reference|S60" if h == "60" else "reference|S24"], float)
        nb = survival_dca(s60, t_star, cr_type, float(h), thresholds=thr)
        ts = sorted(nb)
        ax.plot(ts, [nb[t]["all"] for t in ts], color="black", lw=0.9, ls="--", label="Treat all")
        ax.plot(ts, [nb[t]["model"] for t in ts], color=C_SURV, lw=1.3, label="Reference model")
        for arm in ARMS12[1:]:
            if f"{arm}|{key}" not in pred_base:
                print(f"  [warn] figS3: {arm}@{h} skipped (no saved prediction)")
                continue
            nbx = survival_dca(np.asarray(pred_base[f"{arm}|{key}"], float), t_star, cr_type, float(h), thresholds=thr)
            ax.plot(ts, [nbx[t]["model"] for t in ts], color=C_GREY, lw=0.6, alpha=0.55)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel("Threshold probability")
        ax.set_title(f"({chr(97 + ('24', '60').index(h))}) {h} months")
    axes[0].set_ylabel("Net benefit")
    axes[1].legend(frameon=False, fontsize=6.4, loc="upper right")
    fig.tight_layout(w_pad=1.0)
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"figS3_net_benefit.{ext}", dpi=400, bbox_inches="tight")
    plt.close(fig)
    # table: 12 models x 2 horizons x 10/20/30%
    rows = []
    for arm in ARMS12 + ["stepwise_selection"]:
        m = summary["arms"].get(arm, {}).get("metrics", {})
        for h in ("24", "60"):
            r = {"model": ARMLAB.get(arm, "Stepwise selection"), "horizon": h}
            for t in (10, 20, 30):
                v = m.get(f"nb{t}_{h}")
                r[f"nb{t}"] = None if v is None else round(float(v["median"]), 3)
            rows.append(r)
    return rows


def band_sensitivity(clean_boot, posthoc_dirs, summary):
    """Band sensitivity: share of slope intervals inside the band, band (0.6, 1.5) vs (0.7, 1.3).
    Table-3 side = whether the medians of the first 10 repeats' bootstrap endpoints fall inside the band; Table-4 side = per draw/split/subset share of intervals inside the band (ICI condition not included; stated as such)."""
    z = np.load(clean_boot)
    arms = ["reference", "fixed_penalty", "selection_within_train", "selection_leakage", "preprocessing_leakage", "fixed_penalty_subgroup", "composite_pipeline",
            "fixed_window_complete", "fixed_window_censored", "endpoint_ge2", "endpoint_ge3"]
    rows_t3 = []
    bin_arms = {"fixed_window_complete", "fixed_window_censored", "endpoint_ge2", "endpoint_ge3"}
    for arm in arms:
        for h in (24, 60):
            key = f"{arm}|slope_{h}" if arm in bin_arms else f"{arm}|slope{h}"
            meds = []
            for r in range(10):
                k = f"{key}|r{r}"
                if k not in z:
                    continue
                v = np.asarray(z[k], float); v = v[np.isfinite(v)]
                if len(v) < 100:
                    continue
                meds.append((np.percentile(v, 2.5), np.percentile(v, 97.5)))
            if len(meds) < 3:
                print(f"  [warn] S3 band: {arm}@{h} skipped (only {len(meds)} bootstrapped repeats)")
                continue
            lo = float(np.median([a for a, b in meds])); hi = float(np.median([b for a, b in meds]))
            ici_ok = True   # the ICI condition is independent of the band; noted separately in the table
            rows_t3.append({"model": ARMLAB.get(arm, arm), "horizon": h,
                            "lo_lenient": round(lo, 3), "hi_lenient": round(hi, 3),
                            "in_06_15": bool(lo > 0.6 and hi < 1.5 and ici_ok),
                            "in_07_13": bool(lo > 0.7 and hi < 1.3 and ici_ok)})
    rows_t4 = []
    for base, lab in (("fixed_penalty", "Fixed-penalty control"), ("reference", "Reference model")):
        d = posthoc_dirs[base]
        for lv, repair in (("unrepaired", "Unrepaired"), ("affine", "Affine recalibration"), ("spline", "Spline recalibration")):
            for h in (24, 60):
                for unit, pre in (("draws (168 events)", "draw"), ("splits (about 50 events)", "split"),
                                  ("30% subsets (about 50 events)", "subset")):
                    lo = np.asarray(d.get(f"{pre}lo_{lv}_{h}", np.array([])), float)
                    hi = np.asarray(d.get(f"{pre}hi_{lv}_{h}", np.array([])), float)
                    ok = np.isfinite(lo) & np.isfinite(hi)
                    if ok.sum() < 20:
                        print(f"  [warn] S3 band: {base}/{lv}@{h} {unit} skipped (n={int(ok.sum())})")
                        continue
                    lo, hi = lo[ok], hi[ok]
                    rows_t4.append({"base": lab, "repair": repair, "horizon": h, "unit": unit,
                                    "n": int(ok.sum()),
                                    "share_lenient": round(float(np.mean((lo > 0.6) & (hi < 1.5))), 3),
                                    "share_strict": round(float(np.mean((lo > 0.7) & (hi < 1.3))), 3)})
    return rows_t3, rows_t4


def s5_migration():
    data = json.loads((ROOT / "results/second_cohort_migration.json").read_text())
    rows = []
    for x in data:
        rows.append({"endpoint": x["endpoint"], "n": x["ref_n"],
                     "ref_c_mean": round(x["ref_c2_mean"], 3),
                     "ref_c_ci": [round(x["ref_c2_ci"][0], 3), round(x["ref_c2_ci"][1], 3)],
                     "selection_leakage_delta": round(x["selection_leakage_delta_mean"], 4),
                     "selection_leakage_ci": [round(x["selection_leakage_delta_ci"][0], 4), round(x["selection_leakage_delta_ci"][1], 4)],
                     "preprocessing_leakage_delta": round(x["preprocessing_leakage_delta_mean"], 4),
                     "preprocessing_leakage_ci": [round(x["preprocessing_leakage_delta_ci"][0], 4), round(x["preprocessing_leakage_delta_ci"][1], 4)]})
    return rows


def per_size_table(ev):
    rows = []
    for n in sorted(ev):
        e = ev[n]
        for h in ("60",):
            ev_med = e.get("ev60_median", None)
            rows.append({"size": n, "events_median": ("-" if ev_med is None else round(float(ev_med))),
                         "n_evaluable": e.get("n_est", None),
                         "disc_median": (round(e["disc"]["median"], 3) if e.get("disc") else None),
                         "slope_unrepaired": (round(e["slope"]["unrepaired"][h]["median"], 3) if e["slope"].get("unrepaired", {}).get(h) else None),
                         "pass_unrepaired": (e["pass"]["unrepaired"][h]["pass"] if e["pass"].get("unrepaired", {}).get(h) else None),
                         "pass_affine": (e["pass"]["affine"][h]["pass"] if e["pass"].get("affine", {}).get(h) else None),
                         "fallback": (e.get("N", 0) - e.get("outer_tuned", e.get("N", 0)))})
    return rows


def md_tables(s1, nb, bt3, bt4, s5mig, s6):
    out = []
    out += ["### Supplementary Table S1. Missing data per input covariate (1,129 patients)", "",
            "| Covariate | n missing | % missing |", "|---|---|---|"]
    out += [f"| {r['covariate']} | {r['n_missing']} | {r['pct_missing']} |" for r in s1]
    out += ["", "### Supplementary Table S2. Decision-curve net benefit at 10%, 20% and 30% thresholds (cross-fitted pooled judging)", "",
            "| Model | Horizon (months) | NB at 10% | NB at 20% | NB at 30% |", "|---|---|---|---|---|"]
    out += [f"| {r['model']} | {r['horizon']} | " + " | ".join("-" if r[k] is None else f"{r[k]:.3f}" for k in ("nb10", "nb20", "nb30")) + " |" for r in nb]
    out += ["", "### Supplementary Table S3. Band sensitivity: share of intervals strictly inside the band, per judging unit", "",
            "Slope-interval condition only; the ICI condition of Section 2.4 is unchanged by the band and is not restated here.", "",
            "**Table 3 side (cross-fitted pooled judging; median of the 10 bootstrapped repeats' bounds)**", "",
            "| Model | Horizon (months) | Slope interval [2.5%, 97.5%] | In (0.6, 1.5) | In (0.7, 1.3) |", "|---|---|---|---|---|"]
    out += [f"| {r['model']} | {r['horizon']} | {r['lo_lenient']}, {r['hi_lenient']} | "
            f"{'yes' if r['in_06_15'] else 'no'} | {'yes' if r['in_07_13'] else 'no'} |" for r in bt3]
    out += ["", "**Table 4 side (share of units meeting the slope-interval condition)**", "",
            "| Base model | Repair | Horizon | Unit | n | In (0.6, 1.5) | In (0.7, 1.3) |", "|---|---|---|---|---|---|---|"]
    out += [f"| {r['base']} | {r['repair']} | {r['horizon']} | {r['unit']} | {r['n']} | "
            f"{r['share_lenient']:.0%} | {r['share_strict']:.0%} |" for r in bt4]
    out += ["", "### Supplementary Table S4. Second dataset: pipeline transfer (defect variants vs reference model)", "",
            "| Endpoint | n | Reference C (mean) | 95% interval | Selection-leakage delta | 95% interval | Preprocessing delta | 95% interval |",
            "|---|---|---|---|---|---|---|---|"]
    out += [f"| {r['endpoint']} | {r['n']} | {r['ref_c_mean']} | {r['ref_c_ci'][0]}–{r['ref_c_ci'][1]} | "
            f"{r['selection_leakage_delta']:.4f} | {r['selection_leakage_ci'][0]:.4f}-{r['selection_leakage_ci'][1]:.4f} | {r['preprocessing_leakage_delta']:.4f} | {r['preprocessing_leakage_ci'][0]:.4f}-{r['preprocessing_leakage_ci'][1]:.4f} |" for r in s5mig]
    out += ["", "### Supplementary Table S5. Cohort-size experiment, per size (reference model, 60 months)", "",
            "| Size (patients) | Events (median) | Evaluable | Discrimination | Slope (unrepaired) | Pass, unrepaired | Pass, affine | Fallback repeats |", "|---|---|---|---|---|---|---|---|"]
    for r in s6:
        p0 = "-" if r["pass_unrepaired"] is None else f"{r['pass_unrepaired']:.0%}"
        p1 = "-" if r["pass_affine"] is None else f"{r['pass_affine']:.0%}"
        dm = "-" if r["disc_median"] is None else r["disc_median"]
        sm = "-" if r["slope_unrepaired"] is None else r["slope_unrepaired"]
        out += [f"| {r['size']} | {r['events_median']} | {r['n_evaluable']} | {dm} | "
                f"{sm} | {p0} | {p1} | {r['fallback']} |"]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(HERE.parent / "figures"))
    ap.add_argument("--boot", default=str(HERE / "repeated_cv_bootstrap.npz"))
    ap.add_argument("--pred", default=str(HERE / "repeated_cv_predictions.npz"))
    a = ap.parse_args()
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(RC)
    t0 = datetime.now()

    # shared cohort vectors: the judging npz and the repeated_cv predictions use the same ORN cohort order (1,129); length-checked
    zj = np.load(HERE / "judging_set_predictions_fixed_penalty.npz", allow_pickle=True)
    t_star, cr_type = zj["t_star"].astype(float), zj["cr_type"].astype(float)
    pred_raw = np.load(a.pred, allow_pickle=True)
    assert pred_raw["reference|S60"].shape[1] == t_star.shape[0], "cohort order mismatch between prediction files"
    # row order pinned: the judging npz's t_star/cr_type are identical to the raw ORN row order (exact check)
    from src.io import load_orn as _load
    df = _load()
    orn = df["ORN status"].astype(bool).to_numpy()
    os_ev = df["Overall survival"].astype(bool).to_numpy()
    assert np.array_equal(cr_type.astype(int), np.where(orn, 1, np.where(os_ev, 2, 0))), "cr_type row order mismatch"
    t_ref = np.where(orn, df["Time to event"].to_numpy(float), df["Overall survival time"].to_numpy(float))
    assert np.allclose(t_star, t_ref), "t_star row order mismatch"
    pred = {k: np.asarray(pred_raw[k], float)[0] for k in pred_raw.files}   # take the first repeat everywhere

    # S1
    s1 = s1_missing()
    # S2/S3 figures
    calibration_curves_s2(pred, t_star, cr_type, outdir)
    summary = json.loads((HERE / "repeated_cv_summary.json").read_text())
    nb = net_benefit_s3(pred, t_star, cr_type, summary, outdir)
    # S1 figure copy
    shutil.copyfile(HERE.parent / "figures" / "fig5_judging_24mo.png", outdir / "figS1_judging_24mo.png")
    shutil.copyfile(HERE.parent / "figures" / "fig5_judging_24mo.pdf", outdir / "figS1_judging_24mo.pdf")
    # S3 band sensitivity
    ph = {}
    for base in ("fixed_penalty", "reference"):
        d = dict(np.load(HERE / f"posthoc_rescore_{base}.npz"))
        d.update(dict(np.load(HERE / f"posthoc_rescore_subsets_{base}.npz")))   # subset bounds merged in
        ph[base] = d
    bt3, bt4 = band_sensitivity(Path(a.boot), ph, summary)
    # S4 migration / S5 per-size
    mig = s5_migration()
    ev = load_events(HERE)
    s6 = per_size_table(ev)
    tables = {"S1_missing": s1, "S2_net_benefit": nb, "S3_band_t3": bt3, "S3_band_t4": bt4,
              "S4_migration": mig, "S5_per_size": s6,
              "meta": {"generated": t0.isoformat(timespec="seconds")}}
    (outdir / "supplementary_tables.json").write_text(json.dumps(tables, indent=1, ensure_ascii=False) + "\n")
    (outdir / "supplementary_tables.md").write_text(md_tables(s1, nb, bt3, bt4, mig, s6))
    print(f"-> supplementary package written to {outdir} ({(datetime.now()-t0).total_seconds():.0f}s)")


if __name__ == "__main__":
    main()

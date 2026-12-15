#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
table1_cohort.py - sole source of Table 1 (cohort characteristics) and the cohort description numbers; reads the raw data only, no models involved.
Output: results/table1_cohort.json; every number carries its definition; no bytecode cache in the repository.
Conventions:
  continuous variables: median and quartiles (1st / 3rd, numpy default linear interpolation); categorical: counts and fractions of the full cohort (denominator 1,129);
  cumulative incidence of ORN = Aalen-Johansen estimate (death as competing event); 1-KM is given alongside as a contrast (the overestimate obtained when death is treated as censoring).
  Both columns are computed on the same time scale used for evaluation: T* rebuilt in src/endpoints.py (ORN time for ORN patients;
  time of death for patients without ORN who died; last follow-up otherwise), with death as a competing event. The raw "Time to event" scale (deaths after the last ORN follow-up are recorded at that visit)
  is stored as a separate sensitivity column and does not enter the main text;
  follow-up = overall survival time (deaths included), median and quartiles.
Usage: python3 table1_cohort.py [--out FILE]   (default: results/table1_cohort.json; use --out for a trial run)
"""
import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
ROOT = Path(os.environ.get("ANALYSIS_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from src.endpoints import reconstruct_competing_risk  # noqa: E402
from src.features import build_features  # noqa: E402
from src.io import orn_columns, load_orn  # noqa: E402
from sksurv.nonparametric import kaplan_meier_estimator  # noqa: E402

from src.metrics import aalen_johansen, km_surv  # noqa: E402

H = (12.0, 24.0, 36.0, 60.0)


def quant(x):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    v = np.percentile(x[ok], [25, 50, 75])
    return {"q1": round(float(v[0]), 2), "median": round(float(v[1]), 2), "q3": round(float(v[2]), 2),
            "n_observed": int(ok.sum()), "n_missing": int((~ok).sum())}


def cats(series):
    vc = series.astype(str).value_counts()
    return {str(k): {"n": int(v), "pct": round(100.0 * v / len(series), 1)} for k, v in vc.items()}


def stage_grouped(series, letter):
    """Stage grouping, consistent with the model encoding (src/features.py: T as the ordinal of T1-T4, N as the ordinal of N0-N3; anything else missing).
    T4A merged into T4; N2A/N2B/N2C merged into N2; T0/Tx/Nx and empty values recorded as not recorded."""
    s = series.astype(str)
    digit = s.str.extract(rf"{letter}([0-4])")[0]
    out = {}
    levels = ["1", "2", "3", "4"] if letter == "T" else ["0", "1", "2", "3"]
    if letter == "T":
        n0 = int((digit == "0").sum())                 # T0 as its own column (the model encodes it as missing, but it is an explicit stage category)
        out["0"] = {"n": n0, "pct": round(100.0 * n0 / len(s), 1), "raw_labels": {"T0": n0}, "model_treats_as_missing": True}
    for lv in levels:
        n = int((digit == lv).sum())
        raw = s[digit == lv].value_counts().to_dict()
        out[lv] = {"n": n, "pct": round(100.0 * n / len(s), 1), "raw_labels": {str(k): int(v) for k, v in raw.items()}}
    recorded = digit.isin(levels) | ((digit == "0") if letter == "T" else False)
    miss = int((~recorded).sum())                     # Tx / Nx and empty values (encoded as missing; see the T([1-4]) / N([0-3]) regexes in features.py)
    out["not_recorded"] = {"n": miss, "pct": round(100.0 * miss / len(s), 1),
                           "raw_labels": {str(k): int(v) for k, v in s[~recorded].value_counts().to_dict().items()}}
    assert sum(v["n"] for v in out.values()) == len(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "table1_cohort.json"))
    a = ap.parse_args()
    raw = load_orn()
    cols = orn_columns(raw)
    rec = reconstruct_competing_risk(raw, cols)
    n = len(raw)
    delta = raw["ORN status"].to_numpy(int)
    t_orn = raw["Time to event"].to_numpy(float)
    t_os = raw["Overall survival time"].to_numpy(float)
    os_event = raw["Overall survival"].to_numpy(int)
    grade = raw["ORN Grade (Tsai)"].to_numpy(float)
    cr_t = rec["cr_time"].to_numpy(float)
    cr_type = rec["cr_type"].to_numpy()
    ct_num = np.array([{"censor": 0, "ORN": 1, "death": 2}[c] for c in cr_type])

    def km_at_of(time, event):
        tt, ss = km_surv(time, np.asarray(event, int))
        out = {}
        for h in H:
            i = np.searchsorted(tt, h, side="right")
            out[h] = float(1.0 - ss[i - 1]) if i > 0 else 0.0
        return out

    # main convention: the evaluation time scale T* (cr_time) and event type (cr_type). KM treats death as censoring, AJ as a competing event.
    ut, cif_path, km1_path, at = aalen_johansen(cr_t, ct_num, horizons=H)
    km_at = km_at_of(cr_t, ct_num == 1)
    incidence = {str(int(h)): {"cif_aalen_johansen": round(at[h][0], 6), "one_minus_km": round(km_at[h], 6),
                               "overestimate_if_death_ignored": round(km_at[h] - at[h][0], 6),
                               "n_orn_by_h": int(((delta == 1) & (t_orn <= h)).sum()),
                               "n_death_by_h": int(((ct_num == 2) & (cr_t <= h)).sum()),
                               "n_censored_before_h": int(((ct_num == 0) & (cr_t < h)).sum()),
                               "n_at_risk_h": int((cr_t > h).sum())} for h in H}
    # sensitivity: the raw "Time to event" scale (for patients without ORN who died, death is recorded at the last ORN follow-up, earlier than the actual death)
    died_no_orn = (os_event == 1) & (delta == 0)
    ev_raw = np.where(delta == 1, 1, np.where(died_no_orn, 2, 0)).astype(int)
    at_raw = aalen_johansen(t_orn, ev_raw, horizons=H)[3]
    km_raw = km_at_of(t_orn, delta)
    incidence_raw = {str(int(h)): {"cif_aalen_johansen": round(at_raw[h][0], 6), "one_minus_km": round(km_raw[h], 6),
                                   "overestimate_if_death_ignored": round(km_raw[h] - at_raw[h][0], 6)} for h in H}
    tstar_rules = {str(k): int(v) for k, v in rec["rule"].value_counts().to_dict().items()}
    # follow-up: reverse Kaplan-Meier (still under follow-up treated as survival: censoring = event, ORN and death = competing events); median follow-up time
    gt, gs = kaplan_meier_estimator(ct_num == 0, cr_t)
    i_half = int(np.searchsorted(-gs, -0.5, side="left"))        # first position where G(t) <= 0.5
    rev_km = {"median_follow_up_months": round(float(gt[i_half]), 1) if i_half < len(gt) else None,
              "follow_up_at_24_60_months": [round(float(gs[max(0, np.searchsorted(gt, h, side="right") - 1)]), 3) for h in (24.0, 60.0)],
              "method": "reverse Kaplan-Meier on T* (censoring = event; ORN and death = competing)"}
    # contrast: follow-up counted only to the last ORN assessment (raw "Time to event" scale; patients without ORN exit at that time; same construction as the 73.6 months in the data report)
    gt0, gs0 = kaplan_meier_estimator(delta == 0, t_orn)
    i0 = int(np.searchsorted(-gs0, -0.5, side="left"))
    rev_km["median_follow_up_months_orn_assessment_scale"] = round(float(gt0[i0]), 1) if i0 < len(gt0) else None
    rev_km["method_orn_assessment_scale"] = ("reverse Kaplan-Meier on the raw 'Time to event' column (all patients without ORN leave "
                                             "at their recorded time; same construction as the cohort-descriptor follow-up)")

    dental = raw["Pre-RT dental extractions"].to_numpy(float)
    out = {
        "meta": {"timestamp": datetime.now().isoformat(timespec="seconds"),
                 "data_file": str(ROOT / "data/orn_cohort/TTE_ORN_data_Figshare.csv")},
        "n_patients": n,
        "age_years": quant(raw["Age"]),
        "gender": cats(raw["Gender"]),
        "smoking_status": cats(raw["Smoking status"]),
        "smoking_pack_years": quant(raw["Smoking Pack-Years"]),
        "hpv_p16": cats(raw["HPV/P16 +Ve"]),
        "t_stage_raw_labels": cats(raw["T Stage"]),
        "n_stage_raw_labels": cats(raw["N Stage"]),
        "t_stage_grouped": stage_grouped(raw["T Stage"], "T"),
        "n_stage_grouped": stage_grouped(raw["N Stage"], "N"),
        "tumor_site_group": cats(raw["Tumor site group"]),
        "rt_type": cats(raw["Postop RT vs. Definitive RT"]),
        "chemotherapy": cats(raw["Chemotherapy"]),
        "pre_rt_dental_extraction": {"any": int(np.nansum(dental > 0)), "any_pct": round(100.0 * np.nanmean(dental > 0), 1),
                                     "count": quant(dental)},
        "mandible_volume_cc": quant(raw["Mandible volume (cc)"]),
        "orn": {"events": int(delta.sum()), "pct": round(100.0 * delta.mean(), 1),
                "time_to_orn_months": quant(t_orn[delta == 1]),
                "grade_tsai": {str(int(k)): int(v) for k, v in zip(*np.unique(grade[delta == 1], return_counts=True))},
                "grade_missing_among_events": int(np.isnan(grade[delta == 1]).sum())},
        "death": {"n": int(os_event.sum()), "death_before_orn_or_censor": int((ct_num == 2).sum())},
        "cr_type_counts": {"censor": int((ct_num == 0).sum()), "orn": int((ct_num == 1).sum()), "death": int((ct_num == 2).sum())},
        "follow_up_os_months": quant(t_os),
        "follow_up_reverse_km": rev_km,
        "time_to_event_column_months": quant(t_orn[delta == 0]),
        "incidence": incidence,
        "incidence_raw_time_scale_sensitivity": incidence_raw,
        "time_scale": {"definition": "T* = time to ORN for patients with ORN; time of death for patients who died without ORN; "
                                     "otherwise last follow-up (src/endpoints.py reconstruct_row)",
                       "rule_counts": tstar_rules,
                       "follow_up_range_months": [round(float(np.min(t_os)), 1), round(float(np.max(t_os)), 1)]},
        "feature_matrix": {"n_features": int(build_features(raw)[0].shape[1]),
                           "events_per_variable": round(float(delta.sum()) / build_features(raw)[0].shape[1], 2)},
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"-> {dst}")


if __name__ == "__main__":
    main()

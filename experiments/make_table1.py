#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_table1.py - render Table 1 of the manuscript (Markdown) from table1_cohort.json; computes no numbers - every value comes from the JSON.
Usage: python3 make_table1.py [--json table1_cohort.json] [--out table1.md]
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "results"   # result files directory


def n_pct(d):
    return f"{d['n']:,} ({d['pct']:.1f})"


def med_iqr(q, nd=1):
    f = lambda x: f"{x:.{nd}f}"  # noqa: E731
    return f"{f(q['median'])} ({f(q['q1'])}–{f(q['q3'])})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(HERE / "table1_cohort.json"))
    ap.add_argument("--out", default=str(HERE / "table1.md"))  # HERE = repository results/ when run from experiments/
    a = ap.parse_args()
    d = json.loads(Path(a.json).read_text())
    n = d["n_patients"]
    g = lambda key, k: n_pct(d[key][k])  # noqa: E731
    inc = d["incidence"]
    rk = d["follow_up_reverse_km"]
    rows = [
        ("Age, years", med_iqr(d["age_years"])),
        ("Male sex", n_pct(d["gender"]["Male"])),
        ("Smoking status", "; ".join(f"{k} {g('smoking_status', k)}" for k in ("Current", "Former", "Never"))),
        ("HPV / p16 status", "; ".join(f"{lab} {g('hpv_p16', k)}" for lab, k in (("Positive", "Yes"), ("Negative", "No"), ("Unknown", "Unknown")))),
        ("Primary site", "; ".join(f"{k} {g('tumor_site_group', k)}" for k in ("Oropharynx", "Oral Cavity", "Larynx/Hypopharynx",
                                                                               "Nasopharynx, Nasal Cavity, Paranasal Sinuses",
                                                                               "Other", "Major Salivary Glands"))),
        ("T category", "; ".join(f"T{k} {d['t_stage_grouped'][k]['n']} ({d['t_stage_grouped'][k]['pct']:.1f})" for k in ("0", "1", "2", "3", "4"))
         + f"; Tx or not recorded {d['t_stage_grouped']['not_recorded']['n']} ({d['t_stage_grouped']['not_recorded']['pct']:.1f})"),
        ("N category", "; ".join(f"N{k} {d['n_stage_grouped'][k]['n']} ({d['n_stage_grouped'][k]['pct']:.1f})" for k in ("0", "1", "2", "3"))
         + f"; Nx or not recorded {d['n_stage_grouped']['not_recorded']['n']} ({d['n_stage_grouped']['not_recorded']['pct']:.1f})"),
        ("Radiotherapy", "; ".join(f"{lab} {g('rt_type', k)}" for lab, k in (("Definitive", "Definitive"), ("Postoperative", "postop_RT")))),
        ("Chemotherapy", "; ".join(f"{lab} {g('chemotherapy', k)}" for lab, k in (
            ("None", "No Chemotherapy"), ("Induction", "Induction Chemotherapy"),
            ("Concurrent", "Concurrent Chemotherapy"), ("Induction and concurrent", "Induction and Concurrent")))),
        ("Dental extraction before radiotherapy", f"{d['pre_rt_dental_extraction']['any']:,} ({d['pre_rt_dental_extraction']['any_pct']:.1f})"),
        ("Mandible volume, cm³", med_iqr(d["mandible_volume_cc"])),
        ("Osteoradionecrosis", f"{d['orn']['events']:,} ({d['orn']['pct']:.1f})"),
        ("Time to osteoradionecrosis, months", med_iqr(d["orn"]["time_to_orn_months"], 1)),
        ("Highest grade of osteoradionecrosis (Tsai)", "; ".join(f"Grade {rom}: {v}" for (k, v), rom in
                                                          zip(d["orn"]["grade_tsai"].items(), ("I", "II", "III", "IV")))),
        ("Death", f"{d['death']['n']:,} ({100.0 * d['death']['n'] / n:.1f})"),
        ("Overall survival time, months", med_iqr(d["follow_up_os_months"], 0)),
        ("Median follow-up, months (reverse Kaplan–Meier)", f"{rk['median_follow_up_months']:.0f} to death or last contact; "
         f"{rk['median_follow_up_months_orn_assessment_scale']:.0f} to last ORN assessment"),
        ("Osteoradionecrosis within 24 / 60 months", f"{inc['24']['n_orn_by_h']} / {inc['60']['n_orn_by_h']}"),
        ("Death within 24 / 60 months", f"{inc['24']['n_death_by_h']} / {inc['60']['n_death_by_h']}"),
        ("Cumulative incidence of osteoradionecrosis at 24 / 60 months, % (Aalen–Johansen, death as competing event)",
         f"{100 * inc['24']['cif_aalen_johansen']:.1f} / {100 * inc['60']['cif_aalen_johansen']:.1f}"),
        ("1 − Kaplan–Meier estimate at 24 / 60 months, % (death as censoring)",
         f"{100 * inc['24']['one_minus_km']:.1f} / {100 * inc['60']['one_minus_km']:.1f}"),
    ]
    lines = [f"**Table 1.** Characteristics of the cohort (n = {n:,}).", "",
             "| Characteristic | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in rows]
    lines += ["", "Counts are numbers of patients; percentages in parentheses use the full cohort as denominator. "
              "IQR, interquartile range.", ""]
    Path(a.out).write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()

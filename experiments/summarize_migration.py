#!/usr/bin/env python3
"""Summarise the second-cohort migration draws into the per-endpoint table.

Reads the per-draw rows written by migration_second_cohort.py (one JSON object per
bootstrap draw, arm and endpoint) and produces, for each endpoint: the
discrimination (index of concordance, Harrell's c on a 20% time quantile
scale, column `c2`) of the reference pipeline with its median, mean and
2.5th-97th percentile range, and the paired difference of each defect arm
against the reference on the shared draws, with the same summary statistics.

Usage:
    python3 summarize_migration.py [--jsonl results/second_cohort_migration.jsonl]
                                   [--out results/second_cohort_migration.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np

ENDPOINTS = ["OS", "LC", "RC", "DC"]
ARMS = ["reference", "selection_leakage", "preprocessing_leakage", "wide_matrix"]


def r4(x):
    return round(float(x), 4)


def summarise(rows):
    out = []
    for ep in ENDPOINTS:
        per = {}
        for r in rows:
            if r.get("endpoint") != ep or "c2" not in r:
                continue
            per.setdefault(r["arm"], {})[r["b"]] = r["c2"]
        ref = per["reference"]
        rv = list(ref.values())
        entry = {
            "endpoint": ep,
            "ref_n": len(rv),
            "ref_c2_mean": r4(np.mean(rv)),
            "ref_c2_median": r4(np.median(rv)),
            "ref_c2_ci": [r4(np.percentile(rv, 2.5)), r4(np.percentile(rv, 97.5))],
        }
        for arm in ARMS[1:]:
            if arm not in per:
                continue
            common = sorted(set(ref) & set(per[arm]))
            d = [per[arm][b] - ref[b] for b in common]
            entry[f"{arm}_delta_mean"] = r4(np.mean(d))
            entry[f"{arm}_delta_ci"] = [r4(np.percentile(d, 2.5)), r4(np.percentile(d, 97.5))]
            entry[f"{arm}_n"] = len(common)
        out.append(entry)
    return out


def main():
    here = Path(__file__).resolve().parents[1] / "results"
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default=str(here / "second_cohort_migration.jsonl"))
    ap.add_argument("--out", default=str(here / "second_cohort_migration.json"))
    a = ap.parse_args()
    rows = [json.loads(l) for l in Path(a.jsonl).read_text().splitlines() if l.strip()]
    Path(a.out).write_text(json.dumps(summarise(rows), indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {a.out} ({len(rows)} draw rows)")


if __name__ == "__main__":
    main()

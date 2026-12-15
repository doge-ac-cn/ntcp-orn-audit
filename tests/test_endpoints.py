#!/usr/bin/env python3
"""Unit tests: endpoints (competing-risk reconstruction + fixed-window and grade-threshold endpoints) and io (loading assertions).
Run: python3 -m pytest tests/ -q  or  python3 tests/test_endpoints.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.endpoints import (CENSOR, DEATH, ORN, fixed_window_binary, grade_threshold,
                           reconstruct_competing_risk, reconstruct_row)
from src.io import orn_columns, load_orn


def test_reconstruct_row_rules():
    cases = [
        ((10.0, 1, 20.0, 0), (10.0, ORN, "none")),
        ((5.0, 0, 8.0, 1), (8.0, DEATH, "none")),
        ((30.0, 0, 25.0, 0), (25.0, CENSOR, "rule1_truncate_to_TOS")),
        ((30.0, 0, 25.0, 1), (25.0, DEATH, "rule1_truncate_to_TOS")),
        ((40.0, 0, 50.0, 0), (40.0, CENSOR, "none")),
        ((12.0, 1, 12.0, 0), (12.0, ORN, "rule2_tie_delta1_ORN")),
        ((15.0, 0, 15.0, 1), (15.0, DEATH, "rule2_tie_delta0_death")),
        ((15.0, 0, 15.0, 0), (15.0, CENSOR, "rule2_tie_delta0_censor")),
        # survival-follow-up misalignment (delta=1, no OS event, T_ORN > T_OS): ORN stays at T_ORN
        ((30.0, 1, 20.0, 0), (30.0, ORN, "alive_drift_orn_at_torn")),
        # the only asserted contradiction: delta=1 with an OS event and T_ORN > T_OS
        ((30.0, 1, 20.0, 1), (20.0, "CONTRADICTION", "contradiction")),
    ]
    for args, expect in cases:
        got = reconstruct_row(*args)
        assert got == expect, f"reconstruct_row{args} = {got}, expect {expect}"


def test_reconstruct_competing_risk_full_library():
    """Reconstruction over the real ORN cohort: contradictions must be 0; the ORN count must equal the delta sum (198); the total must be 1,129."""
    df = load_orn()
    rec = reconstruct_competing_risk(df, orn_columns(df))
    assert len(rec) == 1129
    assert int((rec["cr_type"] == "CONTRADICTION").sum()) == 0
    assert int((rec["cr_type"] == ORN).sum()) == int(df["ORN status"].sum()) == 198
    counts = rec["cr_type"].value_counts().to_dict()
    assert counts[ORN] + counts[DEATH] + counts[CENSOR] == 1129
    # the survival-follow-up misalignment class has 5 patients (public-dataset Study IDs 134/155/407/601/1242)
    drift = rec[rec["rule"] == "alive_drift_orn_at_torn"]
    assert sorted(drift["Study ID"].astype(int).tolist()) == [134, 155, 407, 601, 1242]
    # rule 1 truncates 599 patients; ties account for 65 (counts over the full released cohort)
    assert int((rec["rule"] == "rule1_truncate_to_TOS").sum()) == 599
    assert int(rec["rule"].str.startswith("rule2").sum()) == 65


def test_fixed_window_binary_variants():
    t = np.array([5.0, 10.0, 15.0, 30.0, 50.0])
    d = np.array([0, 1, 0, 1, 0])  # event@10; censored@5 (before window) / 15 (before window) / 50 (after window); event@30
    y_a, mask_a, info_a = fixed_window_binary(t, d, 24.0, "fixed_window_complete")
    # complete cases: drop censoring before the window (5, 15); keep event@10, event@30, censored@50
    assert mask_a.tolist() == [False, True, False, True, True]
    assert y_a.tolist() == [0, 1, 0, 0, 0]  # the event@30 lies outside the 24-month window -> negative
    y_b, mask_b, info_b = fixed_window_binary(t, d, 24.0, "fixed_window_censored")
    assert mask_b.all() and y_b.tolist() == [0, 1, 0, 0, 0]
    assert info_b["censored_before_window"] == 2
    try:
        fixed_window_binary(t, d, 24.0, "unknown_variant")
        raise AssertionError("unknown variant should raise")
    except ValueError:
        pass


def test_grade_threshold():
    grade = np.array([0, 0, 1, 2, 4])
    t = np.array([10.0, 100.0, 20.0, 30.0, 5.0])
    r = grade_threshold(grade, 2, t, 24.0)
    assert r["events"] == 2 and r["events_by_window"] == 1  # grade 2 @30 is outside the window; grade 4 @5 is inside
    affine = grade_threshold(grade, 1, t, 24.0)
    assert affine["events"] == 3 and affine["events_by_window"] == 2


if __name__ == "__main__":
    for fn in [test_reconstruct_row_rules, test_reconstruct_competing_risk_full_library,
               test_fixed_window_binary_variants, test_grade_threshold]:
        fn()
        print(f"PASS {fn.__name__}")
    print("All endpoint/io tests passed.")

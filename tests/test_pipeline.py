#!/usr/bin/env python3
"""Unit tests: pipeline determinism and the leakage branches.
With the same seeds, the reference pipeline must be bit-for-bit reproducible; switching on either
leakage branch (full-data selection, full-data preprocessing) must change the out-of-fold predictions.
Run: python3 tests/test_pipeline.py (uses the real ORN cohort; small fold counts keep it fast)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import build_features
from src.pipeline import run_reference_model


def _run(k=3, **kw):
    X, y, delta, t, names = build_features()
    return run_reference_model(np.asarray(X, float), y, delta, t, horizons=(24.0, 60.0),
                               k=k, seed=7, feature_names=names, n_jobs=6, **kw)


def test_deterministic_equivalence():
    a = _run()
    b = _run()
    for h in (24.0, 60.0):
        assert np.array_equal(a["S"][h], b["S"][h]), "same seeds must reproduce predictions bit-for-bit"


def test_preprocessing_leak_changes_predictions():
    base = _run(s4_on=False)
    leak = _run(s4_on=True)
    diff = np.mean(np.abs(leak["S"][60.0] - base["S"][60.0]))
    assert diff > 1e-6, f"full-data preprocessing must change out-of-fold predictions (observed diff {diff})"


def test_selection_leak_changes_predictions():
    base = _run()
    leak = _run(s3_on=True)
    assert leak["n_features"] < 62, f"full-data filtering + LASSO must shrink the feature set (observed {leak['n_features']})"
    diff = np.mean(np.abs(leak["S"][60.0] - base["S"][60.0]))
    assert diff > 1e-6, f"selection leakage must change out-of-fold predictions (observed diff {diff})"


if __name__ == "__main__":
    for fn in [test_deterministic_equivalence, test_preprocessing_leak_changes_predictions,
               test_selection_leak_changes_predictions]:
        fn()
        print(f"PASS {fn.__name__}")
    print("All pipeline tests passed.")

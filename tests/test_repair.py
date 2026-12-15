#!/usr/bin/env python3
"""Unit tests: the repair ladder changes held-out calibration in the right direction (fit on training, judge on hold-out).
Run: python3 tests/test_repair.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import build_features
from src.pipeline import run_reference_model
from src.repair import affine_recalibration, spline_recalibration, stepwise_recalibration
from src.metrics import calibration_slope_citl


def test_affine_repairs_miscalibration_on_holdout():
    """Construct over-confident predictions (slope ~ 0.5): affine fitted on the training part must bring the held-out slope back near 1."""
    rng = np.random.RandomState(9)
    n = 6000
    z = rng.normal(size=n)
    p_true = 1.0 / (1.0 + np.exp(-z))
    yv = (rng.uniform(size=n) < p_true).astype(int)
    time = np.where(yv == 1, 23.0, 25.0)
    delta = yv.copy()
    p_bad = p_true ** 2.0  # over-confident (pushed away from 0.5) -> calibration slope < 1; affine corrects in logit domain
    tr, te = np.arange(0, 3000), np.arange(3000, 6000)
    h = 24.0
    slope_bad, _ = calibration_slope_citl(time[te], delta[te], 1 - p_bad[te], h)
    fixed = affine_recalibration(1 - p_bad[tr], 1 - p_bad[te], time[tr], delta[tr], h)
    slope_fix, _ = calibration_slope_citl(time[te], delta[te], fixed, h)
    assert slope_bad < 0.75, f"the over-confident construction should give a slope clearly below 1 (observed {slope_bad:.3f})"
    assert abs(slope_fix - 1.0) < 0.15, f"after affine the held-out slope should be near 1 (observed {slope_fix:.3f})"


def test_spline_and_stepwise_levels():
    rng = np.random.RandomState(10)
    n = 6000
    z = rng.normal(size=n)
    p_true = 1.0 / (1.0 + np.exp(-z))
    yv = (rng.uniform(size=n) < p_true).astype(int)
    time = np.where(yv == 1, 23.0, 25.0)
    delta = yv.copy()
    p_bad = p_true ** 2.0
    tr, te = np.arange(0, 3000), np.arange(3000, 6000)
    out_spline = spline_recalibration(1 - p_bad[tr], 1 - p_bad[te], time[tr], delta[tr], 24.0)
    slope_spline, _ = calibration_slope_citl(time[te], delta[te], out_spline, 24.0)
    assert abs(slope_spline - 1.0) < 0.15, f"spline should also restore the slope (observed {slope_spline:.3f})"
    out_step, level = stepwise_recalibration(1 - p_bad[tr], 1 - p_bad[te], time[tr], delta[tr], 24.0)
    assert level in ("affine", "affine+spline"), f"closed testing should pick affine or affine+spline (observed {level})"
    slope_step, _ = calibration_slope_citl(time[te], delta[te], out_step, 24.0)
    assert abs(slope_step - 1.0) < 0.15


if __name__ == "__main__":
    for fn in [test_affine_repairs_miscalibration_on_holdout, test_spline_and_stepwise_levels]:
        fn()
        print(f"PASS {fn.__name__}")
    print("All repair tests passed.")

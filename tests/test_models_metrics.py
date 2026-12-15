#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests: models and metrics - directions, hand-computed values, aggregation conventions.
Run: python3 tests/test_models_metrics.py"""
import sys
from pathlib import Path

import numpy as np
from sksurv.util import Surv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import aalen_johansen, calibration_slope_citl, ici, survival_dca, uno_c
from src.models import GBMSurv, CoxLasso, RSFWrap, WAFT

RNG = np.random.RandomState(42)


def synth_surv(n=300, p=6, censor=True, seed=0, lp_coefs=None):
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(n, p))
    coefs = lp_coefs if lp_coefs is not None else np.array([2.0, 0, 0, 0, 0, -1.0])
    lp = X @ coefs
    T = rng.exponential(scale=1.0 / np.exp(-lp / 4))  # higher risk -> faster
    if censor:
        C = rng.uniform(0.5, 12.0, size=n)
        t_obs = np.minimum(T, C)
        delta = (T <= C).astype(int)
    else:
        t_obs, delta = T, np.ones(n, int)
    y = Surv.from_arrays(event=delta.astype(bool), time=t_obs.astype(float))
    return X, y, delta, t_obs.astype(float)


def test_cox_lasso_direction():
    # generator convention: a positive linear predictor lowers the rate exp(-lp/4) -> longer survival;
    # sksurv risk = the linear predictor (higher = higher risk), so the true signal x1 (coefficient +3)
    # must correlate negatively with risk.
    X, y, delta, t = synth_surv(lp_coefs=np.array([3.0, 0, 0, 0, 0, 0]))
    m = CoxLasso(seed=0).fit(X, y)
    r = m.predict_risk(X)
    assert np.corrcoef(r, X[:, 0])[0, 1] < -0.5, "risk must correlate negatively with the truly protective signal"
    s24, s120 = m.predict_surv(X, 1.0), m.predict_surv(X, 5.0)
    assert np.all(s24 >= s120 - 1e-12), "survival must be non-increasing in time"
    assert np.all((s24 > 0) & (s24 <= 1))


def test_other_models_smoke():
    X, y, delta, t = synth_surv(n=250, seed=1)
    for cls in (RSFWrap, GBMSurv):
        m = cls(seed=0).fit(X, y)
        s = m.predict_surv(X[:5], 3.0)
        assert np.all((s > 0) & (s <= 1))
    m = WAFT().fit(X, y)
    s = m.predict_surv(X[:5], 3.0)
    assert np.all((s > 0) & (s <= 1))


def test_uno_c_perfect_and_null():
    X, y, delta, t = synth_surv(n=200, censor=False, seed=2)
    c_perfect = uno_c(y, y, -t, tau=100.0)  # risk = -true time (earlier events = higher risk) -> C = 1
    assert c_perfect > 0.99, f"perfect C={c_perfect}"
    c_null = uno_c(y, y, RNG.normal(size=len(t)), tau=100.0)
    assert 0.4 < c_null < 0.6, f"random risk should give C near 0.5: {c_null}"


def test_calibration_slope_recovers_one():
    """Without censoring: true S(h|x) = 1 - sigmoid(z), cases realised with the true probability -> slope ~ 1, CITL ~ 0."""
    rng = np.random.RandomState(7)
    n = 4000
    z = rng.normal(size=n)
    p_true = 1.0 / (1.0 + np.exp(-z))
    yv = (rng.uniform(size=n) < p_true).astype(int)
    time = np.where(yv == 1, 23.0, 25.0)
    delta = yv.copy()  # cases: T=23<24 with delta=1; controls: T=25>24
    slope, citl = calibration_slope_citl(time, delta, 1.0 - p_true, 24.0)
    assert abs(slope - 1.0) < 0.12, f"slope={slope}"
    assert abs(citl) < 0.08, f"CITL={citl}"
    i = ici(time, delta, 1.0 - p_true, 24.0)
    assert 0 <= i < 0.02, f"a perfect model should have ICI near 0: {i}"


def test_dca_hand_computation():
    """Hand computation without censoring, 4 patients: h=24; cases={5,10}, controls={30,40};
    p=[.9,.8,.3,.2]; pt=0.5 -> NB_model = 2/4 = 0.5; NB_all = 0.5 - 0.5*(0.5/0.5) = 0; NB_none = 0."""
    time = np.array([5.0, 10.0, 30.0, 40.0])
    delta = np.array([1, 1, 0, 0])
    s_hat = 1.0 - np.array([0.9, 0.8, 0.3, 0.2])
    out = survival_dca(s_hat, time, delta, 24.0, thresholds=[0.5])
    r = out[0.5]
    assert abs(r["model"] - 0.5) < 1e-9, r
    assert abs(r["all"] - 0.0) < 1e-9, r
    assert abs(r["none"] - 0.0) < 1e-9, r
    # below the model's smallest prediction (0.05 < 0.2) the model coincides with treat-all (degenerate consistency)
    spline = survival_dca(s_hat, time, delta, 24.0, thresholds=[0.05])[0.05]
    assert abs(spline["model"] - spline["all"]) < 1e-12, f"at a low threshold the model should degenerate to treat-all: {spline}"
    # the Vickers textbook case: the model misses 1 case and false-flags 2 controls (p=[.9,.2,.6,.6]);
    # at pt=0.5 -> NB_model = 1/4 - 2/4*1 = -0.25 < NB_all = 0 (treat-all dominates)
    s_bad = 1.0 - np.array([0.9, 0.2, 0.6, 0.6])
    r3 = survival_dca(s_bad, time, delta, 24.0, thresholds=[0.5])[0.5]
    assert r3["all"] > r3["model"] and abs(r3["model"] - (-0.25)) < 1e-12, r3


def test_aalen_johansen_multiplicative_and_lifelines():
    """Multiplicative-form check at times with several events + the 1-KM cross-check against lifelines KaplanMeierFitter."""
    from lifelines import KaplanMeierFitter
    import pandas as pd
    # three times, two event types: t=1 death, t=2 ORN, t=3 death; t=5 censored
    tt = np.array([1.0, 2.0, 3.0, 5.0])
    ev = np.array([2, 1, 2, 0])
    ut, cif, km1, at = aalen_johansen(tt, ev, horizons=(4.0,))
    # by hand: t=1 death (1/4) -> S=0.75; t=2 ORN (1/3) -> CIF += 0.75/3 = 0.25, S=0.5; t=3 death (1/2) -> S=0.25
    assert abs(at[4.0][0] - 0.25) < 1e-12, at[4.0]
    assert abs(at[4.0][1] - 0.75) < 1e-12, "the 1-KM path must use the multiplicative form (0.75, not a Nelson-Aalen sum)"
    df = pd.DataFrame({"T": tt, "E": (ev > 0).astype(int)})
    kmf = KaplanMeierFitter().fit(df["T"], df["E"])
    s_at_4 = float(kmf.predict(4.0))
    assert abs((1 - s_at_4) - at[4.0][1]) < 1e-12, "the AJ 1-KM path must agree with the all-cause KM"


def test_aalen_johansen_hand_case():
    # A: ORN@1; B: censored@5 -> CIF(ORN) = 0.5 and 1-KM = 0.5 (equal when death does not compete)
    ut, cif, km1, at = aalen_johansen([1.0, 5.0], [1, 0], horizons=(4.0,))
    assert abs(at[4.0][0] - 0.5) < 1e-12 and abs(at[4.0][1] - 0.5) < 1e-12
    # direction of the death competition: CIF_ORN <= 1-KM (deaths never enter the ORN cumulative incidence)
    ut, cif, km1, at = aalen_johansen([1.0, 1.0], [1, 2], horizons=(4.0,))
    assert at[4.0][0] == 0.5 and at[4.0][1] == 1.0  # one ORN and one death: CIF = 0.5, 1-KM = 1.0


if __name__ == "__main__":
    for fn in [test_cox_lasso_direction, test_other_models_smoke, test_uno_c_perfect_and_null,
               test_calibration_slope_recovers_one, test_dca_hand_computation,
               test_aalen_johansen_hand_case, test_aalen_johansen_multiplicative_and_lifelines]:
        fn()
        print(f"PASS {fn.__name__}")
    print("All model/metric tests passed.")

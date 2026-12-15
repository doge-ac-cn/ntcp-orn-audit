#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
features.py - the covariate encoding for the ORN cohort (single source of truth).
4 clinical covariates + 16 volume metrics + 27 dose metrics; encoding only - imputation and
standardisation are deliberately left to preprocess_fold (within-fold, per-fold honest).
"""
from pathlib import Path
import sys

import pandas as pd
from sksurv.util import Surv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.io import orn_columns, load_orn

CONTINUOUS = ["Age", "Smoking Pack-Years", "Pre-RT dental extractions", "Mandible volume (cc)"]  # clinical covariates  # + V x 16 + D x 27 injected by orn_columns


def build_features(df: pd.DataFrame | None = None, return_meta: bool = False):
    """Return (X ndarray float, y StructuredArray, delta int, time float, feature_names).
    Output is encoded only - no imputation, no standardisation: within-fold median imputation and
    standardisation are the responsibility of preprocess_fold; any direct fit must pass through it first."""
    if df is None:
        df = load_orn()
    cols = orn_columns(df)
    cont = df[CONTINUOUS + cols["v_percent"] + cols["d_percent_gy"]].astype(float)
    t_ord = df["T Stage"].astype(str).str.extract(r"T([1-4])")[0].astype(float)
    n_ord = df["N Stage"].astype(str).str.extract(r"N([0-3])")[0].astype(float)
    X = pd.concat([
        cont,
        t_ord.rename("T_ord"), (t_ord.isna()).astype(int).rename("T_unk"),
        n_ord.rename("N_ord"), (n_ord.isna()).astype(int).rename("N_unk"),
        (df["Gender"] == "Male").astype(int).rename("male"),
        (df["Chemotherapy"] != "No Chemotherapy").astype(int).rename("chemo"),
        (df["Postop RT vs. Definitive RT"] == "postop_RT").astype(int).rename("postop"),
        pd.get_dummies(df["Smoking status"], prefix="smoke", drop_first=True),
        pd.get_dummies(df["HPV/P16 +Ve"], prefix="hpv", drop_first=True),
        pd.get_dummies(df["Tumor site group"], prefix="site", drop_first=True),
    ], axis=1).astype(float)
    y = Surv.from_arrays(event=df["ORN status"].astype(bool).to_numpy(),
                         time=df["Time to event"].to_numpy(float))
    arr = X.to_numpy(float)
    # return_meta is a no-op kept for backward compatibility
    if return_meta:
        return arr, y, df["ORN status"].to_numpy(int), df["Time to event"].to_numpy(float), list(X.columns)
    return arr, y, df["ORN status"].to_numpy(int), df["Time to event"].to_numpy(float), list(X.columns)

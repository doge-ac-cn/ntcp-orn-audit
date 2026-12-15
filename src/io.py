#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
io.py - loaders for the ORN cohort and the second cohort, with structural column assertions.
Measured layout: the V columns are percentages, the D% columns are 27 dose points, the second cohort is 3,027 x 38.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ORN_CSV = ROOT / "data/orn_cohort/TTE_ORN_data_Figshare.csv"
HN_XLSX = ROOT / "data/hn_predictor/Clinical_data_HNCPREDICTOR_MDACC.xlsx"

ORN_NUMERIC = ["Age", "Overall survival", "Overall survival time", "ORN status",
               "Time to event", "ORN Grade (Tsai)", "Smoking Pack-Years",
               "Pre-RT dental extractions", "Mandible volume (cc)"]
ORN_SHAPE = (1129, 61)
HN_SHAPE = (3027, 38)


def load_orn(path: Path = ORN_CSV, enforce: bool = True) -> pd.DataFrame:
    """Load the ORN cohort and enforce structural assertions (shape, unique patient IDs, numeric parsing)."""
    df = pd.read_csv(path)
    if enforce:
        assert df.shape == ORN_SHAPE, f"ORN cohort shape {df.shape} != {ORN_SHAPE}"
        assert df["Study ID"].nunique() == len(df), "Study ID is not unique per patient"
    for c in ORN_NUMERIC:
        coerced = pd.to_numeric(df[c], errors="coerce")
        newly_nan = int(coerced.isna().sum() - df[c].isna().sum())
        if newly_nan:
            raise ValueError(f"ORN cohort column {c} contains {newly_nan} non-numeric values")
        df[c] = coerced
    return df


def orn_columns(df: pd.DataFrame) -> dict:
    """Group column names by semantics: 16 V columns in percent, 27 D columns in Gy, endpoints, clinical covariates."""
    vcols = [c for c in df.columns if c.startswith("V") and c.endswith("Gy")]
    dcols = [c for c in df.columns if c.startswith("D") and "%" in c]
    assert len(vcols) == 16, f"V column count drifted: {len(vcols)} != 16"
    assert len(dcols) == 27, f"D column count drifted: {len(dcols)} != 27"
    return {
        "v_percent": vcols,          # percent semantics, 16 columns
        "d_percent_gy": dcols,       # percentile dose points in Gy, 27 columns
        "delta": "ORN status",
        "t_orn": "Time to event",
        "os_event": "Overall survival",
        "t_os": "Overall survival time",
        "grade": "ORN Grade (Tsai)",
        "volume": "Mandible volume (cc)",
    }


def load_hn(path: Path = HN_XLSX, enforce: bool = True) -> pd.DataFrame:
    """Load the second cohort's clinical table (migration demonstration only; no toxicity endpoint)."""
    df = pd.read_excel(path, sheet_name=0)
    if enforce:
        assert df.shape == HN_SHAPE, f"second-cohort clinical table shape {df.shape} != {HN_SHAPE}"
    return df

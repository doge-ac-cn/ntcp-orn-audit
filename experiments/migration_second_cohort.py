#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Second-cohort migration: apply the leakage variants of the reference pipeline to a second public
cohort (3,027 patients, four oncological endpoints, no toxicity endpoint). Includes an OS-consistency
assertion, the wide-matrix arm, a negative-time guard for the DC endpoint, per-arm checkpointing,
and argv-resume of interrupted draws."""
import json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_ipcw
from sksurv.util import Surv
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
second_cohort = ROOT / "data/hn_predictor/Clinical_data_HNCPREDICTOR_MDACC.xlsx"
OUT = ROOT / "results"
B, TAU = 200, (2.0, 5.0)
ARMS = ["reference", "selection_leakage", "preprocessing_leakage", "wide_matrix"]
EP = [("OS", "Overall_survival.1", "censT"), ("LC", "LC", "censT_LC"), ("RC", "RC", "censT_RC"), ("DC", "DC", "censT_DC")]
_df = pd.read_excel(second_cohort)
assert int(((_df["Overall_survival"] == "death").astype(int) != pd.to_numeric(_df["Overall_survival.1"], errors="coerce").fillna(0).astype(int)).sum()) <= 44

def bd():
    df = pd.read_excel(second_cohort)
    wc = [c for c in df.columns if "WARNING" in str(c).upper()]
    df["AGE_n"] = df["AGE"].map({"<55":0,"55-65":1,"65-75":2,">75":3}).fillna(1)
    df["py"] = pd.to_numeric(df["pack_years"], errors="coerce").fillna(0)
    cc = ["Sex","Race","Performance_score","Smoking_status","T_stage_OS","N_stage","site_cat","HPV/P16 status","AJCC_stage auto","RT_type","RT_Technique","chemotherapy"]
    X = pd.concat([df[["AGE_n","py","treatment_year"]], pd.get_dummies(df[cc].astype(str), drop_first=True)], axis=1).astype(float)
    X = X.fillna(X.median())
    w = df[wc].astype(float).fillna(df[wc].astype(float).median())
    return X.to_numpy(float), w.to_numpy(float), list(X.columns), list(w.columns)

def fp(Xtr, ytr, Xte, seed, rule):
    base = CoxnetSurvivalAnalysis(l1_ratio=1.0, n_alphas=100, max_iter=200000).fit(Xtr, ytr)
    a_ref = float(np.quantile(base.alphas_, 0.4))
    if rule == "reference":
        skf = StratifiedKFold(5, shuffle=True, random_state=seed)
        cands = []
        for tr, _ in skf.split(Xtr, ytr["event"]):
            try:
                m = CoxnetSurvivalAnalysis(l1_ratio=1.0, n_alphas=100, max_iter=200000).fit(Xtr[tr], ytr[tr])
                cands.append(m.alphas_[int(np.argmin(np.abs(m.alphas_ - a_ref)))])
            except ArithmeticError:
                continue
        a_star = float(np.median(cands)) if cands else a_ref
    else:
        a_star = a_ref
    for a in [a_star, a_star * 3, 0.05, 0.1, 0.3]:
        try:
            final = CoxnetSurvivalAnalysis(l1_ratio=1.0, alphas=[a], max_iter=200000, fit_baseline_model=True).fit(Xtr, ytr)
            if hasattr(final, 'coef_') and np.abs(final.coef_).sum() > 1e-12:
                pred = final.predict(Xte, alpha=a)
                if np.isnan(pred).any():
                    continue  # NaN risk → try next alpha
                return pred
        except (ArithmeticError, ValueError):
            continue
    # last-resort fallback: CoxPH with an L2 penalty replaces the L1 Coxnet (numerically more stable)
    try:
        from sksurv.linear_model import CoxPHSurvivalAnalysis
        final = CoxPHSurvivalAnalysis(alpha=0.1).fit(Xtr, ytr)
        pred = final.predict(Xte)
        if not np.isnan(pred).any():
            return pred
    except Exception:
        pass
    raise ArithmeticError("fp: all alpha candidates failed or degenerate")

def fs(X):
    med = np.nanmedian(X, axis=0)
    f = np.where(np.isnan(X), med, X)
    mu, sd = f.mean(0), f.std(0)
    return {"m": med, "mu": mu, "sd": np.where(sd < 1e-12, 1.0, sd)}

def asp(s, X):
    A = np.where(np.isnan(X), s["m"], X)
    return (A - s["mu"]) / s["sd"]

def run_ep(b, ep, ev, tt, Xb, Wb, seed):
    if ep == "DC" and (tt < 0).any():
        v = tt >= 0
        ev, tt, Xb, Wb = ev[v], tt[v], Xb[v], Wb[v]
    y = Surv.from_arrays(event=ev.astype(bool), time=tt.astype(float))
    d = ev.astype(int)
    rng = np.random.RandomState(seed)
    iev, ino = np.where(d == 1)[0], np.where(d == 0)[0]
    if len(iev) < 20: return []
    idx = np.concatenate([rng.choice(iev, len(iev), replace=True), rng.choice(ino, len(ino), replace=True)])
    yb = y[idx]  # bootstrap-resampled outcomes (aligned with Xb[idx])
    fl = list(StratifiedKFold(10, shuffle=True, random_state=seed).split(Xb[idx], yb["event"]))
    te = np.concatenate([f[1] for f in fl[7:]])
    tr = np.concatenate([f[1] for f in fl[:7]])
    out = []
    for arm in ARMS:
        ta = time.time()
        try:
            if arm == "preprocessing_leakage":  # spec fitted on the full sample + penalty on the training part (preprocessing-leakage semantics)
                spec = fs(Xb[idx])
                Xt = asp(spec, Xb[idx])
                risk = fp(Xt[tr], yb[tr], Xt[te], seed, "fixed")
            elif arm == "wide_matrix":  # wide matrix (base features + W columns) + training-part spec + full-data alpha quantile (aligned with the selection-leakage mode)
                X_ext = np.column_stack([Xb[idx], Wb[idx]])
                spec = fs(X_ext[tr])
                Xt = asp(spec, X_ext)
                base_full = CoxnetSurvivalAnalysis(l1_ratio=1.0, n_alphas=100, max_iter=200000).fit(Xt, yb)
                a_full = float(np.quantile(base_full.alphas_, 0.4))
                final = CoxnetSurvivalAnalysis(l1_ratio=1.0, alphas=[a_full], max_iter=200000,
                                               fit_baseline_model=True).fit(Xt[tr], yb[tr])
                risk = final.predict(Xt[te], alpha=a_full)
            elif arm == "selection_leakage":
                spec = fs(Xb[idx][tr])
                Xt = asp(spec, Xb[idx])
                base_full = CoxnetSurvivalAnalysis(l1_ratio=1.0, n_alphas=100, max_iter=200000).fit(Xt, yb)
                for a_try in [float(np.quantile(base_full.alphas_, 0.4)), 0.02, 0.05, 0.1]:
                    try:
                        final = CoxnetSurvivalAnalysis(l1_ratio=1.0, alphas=[a_try], max_iter=200000,
                                                       fit_baseline_model=True).fit(Xt[tr], yb[tr])
                        if hasattr(final, 'coef_') and np.abs(final.coef_).sum() > 1e-12:
                            risk = final.predict(Xt[te], alpha=a_try)
                            break
                    except (ArithmeticError, ValueError):
                        continue
                else:
                    raise ArithmeticError("selection_leakage: all alpha degenerate")
            else:
                spec = fs(Xb[idx][tr])
                Xt = asp(spec, Xb[idx])
                risk = fp(Xt[tr], yb[tr], Xt[te], seed, "reference")
            row = {"b": b, "endpoint": ep, "arm": arm, "n": len(idx)}
            for tau in TAU:
                try:
                    c = concordance_index_ipcw(yb[tr], yb[te], risk, tau=tau)[0]
                    row[f"c{int(tau)}"] = round(float(c), 5) if c == c else None
                except Exception:
                    row[f"c{int(tau)}"] = None
            out.append(row)
        except Exception as e:
            out.append({"b": b, "endpoint": ep, "arm": arm, "error": type(e).__name__ + ": " + str(e)[:130]})
    return out

def main(bs, ef=None):
    X, W, names, wnames = bd()
    df = pd.read_excel(second_cohort)
    eps = EP if ef is None else [(e, v, t) for e, v, t in EP if e in ef]
    print(f"migration: {len(eps)} endpoints x {len(ARMS)} arms x B={len(bs)}", flush=True)
    op = OUT / "second_cohort_migration.jsonl"
    done = set()
    if op.exists():
        for l in op.read_text().splitlines():
            try:
                r = json.loads(l)
                if "error" not in r: done.add((r["b"], r["endpoint"], r["arm"]))
            except: pass
    t0 = time.time()
    with op.open("a") as fh:
        for b in bs:
            rng = np.random.RandomState(70000 + b)
            for ep, ev_col, t_col in eps:
                ev = (df[ev_col] == "death").astype(int).to_numpy() if df[ev_col].dtype == object else pd.to_numeric(df[ev_col], errors="coerce").fillna(0).astype(int).to_numpy()
                tt = pd.to_numeric(df[t_col], errors="coerce").to_numpy(float)
                for row in run_ep(b, ep, ev, tt, X, W, 70000 + b):
                    k = (row["b"], row["endpoint"], row["arm"])
                    if k not in done:
                        fh.write(json.dumps(row) + "\n")
            fh.flush()
            if (b - bs[0]) % 20 == 0: print(f"  b={b}; {(time.time()-t0)/60:.1f} min", flush=True)
    print(f"migration done; {(time.time()-t0)/60:.0f} min", flush=True)

if __name__ == "__main__":
    s = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    e = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    ef = sys.argv[3] if len(sys.argv) > 3 else None
    main(list(range(s, e)), ef)

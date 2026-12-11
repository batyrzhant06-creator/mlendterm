"""Drift monitoring: PSI + KS, and a simulation separating covariate drift from concept drift."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from .model_def import FEATURES, NUMERIC, build_pipeline

PSI_ALERT, KS_ALPHA = 0.2, 0.01


def psi(expected, actual, bins: int = 10) -> float:
    """Population Stability Index with quantile bins from the reference (numeric)."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(((a - e) * np.log(a / e)).sum())


def psi_categorical(expected, actual) -> float:
    cats = sorted(set(expected) | set(actual))
    e = np.array([(np.asarray(expected) == c).mean() for c in cats]).clip(1e-4)
    a = np.array([(np.asarray(actual) == c).mean() for c in cats]).clip(1e-4)
    return float(((a - e) * np.log(a / e)).sum())


def drift_report(ref: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in FEATURES:
        if c in NUMERIC:
            s = psi(ref[c], cur[c]); ks = ks_2samp(ref[c], cur[c])
            rows.append(dict(feature=c, psi=s, ks_stat=ks.statistic, ks_p=ks.pvalue))
        else:
            rows.append(dict(feature=c, psi=psi_categorical(ref[c], cur[c]), ks_stat=np.nan, ks_p=np.nan))
    r = pd.DataFrame(rows)
    r["alert"] = (r.psi > PSI_ALERT) | (r.ks_p < KS_ALPHA)
    return r


def simulate(ref: pd.DataFrame, seed: int = 0) -> dict:
    """Three monitoring scenarios against a model fitted on the first half of the reference data."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ref)); train, pool = ref.iloc[idx[:151]], ref.iloc[idx[151:]]
    model = build_pipeline().fit(train[FEATURES], train["disease"])
    out = {}

    def evaluate(name, cur):
        rep = drift_report(train, cur)
        auc = roc_auc_score(cur["disease"], model.predict_proba(cur[FEATURES])[:, 1])
        out[name] = dict(n_alerts=int(rep.alert.sum()), max_psi=float(rep.psi.max()),
                         alerted=rep[rep.alert].feature.tolist(), auc=float(auc))
        return rep

    evaluate("stable (held-out sample)", pool)
    # covariate drift: an older, hypertensive referral population (labels follow the same rule)
    w = np.exp(0.08 * (pool["age"] - pool["age"].mean()))
    older = pool.sample(600, replace=True, weights=w, random_state=seed).copy()
    older["age"] += 8; older["trestbps"] += 14; older["thalach"] -= 12
    evaluate("covariate drift (older, higher BP)", older)
    # concept drift: same inputs, but chest-pain/exercise-angina signals stop predicting disease
    conc = pool.copy()
    flip = (conc["exang"] == 1) & (rng.random(len(conc)) < 0.6)
    conc.loc[flip, "disease"] = 1 - conc.loc[flip, "disease"]
    evaluate("concept drift (label rule changes)", conc)
    return out


if __name__ == "__main__":
    ref = pd.read_csv("models/reference.csv")
    res = {f"seed{s}": simulate(ref, s) for s in range(5)}
    from pathlib import Path

    Path("results").mkdir(exist_ok=True)
    Path("results/stage4_drift.json").write_text(json.dumps(res, indent=2))
    for k, v in res["seed0"].items():
        print(k, v)

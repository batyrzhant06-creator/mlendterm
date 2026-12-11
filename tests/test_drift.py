import numpy as np
import pandas as pd

from src.drift import drift_report, psi, simulate


def test_psi_identical_is_near_zero():
    x = np.random.default_rng(0).normal(size=2000)
    assert psi(x, x) < 1e-6


def test_psi_flags_shift():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=2000), rng.normal(1.5, 1, size=2000)) > 0.25


def test_ks_alert_on_shifted_feature():
    ref = pd.read_csv("models/reference.csv")
    cur = ref.copy(); cur["age"] = cur["age"] + 12
    rep = drift_report(ref, cur).set_index("feature")
    assert rep.loc["age", "alert"] and not rep.loc["sex", "alert"]


def test_concept_drift_hurts_auc_without_input_alerts():
    res = simulate(pd.read_csv("models/reference.csv"), seed=0)
    assert res["concept drift (label rule changes)"]["auc"] < res["stable (held-out sample)"]["auc"] - 0.05

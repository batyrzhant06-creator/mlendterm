"""Stage 3 - Ethics and bias: subgroup performance, fairness metrics with bootstrap CIs, proxy, mitigation."""
from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_score

from .common import FEATURES, RESULTS, encode, load_heart, save_json

warnings.filterwarnings("ignore")
N_BOOT = 1000
THR = 0.5


def design(df, drop=()):
    Z, sl, _ = encode(df)
    idx = []
    for c in FEATURES:
        if c in drop:
            continue
        s, e = sl["numeric"] if c in ("age", "trestbps", "chol", "thalach", "oldpeak") else sl[c]
        if c in ("age", "trestbps", "chol", "thalach", "oldpeak"):
            idx.append(["age", "trestbps", "chol", "thalach", "oldpeak"].index(c))
        else:
            idx += list(range(s, e))
    return Z[:, idx]


def oof_probs(df, weights_fn=None, lam=0.0, drop=(), repeats=5, seed=0):
    """Out-of-fold probabilities averaged over repeated stratified CV (stratified by sex x label)."""
    X = design(df, drop)
    y = df["disease"].values
    strat = df["sex"].values * 2 + y
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed)
    acc, cnt = np.zeros(len(df)), np.zeros(len(df))
    for tr, te in cv.split(X, strat):
        w = None
        if lam > 0:
            w = reweigh_weights(df.iloc[tr], lam)
        m = LogisticRegression(max_iter=2000).fit(X[tr], y[tr], sample_weight=w)
        acc[te] += m.predict_proba(X[te])[:, 1]; cnt[te] += 1
    return acc / cnt


def reweigh_weights(d, lam):
    """Kamiran-Calders reweighing on (sex, label), blended with uniform weights by `lam`."""
    n = len(d)
    w = np.ones(n)
    for s in (0, 1):
        for y in (0, 1):
            m = ((d["sex"] == s) & (d["disease"] == y)).values
            if m.sum():
                w[m] = ((d["sex"] == s).mean() * (d["disease"] == y).mean()) / (m.mean())
    return (1 - lam) + lam * w


def group_stats(y, p, mask, thr):
    pred = (p[mask] >= thr).astype(int); yy = y[mask]
    tpr = pred[yy == 1].mean() if (yy == 1).any() else np.nan
    fpr = pred[yy == 0].mean() if (yy == 0).any() else np.nan
    auc = roc_auc_score(yy, p[mask]) if len(set(yy)) == 2 else np.nan
    return dict(n=int(mask.sum()), prevalence=yy.mean(), selection=pred.mean(), tpr=tpr, fpr=fpr,
                accuracy=(pred == yy).mean(), auc=auc)


def fairness_metrics(y, p, a, b, thr_a=THR, thr_b=THR):
    """Gaps (a minus b) for two boolean group masks."""
    sa, sb = group_stats(y, p, a, thr_a), group_stats(y, p, b, thr_b)
    return dict(dp=sa["selection"] - sb["selection"], eo=sa["tpr"] - sb["tpr"], fpr_gap=sa["fpr"] - sb["fpr"],
                auc_gap=sa["auc"] - sb["auc"])


def boot_ci(fn, n_rows, y, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        idx = rng.integers(0, n_rows, n_rows)
        if len(set(y[idx])) < 2:
            continue
        out.append(fn(idx))
    out = np.array(out, dtype=float)
    return np.nanpercentile(out, 2.5, axis=0), np.nanpercentile(out, 97.5, axis=0)


def gap_with_ci(y, p, a, b, thr_a=THR, thr_b=THR, keys=("dp", "eo", "fpr_gap", "auc_gap")):
    pt = fairness_metrics(y, p, a, b, thr_a, thr_b)

    def fn(idx):
        m = fairness_metrics(y[idx], p[idx], a[idx], b[idx], thr_a, thr_b)
        return [m[k] for k in keys]

    lo, hi = boot_ci(fn, len(y), y)
    return {k: dict(est=float(pt[k]), lo=float(lo[i]), hi=float(hi[i])) for i, k in enumerate(keys)}


def acc_with_ci(y, pred):
    est = float((pred == y).mean())
    lo, hi = boot_ci(lambda idx: [(pred[idx] == y[idx]).mean()], len(y), y)
    return est, float(lo[0]), float(hi[0])


def main():
    df = load_heart()
    y = df["disease"].values
    female, male = (df["sex"] == 0).values, (df["sex"] == 1).values
    p = oof_probs(df)
    res = {"overall_auc": float(roc_auc_score(y, p)), "overall_acc": float(((p >= THR) == y).mean())}

    # ---- subgroup table
    groups = {"female": female, "male": male}
    for lab in df["age_band"].cat.categories:
        groups[f"age {lab}"] = (df["age_band"] == lab).values
    inter = female & (df["age"] >= 60).values
    groups["female & 60+ (intersection)"] = inter
    tbl = pd.DataFrame({k: group_stats(y, p, m, THR) for k, m in groups.items()}).T.round(3)
    tbl.to_csv(RESULTS / "stage3_subgroups.csv"); print(tbl.to_string())

    # ---- fairness metrics with CIs
    res["sex_gaps(female-male)"] = gap_with_ci(y, p, female, male)
    old = (df["age"] >= 60).values
    res["age_gaps(60+ minus <50)"] = gap_with_ci(y, p, old, (df["age"] < 50).values)
    res["intersection_gaps(female&60+ vs rest)"] = gap_with_ci(y, p, inter, ~inter)
    for k, v in res.items():
        if "gaps" in k:
            print(k, {m: (round(d["est"], 3), round(d["lo"], 3), round(d["hi"], 3)) for m, d in v.items()})

    # ---- proxy search: can sex be predicted from features that are not sex?
    Xs = design(df, drop=("sex",)); sx = df["sex"].values
    cvk = StratifiedKFold(5, shuffle=True, random_state=0)
    rf = RandomForestClassifier(300, random_state=0, n_jobs=-1)
    full = cross_val_score(rf, Xs, sx, cv=cvk, scoring="roc_auc").mean()
    drops = {}
    for c in [f for f in FEATURES if f != "sex"]:
        drops[c] = float(full - cross_val_score(rf, design(df, drop=("sex", c)), sx, cv=cvk, scoring="roc_auc").mean())
    proxy = max(drops, key=drops.get)
    res["proxy"] = dict(sex_from_other_features_auc=float(full), auc_drop_when_feature_removed=drops, top_proxy=proxy,
                        corr_with_sex={c: float(np.corrcoef(df[c], df["sex"])[0, 1]) for c in FEATURES if c != "sex"})
    print("sex predictable from other features, AUC =", round(full, 3), "drop-one:", {k: round(v, 3) for k, v in sorted(drops.items(), key=lambda t: -t[1])[:5]})

    # ---- fairness through unawareness: remove sex from the model
    p_unaware = oof_probs(df, drop=("sex",))
    res["unaware_sex_gaps"] = gap_with_ci(y, p_unaware, female, male)
    res["unaware_overall_auc"] = float(roc_auc_score(y, p_unaware))
    print("unaware gaps", {m: (round(d["est"], 3), round(d["lo"], 3), round(d["hi"], 3)) for m, d in res["unaware_sex_gaps"].items()})

    # ---- mitigation curves
    curves = []
    for lam in (0, 0.25, 0.5, 0.75, 1.0, 1.5):
        pl = oof_probs(df, lam=lam)
        g = gap_with_ci(y, pl, female, male, keys=("dp", "eo"))
        acc, lo, hi = acc_with_ci(y, (pl >= THR).astype(int))
        curves.append(dict(method="reweighing", param=lam, acc=acc, acc_lo=lo, acc_hi=hi, auc=roc_auc_score(y, pl),
                           **{f"{m}_{k}": g[m][k] for m in g for k in ("est", "lo", "hi")}))
    for tf in (0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6):  # female threshold, male fixed at 0.5
        pred = np.where(female, p >= tf, p >= THR).astype(int)
        g = gap_with_ci(y, p, female, male, thr_a=tf, thr_b=THR, keys=("dp", "eo"))
        acc, lo, hi = acc_with_ci(y, pred)
        curves.append(dict(method="female threshold", param=tf, acc=acc, acc_lo=lo, acc_hi=hi, auc=res["overall_auc"],
                           **{f"{m}_{k}": g[m][k] for m in g for k in ("est", "lo", "hi")}))
    cur = pd.DataFrame(curves); cur.to_csv(RESULTS / "stage3_tradeoff.csv", index=False)
    print(cur[["method", "param", "acc", "eo_est", "eo_lo", "eo_hi", "dp_est"]].round(3).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for meth, mk in (("reweighing", "o-"), ("female threshold", "s-")):
        c = cur[cur.method == meth]
        ax[0].errorbar(c.eo_est.abs(), c.acc, yerr=[c.acc - c.acc_lo, c.acc_hi - c.acc], fmt=mk, label=meth, capsize=2)
        ax[1].errorbar(c.dp_est.abs(), c.acc, yerr=[c.acc - c.acc_lo, c.acc_hi - c.acc], fmt=mk, label=meth, capsize=2)
    ax[0].set_xlabel("|equal-opportunity gap (TPR female - male)|"); ax[1].set_xlabel("|demographic-parity gap|")
    for a in ax: a.set_ylabel("Accuracy (95% bootstrap CI)"); a.legend()
    ax[0].set_title("Accuracy vs fairness: equal opportunity"); ax[1].set_title("Accuracy vs fairness: demographic parity")
    fig.tight_layout(); fig.savefig(RESULTS / "stage3_tradeoff.png", dpi=110)

    res["tradeoff_csv"] = "stage3_tradeoff.csv"
    save_json(res, "stage3.json")


if __name__ == "__main__":
    main()

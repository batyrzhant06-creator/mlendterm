"""Stage 1 - Unsupervised learning: patient subgroups, k selection, stability, null model."""
from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture

from .common import BINARY, CATEGORICAL, NUMERIC, RESULTS, load_heart, save_json, set_seed

warnings.filterwarnings("ignore")
KS = list(range(2, 9))
SEED = 0


def feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Clustering space: standardised numerics + binaries + one-hots. The label is NOT used."""
    num = ((df[NUMERIC] - df[NUMERIC].mean()) / df[NUMERIC].std(ddof=0)).values
    bins = df[BINARY].values.astype(float)
    ohs = [np.eye(k)[df[c].values.astype(int)] * 0.5 for c, k in CATEGORICAL.items()]
    return np.hstack([num, bins, *ohs])


def select_k(X: np.ndarray) -> pd.DataFrame:
    rows = []
    for k in KS:
        km = KMeans(k, n_init=20, random_state=SEED).fit(X)
        gm = GaussianMixture(k, covariance_type="diag", reg_covar=0.1, n_init=5, random_state=SEED).fit(X)
        rows.append(dict(
            k=k,
            silhouette=silhouette_score(X, km.labels_),
            davies_bouldin=davies_bouldin_score(X, km.labels_),
            inertia=km.inertia_,
            gmm_bic=gm.bic(X),
        ))
    return pd.DataFrame(rows)


def gap_statistic(X: np.ndarray, n_ref: int = 20) -> list[float]:
    """Gap statistic against uniform reference boxes (third k criterion)."""
    rng = np.random.default_rng(SEED)
    lo, hi = X.min(0), X.max(0)
    gaps = []
    for k in KS:
        w = KMeans(k, n_init=10, random_state=SEED).fit(X).inertia_
        wr = [KMeans(k, n_init=3, random_state=SEED).fit(rng.uniform(lo, hi, X.shape)).inertia_
              for _ in range(n_ref)]
        gaps.append(float(np.mean(np.log(wr)) - np.log(w)))
    return gaps


def bootstrap_stability(X: np.ndarray, k: int, method: str, n_boot: int = 20) -> np.ndarray:
    """ARI between the full-data partition and partitions fitted on bootstrap resamples."""
    def fit_predict(Xtr, Xte):
        if method == "kmeans":
            m = KMeans(k, n_init=10, random_state=SEED).fit(Xtr)
            return m.predict(Xte)
        m = GaussianMixture(k, covariance_type="diag", reg_covar=0.1, n_init=3, random_state=SEED).fit(Xtr)
        return m.predict(Xte)

    ref = fit_predict(X, X)
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        out.append(adjusted_rand_score(ref, fit_predict(X[idx], X)))
    return np.array(out)


def null_model(X: np.ndarray, n_draws: int = 50) -> dict:
    """Show when good-looking clusters mean nothing.

    Null A: shuffle each column independently (keeps marginals, destroys structure).
    Null B: multivariate Gaussian with the same mean/covariance as the real data.
    We compare silhouette at each k with the real data, and show that UMAP of a structureless
    null still draws separated blobs.
    """
    rng = np.random.default_rng(SEED)
    res = {"real": {}, "shuffle": {}, "gauss": {}}
    for k in (2, 3, 4):
        res["real"][k] = silhouette_score(X, KMeans(k, n_init=10, random_state=SEED).fit_predict(X))
        for name in ("shuffle", "gauss"):
            vals = []
            for _ in range(n_draws):
                if name == "shuffle":
                    Xn = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
                else:
                    Xn = rng.multivariate_normal(X.mean(0), np.cov(X.T), size=len(X))
                vals.append(silhouette_score(Xn, KMeans(k, n_init=5, random_state=SEED).fit_predict(Xn)))
            res[name][k] = dict(mean=float(np.mean(vals)), sd=float(np.std(vals)),
                                p_ge_real=float(np.mean(np.array(vals) >= res["real"][k])))
    return res


def profile(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    d = df.copy()
    d["cluster"] = labels
    g = d.groupby("cluster")
    out = pd.DataFrame({
        "n": g.size(),
        "age": g["age"].mean(), "chol": g["chol"].mean(), "trestbps": g["trestbps"].mean(),
        "thalach": g["thalach"].mean(), "oldpeak": g["oldpeak"].mean(),
        "pct_male": g["sex"].mean() * 100, "pct_exang": g["exang"].mean() * 100,
        "mean_ca": g["ca"].mean(), "pct_cp0": g["cp"].apply(lambda s: (s == 0).mean() * 100),
        "disease_rate": g["disease"].mean() * 100,
    })
    return out.round(1)


def main() -> None:
    set_seed(SEED)
    df = load_heart()
    X = feature_matrix(df)
    sel = select_k(X)
    sel["gap"] = gap_statistic(X)
    sel.to_csv(RESULTS / "stage1_k_selection.csv", index=False)
    print(sel.round(3).to_string(index=False))

    stab = {}
    for method in ("kmeans", "gmm"):
        for k in (2, 3, 4, 5):
            a = bootstrap_stability(X, k, method)
            stab[f"{method}_k{k}"] = dict(mean=float(a.mean()), sd=float(a.std()))
    print({k: (round(v["mean"], 2), round(v["sd"], 2)) for k, v in stab.items()})

    # agreement between two clustering methods at chosen k
    K = int(sel.loc[sel.silhouette.idxmax(), "k"])
    km = KMeans(K, n_init=20, random_state=SEED).fit(X)
    gm = GaussianMixture(K, covariance_type="diag", reg_covar=0.1, n_init=5, random_state=SEED).fit(X)
    agg = AgglomerativeClustering(K).fit_predict(X)
    agree = dict(kmeans_vs_gmm=adjusted_rand_score(km.labels_, gm.predict(X)),
                 kmeans_vs_ward=adjusted_rand_score(km.labels_, agg))

    nulls = null_model(X)
    # Final choice of k is made in stage1 notes after reading criteria; keep both K and 3 profiles.
    prof = {}
    for k in sorted({K, 3}):
        lab = KMeans(k, n_init=20, random_state=SEED).fit_predict(X)
        prof[k] = profile(df, lab)
        prof[k].to_csv(RESULTS / f"stage1_profile_k{k}.csv")
        print(f"\nProfile k={k}\n", prof[k].to_string())

    # embeddings: PCA, t-SNE (2 perplexities), UMAP
    pca = PCA(2, random_state=SEED).fit(X)
    emb = {"PCA": pca.transform(X),
           "t-SNE p=10": TSNE(2, perplexity=10, random_state=SEED, init="pca").fit_transform(X),
           "t-SNE p=40": TSNE(2, perplexity=40, random_state=SEED, init="pca").fit_transform(X),
           "UMAP": umap.UMAP(random_state=SEED, n_neighbors=15).fit_transform(X)}
    lab = KMeans(K, n_init=20, random_state=SEED).fit_predict(X)
    fig, ax = plt.subplots(2, 4, figsize=(16, 7))
    for j, (name, E) in enumerate(emb.items()):
        ax[0, j].scatter(E[:, 0], E[:, 1], c=lab, cmap="tab10", s=14)
        ax[0, j].set_title(f"{name} - coloured by KMeans k={K}")
        ax[1, j].scatter(E[:, 0], E[:, 1], c=df["disease"], cmap="coolwarm", s=14)
        ax[1, j].set_title(f"{name} - coloured by disease (not used)")
    fig.tight_layout()
    fig.savefig(RESULTS / "stage1_embeddings.png", dpi=110)

    fig, ax = plt.subplots(1, 4, figsize=(16, 3.5))
    ax[0].plot(sel.k, sel.silhouette, "o-"); ax[0].set_title("Silhouette (KMeans)")
    ax[1].plot(sel.k, sel.gmm_bic, "o-"); ax[1].set_title("GMM BIC (lower better)")
    ax[2].plot(sel.k, sel.gap, "o-"); ax[2].set_title("Gap statistic")
    ax[3].plot(sel.k, sel.davies_bouldin, "o-"); ax[3].set_title("Davies-Bouldin (lower)")
    for a in ax: a.set_xlabel("k")
    fig.tight_layout(); fig.savefig(RESULTS / "stage1_k_criteria.png", dpi=110)

    # null-model figure: UMAP of Gaussian null looks clustered too
    rng = np.random.default_rng(SEED)
    Xn = rng.multivariate_normal(X.mean(0), np.cov(X.T), size=len(X))
    En = umap.UMAP(random_state=SEED).fit_transform(Xn)
    ln = KMeans(3, n_init=10, random_state=SEED).fit_predict(Xn)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(*emb["UMAP"].T, c=lab, cmap="tab10", s=14); ax[0].set_title("Real data, UMAP")
    ax[1].scatter(*En.T, c=ln, cmap="tab10", s=14); ax[1].set_title("Structureless Gaussian null, UMAP + KMeans k=3")
    fig.tight_layout(); fig.savefig(RESULTS / "stage1_null_model.png", dpi=110)

    save_json(dict(chosen_k_by_silhouette=K, stability=stab, method_agreement=agree, null_model=nulls,
                   k_selection=sel.round(4).to_dict("list")), "stage1.json")
    print("\nnull model", {a: {k: (round(v, 3) if isinstance(v, float) else {x: round(y, 3) for x, y in v.items()})
                              for k, v in b.items()} for a, b in nulls.items()})
    print("agreement", agree)


if __name__ == "__main__":
    main()

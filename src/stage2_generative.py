"""Stage 2 - VAE (beta sweep) and WGAN-GP on patient records; TSTR, mode-collapse, privacy tests."""
from __future__ import annotations

import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wasserstein_distance
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split

from .common import CATEGORICAL, RESULTS, SEEDS, decode, encode, load_heart, save_json, set_seed

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
BETAS = [0.1, 0.5, 1.0, 2.0, 4.0, 8.0]
GAN_CHECKPOINTS = [250, 500, 1000, 1500, 2000]
NOISE_SIGMAS = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
LATENT = 4
D_OUT = 28
LABEL_COL = 8  # position of 'disease' in the encoded matrix


# ---------------------------------------------------------------- layout helpers
def layout(slices):
    return [(slices[c][0], slices[c][1]) for c in CATEGORICAL]


def activate(raw: torch.Tensor, groups) -> torch.Tensor:
    parts = [raw[:, :5], torch.sigmoid(raw[:, 5:9])]
    parts += [torch.softmax(raw[:, s:e], -1) for s, e in groups]
    return torch.cat(parts, 1)


def sample_hard(soft: torch.Tensor, groups) -> np.ndarray:
    out = soft.detach().clone()
    out[:, 5:9] = torch.bernoulli(out[:, 5:9])
    for s, e in groups:
        idx = torch.multinomial(out[:, s:e].clamp_min(1e-8), 1)
        out[:, s:e] = F.one_hot(idx.squeeze(1), e - s).float()
    return out.numpy()


# ---------------------------------------------------------------- models
class VAE(nn.Module):
    def __init__(self, d=D_OUT, h=64, z=LATENT):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.mu, self.lv = nn.Linear(h, z), nn.Linear(h, z)
        self.dec = nn.Sequential(nn.Linear(z, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, d))

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.lv(h).clamp(-8, 4)

    def forward(self, x):
        mu, lv = self.encode(x)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        return self.dec(z), mu, lv


def vae_loss(raw, x, mu, lv, groups, beta):
    rec = F.mse_loss(raw[:, :5], x[:, :5], reduction="none").sum(1)
    rec = rec + F.binary_cross_entropy_with_logits(raw[:, 5:9], x[:, 5:9], reduction="none").sum(1)
    for s, e in groups:
        rec = rec - (x[:, s:e] * F.log_softmax(raw[:, s:e], -1)).sum(1)
    kl_dim = -0.5 * (1 + lv - mu.pow(2) - lv.exp())
    return (rec + beta * kl_dim.sum(1)).mean(), rec.mean().item(), kl_dim.sum(1).mean().item(), kl_dim.mean(0)


def train_vae(X: np.ndarray, groups, beta: float, seed: int, epochs: int = 200):
    set_seed(seed)
    model = VAE()
    opt = torch.optim.Adam(model.parameters(), 2e-3)
    Xt = torch.tensor(X)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 64):
            xb = Xt[perm[i:i + 64]]
            raw, mu, lv = model(xb)
            loss = vae_loss(raw, xb, mu, lv, groups, beta)[0]
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        raw, mu, lv = model(Xt)
        _, rec, kl, kl_dim = vae_loss(raw, Xt, mu, lv, groups, beta)
    return model, dict(recon=rec, kl=kl, active_dims=int((kl_dim > 0.05).sum()))


def vae_sample(model, n, groups):
    with torch.no_grad():
        return sample_hard(activate(model.dec(torch.randn(n, LATENT)), groups), groups)


class Gen(nn.Module):
    def __init__(self, zdim=16, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(zdim, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, D_OUT))
        self.zdim = zdim

    def forward(self, z):
        return self.net(z)


def make_critic(h=128):
    return nn.Sequential(nn.Linear(D_OUT, h), nn.LeakyReLU(0.2), nn.Linear(h, h), nn.LeakyReLU(0.2), nn.Linear(h, 1))


def train_wgan_gp(X: np.ndarray, groups, seed: int, checkpoints=GAN_CHECKPOINTS, n_critic=5, gp_w=10.0):
    """WGAN-GP; returns {iteration: generator state} snapshots so early-vs-late privacy can be compared."""
    set_seed(seed)
    G, D = Gen(), make_critic()
    oG = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.9))
    oD = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.9))
    Xt = torch.tensor(X)
    snaps = {}
    for it in range(1, max(checkpoints) + 1):
        for _ in range(n_critic):
            real = Xt[torch.randint(0, len(Xt), (64,))]
            fake = activate(G(torch.randn(64, G.zdim)), groups).detach()
            a = torch.rand(64, 1)
            inter = (a * real + (1 - a) * fake).requires_grad_(True)
            g = torch.autograd.grad(D(inter).sum(), inter, create_graph=True)[0]
            gp = ((g.norm(dim=1) - 1) ** 2).mean()
            lossD = D(fake).mean() - D(real).mean() + gp_w * gp
            oD.zero_grad(); lossD.backward(); oD.step()
        lossG = -D(activate(G(torch.randn(64, G.zdim)), groups)).mean()
        oG.zero_grad(); lossG.backward(); oG.step()
        if it in checkpoints:
            snaps[it] = {k: v.clone() for k, v in G.state_dict().items()}
    return G, snaps


def gan_sample(G, state, n, groups):
    G.load_state_dict(state)
    with torch.no_grad():
        return sample_hard(activate(G(torch.randn(n, G.zdim)), groups), groups)


# ---------------------------------------------------------------- evaluation
def clf_auc(Xa, ya, Xb, yb, kind):
    if len(set(ya)) < 2:
        return 0.5
    m = LogisticRegression(max_iter=2000) if kind == "lr" else RandomForestClassifier(200, random_state=0, n_jobs=-1)
    return roc_auc_score(yb, m.fit(Xa, ya).predict_proba(Xb)[:, 1])


def nn_dist(A, B):
    d = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    return np.sqrt(d.min(1))


class Evaluator:
    def __init__(self, train_df, test_df, stats, slices):
        self.stats, self.slices = stats, slices
        self.Ztr = encode(train_df, stats)[0]
        self.Zte = encode(test_df, stats)[0]
        self.keep = [i for i in range(D_OUT) if i != LABEL_COL]
        self.ytr, self.yte = train_df["disease"].values, test_df["disease"].values
        self.base = {k: clf_auc(self.Ztr[:, self.keep], self.ytr, self.Zte[:, self.keep], self.yte, k) for k in ("lr", "rf")}
        self.km = KMeans(3, n_init=10, random_state=0).fit(self.Ztr[:, self.keep])
        self.real_occ = np.bincount(self.km.labels_, minlength=3) / len(self.Ztr)
        self.dcr_holdout = nn_dist(self.Zte, self.Ztr)
        self.corr_real = np.corrcoef(self.Ztr[:, :9].T)

    def __call__(self, M: np.ndarray) -> dict:
        df = decode(M, self.slices, self.stats)
        Z = encode(df, self.stats)[0]
        r = {}
        for k in ("lr", "rf"):
            r[f"tstr_{k}"] = clf_auc(Z[:, self.keep], df["disease"].values, self.Zte[:, self.keep], self.yte, k)
            r[f"trtr_{k}"] = self.base[k]
        # quality
        r["wasserstein"] = float(np.mean([wasserstein_distance(self.Ztr[:, j], Z[:, j]) for j in range(5)]))
        cs = np.corrcoef(Z[:, :9].T + 1e-9 * np.random.randn(9, len(Z)))
        r["corr_diff"] = float(np.linalg.norm(np.nan_to_num(cs) - self.corr_real) / 9)
        X2 = np.vstack([self.Ztr, Z]); y2 = np.r_[np.zeros(len(self.Ztr)), np.ones(len(Z))]
        r["disc_auc"] = float(cross_val_score(RandomForestClassifier(100, random_state=0, n_jobs=-1), X2, y2, cv=5, scoring="roc_auc").mean())
        # mode collapse
        occ = np.bincount(self.km.predict(Z[:, self.keep]), minlength=3) / len(Z)
        r["tv_cluster"] = float(0.5 * np.abs(occ - self.real_occ).sum())
        r["min_cluster_ratio"] = float((occ / self.real_occ).min())
        r["std_ratio"] = float(np.mean(Z[:, :5].std(0) / (self.Ztr[:, :5].std(0) + 1e-9)))
        r["unique_frac"] = float(len(np.unique(Z, axis=0)) / len(Z))
        # privacy
        d_syn = nn_dist(Z, self.Ztr)
        r["dcr_syn_median"] = float(np.median(d_syn))
        r["dcr_holdout_median"] = float(np.median(self.dcr_holdout))
        r["exact_copy_frac"] = float((d_syn < 1e-5).mean())
        mem = nn_dist(self.Ztr, Z); non = nn_dist(self.Zte, Z)
        r["mia_auc"] = float(roc_auc_score(np.r_[np.ones(len(mem)), np.zeros(len(non))], -np.r_[mem, non]))
        return r


def noisy_copy(Ztr, sigma, rng):
    Zn = Ztr.copy()
    Zn[:, :5] += rng.normal(0, sigma, Zn[:, :5].shape)
    Zn[:, 5:] = np.clip(Zn[:, 5:] + rng.normal(0, sigma, Zn[:, 5:].shape), 0, 1)
    return Zn


def run_seed(df, seed):
    train, test = train_test_split(df, test_size=0.3, stratify=df["disease"], random_state=seed)
    Ztr, slices, stats = encode(train)
    groups = layout(slices)
    ev = Evaluator(train, test, stats, slices)
    rows = []
    rng = np.random.default_rng(seed)
    for beta in BETAS:
        model, info = train_vae(Ztr, groups, beta, seed)
        M = vae_sample(model, len(Ztr), groups)
        rows.append(dict(seed=seed, family="VAE", param=beta, **info, **ev(M)))
    G, snaps = train_wgan_gp(Ztr, groups, seed)
    for it, st in snaps.items():
        M = gan_sample(G, st, len(Ztr), groups)
        rows.append(dict(seed=seed, family="WGAN-GP", param=it, **ev(M)))
    for s in NOISE_SIGMAS:
        rows.append(dict(seed=seed, family="noisy copy", param=s, **ev(noisy_copy(Ztr, s, rng))))
    return rows


def figures(df, runs):
    summ = runs.groupby(["family", "param"]).agg(["mean", "std"])
    summ.columns = ["_".join(c) for c in summ.columns]
    summ.to_csv(RESULTS / "stage2_summary.csv")
    fig, ax = plt.subplots(figsize=(7, 5))
    for fam, mk in (("noisy copy", "s-"), ("VAE", "o-"), ("WGAN-GP", "^-")):
        s = summ.loc[fam]
        ax.errorbar(s["mia_auc_mean"], s["tstr_rf_mean"], xerr=s["mia_auc_std"], yerr=s["tstr_rf_std"], fmt=mk, label=fam, capsize=2)
    ax.axhline(runs["trtr_rf"].mean(), ls="--", c="gray"); ax.axvline(0.5, ls=":", c="gray")
    ax.set_xlabel("Membership-inference AUC (0.5 = no leak)"); ax.set_ylabel("TSTR AUC (random forest)")
    ax.set_title("Utility vs privacy (mean +/- sd over 5 seeds)"); ax.legend()
    fig.tight_layout(); fig.savefig(RESULTS / "stage2_utility_privacy.png", dpi=110)

    # latent space + interpolation (seed 0, all data)
    Z, slices, stats = encode(df); groups = layout(slices)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    interp = None
    for a, beta in zip(ax, (0.1, 1.0, 4.0)):
        model, info = train_vae(Z, groups, beta, 0)
        with torch.no_grad():
            mu = model.encode(torch.tensor(Z))[0].numpy()
        P = PCA(2).fit_transform(mu) if mu.std(0).max() > 1e-6 else mu[:, :2]
        a.scatter(P[:, 0], P[:, 1], c=df["disease"], cmap="coolwarm", s=12)
        a.set_title(f"VAE latent (mu, PCA), beta={beta}, active dims={info['active_dims']}")
        if beta == 1.0:
            young = int(df[(df.disease == 0) & (df.age < 45)].index[0]); old = int(df[(df.disease == 1) & (df.age > 62)].index[0])
            ts = np.linspace(0, 1, 7)
            with torch.no_grad():
                za, zb = model.encode(torch.tensor(Z[[young, old]]))[0]
                zs = torch.stack([(1 - t) * za + t * zb for t in ts])
                soft = activate(model.dec(zs), groups).numpy()
            M = soft.copy()
            for s_, e_ in groups:
                idx = soft[:, s_:e_].argmax(1); M[:, s_:e_] = np.eye(e_ - s_)[idx]
            M[:, 5:9] = (soft[:, 5:9] > 0.5)
            interp = decode(M, slices, stats)[["age", "sex", "chol", "thalach", "oldpeak", "cp", "exang", "disease"]]
            interp["P(disease)"] = soft[:, LABEL_COL].round(2); interp.insert(0, "t", ts.round(2))
            interp.to_csv(RESULTS / "stage2_interpolation.csv", index=False)
    fig.tight_layout(); fig.savefig(RESULTS / "stage2_latent_space.png", dpi=110)
    print("\ninterpolation:\n", interp.to_string(index=False))


def main():
    """`python -m src.stage2_generative SEED` runs one seed; no argument aggregates all saved seeds."""
    df = load_heart()
    if len(sys.argv) > 1:
        seed = int(sys.argv[1])
        pd.DataFrame(run_seed(df, seed)).to_csv(RESULTS / f"stage2_seed{seed}.csv", index=False)
        print("seed", seed, "done", flush=True)
        return
    runs = pd.concat([pd.read_csv(RESULTS / f"stage2_seed{s}.csv") for s in SEEDS])
    runs.to_csv(RESULTS / "stage2_runs.csv", index=False)
    figures(df, runs)
    cols = ["tstr_lr", "tstr_rf", "trtr_rf", "wasserstein", "corr_diff", "disc_auc", "tv_cluster", "min_cluster_ratio",
            "std_ratio", "dcr_syn_median", "dcr_holdout_median", "exact_copy_frac", "mia_auc"]
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    print(runs.groupby(["family", "param"])[cols].mean().round(3).to_string())
    print(runs.groupby(["family", "param"])[["tstr_rf", "mia_auc"]].std().round(3).to_string())
    save_json(dict(note="see stage2_runs.csv / stage2_summary.csv"), "stage2.json")


if __name__ == "__main__":
    main()

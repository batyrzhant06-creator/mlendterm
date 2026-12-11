# Digital Patient Twins - RK2 Project 4 (Machine Learning II)

Can synthetic patients replace real ones? **Thesis:** *synthetic patients are private only if they are useless.*
Data: UCI Heart Disease (Cleveland, 302 unique rows) in `data/heart.csv`.

## Run it
```bash
pip install -r requirements-research.txt      # everything, incl. torch + umap
python -m src.stage1_clustering                # ~30 s   -> results/stage1_*
for s in 0 1 2 3 4; do python -m src.stage2_generative $s; done   # ~70 s per seed on 1 CPU core
python -m src.stage2_generative                # aggregate seeds, figures -> results/stage2_*
python -m src.stage3_fairness                  # ~1 min  -> results/stage3_*
python -m src.train_model                      # trains API model, logs to MLflow (sqlite:///mlflow.db)
python -m src.drift                            # PSI/KS drift simulation -> results/stage4_drift.json
pytest -q && ruff check .                      # 16 tests, lint
uvicorn app.main:app --reload                  # http://localhost:8000/docs
docker build -t patient-twins . && docker run -p 8000:8000 patient-twins
```
All randomness is seeded (seeds 0-4 for anything stochastic; mean +/- sd reported over 5 seeds).
Stage 2 numbers are for CPU torch 2.15; GAN results can differ slightly across hardware.

## Layout
`src/stage1_clustering.py`, `stage2_generative.py`, `stage3_fairness.py`, `train_model.py`, `drift.py` | `app/main.py` (FastAPI:
`/predict`, `/health`, Pydantic validation) | `tests/` | `.github/workflows/ci.yml` (lint, test, build) | `docs/MODEL_CARD.md`,
`docs/stage5_case_and_essay.md` | `results/` (CSV/JSON/PNG, reproducible from the commands above).

## Key results
| Stage | Result |
|---|---|
| 1 | k=3 (gap statistic max; bootstrap ARI 0.70 +/- 0.14 KMeans, 0.71 +/- 0.14 GMM). Silhouette is low (0.18) and a structureless Gaussian null scores 0.14 (0.17 at k=2 vs 0.20 real): clusters are weakly separated slices of a continuum. |
| 2 | WGAN-GP TSTR AUC 0.918 +/- 0.013 vs real-data 0.906; MIA AUC 0.54 +/- 0.02. VAE collapses at high beta (beta=8: 0 active latent dims, TSTR 0.51). Noisy copy leaks (MIA 0.78 at TSTR 0.87). |
| 3 | TPR gap (F-M) -0.08 [-0.27, 0.10]; FPR gap -0.14 [-0.22, -0.06]; proxy for sex: `thal`. |
| 4 | Drift sim: covariate shift triggers 3-5 feature alerts, AUC barely moves; concept drift triggers 0-1 alerts, AUC drops from 0.91 to 0.75. |

## Rollback plan
* **Versioning:** each image is tagged with the git SHA and `MODEL_VERSION` (see `src/model_def.py`); keep the last 3 images.
* **Triggers:** `/health` not ok for 5 min; PSI > 0.2 (or KS p < 0.01) on >= 2 features for 2 consecutive weekly windows; labelled-outcome AUC drops
  more than 0.05 below the 0.92 CV baseline; any fairness-gap CI that excludes 0 on a metric it previously included.
* **First triage step:** compare input alerts with labelled performance. Input alerts without an AUC drop mean covariate drift (re-check
  calibration, plan retraining); an AUC drop without input alerts means concept drift (stop using the score, investigate labels).
* **Rollback:** `docker run -p 8000:8000 patient-twins:<previous-sha>` (or `git revert <sha>`, let CI rebuild). If no safe version exists, serve
  503 from `/predict` so users fall back to clinical judgement.
* **After rollback:** record the incident, re-run `python -m src.drift`, and re-open the Model Card.

## Honest limits
Single site, 302 patients, wide intervals; the CI workflow and Dockerfile were written but **not executed in this environment** (no Docker or GitHub runner) - run them once and fix anything that breaks.

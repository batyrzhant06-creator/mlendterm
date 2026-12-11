# Model Card - Heart-disease risk score (Digital Patient Twins, RK2 Project 4)

**Version** 1.0.0 | **Type** logistic regression (13 inputs, standardised numerics + one-hot categoricals) | **Status** research prototype

**Intended use.** Teaching and research on synthetic patient data, fairness auditing and MLOps. **Not** for diagnosis, triage or any
clinical decision; not a medical device. Every API response carries this disclaimer.

**Data.** UCI Heart Disease (Cleveland), 303 rows, 1 duplicate removed, 302 used; public and anonymised. Label `disease` = 1 - `target`
because the public CSV's `target` is inverted relative to clinical markers (checked in `tests/test_data.py`).
Population: one US clinic, collected decades ago; 32% female (96/302), ages 29-77.
Not representative of any current population.

**Performance (5x5 repeated stratified CV, threshold 0.5).** AUC 0.920 +/- 0.026 (fold sd); out-of-fold accuracy 0.868.

| Group | n | Prevalence | TPR | FPR | AUC |
|---|---|---|---|---|---|
| Female | 96 | 0.25 | 0.75 | 0.014 | 0.935 |
| Male | 206 | 0.55 | 0.83 | 0.152 | 0.892 |
| Age <50 | 87 | 0.30 | 0.69 | 0.016 | 0.920 |
| Age 50-59 | 125 | 0.48 | 0.83 | 0.123 | 0.916 |
| Age 60+ | 90 | 0.58 | 0.87 | 0.158 | 0.888 |
| Female and 60+ | 38 | 0.34 | 0.77 | 0.040 | 0.889 |

**Fairness (95% bootstrap CIs, 1000 resamples; female minus male).**
Equal-opportunity gap (TPR) -0.083 [-0.273, 0.103], so no detectable TPR disparity (only 24 diseased women).
False-positive gap -0.138 [-0.220, -0.064], meaning men get significantly more false alarms.
Demographic-parity gap -0.331 [-0.434, -0.225] is large but mostly reflects different base rates (25% vs 55%), so it is not
treated as evidence of bias. Equal opportunity and demographic parity cannot both be satisfied when prevalence differs.
Intersection (female and 60+, n=38): TPR gap -0.055 [-0.324, 0.183]; too few cases for a conclusion.
**Proxy:** removing `sex` does not remove it. Sex is predictable from the other features (AUC 0.77); `thal` is the strongest proxy
(drop in AUC 0.059 when removed). The model without `sex` still shows a DP gap of -0.281 [-0.389, -0.169].

**Mitigation and trade-off.** Reweighing (sex x label) at full strength flips the TPR gap to +0.044 and cuts the DP gap to
-0.224, at a cost of 2.0 points of accuracy (0.868 to 0.848); a lower female threshold (0.30) gives TPR gap 0.000 at accuracy
0.851 but raises female false positives. All TPR-gap intervals contain 0, so no mitigation is statistically justified. The
deployed model uses **no mitigation**; the curves are in `results/stage3_tradeoff.png`.

**Synthetic data caveat.** A WGAN-GP trained on this data matched real-data utility (TSTR AUC 0.918 vs 0.906) with a
distance-based membership-inference AUC of 0.54 +/- 0.02. This is evidence against one weak attacker, not a privacy guarantee.

**Limitations and risks.** Tiny single-site sample; wide intervals; no external validation (the Epic Sepsis Model case shows
how much performance can drop); categorical codes follow the public CSV and were not clinically verified; calibration was
not assessed beyond AUC. Who could be harmed: patients if the score were used clinically (missed cases, 25% of diseased
women and 17% of diseased men are missed at threshold 0.5), and groups under-represented in the training data.

**Monitoring.** PSI > 0.2 or KS p < 0.01 on inputs, plus labelled-outcome AUC tracking; input monitoring alone missed simulated
concept drift. See README for the rollback plan.

**Would I sign it?** For a classroom demonstration, yes. For any clinical use, no.

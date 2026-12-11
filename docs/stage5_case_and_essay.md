# Stage 5 - Case study and essay

## Case study: the Epic Sepsis Model and its external validation

**What happened.** The Epic Sepsis Model (ESM) is a proprietary penalised logistic-regression early-warning score that runs inside
Epic's EHR at hundreds of US hospitals. Wong et al. (JAMA Internal Medicine, 2021) validated it independently on 38,455
hospitalisations (27,697 patients) at Michigan Medicine, where sepsis occurred in 7% of stays. The hospitalisation-level AUC was
**0.63** (95% CI 0.62-0.64), well below the 0.76-0.83 reported by the vendor. At the alerting threshold, sensitivity was 33%,
the PPV 12%, 18% of all patients triggered an alert, and 67% of sepsis cases were missed.
Differences in how "onset" was defined (billing codes versus clinical criteria, and whether scores after clinician
intervention were counted) explain much of the gap.

**How it ties to my results.**

1. *Internal numbers flatter the model.* My logistic-regression risk model reaches a cross-validated AUC of 0.92 +/- 0.03, but
   it was fitted and validated on one site (302 Cleveland records). The ESM's gap (vendor 0.76-0.83 vs external 0.63)
   is the same failure at scale; my 0.92 is an internal estimate, not evidence of clinical performance.
2. *Concept drift is invisible to input monitoring.* In my drift simulation, a changed label rule left PSI/KS silent
   (0 alerts in 3 of 5 seeds) while AUC fell from about 0.91 to 0.75. The ESM's problem was a mismatch in what "sepsis onset" means.
   Monitoring inputs alone would not have caught it; labelled outcome monitoring is required.
3. *Alert burden.* Alerting 18% of patients with 12% PPV produces alert fatigue. In my model, the false-positive gap
   (male 15% vs female 1.4%) shows the same asymmetry: errors fall unevenly on groups.
4. *Opacity.* A proprietary score cannot be audited. My model is a logistic regression with a Model Card, subgroup
   tables with confidence intervals, and a documented rollback plan.
5. *Thesis link.* Synthetic patients inherit the training distribution. They cannot fix a distribution shift
   between sites, so a model trained on twins would fail externally in the same way as the ESM.

*Sources:* Wong A. et al., JAMA Intern Med 2021;181(8):1065-1070, doi:10.1001/jamainternmed.2021.2626; editorial by Habib,
Lin, Grant, JAMA Intern Med 2021;181(8):1040-1041. Check figures against the papers before the viva.

## Essay: My project in 2030

By 2030 I expect the question "can synthetic patients replace real ones?" to be asked less often and answered with more care.

**Foundation models.** Tabular foundation models (TabPFN-style in-context learners) already perform well on small tables like mine
without training a GAN at all, and large clinical models can produce realistic records from text. This makes generation
cheap, so quality is no longer the bottleneck; evidence of *what a generator memorised* is. My membership-inference
and nearest-neighbour tests would need to become a standard release gate, run against much stronger attackers than my
distance-based one (AUC 0.54 for the best GAN is reassuring only against that attacker).

**Regulation.** Synthetic data is not automatically anonymous: if a record can be linked to a person, health-data law still applies,
and medical-AI rules (for example, the EU AI Act's high-risk category and medical-device regulation) expect documented
data governance, subgroup performance, human oversight and post-market monitoring. My Model Card, CI and drift plan are
a small version of that paper trail. Formal guarantees such as differential privacy will matter more than empirical
attacks, because "we tried one attack and it failed" will not satisfy a regulator.

**Edge AI.** A logistic regression with 13 inputs can run on a clinic tablet or a wearable. Moving inference to the device
keeps records local, and federated training could make shared synthetic data unnecessary for some uses. The cost is that
I lose central monitoring: drift detection must run on-device and report only aggregates.

**Explainability.** Clinicians will ask why a patient was flagged. A linear model gives coefficients, but explanations built on
proxies (my analysis found `thal` carries the most sex information) can mislead. I expect counterfactual explanations,
calibrated probabilities and uncertainty intervals to be required rather than optional.

In 2030 my project would be a monitored, documented, privacy-tested component, not a clever generator. The strongest lesson
from this work is that the evidence has to be rebuilt at every new site.

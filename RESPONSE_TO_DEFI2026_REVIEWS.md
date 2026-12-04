# Response to DEFI 2026 Reviews — Submission 17

Submitted title: *Policy-Weighted Calibration Loss for Governance-Aware Explainable AI in Digital Poverty Targeting* (rejected).
Revised manuscript: `Paper.tex`, retitled *Cost-Sensitive Loss or Cost-Sensitive Threshold? A Household-Level Evaluation of Gradient Boosting for Poverty Targeting*. The paper is now framed around one question: does building the 4:1 cost into the loss beat applying it at the threshold? The equal-budget and cost-ratio results are its main findings.

## Summary of the revision

The reviews confirmed problems we also found when auditing our own pipeline (`AUDIT_REPORT.md`):

- **Person-level leakage.** The submitted experiments split the data by person. Members of the same household could appear in both training and test data.
- **The "PWC" model was not the loss we described.** The headline tables reported a model trained with weighted BCE plus sigmoid calibration. That is not the focal-type objective in Eq. (2).
- **The figures and tables came from different experiments.** This is the cause of the R1.1 discrepancy.

All results were therefore regenerated on 2,988 households. We used five stratified, household-disjoint 60/20/20 splits. Each validation set is split into separate halves, one for fitting calibration and one for choosing the threshold.

We no longer claim a new loss. The paper now says that the objective (Eq. (3) in the revision) is exactly positive-class-weighted focal loss. It is evaluated as an empirical benchmark against that loss and its components. The new analyses below (equal budget, cost-ratio sweep, calibration × decision rule) are produced by `run_reviewer_analyses.py` from the saved predictions. Its 4:1 results reproduce Table I exactly.

---

## Reviewer 1

**R1.1 — Figure 3 vs. Tables V/VIII (ECE 0.1230 / FNR 9.8% vs. 0.0251 / 11.7%).**
The reviewer is right: the two sets of numbers come from different experiments.

- **Old Figure 3 (ECE 0.1230):** made by `run_sensitivity_grid.py`. It used the raw custom-objective model on a row-level split, scaled before splitting.
- **Old tables (ECE 0.0251):** came from a different model, weighted BCE with sigmoid calibration.
- **FNR 9.8%:** we cannot trace its source, because no prediction file was saved for it.

All of these values have been withdrawn. The new sensitivity figure (Fig. 3) plots recall, Brier score, ECE and cost for all 12 cells of the stated grid, α ∈ {1, 2, 4, 8} and γ ∈ {0, 1, 2}, on seed 42. Every cell uses the same model settings, splits and threshold protocol as the main benchmark. At α=4, γ=2 it reproduces the saved predictions: threshold 0.332, recall 0.842, ECE 0.135, cost 269. The text states that this is a single-seed result and must not be compared with the five-seed values in Table I. The parameter range in the text now matches the grid.

**R1.2 — Post-hoc calibration can change exclusion error; threshold protocol; equal-budget comparison.**
We agree, and the claim that it cannot has been removed. Table II now reports both decision rules, with classifications made *after* calibration:

- **Fixed threshold 0.5:** calibration changes classifications a lot. BCE recall goes from 0.402 (raw) to 0.341 (Platt) and 0.332 (isotonic). Class-weighted focal recall goes from 0.526 to 0.307 and 0.296.
- **4:1 threshold re-selected on the decision half:** Platt gives exactly the same classifications as raw scores, because it is strictly increasing. Isotonic regression creates tied scores, which do change the selections (class-weighted focal recall 0.741 vs 0.758).

We also added the equal-budget comparison you requested (new Table III and Fig. 2). Every model assists the same top-*k* households, at 15%, 22.2%, 30% and 40% of the test set. Across models, recall differs by at most 0.022, which is within the across-split SD. So the recall gains seen at cost-selected thresholds come mostly from selecting more households, not from ranking poor households better.

**R1.3 — g_i/h_i and α.**
Thank you; the earlier statement was wrong. For one positive example, α multiplies both g_i and h_i, so the ratio g_i/h_i does not depend on α before Hessian flooring. The revised Section IV-A says this and explains where α does have an effect:

- It changes the relative weight of positive and negative examples in the leaf sums G and H.
- Through those sums, it changes the split gain under λ=1.
- It changes the min-child-weight constraint, which bounds H.
- Where the 10⁻⁶ Hessian floor applies, the ratio is no longer α-invariant.

**R1.4 — Lemma 3 and the O(2^-D) bound; convergence.**
Removed. The paper makes no claim about tree depth or convergence. It states that the custom Hessian is floored at 10⁻⁶ as a safeguard, because the true Hessian is negative for confidently wrong predictions (about 36% of logits in [−10, 10] for γ=2). We also checked whether the floor matters. It never activated in any training iteration: the smallest Hessian was 6.4×10⁻⁵, and floors from 10⁻⁸ to 10⁻⁴ give the same test metrics. Finite updates are not presented as evidence of stability, and no general convergence claim is made.

**R1.5 — Novelty; ranking vs. calibration; reference [26].**
The objective is class-weighted focal loss, and the revision says so in Sections I and IV-A. The contribution is restated as a household-level, leakage-free benchmark that compares the objective with its components (BCE, weighted BCE, focal) and with LightGBM.

Ranking and calibration are now reported separately:
- **Ranking:** ROC-AUC and the equal-budget recall.
- **Calibration:** Brier score and ECE.
- **Decisions:** threshold-dependent recall and cost.

On Mukhoti et al. [26]: their finding concerns overconfident deep networks and uses no positive-class weighting. We cite it and explain why it does not predict calibration for weighted boosted trees. In our data, both focal (ECE 0.088) and class-weighted focal (0.128) are less well calibrated than BCE (0.067) on raw scores. After Platt scaling all three are similar (about 0.04), as the new reliability figure (Fig. 1) shows.

---

## Reviewer 2

**R2.1 — Novelty; compare against class-weighted focal loss in XGBoost.**
The proposed objective *is* class-weighted focal loss in XGBoost (α=4, γ=2), so the requested comparison is the model itself. The benchmark also includes each component on the same splits: BCE, weighted BCE (γ=0), focal loss (α=1), and LightGBM. Across five splits, class-weighted focal loss is not better than these simpler baselines on cost, recall at equal budget, or calibration.

**R2.2 — Asymmetric weighting alone had higher recall (0.919 vs 0.883).**
The 0.919 / 0.883 values came from the person-level experiment and have been withdrawn. In the household-level re-run at the 4:1 threshold, recall is:

| Model | Recall |
|---|---|
| Weighted BCE | 0.755 |
| Class-weighted focal | 0.758 |
| Focal | 0.798 (highest) |

At equal budgets, recall for all models differs by at most 0.022. We therefore no longer say the full loss is preferred. Recall at a cost-selected threshold mostly reflects how many households that threshold selects.

**R2.3 — Justify the 4:1 cost ratio.**
We could not find a local estimate of the relative harm of exclusion and inclusion errors. The World Bank targeting review [grosh2022] does not prescribe a ratio. The paper now presents 4:1 as an assumed scenario, not a policy value.

The threshold is re-selected for ratios 1, 2, 3, 4, 6, 8 and 10 (new Table IV). The lowest-cost model changes with the ratio:

| FN:FP ratio | Lowest mean cost |
|---|---|
| 1 and 2 | BCE |
| 3 | BCE tied with LightGBM |
| 4 and 10 | Focal |
| 6 | LightGBM |
| 8 | BCE |

At 4:1, BCE has the lowest cost on 3 of the 5 splits. Under the main configuration, class-weighted focal loss never has the lowest mean cost. It does become cheapest under two protocol variants (majority household labels, and a log-odds initial margin), in each case winning only 3 of 5 splits (Table VI). This instability is itself evidence that the differences are within split-to-split noise. Building the ratio into training gave no benefit over applying it through the threshold of an unweighted model.

**R2.4 — How thresholds were applied with Platt/isotonic calibration.**
See R1.2. Section V and the new Table II state that:
- calibration maps are fitted on the calibration half only;
- test classifications are made after calibration;
- results are reported both at a fixed 0.5 threshold and with the 4:1 threshold re-selected on the separate decision half.

**R2.5 — McNemar pairing under repeated CV.**
Predictions from the repeated splits are no longer pooled. Exact McNemar tests are run only on the 598 seed-42 test households. The two classifiers being compared are each scored on the same households, with model-specific thresholds chosen on the decision half. *b* counts households where BCE is wrong and the candidate right; *c* counts the reverse. p-values are Holm-adjusted over four comparisons.

The paper now states the direction of each result. In the three significant comparisons *c > b*, so BCE is correct more often than focal, class-weighted focal and LightGBM (accuracy 0.704 vs 0.645, 0.656 and 0.669). Those models select more households and therefore make more false positives. Their 4:1 costs on this split are still close to BCE's (263 and 269 vs 261 for the two focal models).

The paper states that the tests concern correctness on this one split. They do not cover cost or calibration, and they do not generalise across the overlapping repeated splits [dietterich1998]. Five-split results are reported only as descriptive means and SDs.

To quantify uncertainty across splits properly, we added a 30-split analysis (new Table V, `run_repeated_splits.py`). It uses the same protocol on seeds 1000–1029. Paired differences from BCE are summarised with the corrected resampled t-test of Nadeau and Bengio [nadeau2003], which accounts for the overlap between repeated training and test sets:

| Difference from BCE (95% corrected CI) | 4:1 cost | Raw ECE |
|---|---|---|
| Weighted BCE | −0.7 [−23.5, 22.1] | +0.027 [0.013, 0.041] |
| Focal | −3.5 [−18.7, 11.8] | +0.021 [0.002, 0.040] |
| Class-weighted focal | −3.2 [−24.6, 18.2] | +0.061 [0.042, 0.080] |
| LightGBM | +1.7 [−30.7, 34.0] | +0.009 [−0.003, 0.020] |

No model differs from BCE in cost, equal-budget recall or ROC-AUC. Class weighting worsens raw calibration systematically: class-weighted focal is worse than BCE in all 30 splits. After Platt scaling, every model's mean ECE is within 0.002 of BCE's.

## Additional check: per-model hyperparameter tuning

Using one fixed configuration could favour some objectives, so we also tuned each model separately on the five main splits (`run_tuning_check.py`). The grid was depth {3, 6} × learning rate {0.05, 0.1} × rounds {150, 300}. Each configuration was selected by PR-AUC on the calibration half, and the threshold on the decision half.

- ROC-AUC rises to 0.807–0.820 for all models.
- Weighted BCE has the lowest mean 4:1 cost (253.2 vs 258.6 for BCE). It is cheaper than BCE on 3 splits and more expensive on 2.
- Class-weighted focal (265.0) remains more expensive than BCE on average.

Tuning changes the cost ordering but favours no loss consistently, so the conclusions are unchanged.

## Further changes in the final revision (v3)

These go beyond the reviewers' points and were found in our own full audit:

- **Linear proxy-means test (PMT) baseline under the same protocol.** The submitted version reported a large advantage of machine learning over a logistic-regression PMT. That comparison used the leaky person-level split and a fixed 0.5 threshold. Under household-disjoint splits with the same calibration and threshold protocol, the PMT is at least as good as every boosted model:
  - mean 4:1 cost 265.2 over five splits and 261.1 over 30 splits, versus 272.2 and 278.2 for BCE;
  - ROC-AUC 0.820;
  - best raw calibration;
  - cheaper than BCE in 24 of 30 splits, though the corrected cost interval includes zero.

  We report this in Tables I, III, V and VI.
- **Decision-theoretic threshold.** We added a third rule: the threshold 1/(1+r) = 0.2 applied to Platt-calibrated probabilities with no threshold search. It costs 5–10 less than the searched threshold on average, but the intervals include zero.
- **Population-minimiser argument (Section IV-B).** For every loss studied, the population minimiser is a strictly increasing transformation of P(y=1|x). Class weighting therefore changes calibration and 0.5-threshold labels, but not the population ranking. This explains the equal-budget results and replaces the withdrawn Theorem/Lemma material.
- **Disclosed implementation asymmetry.** XGBoost fits an intercept for built-in BCE but starts custom objectives at margin 0.5. Restarting the focal models from the training log-odds changes their costs by up to 9 units and reorders the models (Table VI).
- **Majority-label sensitivity results** are now reported. Only 10 household labels change, but the stratified splits change with them, and class-weighted focal loss becomes cheapest on average (286.8 vs 293.8), again winning only 3 of 5 splits.
- **Subgroup metric corrected.** The submitted "equalized-odds difference" was the mean of the TPR and FPR gaps. We now report ΔTPR and ΔFPR separately, with the equalized-odds gap taken as their maximum.
- **Removed material.** Two references in the submitted version could not be verified and were removed: Kshirsagar, Waldinger & Levin (2021) and Norambuena & Torres (2020). The UCI Adult "cross-dataset" analysis, the hardware benchmarks and the SHAP stability claims were also removed, because they did not address the research question.

## Final audit (v5)

A full reproducibility and mathematical audit was run on the final version (`AUDIT_PHASE1.md`, `AUDIT_PHASES2-6.md`).

- **Reproducibility.** All results reproduce bit-for-bit. `validate_all_claims.py` checks all 432 reported numbers against the saved outputs. `test_math_verification.py` verifies the derivatives, the population-minimiser argument and the Bayes threshold symbolically and numerically.
- **Hessian floor.** The custom Hessian floor (10⁻⁶) never activated during training, so the main runs are exact Newton-boosting fits.
- **Subgroup gaps.** These are now reported over 30 splits, not one. The urban–rural gap comes from false positives; the sex-of-head gap comes from recall. No loss changes either gap detectably.
- **PMT.** The logistic-regression PMT has the lowest cost at all seven cost ratios, and under majority labels.

---

## Remaining limitations (stated in the paper)

- One dataset. Repeated test partitions overlap; the corrected resampled t-test handles this only approximately.
- The tuning grid is small and covers five splits.
- No external validation and no real programme budget.
- The household-label rule needs confirming against the dataset documentation. A majority-label sensitivity run is provided.
- Subgroup metrics are descriptive only.

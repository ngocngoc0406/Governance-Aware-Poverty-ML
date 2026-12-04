# Cost-Sensitive Loss or Cost-Sensitive Threshold? Poverty-Targeting Benchmark

Code and results for the paper *Cost-Sensitive Loss or Cost-Sensitive Threshold? A Household-Level Evaluation of Gradient Boosting for Poverty Targeting*. The paper compares XGBoost BCE, weighted BCE, focal loss, class-weighted focal loss, LightGBM BCE and a logistic-regression proxy-means test (PMT) on the Costa Rican household poverty data. All runs use household-disjoint splits.

## Main findings

The study asks whether building a 4:1 false-negative/false-positive cost into the training loss beats applying the same cost through the decision threshold. On these data, it does not.

- **4:1 threshold:**
  - The boosted models' mean costs span about 10 units (271.2–281.6).
  - Focal loss has the highest boosted recall (0.798) but costs only 1.0 less than BCE.
  - BCE is cheaper on 3 of the 5 splits.
- **Equal assistance budget:** when every model assists the same share of households, the boosted models' recall differs by at most 0.021.
- **30 repeated splits:** no boosted model differs from BCE in 4:1 cost, equal-budget recall or ROC-AUC (all Nadeau–Bengio corrected 95% intervals include zero).
- **Calibration:** class weighting consistently worsens raw calibration, and Platt scaling removes the difference.
- **Robustness:** the cheapest boosted model changes with the cost ratio, per-model tuning, the initial margin and the household-label rule.
- **Hessian floor:** the 1e-6 floor never activated in any training iteration.
- **PMT:**
  - Its point estimates match or beat every boosted model.
  - It has the lowest cost at all seven cost ratios and the smallest urban–rural error gap.
  - Its advantage is still within the corrected uncertainty.

The 4:1 ratio is an assumed scenario, not a measured welfare cost. The objective is exactly positive-class-weighted focal loss, and no new loss is claimed.

## Files

| File | Purpose |
|---|---|
| `Paper.tex` | **Manuscript (final version)** |
| `Paper_Overleaf.zip`, `overleaf/` | Upload-ready Overleaf package (`main.tex` + the three figures) |
| `AUDIT_PHASE1.md`, `AUDIT_PHASES2-6.md` | Reproducibility, mathematical and experimental audit of the final version |
| `DEFI17_FEEDBACK_CHECK.md` | Submitted DEFI version vs reviewer feedback and v3 |
| `RESPONSE_TO_DEFI2026_REVIEWS.md` | Point-by-point reply to the DEFI 2026 reviews |
| `AUDIT_REPORT.md` | Findings on the withdrawn person-level experiments (the scripts it cites were removed; tracked ones remain in git history) |
| `REPRODUCIBILITY_REPORT.md` | Commands, protocol, environment, data checksum |
| `reproduce_benchmark.py` | Household-level benchmark: models, calibration, thresholds, sensitivity grid, fairness, SHAP, paired tests |
| `run_reviewer_analyses.py` | Equal-budget, cost-ratio and calibration × decision-rule analyses, computed from saved predictions |
| `run_repeated_splits.py` | 30-split paired differences from BCE with corrected resampled-t intervals |
| `run_tuning_check.py` | Per-model hyperparameter tuning check on the five main splits |
| `run_base_score_check.py` | Focal objectives restarted from the training log-odds (initial-margin check) |
| `run_pmt_baseline.py` | Logistic-regression proxy-means-test baseline under the household protocol |
| `run_extended_analyses.py` | PMT cost-ratio sweep and subgroup error gaps across repeated splits |
| `run_hessian_floor_check.py` | Hessian-floor sensitivity and per-iteration Hessian trace for the focal objectives |
| `validate_all_claims.py` | Checks every number in `Paper.tex` against the saved outputs |
| `test_math_verification.py` | Symbolic/numerical checks: derivatives, alpha cancellation, population minimisers, Bayes threshold |
| `make_figures.py` | Paper figures (`reproduced_results/figures/fig_*.png/.pdf`) from saved predictions |
| `validate_reproduced_results.py` | Recomputes every reported metric from the saved predictions |
| `test_reproduce_benchmark.py` | Derivative, household-processing, split, threshold and paired-test checks |
| `reproduced_results/` | Primary run (household-head labels): predictions, splits, models, metrics, figures |
| `reproduced_results_30splits/` | 30-split run (seeds 1000–1029): predictions, splits, metrics |
| `reproduced_results_majority/` | Sensitivity run with household-majority labels |
| `data/train.csv` | Kaggle *Costa Rican Household Poverty Level Prediction* training file |

## Reproduce

Run these from the repository root, using the packages in `requirements.txt`:

```bash
# 1. models and core metrics (three runs)
python reproduce_benchmark.py --data data/train.csv --output reproduced_results --label-policy head --with-shap
python reproduce_benchmark.py --data data/train.csv --output reproduced_results_majority --label-policy majority --skip-sensitivity
python reproduce_benchmark.py --data data/train.csv --output reproduced_results_30splits --seeds $(python -c "print(','.join(str(1000+i) for i in range(30)))") --skip-sensitivity --bootstrap-replicates 10
python validate_reproduced_results.py --output reproduced_results
python validate_reproduced_results.py --output reproduced_results_majority

# 2. analyses from saved predictions and checks that retrain
python run_reviewer_analyses.py --output reproduced_results
python run_repeated_splits.py --output reproduced_results_30splits
python run_tuning_check.py --output reproduced_results
python run_base_score_check.py --output reproduced_results
python run_hessian_floor_check.py --output reproduced_results
python run_pmt_baseline.py --output reproduced_results
python run_pmt_baseline.py --output reproduced_results_majority
python run_pmt_baseline.py --output reproduced_results_30splits
python run_extended_analyses.py --output reproduced_results
python run_extended_analyses.py --output reproduced_results_30splits

# 3. figures, claim check, tests
python make_figures.py --output reproduced_results
python validate_all_claims.py
python -m pytest -q
```

## Data notes

- **Rows and labels.** The file has 9,557 person rows and 2,988 households. Each household takes the label of its first household-head record. The 15 households without a head use a binary-majority label, with class 0 on ties.
- **Label inconsistencies.** 85 households have inconsistent original `Target` values. A majority-label alternative is saved separately.
- **Subgroup attributes.** `male` and `area1` are excluded from the model features and used only for descriptive subgroup metrics.
- **Hessian floor.** The custom focal-loss Hessian is floored at `1e-6` because the exact Hessian can be negative. No convergence claim is made.

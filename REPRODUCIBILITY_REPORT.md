# Reproducibility Report

## Status and scope

The primary and majority-label household benchmarks were rerun from `data/train.csv`. Saved predictions and split assignments support an independent numerical check. Two threshold protocols are retained, but only the disjoint calibration/decision-validation protocol is used for the revised manuscript's primary results.

The output named `full_validation_protocol_*` reproduces the earlier design in which calibration and threshold selection can use the same complete validation fold. It is retained for comparison, not as the primary estimate. The separately named `calibration_decision_disjoint_*` files use a validation fold divided into disjoint calibration-fitting and threshold-selection halves.

## Commands

Run from the repository root:

```powershell
python -m pytest -q test_reproduce_benchmark.py
python reproduce_benchmark.py --data data/train.csv --output reproduced_results --label-policy head --with-shap
python validate_reproduced_results.py --output reproduced_results
python reproduce_benchmark.py --data data/train.csv --output reproduced_results_majority --label-policy majority --skip-sensitivity
python validate_reproduced_results.py --output reproduced_results_majority
python run_reviewer_analyses.py --output reproduced_results
python make_figures.py --output reproduced_results
python run_tuning_check.py --output reproduced_results
python run_base_score_check.py --output reproduced_results
python run_pmt_baseline.py --output reproduced_results
python run_pmt_baseline.py --output reproduced_results_30splits
python run_pmt_baseline.py --output reproduced_results_majority
python run_extended_analyses.py --output reproduced_results
python run_extended_analyses.py --output reproduced_results_30splits
python run_hessian_floor_check.py --output reproduced_results
python make_figures.py --output reproduced_results
python validate_all_claims.py
python -m pytest -q
python reproduce_benchmark.py --data data/train.csv --output reproduced_results_30splits --seeds 1000,1001,1002,1003,1004,1005,1006,1007,1008,1009,1010,1011,1012,1013,1014,1015,1016,1017,1018,1019,1020,1021,1022,1023,1024,1025,1026,1027,1028,1029 --skip-sensitivity --bootstrap-replicates 10
python run_repeated_splits.py --output reproduced_results_30splits
```

`run_reviewer_analyses.py` writes `reviewer_calibration_threshold.csv`, `reviewer_equal_budget.csv` and `reviewer_cost_ratio.csv` to `reproduced_results/metrics/`. It uses only saved predictions and the saved calibration/decision splits. `run_tuning_check.py` writes `tuning_check_by_seed.csv` and `tuning_check_summary.csv` (per-model grid, selected by calibration-half PR-AUC). `run_repeated_splits.py` writes `repeated_splits_by_seed.csv` and `repeated_splits_paired.csv` (Nadeau–Bengio corrected resampled-t intervals over 30 splits) to `reproduced_results_30splits/metrics/`.

## Data, labels, and splits

- Input: `data/train.csv`; SHA-256: `702bcfd0d8344acd9fd5649631605519a7a850d171936621d99a35f4cfbcdaf1`.
- The source has 9,557 person rows and 2,988 household IDs. The binary outcome is `Target <= 2`.
- Primary labels use the first household-head record (`parentesco1 == 1`). The 15 households without a head use within-household binary majority; ties select class 0.
- Source diagnostics: 85 households have inconsistent original `Target` values; the head label differs from the binary household mode for 10 households; 8 households have tied binary modes.
- The sensitivity label rule uses the binary household majority, with the head label resolving ties when a head exists and class 0 for ties without a head.
- The first head row is selected when present; this dataset has no duplicate household-head records.
- `Id`, `idhogar`, `Target`, `household_id`, `target`, `target_source`, `source_rows`, `target_inconsistent`, `male`, and `area1` are excluded from model features. `male` and `area1` are retained only for descriptive subgroup analysis.
- Five stratified, household-disjoint splits use seeds 42, 101, 202, 303, and 505, with 60% train, 20% validation, and 20% test. Each test set contains 598 households and 133 positives. Test sets overlap across seeds, so repeated-run means and standard deviations are descriptive, not independent-sample confidence intervals.
- Numeric median imputation, categorical mode imputation, and one-hot encoding are fit only on each training partition. Validation and test partitions are transformed with that fitted preprocessor. The unlabeled Kaggle test file is not used.

The source does not establish an authoritative resolution rule for inconsistent household labels. The head-based primary run and majority-label sensitivity are both saved; the target convention should be confirmed with the dataset source before operational use.

## Models, objective, and calibration

The five models are XGBoost BCE, positive-class-weighted BCE, focal loss, class-weighted focal loss, and LightGBM BCE. The stated PWC equation is algebraically identical to positive-class-weighted focal loss; no separate PWC novelty or model is asserted. The custom focal objective clips Hessians below at `1e-6` for the tree optimizer, which changes the second-order approximation.

For the primary protocol, each validation fold is split deterministically and stratified into disjoint calibration and decision-validation roles. Platt calibration is fit to raw model margins; isotonic calibration is fit to raw probabilities. Both maps are fit only on the calibration subset. The threshold minimizing `4 * FN + 1 * FP` is selected only on the decision-validation subset. The held-out test fold is used only for evaluation. This separation avoids direct observation reuse, although the smaller halves can make both estimates noisy.

Fixed-threshold results at 0.5 are reported separately. A strictly increasing calibration map can preserve ranking while changing 0.5 classifications. The 4:1 cost ratio is a scenario assumption, not a local welfare or administrative cost measurement. An equal-budget analysis (top-k selection at 15%, 22.2%, 30% and 40% of test households) and a cost-ratio sweep (1 to 10) are produced by `run_reviewer_analyses.py`.

## Metrics and statistical procedures

- Accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion counts, and policy cost are recomputed from saved probabilities and test labels.
- FNR is calculated as `FN / (FN + TP)` per split and then averaged. Each test fold has 133 positives, so this mean equals the pooled FNR over split evaluations; FNR and recall have identical sample standard deviations.
- Brier score and 10-bin equal-width ECE are computed from test probabilities. ECE is binning-dependent and descriptive.
- Five-seed means and sample standard deviations are reported; overlapping test folds make them descriptive summaries, not confidence intervals.
- Calibration summaries include all five models at fixed threshold 0.5 and separately at validation-selected thresholds.
- Exact two-sided McNemar tests use the same 598 seed-42 households and model-specific decision-validation thresholds. Holm adjustment covers four comparisons. These tests concern paired correctness on this split only, not calibration, cost, or generalization across overlapping test sets.
- Seed-42 subgroup statistics for `male` and `area1` are descriptive and are not fairness guarantees. Bootstrap intervals use a single test split and are conditional on that split.

## Primary result snapshot

Means (sample SD) at raw-score, decision-validation-selected thresholds:

| Model | Accuracy | Recall | FNR | ROC-AUC | Brier | ECE | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost BCE | 0.698 (0.041) | 0.770 (0.100) | 0.230 (0.100) | 0.806 (0.018) | 0.139 (0.008) | 0.067 (0.009) | 272.2 (28.7) |
| XGBoost weighted BCE | 0.693 (0.041) | 0.755 (0.064) | 0.245 (0.064) | 0.799 (0.021) | 0.155 (0.012) | 0.097 (0.019) | 281.6 (26.1) |
| XGBoost focal | 0.681 (0.035) | 0.798 (0.076) | 0.202 (0.076) | 0.806 (0.017) | 0.142 (0.004) | 0.088 (0.007) | 271.2 (26.6) |
| XGBoost class-weighted focal | 0.702 (0.051) | 0.758 (0.069) | 0.242 (0.069) | 0.798 (0.018) | 0.155 (0.006) | 0.128 (0.004) | 274.8 (26.1) |
| LightGBM BCE | 0.681 (0.026) | 0.792 (0.061) | 0.208 (0.061) | 0.798 (0.022) | 0.145 (0.010) | 0.079 (0.015) | 273.6 (25.8) |

Focal loss has the highest mean recall and a 1.0 lower mean scenario cost than BCE in the disjoint-validation primary protocol. This difference is descriptive and small relative to split-to-split cost variation; it is not evidence of significant or universal superiority. The earlier full-validation protocol has a different cost ranking and is archived under explicitly qualified filenames.

## Validation results and generated artifacts

The independent validator passed for both label policies:

- Primary head-label run: 150 full-validation metric rows, 30 saved summary aggregates, 75 disjoint calibration/decision rows, both paired-test files, 20 subgroup rows, and the 12-point seed-42 sensitivity grid verified.
- Majority-label run: the same metric, summary, disjoint-protocol, paired-test, and subgroup checks passed. Sensitivity grid was intentionally skipped.
- Test run (2026-11-15): `test_reproduce_benchmark.py`, 6 passed.

`reproduced_results/` contains saved predictions (including raw model margins), split assignments, model checkpoints, metric CSVs, subgroup and paired-test outputs, metadata, figures, and SHAP outputs. `reproduced_results_majority/` contains the alternative label-policy run. Filenames containing `full_validation_protocol` refer to the protocol with reused validation observations; `calibration_decision_disjoint_*` is the primary protocol.

## Manuscript

`Paper.tex` is packaged with its three figures in `Paper_Overleaf.zip` (the same files are in `overleaf/`). Compile it in Overleaf to check the page count.

## Remaining scientific limitations

Authoritative confirmation of the household label convention, policy-specific error costs or a specific programme budget, external validation, and adequately powered subgroup fairness analysis require information or experiments not present in the repository. No paper submission or GitHub push was made.

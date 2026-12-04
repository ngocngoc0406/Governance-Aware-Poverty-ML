# Forensic Audit Report

> Note (2026-11-15): the legacy scripts, tables and manuscripts this report cites were removed from the working tree. Files that were tracked in git (e.g. `run_pipeline_v6.py`, `run_sensitivity_grid.py`, `tables/`) can be recovered from commit 63c4920.

## Status and scope

This audit inspected the available LaTeX source, Python pipelines, CSV tables, figures, logs, and the supplied `data/train.csv` and `data/test.csv`. No PDF manuscript was present in the repository, so the compiled-PDF layout and any PDF-only material could not be checked. The pre-existing worktree was already modified; the current manuscript and legacy experiment files were copied to the session backup before new work began. Legacy files and legacy result tables were not overwritten.

The new, separate evaluation is in `reproduce_benchmark.py`; its outputs are in `reproduced_results/`. It is a corrected, reproducible benchmark, not evidence that the paper is ready for submission.

## High-severity findings

### 1. The main-table model was not the manuscript's custom PWC objective

- **Evidence:** In `run_pipeline_v6.py`, the model added to the main performance table is an `XGBClassifier` with `scale_pos_weight=4.0`, wrapped in `CalibratedClassifierCV(method='sigmoid')`. That path does not call `custom_pwc_obj`.
- **Impact:** Results labeled “PWC-Loss” in the main table cannot be interpreted as results for the custom focal objective in the equations. The code combines a weighted-BCE-style classifier and Platt calibration under the proposed-method name.
- **Related inconsistency:** The ablation obtains the “Full PWC” prediction from that calibrated classifier, while focal-only uses a custom XGBoost objective. The ablation therefore does not compare the stated objectives on a consistent implementation and evaluation path.
- **Correction/evidence:** The new pipeline has separate BCE, weighted BCE, focal, and weighted-focal implementations. It records saved predictions and explicitly treats weighted focal and the paper's PWC equation as the same objective.

### 2. Row-level splitting leaks household information

- **Evidence:** `data/train.csv` contains 9,557 person-level rows but only 2,988 distinct `idhogar` values; 6,569 rows repeat a household ID. Legacy pipelines use row-level `train_test_split` or `StratifiedKFold` and drop `idhogar` only after splitting.
- **Impact:** Members of the same household can occur in both training and evaluation data. Metrics, calibration, fairness, and significance results from those splits are not valid estimates of household-disjoint generalization.
- **Correction/evidence:** The new pipeline creates one household record and splits households into disjoint 60/20/20 train/validation/test sets. `validate_reproduced_results.py` checks the splits and recomputes all 150 saved metric rows from saved predictions.

### 3. Preprocessing used information from the evaluation data

- **Evidence:** In legacy scripts, missing-value imputation, label encoding, and/or scaling are fit before the train/test split. `run_sensitivity_grid.py` also fits its scaler before splitting.
- **Impact:** Test-distribution information leaks into preprocessing and contaminates the reported results.
- **Correction/evidence:** The new `ColumnTransformer` is fit only on each training partition and then applied to validation and test partitions.

### 4. The proposed equation is class-weighted focal loss

The manuscript objective

`-alpha*y*(1-p)^gamma*log(p) - (1-y)*p^gamma*log(1-p)`

is exactly a positive-class-weighted binary focal loss. The available implementation and manuscript do not define a separate mathematical operation that distinguishes “PWC” from class-weighted focal loss. Renaming this formulation does not establish a novel loss. The revised manuscript should frame the work as a policy-oriented application/evaluation unless a genuinely distinct, justified formulation is introduced.

### 5. Hessian flooring changes the second-order optimization

- The new analytic derivatives match finite-difference tests for `alpha` in `{1,4}` and `gamma` in `{0,1,2,3}`.
- Focal-loss Hessians can be negative. On an evenly spaced logit grid from -10 to 10, the unfloored positive-class Hessian was negative for approximately 34.5%, 36.0%, and 36.0% of grid points at `gamma=1,2,3`, respectively. This is a grid diagnostic, not a frequency measured on training data.
- XGBoost requires nonnegative Hessians for its tree approximation. The new implementation applies `max(h, 1e-6)` and records this as a change to the curvature approximation, not an exact second-order minimization of the original loss.
- The old `run_multiseed_evaluation.py` uses simplified Hessian expressions that do not match the full derivatives of the stated objective.

For a pure-positive leaf with no Hessian floor and `lambda=0`, a common positive scaling of `G` and `H` cancels in `-G/H`. For mixed leaves, alpha changes the positive-to-negative composition of both sums; with positive regularization, even a common scaling does not cancel; Hessian flooring further changes that relationship. Therefore alpha is not guaranteed to increase a leaf weight or split gain monotonically.

### 6. Calibration and decision thresholds were conflated

- A monotonic calibrator can preserve ranking while changing probability values. At a fixed threshold such as 0.5, it can change class labels and exclusion error.
- Legacy `run_posthoc_calibration.py` evaluates models at 0.5, but hardcodes the proposed method's ECE and Brier values instead of calculating them from saved predictions.
- The new pipeline fits Platt-style sigmoid and isotonic maps on validation predictions only, evaluates them on held-out households, and reports both fixed-0.5 outcomes and validation-selected policy-cost thresholds.
- No assistance-budget information was provided, so an equal-budget allocation comparison was not assumed or fabricated.

### 7. Figure/table ECE discrepancy and exclusion-error provenance

- `tables/Table_14_Sensitivity_Grid_ECE.csv` records ECE `0.1230036616` at `alpha=4, gamma=2`. It was generated by the custom-objective sensitivity route in `run_sensitivity_grid.py` using a row-level split, pre-split scaling, and raw custom-objective probabilities.
- The legacy main benchmark's named PWC model is instead weighted BCE plus sigmoid calibration; its stored table reports ECE `0.0251`.
- These are not measurements of the same model/probabilities and therefore cannot be reconciled by editing either number.
- The sensitivity script computes FNR in memory but saves only the ECE grid; the cited 9.8% FNR does not have a corresponding prediction file in the repository. Its exact source cannot be independently recovered. The code paths indicate a different raw custom-objective model and threshold from the main-table calibrated weighted-BCE model.
- The corrected sensitivity grid and its validation/test predictions are now saved separately under `reproduced_results/`.

### 8. Legacy statistical claims are not adequately supported

- The legacy McNemar table has no paired prediction artifact in the repository and is based on row-level evaluation, where household dependence violates the simple independent-unit interpretation.
- The manuscript reports comparisons beyond the available tests and includes significance claims that are not traceable to saved paired predictions.
- The new pipeline performs exact paired binomial McNemar tests on correctness-discordant pairs from the same 598 seed-42 test households, with model thresholds selected on validation data and Holm adjustment over four comparisons. These are conditional, single-split comparisons, not evidence of universal superiority; no repeated-split predictions are pooled as independent observations.

## Dataset and implementation details

- `data/test.csv` is unlabeled and was not used for model selection or reported scores.
- The training file has 85 households with inconsistent original multiclass `Target` values, 15 households without a `parentesco1 == 1` head record, and 8 households tied in binary within-household labels.
- The main corrected run uses the household-head label when a head is present and binary majority fallback otherwise. Ten head labels differ from the binary within-household majority. An alternative majority-label run is also saved; the results change modestly, so the target-resolution rule remains an explicit limitation.
- The new model excludes direct `male` and `area1` predictors, but reports subgroup metrics for those attributes. This is a consistent modeling choice across all compared models.
- The original scripts' Adult Income benchmark fetches data from a URL at runtime and does not provide an immutable downloaded snapshot/hash. It was not included in the corrected benchmark.

## Mathematical and theoretical claims

The current source no longer needs a depth-based `O(2^{-D})` lemma. No proof with valid assumptions was found in the repository. The revised manuscript removes that bound and avoids convergence guarantees. The new finite-difference tests verify derivatives, not model convergence or optimality.

## References and manuscript audit

- All bibliography keys in the available English `.tex` file resolve to a bibliography item, and all listed items are cited.
- Citation metadata and claim support were not fully verifiable from the available sources. In particular, Crossref lookup did not identify a matching record for the listed Norambuena/Torres item; a lookup for the listed Kshirsagar title returned an unrelated result. These should be removed or verified from primary sources before submission.
- The current source cites Brier (1950) and Guo et al. (2017) around calibration claims, but neither is a primary citation for both Platt scaling and isotonic regression. The claim that focal loss generally causes poor calibration is also too broad; the cited Mukhoti et al. paper studies calibration using focal loss and does not support a universal miscalibration claim.
- No assertion is made that every reference in the old manuscript has been fully bibliographically verified.

## Files and validation evidence

- New implementation: `reproduce_benchmark.py`
- Automated result audit: `validate_reproduced_results.py`
- Objective/split tests: `test_reproduce_benchmark.py`
- Primary outputs: `reproduced_results/`
- Alternative household-label outputs: `reproduced_results_majority/`
- Existing smoke suite: `python -m pytest -q test_pipeline.py` — 5 passed (these tests concern an unrelated application pipeline).
- Combined targeted test run: 10 passed; four convergence warnings are from the unrelated application smoke tests.
- Result consistency check: PASS; 150 per-seed model/calibration/threshold metric rows and the sensitivity grid recompute from saved predictions.
- Paired-test validation: PASS; the exact paired test counts correctness errors in each direction and reproduces all Holm-adjusted values from the same saved seed-42 test predictions.
- Replacement manuscript: `Paper_Revised.tex`; all reference keys are checked for resolution, but bibliographic and claim verification remains incomplete. The old draft is preserved unchanged.

## Current assessment

The legacy manuscript's central superiority and significance claims are not supported by the legacy code/results as stored. The corrected benchmark is traceable, but it does not support claiming that the proposed class-weighted focal/PWC objective dominates BCE, weighted BCE, focal loss, or LightGBM. The revised paper is a defensible preliminary negative/qualified result, not a submission-ready validation: the poverty label resolution, single-country scope, budget assumption, literature verification, and lack of an equal-budget deployment analysis remain material limitations.

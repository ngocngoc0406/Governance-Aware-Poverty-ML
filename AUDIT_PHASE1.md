# Phase 1 — Reproducibility Audit of the v4 manuscript

**Manuscript audited:** the compiled v4 manuscript (7 pages). Version 4 has since been superseded by the final `Paper.tex`, and the old version files were removed.
**Date:** 2026-11-20.
**Environment:** Python 3.13.11 (miniconda) with numpy 2.4.1, pandas 2.3.3, scikit-learn 1.8.0, scipy 1.17.0, xgboost 3.3.0, lightgbm 4.6.0.

The manuscript has **not** been modified in this phase.

## 1. What was done

| Step | Method | Result |
|---|---|---|
| Inventory | Listed every script cited in the paper's Reproducibility section | 9 scripts present locally (below) |
| Published repository | `git ls-remote origin` | **Public `main` = commit 63c4920 (old person-level code).** None of the cited scripts are published (see D1) |
| Full re-run, main protocol | `reproduce_benchmark.py --label-policy head` into a clean directory | All predictions, split files and 6 metric tables **bit-identical** (max \|diff\| = 0) |
| Full re-run, majority labels | `--label-policy majority` | 16 files bit-identical |
| Full re-run, 30 splits | seeds 1000–1029 | 91 files bit-identical |
| Derived analyses | Re-ran `run_reviewer_analyses`, `run_repeated_splits`, `run_tuning_check`, `run_base_score_check`, `run_pmt_baseline` (5 and 30 splits) | 10 output tables bit-identical |
| Validator / tests | `validate_reproduced_results.py`; `pytest` | Exit 0; 6/6 tests pass |
| Independent recomputation | Scratch script `verify_all.py`, which re-implements the threshold search, ECE, budget recall and McNemar | Tables I–IV, McNemar counts and Holm p-values, subgroup rates, dataset diagnostics and Fig. 3 cells all match |
| Claim-by-claim check | Scratch script `check_claims.py`: 167 numeric claims in Tables V–VI and the text, strict rounding from exact values | 163 match, **4 rounding errors** (D2) |

**Scripts present locally:**
- `reproduce_benchmark.py`
- `validate_reproduced_results.py`
- `run_reviewer_analyses.py`
- `run_repeated_splits.py`
- `run_tuning_check.py`
- `run_base_score_check.py`
- `run_pmt_baseline.py`
- `make_figures.py`
- `test_reproduce_benchmark.py`

## 2. Leakage audit

| Check | Evidence | Verdict |
|---|---|---|
| 9,557 persons → 2,988 households, one row each | `build_household_table` asserts unique IDs; diagnostics file | Pass |
| Household-disjoint train/validation/test | Assertion in code; re-checked on all saved split files | Pass |
| Preprocessing fitted on training rows only | `preprocessor.fit_transform(features.iloc[train_idx])`; the PMT uses a pipeline fitted on training rows | Pass |
| Calibration maps fitted on the calibration half only (Table I/II source) | `run_disjoint_calibration_decision_audit`: Platt/isotonic fitted on `calibration_idx` | Pass |
| Thresholds chosen on the decision half only | `choose_cost_threshold(decision_labels, …)` | Pass |
| Test data never used for selection | No test labels enter the threshold, calibration or tuning code paths. The tuning check selects on calibration-half PR-AUC | Pass |
| Feature leakage | 138 numeric features; no ID- or target-derived names; best single-feature AUC is 0.727 (`v2a1`) | Pass |
| Equal-budget fairness across models | The same *k* for every model; ties at the cut-off are handled by expected value (isotonic) | Pass |
| Overlapping repeated splits | Not pooled; Nadeau–Bengio correction applied (approximate, stated in the paper) | Pass, with a stated limitation |
| Secondary "full-validation" protocol | Reuses the full validation fold for both calibration and threshold. It is reported in the paper only as a sensitivity contrast (266.6 vs 272.6) | Acceptable, as disclosed |

No leakage was found in the household-level pipeline.

## 3. Discrepancy report

| ID | Severity | Location | Finding | Evidence | Proposed correction |
|---|---|---|---|---|---|
| **D1** | **Critical** | Reproducibility section; abstract implicitly | The cited public repository contains none of the household-level code. `main` is commit 63c4920 (the withdrawn person-level pipeline). 285 local changes are staged but not committed or pushed. A reviewer following the link would find code that contradicts the paper. | `git ls-remote origin` → `63c4920 refs/heads/main` | Commit and push branch `resubmission-household-benchmark`, merge into `main`, and tag a release (e.g. `v1.0-resubmission`) whose name is cited in the paper. Only the user can do this. |
| **D2** | Minor | Table V | Four cells were double-rounded. | exact values: 0.02145, 0.00949, 0.00846, 0.00748 | Weighted BCE recall@22.2% upper bound 0.022→**0.021**; focal Platt-ECE upper bound 0.010→**0.009**; LightGBM raw-ECE mean 0.009→**0.008**; PMT Platt-ECE mean 0.008→**0.007** |
| **D3** | Minor | Table V, PMT row | The PMT raw-ECE interval excludes zero but is not rendered bold, because `\textbf{}` does not bold math-mode minus signs or numbers. | PDF page 6 | Use `\boldmath`/`\mathbf` or text-mode minus signs |
| **D4** | Minor | §VI-E, rule (c) sentence | "it is 5.1–10.3 cheaper than rule (b) … winning in 17–20 of 30 splits" covers the boosted models only. For the PMT the saving is 4.7, in 17/30 splits. | `check_claims.py` NOTE | Say "for each boosted model", and add the PMT figure |
| **D5** | Major (reproducibility) | Reproducibility section | The paper says `validate_reproduced_results.py` "recomputes the reported values". It covers only the original Table I/II metrics, not the 30-split, PMT, tuning, initialisation or Bayes-threshold results (Tables V–VI). | grep of the validator | Extend the validator (or add `validate_all_claims.py`, based on `check_claims.py`), or narrow the sentence |
| **D6** | Major (reproducibility) | `requirements.txt` | Packages are unpinned. It lists unused packages (catboost, interpret, seaborn, shap) and omits `scipy` and `joblib`. XGBoost's intercept behaviour differs across major versions (relevant to Table VI "Init."), so unpinned installs may not reproduce. | file contents | Pin the exact versions in `run_metadata.json` |
| **D7** | Minor | §IV-A | The paper says derivatives were "checked against symbolic … derivatives". The repository has only a finite-difference test; the symbolic check was run interactively and is not saved. | `test_reproduce_benchmark.py` | Add a sympy-based test, or drop the word "symbolic" |
| **D8** | Minor | Reproducibility section | "trained models … are available": true for the 5 main splits. Models for the 30-split run were not kept, though its predictions are. | directory listing | Say "trained models for the main splits" |
| **D9** | Minor (wording) | Abstract; §VII | "The PMT is at least as good as every boosted model" and "Ranking … does not depend on the loss" read as established facts. The evidence is point estimates plus intervals that include zero, except PMT raw ECE. | Table V | "is as good as or better than … on every point estimate"; "did not differ detectably" |
| **D10** | Minor | Fig. 2 vs Table III | The PMT is in Table III but not in the Fig. 2 recall curves. | PDF page 4 | Add the PMT curve and its 4:1 point |
| **D11** | Minor (open) | §III-A | The head-of-household scoring convention is confirmed only by secondary sources, not by the primary Kaggle page. | earlier search | Check the Kaggle data page; adjust the wording if needed |
| **D12** | Minor (code) | `reproduce_benchmark.py` l.517 | The CSV column `equalized_odds_difference` holds the mean of the TPR and FPR gaps. The paper text is now correct, but the artefact label is misleading. | code | Rename to `average_odds_difference` and add a true EO column |
| **D13** | Info | Whole paper | 7 pages compiled. Check the venue limit. | PDF | — |

## 4. Verified as correct (no action needed)

- Abstract numbers: 9,557 → 2,988; 271.2–281.6; ≤ 0.021.
- Data section: 15 headless, 85 inconsistent and 10 head ≠ majority households; 1,792/598/598; 299 households per half; 133 positives per test set.
- Table I, including SDs, and the derived figures: 3.8 fewer FN; 14.2 more FP; 266.6 vs 272.6.
- Table II, including the rule-(c) column; 0.964 / 322.2.
- Table III; the 0.020–0.043 SD range; operating-point shares of 41–45%.
- Table IV and the per-split statement "BCE cheapest in 3/5".
- Fig. 3 cells; the three 0.842 recall cells with FP 183/185/191.
- McNemar (b, c), Holm p-values and accuracies.
- Table V: all other cells; 278.2 / 16.6; winner counts 8/6/6/5/5; class-weighted focal ECE worse than BCE in 30/30 splits; PMT 261.1, 24/30 and 25/30, rule (c) 256.5.
- Table VI: every cell; the 389/598 overlap; the 3/5 statements.
- Subgroup TPR/FPR values.

## 5. Proposed next phases (not started)

- **Phase 2 — mathematical audit.** Symbolic and finite-difference re-verification of the loss, gradients, Hessians, the population-minimiser argument, the Bayes threshold, and Hessian-floor behaviour. Add the checks as repository tests (fixes D7).
- **Phase 3 — new experiments requested by the prompt and not yet run:**
  1. Hessian-floor sensitivity (floor ∈ {1e−8, 1e−6, 1e−4, 1e−2} for the focal models).
  2. Fairness (ΔTPR, ΔFPR, EO gap) across the 30 splits with corrected intervals, instead of seed 42 only.
  3. PMT in the cost-ratio sweep and in the majority-label run (fills the "–" cells in Table VI).
  4. PMT in Fig. 2 (D10).
  5. External validation: search for a freely downloadable household poverty dataset. If none is usable without registration, document this as a limitation.
- **Phase 4/5 — manuscript revision.** Fix D2–D5 and D7–D10, and integrate the Phase 3 results.

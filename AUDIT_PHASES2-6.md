# Phases 2–6: Mathematical Audit, Experiments, Revision, Review

This report follows `AUDIT_PHASE1.md`. The revised manuscript (v5) is the final `Paper.tex`, packaged as `Paper_Overleaf.zip`. Older versions were removed.

**Status of checks**
- `validate_all_claims.py`: **432/432** numbers in v5 match the saved outputs.
- `pytest`: **30/30** pass.
- `validate_reproduced_results.py`: passes for the head-label and majority-label runs.
- LaTeX: v5 passes the static checks (balanced braces/environments; all citations, references and figure files resolve). It was not compiled locally, so compile in Overleaf.

---

## Phase 2 — Mathematical verification report

All checks are now repository tests in `test_math_verification.py`. They pass with sympy 1.14 and numpy 2.4.

| # | Claim in paper | Check | Result |
|---|---|---|---|
| 1 | Eq. (3) is class-weighted focal loss; α=1 gives focal, γ=0 weighted BCE, both give BCE | Closed-form reduction of g and h | Verified |
| 2 | Gradients, Eqs. (4)–(5) | Code vs sympy for 6 (α, γ) settings, logits in [−12, 12] (tolerance 1e−9); vs central finite differences of the loss (< 1e−5) | Verified |
| 3 | Hessian h = p(1−p)∂g/∂p, Eq. (6) | Code vs sympy second derivative | Verified. The closed forms in the original DEFI paper (Eqs. 5 and 7) also match exactly |
| 4 | α cancels in g/h for positives before flooring | g(α=4) = 4g(α=1) and h(α=4) = 4h(α=1) | Verified |
| 5 | Negative-Hessian share ≈ 36% on [−10, 10] at γ=2, both classes | Grid of 2,001 points | Verified (36%). **New:** negativity occurs only where \|f\| > 2.8 on the wrong side (confidently misclassified examples) |
| 6 | Population minimiser is strictly increasing in η; equals η′ = αη/(αη+1−η) for γ=0; equals η only for BCE | Numerical minimisation of the expected risk (grid + bounded refinement) for (α, γ) ∈ {(1,0), (4,0), (1,2), (4,2)}, η ∈ [0.02, 0.98] | Verified, including the γ>0 case cited from Charoenphakdee et al. The reweighting identity E[ℓ] = (αη+1−η)·R_focal(η′) holds by direct algebra |
| 7 | Bayes threshold 1/(1+r) for calibrated p | Pointwise expected-cost comparison for r ∈ {1, 2, 4, 8, 10} | Verified |
| 8 | Hessian flooring consequences | Experiment (Phase 3, E1) | **Correction:** the paper said training "is not exact second-order optimisation". In fact the 1e−6 floor never activated in any iteration on any split, so the main runs are unaffected. The text is corrected |

No convexity or convergence claim is made. The risk in q is not convex for γ>0, so the minimiser is found numerically, not assumed.

## Phase 3 — Experimental comparison report

| ID | Experiment | Script / output | Result | Used in v5 |
|---|---|---|---|---|
| E1 | Hessian-floor sensitivity (1e−8 … 1e−1), plus a per-iteration trace | `run_hessian_floor_check.py` → `hessian_floor_check.csv` | Floors 1e−8 to 1e−4 give the same test metrics on all 5 splits. At 1e−6 nothing is ever floored: the minimum Hessian over all iterations is 6.4e−5 and margins stay in [−3.9, 2.6]. Floors of 1e−2 and 1e−1 bind on 13% and 45–55% of examples and move cost by −10.0 to +3.4 | §IV-A, §VI-E |
| E2 | Fairness across 30 splits (ΔTPR, ΔFPR, EO gap = max; signed directions; Nadeau–Bengio paired differences) | `run_extended_analyses.py` → `subgroup_gaps_*.csv` | Area gap is driven by FPR: rural non-poor are selected 0.169 more often under BCE, in 30/30 splits. Sex-of-head gap is driven by TPR: female-headed poor are selected 0.100 more, in 26/30. No loss changes the gaps detectably. The PMT has the smallest area gap (0.113), but its difference from BCE includes zero | §VI-F, new Table VII |
| E3 | PMT in the cost-ratio sweep | `run_extended_analyses.py` → `pmt_cost_ratio.csv` | PMT is cheapest at all 7 ratios, by 2.4–9.8 units | Table IV, text, abstract |
| E4 | PMT under majority labels | `run_pmt_baseline.py` on the majority run | 277.8, lower than every boosted model (best boosted 286.8) | Table VI |
| E5 | PMT in Fig. 2 | `make_figures.py` | Dashed curve and × marker; the PMT is slightly above all boosted curves | Fig. 2 |
| E6 | External validation | — | No household poverty dataset with comparable labels was available without registration and major re-engineering (LSMS and DHS require registration). **Not performed**; stated as a limitation | §VIII |
| — | Calibration sensitivity, cost ratios 1–10, equal budget, label sensitivity | existing scripts, re-verified | Unchanged | — |

All new results were produced by scripts in the repository and are checked by `validate_all_claims.py`.

## Phase 4/5 — Change log (v4 → v5)

| Change | Reason / ID |
|---|---|
| Table V: four double-rounded cells corrected (0.022→0.021, 0.010→0.009, 0.009→0.008, 0.008→0.007) | D2 |
| Table V: PMT raw-ECE interval now actually bold (`\boldmath`) | D3 |
| Rule (c) sentence split into boosted models (5.1–10.3, 17–20 splits) and PMT (4.7, 17 splits) | D4 |
| Reproducibility: names `validate_all_claims.py` and `test_math_verification.py`; "trained models for the main splits"; pinned versions | D5, D7, D8, D6 |
| Abstract, §VI-A and §VII: "at least as good" and "does not depend" softened to point-estimate and "did not differ detectably" wording | D9 |
| Fig. 2 and caption: PMT added | D10 |
| §IV-A: Hessian-floor paragraph rewritten from the E1 results (where negativity occurs, floor never activated, binding floors) | Phase 2 #8, E1 |
| Table IV: PMT row and caption; text on PMT being cheapest at every ratio | E3 |
| Table VI: PMT majority-label cell (277.8) and caption | E4 |
| §VI-E: Hessian-floor robustness sentence | E1 |
| §VI-F rewritten over 30 splits, with new Table VII | E2 |
| §VII Discussion: PMT sentence extended (all ratios, smaller area gap) | E2, E3 |
| §VIII Limitations: Hessian-floor statement corrected; external validation not possible, with reason | E1, E6 |
| §IX Conclusion: "at every cost ratio" | E3 |
| Code: `fairness_metrics` now outputs `average_odds_difference` (old quantity) and a true `equalized_odds_difference` (max). Benchmarks re-run; predictions bit-identical | D12 |
| `requirements.txt` pinned; unused packages removed; scipy, joblib, sympy, pytest added | D6 |
| README: findings updated; reproduce commands put in dependency order | D5 |

Unchanged: the research question, all previously verified results, and all limitations, some of which were expanded.

## Reviewer-response checklist

| Item | Status |
|---|---|
| D1 Public repository out of date | **Open; needs the user.** Commit, push, merge to `main`, and tag a release (e.g. `v1.0-resubmission`) |
| D2–D10, D12 | Fixed (see change log) |
| D11 Head-of-household convention (primary source) | Open: check the wording on the Kaggle data page |
| D13 Page count | Open: v5 is about 4,540 words, 7 tables and 3 figures, probably 7–8 pages. Check the venue limit; if needed, move Fig. 3 and Table II to a supplement |
| DEFI R1.1–R1.5, R2.1–R2.5 | Addressed since v2–v4; still valid in v5 |
| AI-assistance disclosure | Open: add an acknowledgment if the venue requires it |
| Double-blind anonymisation | Open: anonymise the author block and repository URL if required |

## Phase 6 — Independent reviews of v5

### Reviewer 1 — ML methodology
- **Strengths:**
  - Correct, test-verified derivations.
  - An honest Hessian-floor analysis showing the safeguard is inert here.
  - A clean population-minimiser argument that predicts the equal-budget result.
  - Fair baselines: the components of the loss, LightGBM, PMT, and per-model tuning.
- **Major weaknesses:**
  1. Only one weighted-loss setting is evaluated across splits; the α–γ grid is single-split.
  2. The tuning grid is small (8 configurations).
  3. Only one model family per loss.
- **Minor weaknesses:**
  - The γ>0 monotonicity relies on a cited result plus numerical verification, not a self-contained proof.
  - No discussion of other cost-sensitive objectives (e.g. class-balanced or LDAM losses).
- **Required corrections:** none blocking.
- **Recommendation:** Weak Accept.

### Reviewer 2 — Statistical validity and design
- **Strengths:**
  - Household-disjoint splits.
  - Disjoint calibration and threshold data.
  - Bit-exact reproducibility.
  - A claim-level validator.
  - Overlap-corrected intervals.
  - Negative and unstable results reported openly.
- **Major weaknesses:**
  1. The null conclusion rests on wide intervals (±15–32 cost units). Without a pre-specified equivalence margin, "no difference" means "not detected".
  2. Overlapping repeated splits make the Nadeau–Bengio correction approximate; grouped repeated k-fold would be cleaner.
  3. The 299-household calibration and threshold halves are small.
- **Minor weaknesses:**
  - McNemar on a single split.
  - The fairness analysis covers two attributes.
- **Required corrections:** none blocking. Optionally add an equivalence (TOST) analysis with a policy margin, e.g. ±10 cost units per 598 households.
- **Recommendation:** Weak Accept.

### Reviewer 3 — Paper quality and contribution
- **Strengths:**
  - A clear question and an actionable recommendation (calibrated unweighted model plus cost or budget threshold).
  - A surprising and useful PMT result.
  - Careful separation of ranking, calibration, threshold and selection volume.
  - Transparent reproducibility.
- **Major weaknesses:**
  1. A single dataset, with no external validation.
  2. The contribution is an evaluation with a largely null main result, which may be judged incremental at method-focused venues.
  3. Length is probably above a 6-page limit.
- **Minor weaknesses:**
  - Dense tables (V and VI).
  - Many robustness variants could go to a supplement.
- **Required corrections:**
  - Fit the page limit.
  - Resolve D1 before submission.
- **Recommendation:** Weak Accept at an applied venue (Borderline at a methods venue).

## Remaining risks

1. **D1 (critical).** If the repository is not updated, the reproducibility claim is false at review time.
2. **Single dataset.** External validity is untested.
3. **Page limit.** Content may need to move to a supplement.
4. **Primary-source check of the label convention (D11).**
5. **Disclosure of AI assistance,** per venue policy.

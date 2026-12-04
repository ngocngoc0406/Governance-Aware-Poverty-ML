"""Additional analyses requested by DEFI 2026 reviewers (submission 17).

Uses only saved household-level predictions and the calibration/decision
splits produced by reproduce_benchmark.py; no model is retrained.

Outputs (under <output>/metrics/):
  reviewer_calibration_threshold.csv  R1.2 / R2.4: raw vs Platt vs isotonic
                                       under (a) fixed 0.5, (b) threshold
                                       re-selected after calibration.
  reviewer_equal_budget.csv            R1.2: recall / FNR when every model
                                       selects the same number of households.
  reviewer_cost_ratio.csv              R2.3: test results when the FN:FP cost
                                       ratio used for threshold selection varies.
  bayes_threshold_4to1.csv             the 4:1 decision-theoretic threshold
                                       1/(1+4)=0.2 applied to raw, Platt and
                                       isotonic scores with no threshold search.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from reproduce_benchmark import choose_cost_threshold, fit_platt

SEEDS = (42, 101, 202, 303, 505)
MODELS = ("xgb_bce", "xgb_weighted_bce", "xgb_focal", "xgb_weighted_focal", "lightgbm_bce")
BUDGET_SHARES = (0.15, 0.2224, 0.30, 0.40)  # 0.2224 = 133/598, the test base rate
COST_RATIOS = (1, 2, 3, 4, 6, 8, 10)


def load(output: Path, seed: int):
    val = pd.read_csv(output / "predictions" / f"validation_predictions_seed{seed}.csv")
    test = pd.read_csv(output / "predictions" / f"test_predictions_seed{seed}.csv")
    roles = pd.read_csv(output / "splits" / "calibration_decision_validation_splits.csv")
    roles = roles[roles.seed == seed].set_index("household_id")["role"]
    role = val["household_id"].map(roles)
    if role.isna().any():
        raise RuntimeError(f"seed {seed}: validation household without role")
    return val, test, role.to_numpy()


def calibrated_scores(val, test, role, model):
    cal = role == "calibration"
    dec = role == "decision_validation"
    y_val = val["y_true"].to_numpy(int)
    raw_v, raw_t = val[f"{model}_raw"].to_numpy(float), test[f"{model}_raw"].to_numpy(float)
    m_v, m_t = val[f"{model}_margin"].to_numpy(float), test[f"{model}_margin"].to_numpy(float)
    platt = fit_platt(m_v[cal], y_val[cal])
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw_v[cal], y_val[cal])
    return y_val[dec], {
        "raw": (raw_v[dec], raw_t),
        "platt": (platt(m_v[dec]), platt(m_t)),
        "isotonic": (iso.predict(raw_v[dec]), iso.predict(raw_t)),
    }


def confusion(y, pred):
    tp = int(np.sum((y == 1) & pred)); fn = int(np.sum((y == 1) & ~pred))
    fp = int(np.sum((y == 0) & pred)); tn = int(np.sum((y == 0) & ~pred))
    return tp, fn, fp, tn


def budget_expected(y, scores, k):
    """Expected TP when the k highest-scoring units are selected and ties at
    the cut-off are broken uniformly at random (relevant for isotonic steps)."""
    order = np.sort(scores)[::-1]
    cutoff = order[k - 1]
    above = scores > cutoff
    tied = scores == cutoff
    remaining = k - int(above.sum())
    tp = y[above].sum() + remaining * y[tied].mean()
    return float(tp), int(tied.sum())


def main(output: Path):
    cal_rows, budget_rows, ratio_rows, bayes_rows = [], [], [], []
    for seed in SEEDS:
        val, test, role = load(output, seed)
        y_test = test["y_true"].to_numpy(int)
        n, pos = len(y_test), int(y_test.sum())
        for model in MODELS:
            y_dec, scores = calibrated_scores(val, test, role, model)
            for cal_name, (s_dec, s_test) in scores.items():
                # R1.2/R2.4: fixed threshold vs threshold re-selected after calibration
                for rule in ("fixed_0.5", "reselected_4to1"):
                    t = 0.5 if rule == "fixed_0.5" else choose_cost_threshold(y_dec, s_dec, 4.0, 1.0)
                    tp, fn, fp, tn = confusion(y_test, s_test >= t)
                    cal_rows.append(dict(seed=seed, model=model, calibration=cal_name, rule=rule,
                                         threshold=t, recall=tp / pos, fnr=fn / pos, fp=fp, fn=fn,
                                         selected=tp + fp, cost=4 * fn + fp))
                # R1.2: equal assistance budget
                for share in BUDGET_SHARES:
                    k = int(round(share * n))
                    tp, ties = budget_expected(y_test, s_test, k)
                    budget_rows.append(dict(seed=seed, model=model, calibration=cal_name,
                                            budget_share=share, k=k, recall=tp / pos,
                                            fnr=1 - tp / pos, precision=tp / k, ties_at_cutoff=ties))
            # Decision-theoretic threshold 1/(1+r) applied without any threshold search
            for cal_name, (_, s_test) in scores.items():
                tp, fn, fp, tn = confusion(y_test, s_test >= 0.2)
                bayes_rows.append(dict(seed=seed, model=model, calibration=cal_name, threshold=0.2,
                                       recall=tp / pos, fn=fn, fp=fp, selected_share=(tp + fp) / n,
                                       cost=4 * fn + fp))
            # R2.3: cost-ratio sensitivity (raw scores, threshold on decision half)
            s_dec, s_test = scores["raw"]
            for r in COST_RATIOS:
                t = choose_cost_threshold(y_dec, s_dec, float(r), 1.0)
                tp, fn, fp, tn = confusion(y_test, s_test >= t)
                ratio_rows.append(dict(seed=seed, model=model, cost_ratio=r, threshold=t,
                                       recall=tp / pos, fnr=fn / pos, fn=fn, fp=fp,
                                       selected_share=(tp + fp) / n, cost=r * fn + fp))

    out = output / "metrics"
    cal = pd.DataFrame(cal_rows); cal.to_csv(out / "reviewer_calibration_threshold.csv", index=False)
    bud = pd.DataFrame(budget_rows); bud.to_csv(out / "reviewer_equal_budget.csv", index=False)
    rat = pd.DataFrame(ratio_rows); rat.to_csv(out / "reviewer_cost_ratio.csv", index=False)
    bay = pd.DataFrame(bayes_rows); bay.to_csv(out / "bayes_threshold_4to1.csv", index=False)
    print("== Fixed 4:1 Bayes threshold 0.2 (no search): mean cost ==")
    print(bay.pivot_table(index="model", columns="calibration", values="cost", aggfunc="mean").round(1).to_string())

    pd.set_option("display.width", 200)
    print("== Calibration x threshold rule (5-seed means) ==")
    print(cal.groupby(["model", "calibration", "rule"])[["threshold", "recall", "fn", "fp", "cost"]]
          .mean().round(3).to_string())
    print("\n== Equal budget (5-seed mean recall) ==")
    print(bud.pivot_table(index=["model", "calibration"], columns="budget_share",
                          values="recall", aggfunc="mean").round(3).to_string())
    print("max ties at cutoff:", bud.groupby("calibration").ties_at_cutoff.max().to_dict())
    print("\n== Cost ratio: mean test cost ==")
    print(rat.pivot_table(index="model", columns="cost_ratio", values="cost", aggfunc="mean").round(1).to_string())
    print("\n== Cost ratio: mean recall ==")
    print(rat.pivot_table(index="model", columns="cost_ratio", values="recall", aggfunc="mean").round(3).to_string())
    print("\n== Cost ratio: mean selected share ==")
    print(rat.pivot_table(index="model", columns="cost_ratio", values="selected_share", aggfunc="mean").round(3).to_string())
    print("\n== Cost ratio: per-seed winner counts ==")
    win = rat.loc[rat.groupby(["seed", "cost_ratio"]).cost.idxmin()]
    print(win.groupby(["cost_ratio", "model"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("reproduced_results"))
    main(p.parse_args().output)

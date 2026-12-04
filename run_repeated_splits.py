"""Paired comparison against XGBoost BCE over many repeated household splits.

Run reproduce_benchmark.py first with many seeds, e.g.
  python reproduce_benchmark.py --output reproduced_results_30splits \
      --seeds 1000,...,1029 --skip-sensitivity --bootstrap-replicates 10

For every split and model this computes, from the saved predictions:
4:1 cost and recall (threshold chosen on the decision half, raw scores),
4:1 cost at the fixed decision-theoretic threshold 0.2 on Platt scores,
recall when assisting the base-rate share of households, ROC-AUC, Brier,
raw ECE and ECE after Platt scaling (fitted on the calibration half).

Differences from BCE are summarised with the corrected resampled t-test of
Nadeau and Bengio (2003), which inflates the variance by n_test/n_train
because the repeated test sets overlap.

Output: <output>/metrics/repeated_splits_by_seed.csv, repeated_splits_paired.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import brier_score_loss, roc_auc_score

from reproduce_benchmark import choose_cost_threshold, expected_calibration_error
from run_reviewer_analyses import MODELS, calibrated_scores, load

BASE_RATE = 0.2224
METRICS = ["cost", "cost_bayes_platt", "recall", "selected_share", "recall_at_base_rate", "roc_auc",
           "brier", "ece_raw", "ece_platt"]


def main(output: Path):
    seeds = json.loads((output / "run_metadata.json").read_text())["config"]["seeds"]
    rows = []
    for seed in seeds:
        val, test, role = load(output, seed)
        y = test["y_true"].to_numpy(int)
        k = int(round(BASE_RATE * len(y)))
        for m in MODELS:
            y_dec, sc = calibrated_scores(val, test, role, m)
            s_dec, s_te = sc["raw"]
            t = choose_cost_threshold(y_dec, s_dec, 4.0, 1.0)
            pred = s_te >= t
            fn = int(np.sum((y == 1) & ~pred)); fp = int(np.sum((y == 0) & pred))
            top = np.argsort(-s_te, kind="stable")[:k]
            rows.append(dict(seed=seed, model=m, cost=4 * fn + fp, recall=1 - fn / y.sum(),
                             selected_share=pred.mean(), recall_at_base_rate=y[top].sum() / y.sum(),
                             roc_auc=roc_auc_score(y, s_te), brier=brier_score_loss(y, s_te),
                             ece_raw=expected_calibration_error(y, s_te),
                             ece_platt=expected_calibration_error(y, sc["platt"][1]),
                             cost_bayes_platt=4 * int(np.sum((y == 1) & (sc["platt"][1] < 0.2)))
                             + int(np.sum((y == 0) & (sc["platt"][1] >= 0.2)))))
    by_seed = pd.DataFrame(rows)
    by_seed.to_csv(output / "metrics" / "repeated_splits_by_seed.csv", index=False)

    n_train, n_test = 1792, 598  # 60% / 20% of 2,988 households
    J = len(seeds)
    paired = []
    base = by_seed[by_seed.model == "xgb_bce"].set_index("seed")
    for m in MODELS:
        cur = by_seed[by_seed.model == m].set_index("seed")
        for metric in METRICS:
            row = dict(model=m, metric=metric, mean=cur[metric].mean(), sd=cur[metric].std(ddof=1))
            if m != "xgb_bce":
                d = (cur[metric] - base[metric]).loc[seeds].to_numpy()
                se = np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1))
                tq = stats.t.ppf(0.975, J - 1)
                row.update(diff_mean=d.mean(), ci_low=d.mean() - tq * se, ci_high=d.mean() + tq * se,
                           p_corrected=2 * stats.t.sf(abs(d.mean() / se), J - 1),
                           share_better=float(np.mean(d < 0 if metric in ("cost", "cost_bayes_platt", "brier", "ece_raw", "ece_platt", "selected_share") else d > 0)))
            paired.append(row)
    paired = pd.DataFrame(paired)
    paired.to_csv(output / "metrics" / "repeated_splits_paired.csv", index=False)

    winners = by_seed.loc[by_seed.groupby("seed").cost.idxmin()].model.value_counts()
    pd.set_option("display.width", 220)
    print(f"{J} splits")
    print(paired.round(4).to_string())
    print("\nlowest 4:1 cost per split:\n", winners.to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("reproduced_results_30splits"))
    main(p.parse_args().output)

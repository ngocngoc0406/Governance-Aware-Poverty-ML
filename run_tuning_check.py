"""Hyperparameter robustness check for the five main household splits.

The main benchmark uses one fixed configuration for every model. Here each
model gets its own small grid (tree depth x learning rate x boosting rounds).
The configuration is chosen per model and split by PR-AUC on the calibration
half of the validation set. The 4:1 threshold is then chosen on the separate
decision half, as in the main benchmark. Test households are used only once.

Output: <output>/metrics/tuning_check_by_seed.csv and tuning_check_summary.csv
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from reproduce_benchmark import (
    MODEL_SPECS, build_household_table, calibration_decision_split, choose_cost_threshold,
    expected_calibration_error, make_focal_objective, make_preprocessor,
    predict_margin, prepare_feature_frame, sigmoid, split_indices,
)

SEEDS = (42, 101, 202, 303, 505)
GRID = list(itertools.product((3, 6), (0.05, 0.1), (150, 300)))  # depth, eta, rounds
BUDGET = 0.2224


def fit(model_id, x, y, seed, depth, eta, rounds):
    if model_id == "lightgbm_bce":
        m = LGBMClassifier(objective="binary", n_estimators=rounds, learning_rate=eta,
                           max_depth=depth, num_leaves=min(31, 2 ** depth), random_state=seed,
                           n_jobs=1, verbosity=-1)
        m.fit(pd.DataFrame(x, columns=[f"feature_{i}" for i in range(x.shape[1])]), y)
        return m, "lightgbm"
    _, alpha, gamma, _ = MODEL_SPECS[model_id]
    custom = gamma > 0
    w = None if custom or alpha == 1 else np.where(y == 1, alpha, 1.0)
    params = {"max_depth": depth, "eta": eta, "subsample": 0.8, "colsample_bytree": 0.8,
              "min_child_weight": 3, "lambda": 1.0, "seed": seed, "nthread": 1,
              "tree_method": "hist", "disable_default_eval_metric": 1}
    d = xgb.DMatrix(x, label=y, weight=w)
    if custom:
        return xgb.train(params, d, rounds, obj=make_focal_objective(alpha, gamma)), "xgb"
    params["objective"] = "binary:logistic"
    return xgb.train(params, d, rounds), "xgb"


def main(data: Path, output: Path):
    households, _ = build_household_table(pd.read_csv(data), "head")
    features, labels = prepare_feature_frame(households)
    y_all = labels.to_numpy()
    models = tuple(MODEL_SPECS) + ("lightgbm_bce",)
    rows = []
    for seed in SEEDS:
        tr, va, te = split_indices(y_all, seed)
        pre = make_preprocessor(features)
        x_tr = pre.fit_transform(features.iloc[tr])
        x_va, x_te = pre.transform(features.iloc[va]), pre.transform(features.iloc[te])
        y_tr, y_va, y_te = y_all[tr], y_all[va], y_all[te]
        cal, dec = calibration_decision_split(y_va, seed)
        k = int(round(BUDGET * len(y_te)))
        for mid in models:
            best = None
            for depth, eta, rounds in GRID:
                m, kind = fit(mid, x_tr, y_tr, seed, depth, eta, rounds)
                p_va = sigmoid(predict_margin(m, x_va, kind))
                score = average_precision_score(y_va[cal], p_va[cal])
                if best is None or score > best[0]:
                    best = (score, (depth, eta, rounds), m, kind, p_va)
            score, cfg, m, kind, p_va = best
            p_te = sigmoid(predict_margin(m, x_te, kind))
            t = choose_cost_threshold(y_va[dec], p_va[dec], 4.0, 1.0)
            pred = p_te >= t
            fn = int(np.sum((y_te == 1) & ~pred)); fp = int(np.sum((y_te == 0) & pred))
            top = np.argsort(-p_te, kind="stable")[:k]
            rows.append(dict(seed=seed, model=mid, depth=cfg[0], eta=cfg[1], rounds=cfg[2],
                             val_pr_auc=score, threshold=t, cost=4 * fn + fp,
                             recall=1 - fn / y_te.sum(), selected_share=pred.mean(),
                             recall_at_base_rate=y_te[top].sum() / y_te.sum(),
                             roc_auc=roc_auc_score(y_te, p_te), brier=brier_score_loss(y_te, p_te),
                             ece=expected_calibration_error(y_te, p_te)))
            print(seed, mid, cfg, round(score, 3), rows[-1]["cost"], flush=True)
    by_seed = pd.DataFrame(rows)
    out = output / "metrics"
    by_seed.to_csv(out / "tuning_check_by_seed.csv", index=False)
    cols = ["cost", "recall", "selected_share", "recall_at_base_rate", "roc_auc", "brier", "ece"]
    summary = by_seed.groupby("model")[cols].agg(["mean", "std"]).round(4)
    summary.to_csv(out / "tuning_check_summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/train.csv"))
    p.add_argument("--output", type=Path, default=Path("reproduced_results"))
    a = p.parse_args()
    main(a.data, a.output)

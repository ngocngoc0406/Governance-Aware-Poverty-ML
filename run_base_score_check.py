"""Initial-margin check for the custom focal objectives.

XGBoost estimates an intercept (base_score) from the data for built-in
binary:logistic, but custom objectives start from a fixed margin of 0.5.
This script refits focal and class-weighted focal loss on the five main
splits with the starting margin set to logit(training prevalence), keeping
everything else as in reproduce_benchmark.py, and compares test results.

Output: <output>/metrics/base_score_check.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.special
import xgboost as xgb
from sklearn.metrics import brier_score_loss, roc_auc_score

from reproduce_benchmark import (
    build_household_table, calibration_decision_split, choose_cost_threshold,
    expected_calibration_error, make_focal_objective, make_preprocessor,
    prepare_feature_frame, sigmoid, split_indices,
)

SEEDS = (42, 101, 202, 303, 505)
SPECS = {"xgb_focal": (1.0, 2.0), "xgb_weighted_focal": (4.0, 2.0)}


def main(data: Path, output: Path):
    households, _ = build_household_table(pd.read_csv(data), "head")
    features, labels = prepare_feature_frame(households)
    y_all = labels.to_numpy()
    rows = []
    for seed in SEEDS:
        tr, va, te = split_indices(y_all, seed)
        pre = make_preprocessor(features)
        x_tr = pre.fit_transform(features.iloc[tr])
        x_va, x_te = pre.transform(features.iloc[va]), pre.transform(features.iloc[te])
        y_tr, y_va, y_te = y_all[tr], y_all[va], y_all[te]
        _, dec = calibration_decision_split(y_va, seed)
        for mid, (alpha, gamma) in SPECS.items():
            for init in ("default_0.5", "logit_prevalence"):
                params = {"max_depth": 6, "eta": 0.05, "subsample": 0.8, "colsample_bytree": 0.8,
                          "min_child_weight": 3, "lambda": 1.0, "seed": seed, "nthread": 1,
                          "tree_method": "hist", "disable_default_eval_metric": 1}
                if init == "logit_prevalence":
                    params["base_score"] = float(scipy.special.logit(y_tr.mean()))
                booster = xgb.train(params, xgb.DMatrix(x_tr, label=y_tr), 300,
                                    obj=make_focal_objective(alpha, gamma))
                p_va = sigmoid(booster.predict(xgb.DMatrix(x_va), output_margin=True))
                p_te = sigmoid(booster.predict(xgb.DMatrix(x_te), output_margin=True))
                t = choose_cost_threshold(y_va[dec], p_va[dec], 4.0, 1.0)
                pred = p_te >= t
                fn = int(np.sum((y_te == 1) & ~pred)); fp = int(np.sum((y_te == 0) & pred))
                rows.append(dict(seed=seed, model=mid, init=init, cost=4 * fn + fp,
                                 recall=1 - fn / y_te.sum(), roc_auc=roc_auc_score(y_te, p_te),
                                 brier=brier_score_loss(y_te, p_te),
                                 ece=expected_calibration_error(y_te, p_te)))
    df = pd.DataFrame(rows)
    df.to_csv(output / "metrics" / "base_score_check.csv", index=False)
    print(df.groupby(["model", "init"])[["cost", "recall", "roc_auc", "brier", "ece"]].mean().round(4).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/train.csv"))
    p.add_argument("--output", type=Path, default=Path("reproduced_results"))
    a = p.parse_args()
    main(a.data, a.output)

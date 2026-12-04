"""Hessian-floor sensitivity for the custom focal objectives (five main splits).

The custom objective floors Hessians at 1e-6 because the focal Hessian can be
negative. Here focal (alpha=1, gamma=2) and class-weighted focal (alpha=4,
gamma=2) are refitted with floors 1e-8, 1e-6 (main), 1e-4, 1e-2 and 1e-1;
everything else matches reproduce_benchmark.py. For each fit we record test
results under the main 4:1 rule and the share of training examples whose
Hessian is floored at the final model.

Output: <output>/metrics/hessian_floor_check.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import brier_score_loss, roc_auc_score

from reproduce_benchmark import (
    build_household_table, calibration_decision_split, choose_cost_threshold,
    expected_calibration_error, make_preprocessor, objective_derivatives,
    prepare_feature_frame, sigmoid, split_indices,
)

SEEDS = (42, 101, 202, 303, 505)
SPECS = {"xgb_focal": (1.0, 2.0), "xgb_weighted_focal": (4.0, 2.0)}
FLOORS = (1e-8, 1e-6, 1e-4, 1e-2, 1e-1)


def objective(alpha, gamma, floor, trace):
    def obj(pred, dmat):
        y = dmat.get_label().astype(int)
        _, h_raw = objective_derivatives(pred, y, alpha, gamma)
        trace["min_h"] = min(trace.get("min_h", np.inf), float(h_raw.min()))
        trace["max_floored"] = max(trace.get("max_floored", 0.0), float(np.mean(h_raw < floor)))
        trace["min_margin"] = min(trace.get("min_margin", np.inf), float(pred.min()))
        trace["max_margin"] = max(trace.get("max_margin", -np.inf), float(pred.max()))
        return objective_derivatives(pred, y, alpha, gamma, hessian_floor=floor)
    return obj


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
            for floor in FLOORS:
                params = {"max_depth": 6, "eta": 0.05, "subsample": 0.8, "colsample_bytree": 0.8,
                          "min_child_weight": 3, "lambda": 1.0, "seed": seed, "nthread": 1,
                          "tree_method": "hist", "disable_default_eval_metric": 1}
                dtr = xgb.DMatrix(x_tr, label=y_tr)
                trace = {}
                bst = xgb.train(params, dtr, 300, obj=objective(alpha, gamma, floor, trace))
                m_tr = bst.predict(dtr, output_margin=True)
                _, h_raw = objective_derivatives(m_tr, y_tr, alpha, gamma)
                p_va = sigmoid(bst.predict(xgb.DMatrix(x_va), output_margin=True))
                p_te = sigmoid(bst.predict(xgb.DMatrix(x_te), output_margin=True))
                t = choose_cost_threshold(y_va[dec], p_va[dec], 4.0, 1.0)
                pred = p_te >= t
                fn = int(np.sum((y_te == 1) & ~pred)); fp = int(np.sum((y_te == 0) & pred))
                rows.append(dict(seed=seed, model=mid, floor=floor, cost=4 * fn + fp, recall=1 - fn / y_te.sum(),
                                 roc_auc=roc_auc_score(y_te, p_te), brier=brier_score_loss(y_te, p_te),
                                 ece=expected_calibration_error(y_te, p_te),
                                 share_floored_train=float(np.mean(h_raw < floor)),
                                 min_hessian_all_iters=trace["min_h"],
                                 max_share_floored_any_iter=trace["max_floored"],
                                 min_margin_all_iters=trace["min_margin"], max_margin_all_iters=trace["max_margin"]))
            print(seed, mid, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(output / "metrics" / "hessian_floor_check.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.groupby(["model", "floor"])[["cost", "recall", "roc_auc", "brier", "ece", "share_floored_train"]].mean().round(4).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/train.csv"))
    p.add_argument("--output", type=Path, default=Path("reproduced_results"))
    a = p.parse_args()
    main(a.data, a.output)

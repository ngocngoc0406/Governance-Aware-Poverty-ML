"""Logistic-regression proxy-means-test (PMT) baseline under the household protocol.

Uses exactly the household splits and calibration/decision halves of an existing
reproduce_benchmark.py run (they are recomputed from the seeds and checked
against the saved split files). The model is an L2 logistic regression on
median/mode-imputed, one-hot-encoded, standardized features fitted on the
training partition only.

Output: <output>/metrics/pmt_baseline_by_seed.csv and
<output>/predictions/pmt_{test,validation}_predictions_seed*.csv.
The label policy (head or majority) is read from the run's metadata.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from reproduce_benchmark import (
    build_household_table, calibration_decision_split, choose_cost_threshold,
    expected_calibration_error, fit_platt, make_preprocessor, prepare_feature_frame,
    sigmoid, split_indices,
)

SHARES = (0.15, 0.2224, 0.30, 0.40)


def main(data: Path, output: Path):
    config = json.loads((output / "run_metadata.json").read_text())["config"]
    seeds = config["seeds"]
    households, _ = build_household_table(pd.read_csv(data), config.get("label_policy", "head"))
    features, labels = prepare_feature_frame(households)
    y_all, ids = labels.to_numpy(), households["household_id"].to_numpy()
    roles = pd.read_csv(output / "splits" / "calibration_decision_validation_splits.csv")
    rows = []
    for seed in seeds:
        tr, va, te = split_indices(y_all, seed)
        saved = pd.read_csv(output / "splits" / f"household_split_seed{seed}.csv").set_index("household_id").split
        assert set(ids[te]) == set(saved[saved == "test"].index), "split mismatch"
        model = make_pipeline(make_preprocessor(features), StandardScaler(),
                              LogisticRegression(C=1.0, max_iter=5000))
        model.fit(features.iloc[tr], y_all[tr])
        m_va, m_te = model.decision_function(features.iloc[va]), model.decision_function(features.iloc[te])
        p_va, p_te = sigmoid(m_va), sigmoid(m_te)
        y_va, y_te = y_all[va], y_all[te]
        cal, dec = calibration_decision_split(y_va, seed)
        r = roles[roles.seed == seed].set_index("household_id").role
        assert (r.loc[ids[va][dec]] == "decision_validation").all(), "role mismatch"
        t = choose_cost_threshold(y_va[dec], p_va[dec], 4.0, 1.0)
        pred = p_te >= t
        fn = int(np.sum((y_te == 1) & ~pred)); fp = int(np.sum((y_te == 0) & pred))
        platt = fit_platt(m_va[cal], y_va[cal]); pp = platt(m_te)
        b = pp >= 0.2
        row = dict(seed=seed, model="logistic_pmt", threshold=t, cost=4 * fn + fp, recall=1 - fn / y_te.sum(),
                   accuracy=float(np.mean(pred == y_te)), selected_share=pred.mean(),
                   roc_auc=roc_auc_score(y_te, p_te), brier=brier_score_loss(y_te, p_te),
                   ece_raw=expected_calibration_error(y_te, p_te), ece_platt=expected_calibration_error(y_te, pp),
                   cost_bayes_platt=4 * int(np.sum((y_te == 1) & ~b)) + int(np.sum((y_te == 0) & b)),
                   recall_fixed05=float(np.mean(p_te[y_te == 1] >= 0.5)))
        pd.DataFrame({"household_id": ids[te], "y_true": y_te,
                      "male": households.iloc[te]["male"].to_numpy(), "area1": households.iloc[te]["area1"].to_numpy(),
                      "logistic_pmt_margin": m_te, "logistic_pmt_raw": p_te, "logistic_pmt_platt": pp}
                     ).to_csv(output / "predictions" / f"pmt_test_predictions_seed{seed}.csv", index=False)
        pd.DataFrame({"household_id": ids[va], "y_true": y_va, "logistic_pmt_margin": m_va, "logistic_pmt_raw": p_va}
                     ).to_csv(output / "predictions" / f"pmt_validation_predictions_seed{seed}.csv", index=False)
        order = np.argsort(-p_te, kind="stable")
        for s in SHARES:
            k = int(round(s * len(y_te))); row[f"recall_at_{s}"] = y_te[order[:k]].sum() / y_te.sum()
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(output / "metrics" / "pmt_baseline_by_seed.csv", index=False)
    print(len(seeds), "splits"); print(df.drop(columns=["seed", "model"]).agg(["mean", "std"]).round(4).T.to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/train.csv"))
    p.add_argument("--output", type=Path, default=Path("reproduced_results"))
    a = p.parse_args()
    main(a.data, a.output)

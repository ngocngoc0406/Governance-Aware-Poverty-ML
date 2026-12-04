"""Extended analyses from saved predictions (no retraining).

1. PMT cost-ratio sweep on the five main splits, with the same rule as
   run_reviewer_analyses.py (threshold re-selected on the decision half, raw
   scores), so the PMT can be added to the cost-ratio table.
2. Subgroup error gaps across repeated splits. For every split, model and
   attribute (male = sex of the head, area1 = urban zone) we compute, at each
   model's 4:1 decision-half threshold: dTPR, dFPR, the equalized-odds gap
   max(dTPR, dFPR), and the selection-rate gap. We report the mean and SD
   over splits and, for the 30-split run, paired differences from BCE with the
   Nadeau-Bengio corrected resampled t interval.

Outputs: <output>/metrics/pmt_cost_ratio.csv, subgroup_gaps_by_seed.csv,
         subgroup_gaps_summary.csv, subgroup_gaps_paired.csv (30-split run)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from reproduce_benchmark import choose_cost_threshold
from run_reviewer_analyses import COST_RATIOS, MODELS, load

ALL = MODELS + ("logistic_pmt",)


def frames(output: Path, seed: int):
    val, test, role = load(output, seed)
    pv = pd.read_csv(output / "predictions" / f"pmt_validation_predictions_seed{seed}.csv")
    pt = pd.read_csv(output / "predictions" / f"pmt_test_predictions_seed{seed}.csv")
    assert (pv.household_id.to_numpy() == val.household_id.to_numpy()).all()
    assert (pt.household_id.to_numpy() == test.household_id.to_numpy()).all()
    val["logistic_pmt_raw"] = pv.logistic_pmt_raw.to_numpy()
    test["logistic_pmt_raw"] = pt.logistic_pmt_raw.to_numpy()
    return val, test, role


def gaps(y, pred, group):
    out = {}
    rates = {}
    for k in (0, 1):
        m = group == k
        rates[k] = (pred[m & (y == 1)].mean(), pred[m & (y == 0)].mean(), pred[m].mean())
    # signed: group 0 (female head / rural) minus group 1 (male head / urban)
    out["tpr_g0_minus_g1"] = rates[0][0] - rates[1][0]
    out["fpr_g0_minus_g1"] = rates[0][1] - rates[1][1]
    out["d_tpr"] = abs(rates[0][0] - rates[1][0])
    out["d_fpr"] = abs(rates[0][1] - rates[1][1])
    out["eo_gap"] = max(out["d_tpr"], out["d_fpr"])
    out["d_selection"] = abs(rates[0][2] - rates[1][2])
    return out


def main(output: Path):
    seeds = json.loads((output / "run_metadata.json").read_text())["config"]["seeds"]
    ratio_rows, gap_rows = [], []
    for seed in seeds:
        val, test, role = frames(output, seed)
        dec = role == "decision_validation"
        yv, yt = val.y_true.to_numpy(int), test.y_true.to_numpy(int)
        for m in ALL:
            sv, st = val[f"{m}_raw"].to_numpy(float), test[f"{m}_raw"].to_numpy(float)
            if m == "logistic_pmt":
                for r in COST_RATIOS:
                    pr = st >= choose_cost_threshold(yv[dec], sv[dec], float(r), 1.0)
                    fn = int(((yt == 1) & ~pr).sum()); fp = int(((yt == 0) & pr).sum())
                    ratio_rows.append(dict(seed=seed, model=m, cost_ratio=r, recall=1 - fn / yt.sum(),
                                           selected_share=pr.mean(), cost=r * fn + fp))
            pred = st >= choose_cost_threshold(yv[dec], sv[dec], 4.0, 1.0)
            for attr in ("male", "area1"):
                gap_rows.append(dict(seed=seed, model=m, attribute=attr,
                                     **gaps(yt, pred, test[attr].to_numpy(int))))
    met = output / "metrics"
    pd.DataFrame(ratio_rows).to_csv(met / "pmt_cost_ratio.csv", index=False)
    g = pd.DataFrame(gap_rows); g.to_csv(met / "subgroup_gaps_by_seed.csv", index=False)
    summ = g.groupby(["attribute", "model"])[["d_tpr", "d_fpr", "eo_gap", "d_selection"]].agg(["mean", "std"])
    summ.to_csv(met / "subgroup_gaps_summary.csv")
    pd.set_option("display.width", 200)
    print(summ.round(3).to_string())
    if len(seeds) >= 10:
        J = len(seeds); q = stats.t.ppf(0.975, J - 1); rows = []
        for attr in ("male", "area1"):
            base = g[(g.model == "xgb_bce") & (g.attribute == attr)].set_index("seed")
            for m in ALL:
                if m == "xgb_bce":
                    continue
                cur = g[(g.model == m) & (g.attribute == attr)].set_index("seed")
                for metric in ("d_tpr", "d_fpr", "eo_gap"):
                    d = (cur[metric] - base[metric]).loc[seeds].to_numpy()
                    se = np.sqrt((1 / J + 598 / 1792) * d.var(ddof=1))
                    rows.append(dict(attribute=attr, model=m, metric=metric, diff_mean=d.mean(),
                                     ci_low=d.mean() - q * se, ci_high=d.mean() + q * se))
        paired = pd.DataFrame(rows); paired.to_csv(met / "subgroup_gaps_paired.csv", index=False)
        print(paired[paired.metric == "eo_gap"].round(3).to_string())
    else:
        r = pd.DataFrame(ratio_rows)
        print(r.pivot_table(index="model", columns="cost_ratio", values="cost").round(1).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("reproduced_results"))
    main(p.parse_args().output)

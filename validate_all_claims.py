"""Check every reported number in Paper.tex against the saved outputs.

Each claim is the value as printed in the paper. It is compared with the value
recomputed from the saved CSV files, rounded to the same number of decimals as
printed (counts must match exactly). Run after all analysis scripts.

Exit code 0 and "ALL CLAIMS MATCH" on success; otherwise the mismatches are listed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

R, R30, RM = Path("reproduced_results"), Path("reproduced_results_30splits"), Path("reproduced_results_majority")
M = ["xgb_bce", "xgb_weighted_bce", "xgb_focal", "xgb_weighted_focal", "lightgbm_bce"]
fails, n = [], 0


def claim(name, printed, value, nd):
    """printed: value in the paper; nd: decimals printed (None = exact integer)."""
    global n
    n += 1
    ok = (int(round(float(value))) == int(printed)) if nd is None else (round(float(value) + 0.0, nd) == round(printed, nd))
    if not ok:
        fails.append(f"{name}: paper {printed} vs data {value:.6g}")


def m(path):
    return pd.read_csv(path)


# ---------- data (Section III)
d = m(R / "metrics" / "dataset_diagnostics.csv").iloc[0]
for k, v in [("input_rows", 9557), ("households", 2988), ("households_with_inconsistent_original_target", 85),
             ("households_missing_head_record", 15), ("head_label_differs_from_binary_household_mode", 10)]:
    claim(k, v, d[k], None)
claim("prevalence %", 22.2, d["household_level_class_prevalence"] * 100, 1)

# ---------- Table I
by = m(R / "metrics" / "calibration_decision_disjoint_by_seed.csv"); by = by[by.calibration == "raw"]
T1 = {"xgb_bce": [.698, .041, .770, .100, .230, .100, .806, .018, .139, .008, .067, .009, 272.2, 28.7],
      "xgb_weighted_bce": [.693, .041, .755, .064, .245, .064, .799, .021, .155, .012, .097, .019, 281.6, 26.1],
      "xgb_focal": [.681, .035, .798, .076, .202, .076, .806, .017, .142, .004, .088, .007, 271.2, 26.6],
      "xgb_weighted_focal": [.702, .051, .758, .069, .242, .069, .798, .018, .155, .006, .128, .004, 274.8, 26.1],
      "lightgbm_bce": [.681, .026, .792, .061, .208, .061, .798, .022, .145, .010, .079, .015, 273.6, 25.8]}
cols = ["accuracy", "recall", "exclusion_error_fnr", "roc_auc", "brier", "ece_10_equal_width", "policy_cost"]
for mod, vals in T1.items():
    g = by[by.model_id == mod]
    for i, c in enumerate(cols):
        nd = 1 if c == "policy_cost" else 3
        claim(f"T1 {mod} {c} mean", vals[2 * i], g[c].mean(), nd)
        claim(f"T1 {mod} {c} sd", vals[2 * i + 1], g[c].std(ddof=1), nd)
pm = m(R / "metrics" / "pmt_baseline_by_seed.csv")
for c, mu, sd, nd in [("accuracy", .686, .045, 3), ("recall", .806, .103, 3), ("roc_auc", .820, .014, 3),
                      ("brier", .133, .005, 3), ("ece_raw", .034, .007, 3), ("cost", 265.2, 24.2, 1)]:
    claim(f"T1 PMT {c} mean", mu, pm[c].mean(), nd); claim(f"T1 PMT {c} sd", sd, pm[c].std(ddof=1), nd)
b = by[by.model_id == "xgb_bce"].set_index("seed"); f = by[by.model_id == "xgb_focal"].set_index("seed")
claim("focal dFN", -3.8, (f.fn - b.fn).mean(), 1); claim("focal dFP", 14.2, (f.fp - b.fp).mean(), 1)
fv = m(R / "metrics" / "full_validation_protocol_summary.csv")
fv = fv[(fv.calibration == "raw") & (fv.threshold_rule == "validation_policy_cost")].set_index("model_id").policy_cost_mean
claim("full-val BCE", 266.6, fv["xgb_bce"], 1); claim("full-val focal", 272.6, fv["xgb_focal"], 1)

# ---------- Table II
ct = m(R / "metrics" / "reviewer_calibration_threshold.csv")
bay = m(R / "metrics" / "bayes_threshold_4to1.csv")
T2 = {("xgb_bce", "raw"): (.402, .770, 272.2, 274.6, .139, .067), ("xgb_bce", "platt"): (.341, .770, 272.2, 266.0, .136, .039),
      ("xgb_bce", "isotonic"): (.332, .771, 266.0, 268.0, .137, .040),
      ("xgb_weighted_focal", "raw"): (.526, .758, 274.8, 322.2, .155, .128),
      ("xgb_weighted_focal", "platt"): (.307, .758, 274.8, 275.6, .139, .037),
      ("xgb_weighted_focal", "isotonic"): (.296, .741, 278.0, 277.6, .141, .044)}
cal_by = m(R / "metrics" / "calibration_decision_disjoint_by_seed.csv")
for (mod, cal), (r05, rr, cr, c02, br, ec) in T2.items():
    g = ct[(ct.model == mod) & (ct.calibration == cal)]
    claim(f"T2 {mod} {cal} recall@0.5", r05, g[g.rule == "fixed_0.5"].recall.mean(), 3)
    claim(f"T2 {mod} {cal} recall re-sel", rr, g[g.rule == "reselected_4to1"].recall.mean(), 3)
    claim(f"T2 {mod} {cal} cost re-sel", cr, g[g.rule == "reselected_4to1"].cost.mean(), 1)
    claim(f"T2 {mod} {cal} cost@0.2", c02, bay[(bay.model == mod) & (bay.calibration == cal)].cost.mean(), 1)
    h = cal_by[(cal_by.model_id == mod) & (cal_by.calibration == cal)]
    claim(f"T2 {mod} {cal} brier", br, h.brier.mean(), 3); claim(f"T2 {mod} {cal} ece", ec, h.ece_10_equal_width.mean(), 3)
claim("rule(c) raw CWF recall", .964, bay[(bay.model == "xgb_weighted_focal") & (bay.calibration == "raw")].recall.mean(), 3)

# ---------- Table III
eb = m(R / "metrics" / "reviewer_equal_budget.csv"); eb = eb[eb.calibration == "raw"]
T3 = {"xgb_bce": (.408, .516, .636, .756), "xgb_weighted_bce": (.397, .517, .624, .750), "xgb_focal": (.408, .519, .630, .753),
      "xgb_weighted_focal": (.391, .501, .627, .747), "lightgbm_bce": (.386, .507, .627, .752)}
for mod, vals in T3.items():
    for s, v in zip((0.15, 0.2224, 0.30, 0.40), vals):
        claim(f"T3 {mod} {s}", v, eb[(eb.model == mod) & (eb.budget_share == s)].recall.mean(), 3)
for s, v in zip((0.15, 0.2224, 0.3, 0.4), (.412, .553, .663, .773)):
    claim(f"T3 PMT {s}", v, pm[f"recall_at_{s}"].mean(), 3)
spread = eb.groupby(["budget_share", "model"]).recall.mean().groupby("budget_share").agg(lambda x: x.max() - x.min()).max()
claim("budget max spread", .021, spread, 3)
sd = eb.groupby(["model", "budget_share"]).recall.std()
claim("budget SD min", .020, sd.min(), 3); claim("budget SD max", .043, sd.max(), 3)

# ---------- Table IV
cr = m(R / "metrics" / "reviewer_cost_ratio.csv"); pc = m(R / "metrics" / "pmt_cost_ratio.csv")
T4 = {"xgb_bce": (117.2, 190.0, 235.0, 272.2, 323.8, 340.4, 370.0), "xgb_weighted_bce": (120.2, 197.6, 247.0, 281.6, 336.6, 349.4, 381.6),
      "xgb_focal": (118.8, 194.8, 244.2, 271.2, 320.8, 344.0, 360.6), "xgb_weighted_focal": (122.0, 199.0, 247.0, 274.8, 336.0, 367.8, 365.2),
      "lightgbm_bce": (120.2, 198.6, 235.0, 273.6, 318.0, 358.4, 373.8), "logistic_pmt": (114.8, 180.8, 229.6, 265.2, 314.4, 330.6, 356.6)}
both = pd.concat([cr[["seed", "model", "cost_ratio", "cost", "selected_share"]], pc[["seed", "model", "cost_ratio", "cost", "selected_share"]]])
for mod, vals in T4.items():
    for r, v in zip((1, 2, 3, 4, 6, 8, 10), vals):
        claim(f"T4 {mod} r={r}", v, both[(both.model == mod) & (both.cost_ratio == r)].cost.mean(), 1)
r4 = cr[cr.cost_ratio == 4]; claim("BCE cheapest boosted r=4 (splits)", 3, (r4.loc[r4.groupby("seed").cost.idxmin()].model == "xgb_bce").sum(), None)
sh = r4.groupby("model").selected_share.mean() * 100; claim("op share min %", 41, sh.min(), 0); claim("op share max %", 45, sh.max(), 0)
mb = both[both.model != "logistic_pmt"].groupby(["cost_ratio", "model"]).cost.mean().groupby("cost_ratio").min()
gap = mb - both[both.model == "logistic_pmt"].groupby("cost_ratio").cost.mean()
claim("PMT margin min", 2.4, gap.min(), 1); claim("PMT margin max", 9.8, gap.max(), 1)

# ---------- Fig. 3 / McNemar / seed 42
sg = m(R / "metrics" / "policy_sensitivity_seed42.csv").set_index(["alpha", "gamma"])
claim("grid a1g0 cost", 261, sg.loc[(1, 0), "policy_cost"], None); claim("grid a1g1 cost", 281, sg.loc[(1, 1), "policy_cost"], None)
claim("grid a2g1 cost", 252, sg.loc[(2, 1), "policy_cost"], None); claim("grid a4g2 cost", 269, sg.loc[(4, 2), "policy_cost"], None)
claim("grid a4g2 thr", .332, sg.loc[(4, 2), "threshold_selected_on_validation"], 3); claim("grid a4g2 recall", .842, sg.loc[(4, 2), "recall"], 3)
for (a, fp) in [(2, 183), (4, 185), (8, 191)]:
    claim(f"grid a{a}g2 FN", 21, sg.loc[(a, 2), "fn"], None); claim(f"grid a{a}g2 FP", fp, sg.loc[(a, 2), "fp"], None)
mc = m(R / "metrics" / "paired_exact_tests_seed42.csv").set_index("comparison")
for comp, bb, cc, p, nd in [("xgb_bce vs xgb_weighted_bce", 28, 18, .184, 3), ("xgb_bce vs xgb_focal", 11, 46, 1.32e-5, 7),
                            ("xgb_bce vs xgb_weighted_focal", 12, 41, 2.45e-4, 6), ("xgb_bce vs lightgbm_bce", 18, 39, .0150, 4)]:
    claim(f"McNemar b {comp}", bb, mc.loc[comp, "a_incorrect_b_correct"], None); claim(f"McNemar c {comp}", cc, mc.loc[comp, "a_correct_b_incorrect"], None)
    claim(f"McNemar Holm p {comp}", p, mc.loc[comp, "holm_adjusted_p"], nd)
s42 = by[by.seed == 42].set_index("model_id")
for mod, v in [("xgb_bce", 261), ("xgb_focal", 263), ("xgb_weighted_focal", 269)]:
    claim(f"seed42 cost {mod}", v, s42.loc[mod, "policy_cost"], None)
for mod, v in [("xgb_bce", .704), ("xgb_focal", .645), ("xgb_weighted_focal", .656), ("lightgbm_bce", .669)]:
    claim(f"seed42 acc {mod}", v, s42.loc[mod, "accuracy"], 3)

# ---------- Table V and Section VI-E (30 splits)
p = m(R30 / "metrics" / "repeated_splits_paired.csv").set_index(["model", "metric"])
bs = m(R30 / "metrics" / "repeated_splits_by_seed.csv"); base = bs[bs.model == "xgb_bce"].set_index("seed")
T5 = {"xgb_weighted_bce": [(-0.7, -23.5, 22.1), (1.1, -12.1, 14.4), (-.001, -.023, .021), (-.001, -.008, .005), (.013, .008, .018), (.027, .013, .041), (-.001, -.012, .010)],
      "xgb_focal": [(-3.5, -18.7, 11.8), (-1.4, -13.8, 10.9), (.002, -.019, .022), (.001, -.004, .006), (.002, -.003, .007), (.021, .002, .040), (-.002, -.013, .009)],
      "xgb_weighted_focal": [(-3.2, -24.6, 18.2), (-0.7, -17.7, 16.3), (.001, -.022, .025), (.000, -.007, .007), (.013, .008, .018), (.061, .042, .080), (.000, -.011, .011)],
      "lightgbm_bce": [(1.7, -30.7, 34.0), (-1.1, -18.5, 16.4), (-.012, -.038, .015), (-.006, -.017, .005), (.004, -.0004, .008), (.008, -.003, .020), (.000, -.013, .013)]}
mets = ["cost", "cost_bayes_platt", "recall_at_base_rate", "roc_auc", "brier", "ece_raw", "ece_platt"]
for mod, rows in T5.items():
    for met, (mu, lo, hi) in zip(mets, rows):
        nd = 1 if "cost" in met else (4 if abs(lo) < 0.001 and lo != 0 else 3)
        claim(f"T5 {mod} {met} mean", mu, p.loc[(mod, met), "diff_mean"], 1 if "cost" in met else 3)
        claim(f"T5 {mod} {met} lo", lo, p.loc[(mod, met), "ci_low"], nd)
        claim(f"T5 {mod} {met} hi", hi, p.loc[(mod, met), "ci_high"], 1 if "cost" in met else 3)
p30 = m(R30 / "metrics" / "pmt_baseline_by_seed.csv").set_index("seed"); J = 30; q = stats.t.ppf(.975, J - 1)
for a, bcol, (mu, lo, hi) in [("cost", "cost", (-17.1, -44.5, 10.3)), ("cost_bayes_platt", "cost_bayes_platt", (-14.2, -39.3, 11.0)),
                              ("recall_at_0.2224", "recall_at_base_rate", (.025, -.015, .065)), ("roc_auc", "roc_auc", (.012, -.006, .030)),
                              ("brier", "brier", (-.006, -.014, .001)), ("ece_raw", "ece_raw", (-.023, -.040, -.005)), ("ece_platt", "ece_platt", (.007, -.009, .024))]:
    dd = (p30[a] - base[bcol]).loc[base.index]; se = np.sqrt((1 / J + 598 / 1792) * dd.var(ddof=1)); nd = 1 if "cost" in a else 3
    claim(f"T5 PMT {a} mean", mu, dd.mean(), nd); claim(f"T5 PMT {a} lo", lo, dd.mean() - q * se, nd); claim(f"T5 PMT {a} hi", hi, dd.mean() + q * se, nd)
claim("BCE 30 mean cost", 278.2, base.cost.mean(), 1); claim("BCE 30 SD", 16.6, base.cost.std(), 1)
w = bs.loc[bs.groupby("seed").cost.idxmin()].model.value_counts()
for mod, v in [("lightgbm_bce", 8), ("xgb_weighted_bce", 6), ("xgb_focal", 6), ("xgb_bce", 5), ("xgb_weighted_focal", 5)]:
    claim(f"30 winners {mod}", v, w.get(mod, 0), None)
cw = bs[bs.model == "xgb_weighted_focal"].set_index("seed"); claim("CWF ECE worse 30/30", 30, (cw.ece_raw > base.ece_raw).sum(), None)
claim("PMT 30 cost", 261.1, p30.cost.mean(), 1); claim("PMT cheaper splits", 24, (p30.cost < base.cost).sum(), None)
claim("PMT AUC better splits", 25, (p30.roc_auc > base.roc_auc).sum(), None); claim("PMT rule(c)", 256.5, p30.cost_bayes_platt.mean(), 1)
rc = bs.groupby("model").cost_bayes_platt.mean(); claim("rule(c) min", 269.2, rc.min(), 1); claim("rule(c) max", 271.8, rc.max(), 1)
sv = (bs.cost_bayes_platt - bs.cost).groupby(bs.model); claim("rule(c) saving min", 5.1, -sv.mean().max(), 1); claim("rule(c) saving max", 10.3, -sv.mean().min(), 1)
wn = (bs.cost_bayes_platt < bs.cost).groupby(bs.model).sum(); claim("rule(c) wins min", 17, wn.min(), None); claim("rule(c) wins max", 20, wn.max(), None)
claim("PMT rule(c) saving", 4.7, (p30.cost - p30.cost_bayes_platt).mean(), 1); claim("PMT rule(c) wins", 17, (p30.cost_bayes_platt < p30.cost).sum(), None)

# ---------- Table VI and variants text
tu = m(R / "metrics" / "tuning_check_by_seed.csv").groupby("model")
for mod, v in [("xgb_bce", 258.6), ("xgb_weighted_bce", 253.2), ("xgb_focal", 274.0), ("xgb_weighted_focal", 265.0), ("lightgbm_bce", 276.2)]:
    claim(f"T6 tuned {mod}", v, tu.cost.mean()[mod], 1)
claim("tuned AUC min", .807, tu.roc_auc.mean().min(), 3); claim("tuned AUC max", .820, tu.roc_auc.mean().max(), 3)
claim("tuned wBCE ECE", .178, tu.ece.mean()["xgb_weighted_bce"], 3); claim("tuned BCE ECE", .045, tu.ece.mean()["xgb_bce"], 3)
bsc = m(R / "metrics" / "base_score_check.csv").groupby(["model", "init"]).cost.mean()
claim("init focal", 274.0, bsc[("xgb_focal", "logit_prevalence")], 1); claim("init CWF", 266.0, bsc[("xgb_weighted_focal", "logit_prevalence")], 1)
mj = m(RM / "metrics" / "calibration_decision_disjoint_summary.csv"); mj = mj[mj.calibration == "raw"].set_index("model_id").policy_cost_mean
for mod, v in [("xgb_bce", 293.8), ("xgb_weighted_bce", 290.6), ("xgb_focal", 300.8), ("xgb_weighted_focal", 286.8), ("lightgbm_bce", 299.4)]:
    claim(f"T6 majority {mod}", v, mj[mod], 1)
claim("T6 majority PMT", 277.8, m(RM / "metrics" / "pmt_baseline_by_seed.csv").cost.mean(), 1)
bp = bay[bay.calibration == "platt"].groupby("model").cost.mean()
for mod, v in [("xgb_bce", 266.0), ("xgb_weighted_bce", 276.0), ("xgb_focal", 264.2), ("xgb_weighted_focal", 275.6), ("lightgbm_bce", 269.2)]:
    claim(f"T6 Platt@0.2 {mod}", v, bp[mod], 1)
claim("T6 Platt@0.2 PMT", 262.8, pm.cost_bayes_platt.mean(), 1)
a = m(R / "splits" / "household_split_seed42.csv").set_index("household_id").split
bb_ = m(RM / "splits" / "household_split_seed42.csv").set_index("household_id").split.loc[a.index]
claim("seed42 test overlap", 389, ((a == "test") & (bb_ == "test")).sum(), None)

# ---------- Hessian floor (Section IV-A, VI-E)
hf = m(R / "metrics" / "hessian_floor_check.csv")
low = hf[hf.floor <= 1e-4].round(6).groupby(["model", "seed"])[["cost", "recall", "roc_auc", "brier", "ece"]].nunique()
claim("floors 1e-8..1e-4 same test metrics", 1, int(low.max().max()), None)
claim("floor 1e-4 max share floored %", 0.1, hf[hf.floor == 1e-4].share_floored_train.max() * 100, 1)
g = hf.groupby(["model", "floor"])
share = g.share_floored_train.mean()
claim("floor 1e-2 share % (focal)", 13, share[("xgb_focal", 1e-2)] * 100, 0); claim("floor 1e-2 share % (CWF)", 13, share[("xgb_weighted_focal", 1e-2)] * 100, 0)
claim("floor 1e-1 share % min", 45, share.xs(1e-1, level="floor").min() * 100, 0); claim("floor 1e-1 share % max", 55, share.xs(1e-1, level="floor").max() * 100, 0)
main_floor = hf[hf.floor == 1e-6]
claim("floor 1e-6 never active (max share any iter)", 0, main_floor.max_share_floored_any_iter.max(), None)
claim("min Hessian all iters (x1e-5)", 6.4, main_floor.min_hessian_all_iters.min() * 1e5, 1)
claim("min margin", -3.9, main_floor.min_margin_all_iters.min(), 1); claim("max margin", 2.6, main_floor.max_margin_all_iters.max(), 1)
cm = g.cost.mean(); base_c = {k: cm[(k, 1e-6)] for k in ("xgb_focal", "xgb_weighted_focal")}
moves = [cm[(k, f)] - base_c[k] for k in base_c for f in (1e-2, 1e-1)]
claim("floor move min", -10.0, min(moves), 1); claim("floor move max", 3.4, max(moves), 1)

# ---------- Table VII (subgroup gaps, 30 splits)
gs = m(R30 / "metrics" / "subgroup_gaps_by_seed.csv")
T7 = {"xgb_bce": (.113, .067, .169, .054), "xgb_weighted_bce": (.109, .060, .186, .054), "xgb_focal": (.112, .063, .171, .069),
      "xgb_weighted_focal": (.101, .055, .187, .064), "lightgbm_bce": (.099, .047, .182, .056), "logistic_pmt": (.112, .050, .113, .046)}
for mod, (mm, ms, am, asd) in T7.items():
    x = gs[(gs.model == mod) & (gs.attribute == "male")].eo_gap; y = gs[(gs.model == mod) & (gs.attribute == "area1")].eo_gap
    claim(f"T7 {mod} male mean", mm, x.mean(), 3); claim(f"T7 {mod} male sd", ms, x.std(), 3)
    claim(f"T7 {mod} area mean", am, y.mean(), 3); claim(f"T7 {mod} area sd", asd, y.std(), 3)
gp = m(R30 / "metrics" / "subgroup_gaps_paired.csv")
claim("no subgroup diff excludes zero", 0, int(((gp.ci_low > 0) | (gp.ci_high < 0)).sum()), None)
e = gp[(gp.model == "logistic_pmt") & (gp.attribute == "area1") & (gp.metric == "eo_gap")].iloc[0]
claim("PMT area diff", -.056, e.diff_mean, 3); claim("PMT area lo", -.131, e.ci_low, 3); claim("PMT area hi", .020, e.ci_high, 3)
bf = gs[(gs.model == "xgb_bce") & (gs.attribute == "area1")]; claim("BCE area dFPR", .169, bf.d_fpr.mean(), 3)
claim("BCE rural-urban FPR signed", .169, bf.fpr_g0_minus_g1.mean(), 3); claim("rural FPR higher splits", 30, (bf.fpr_g0_minus_g1 > 0).sum(), None)
bm = gs[(gs.model == "xgb_bce") & (gs.attribute == "male")]
claim("female-male TPR signed", .100, bm.tpr_g0_minus_g1.mean(), 3); claim("female TPR higher splits", 26, (bm.tpr_g0_minus_g1 > 0).sum(), None)

# ---------- Section IV-A numeric facts (recomputed here)
from reproduce_benchmark import objective_derivatives
fgrid = np.linspace(-10, 10, 2001)
for y in (0, 1):
    _, hh = objective_derivatives(fgrid, np.full(fgrid.shape, y), 4.0, 2.0)
    claim(f"negative-H share % (y={y})", 36, np.mean(hh < 0) * 100, 0)
    neg = fgrid[hh < 0]
    claim(f"negative-H boundary |f| (y={y})", 2.8, (neg.max() if y == 1 else neg.min()) * (-1 if y == 1 else 1), 1)

print(f"{n} claims checked")
if fails:
    print("MISMATCHES:"); print("\n".join(fails)); sys.exit(1)
print("ALL CLAIMS MATCH")

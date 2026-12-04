"""Paper figures for Paper.tex, built from saved predictions.

  fig_budget_curve.png   recall vs share of households assisted (5-split mean),
                         with each model's 4:1 cost-selected operating point
  fig_reliability.png    reliability of raw vs Platt scores, pooled test splits
  fig_sensitivity.png    seed-42 alpha/gamma grid: recall, Brier, ECE, cost

Run after reproduce_benchmark.py and run_reviewer_analyses.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from run_reviewer_analyses import MODELS, SEEDS, calibrated_scores, load

# Categorical order validated with the dataviz palette checker (light mode).
COLORS = dict(zip(MODELS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
MARKERS = dict(zip(MODELS, ["o", "s", "^", "D", "v"]))
LABELS = {
    "xgb_bce": "BCE",
    "xgb_weighted_bce": "Weighted BCE",
    "xgb_focal": "Focal",
    "xgb_weighted_focal": "Class-weighted focal",
    "lightgbm_bce": "LightGBM",
}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281"]
)

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def recall_at_share(y, scores, shares):
    order = np.argsort(-scores, kind="stable")
    cum_tp = np.concatenate([[0], np.cumsum(y[order])])
    ks = np.round(shares * len(y)).astype(int)
    return cum_tp[ks] / y.sum()


def fig_budget(output: Path, figdir: Path):
    shares = np.linspace(0, 0.7, 141)
    curves = {m: [] for m in MODELS}
    for seed in SEEDS:
        _, test, _ = load(output, seed)
        y = test["y_true"].to_numpy(int)
        for m in MODELS:
            curves[m].append(recall_at_share(y, test[f"{m}_raw"].to_numpy(float), shares))
    ops = pd.read_csv(output / "metrics" / "reviewer_cost_ratio.csv")
    ops = ops[ops.cost_ratio == 4].groupby("model")[["selected_share", "recall"]].mean()
    # Logistic-regression PMT reference (run_pmt_baseline.py + run_extended_analyses.py)
    pmt_curve = []
    for seed in SEEDS:
        t = pd.read_csv(output / "predictions" / f"pmt_test_predictions_seed{seed}.csv")
        pmt_curve.append(recall_at_share(t["y_true"].to_numpy(int), t["logistic_pmt_raw"].to_numpy(float), shares))
    pmt_curve = np.mean(pmt_curve, axis=0)
    pr = pd.read_csv(output / "metrics" / "pmt_cost_ratio.csv")
    pmt_op = pr[pr.cost_ratio == 4][["selected_share", "recall"]].mean()

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for m in MODELS:
        ax.plot(shares * 100, np.mean(curves[m], axis=0), color=COLORS[m], lw=1.4, label=LABELS[m])
    ax.plot(shares * 100, pmt_curve, color=INK, lw=1.2, ls="--", label="Logistic PMT")
    for m in MODELS:
        x, y = ops.loc[m, "selected_share"] * 100, ops.loc[m, "recall"]
        ax.plot(x, y, MARKERS[m], ms=6, color=COLORS[m], mec="white", mew=1.0, zorder=5)
    ax.plot(pmt_op.selected_share * 100, pmt_op.recall, "X", ms=6, color=INK, mec="white", mew=1.0, zorder=5)
    ax.set_xlim(0, 70)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Households assisted (% of test set)")
    ax.set_ylabel("Recall")
    ax.legend(loc="lower right", frameon=False, handlelength=1.6)
    # zoom on the operating points
    x0, x1, y0, y1 = 39, 47, 0.72, 0.84
    ins = ax.inset_axes([0.06, 0.66, 0.36, 0.30])
    for m in MODELS:
        ins.plot(shares * 100, np.mean(curves[m], axis=0), color=COLORS[m], lw=1.0)
    ins.plot(shares * 100, pmt_curve, color=INK, lw=0.9, ls="--")
    for m in MODELS:
        ins.plot(ops.loc[m, "selected_share"] * 100, ops.loc[m, "recall"], MARKERS[m], ms=5,
                 color=COLORS[m], mec="white", mew=0.8, zorder=5)
    ins.plot(pmt_op.selected_share * 100, pmt_op.recall, "X", ms=5, color=INK, mec="white", mew=0.8, zorder=5)
    ins.set_xlim(x0, x1)
    ins.set_ylim(y0, y1)
    ins.tick_params(labelsize=6, length=2)
    ins.yaxis.tick_right()
    for sp in ins.spines.values():
        sp.set_visible(True)
        sp.set_color(MUTED)
        sp.set_linewidth(0.5)
    ins.set_title("4:1 operating points", fontsize=6.5, color=MUTED, pad=2)
    ax.indicate_inset_zoom(ins, edgecolor=MUTED, alpha=0.8)
    fig.savefig(figdir / "fig_budget_curve.png")
    fig.savefig(figdir / "fig_budget_curve.pdf")
    plt.close(fig)


def fig_reliability(output: Path, figdir: Path, min_count: int = 15):
    show = ("xgb_bce", "xgb_focal", "xgb_weighted_focal")
    pooled = {(m, c): ([], []) for m in show for c in ("raw", "platt")}
    for seed in SEEDS:
        val, test, role = load(output, seed)
        y = test["y_true"].to_numpy(int)
        for m in show:
            _, scores = calibrated_scores(val, test, role, m)
            for c in ("raw", "platt"):
                pooled[(m, c)][0].append(y)
                pooled[(m, c)][1].append(scores[c][1])
    edges = np.linspace(0, 1, 11)
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.95), sharey=True)
    for ax, (c, title) in zip(axes, [("raw", "Raw scores"), ("platt", "After Platt scaling")]):
        ax.plot([0, 1], [0, 1], ls="--", lw=0.7, color=MUTED)
        ax.grid(color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        for m in show:
            y = np.concatenate(pooled[(m, c)][0])
            p = np.concatenate(pooled[(m, c)][1])
            b = np.minimum(np.digitize(p, edges[1:-1]), 9)
            xs, ys = [], []
            for i in range(10):
                mask = b == i
                if mask.sum() >= min_count:
                    xs.append(p[mask].mean()); ys.append(y[mask].mean())
            ax.plot(xs, ys, marker=MARKERS[m], ms=3.5, lw=1.2, color=COLORS[m],
                    mec="white", mew=0.5, label=LABELS[m])
        ax.set_title(title, color=INK)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    axes[0].set_ylabel("Observed poor fraction")
    fig.supxlabel("Mean predicted probability", fontsize=8, y=0.11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.03), handlelength=1.4, columnspacing=1.0)
    fig.subplots_adjust(bottom=0.30, wspace=0.18)
    fig.savefig(figdir / "fig_reliability.png")
    fig.savefig(figdir / "fig_reliability.pdf")
    plt.close(fig)


def fig_sensitivity(output: Path, figdir: Path):
    g = pd.read_csv(output / "metrics" / "policy_sensitivity_seed42.csv")
    alphas, gammas = sorted(g.alpha.unique()), sorted(g.gamma.unique())
    panels = [("recall", "Recall (higher better)", "{:.3f}"),
              ("brier", "Brier (lower better)", "{:.3f}"),
              ("ece_10_equal_width", "ECE (lower better)", "{:.3f}"),
              ("policy_cost", "Cost 4FN+FP (lower better)", "{:.0f}")]
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 1.9))
    for ax, (col, title, fmt) in zip(axes, panels):
        grid = g.pivot(index="alpha", columns="gamma", values=col).loc[alphas, gammas].to_numpy()
        lo, hi = grid.min(), grid.max()
        ax.imshow(grid, cmap=BLUES, vmin=lo, vmax=hi, aspect="auto")
        for i in range(len(alphas)):
            for j in range(len(gammas)):
                v = grid[i, j]
                dark = (v - lo) / (hi - lo + 1e-12) > 0.55
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6.5,
                        color="white" if dark else INK)
        i, j = alphas.index(4.0), gammas.index(2.0)
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.4))
        ax.set_title(title, color=INK)
        ax.set_xticks(range(len(gammas)), [f"{x:g}" for x in gammas])
        ax.set_yticks(range(len(alphas)), [f"{x:g}" for x in alphas])
        ax.set_xlabel(r"$\gamma$")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel(r"$\alpha$")
    fig.subplots_adjust(wspace=0.32)
    fig.savefig(figdir / "fig_sensitivity.png")
    fig.savefig(figdir / "fig_sensitivity.pdf")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("reproduced_results"))
    args = p.parse_args()
    figdir = args.output / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    fig_budget(args.output, figdir)
    fig_reliability(args.output, figdir)
    fig_sensitivity(args.output, figdir)
    print("figures written to", figdir)

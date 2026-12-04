"""Reproduce the poverty-targeting benchmark without modifying legacy outputs."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import scipy.optimize
import scipy.special
import scipy.stats
import sklearn
import xgboost as xgb
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


MODEL_SPECS = {
    "xgb_bce": ("XGBoost BCE", 1.0, 0.0, "binary:logistic"),
    "xgb_weighted_bce": ("XGBoost weighted BCE", 4.0, 0.0, "binary:logistic"),
    "xgb_focal": ("XGBoost focal", 1.0, 2.0, "custom"),
    "xgb_weighted_focal": ("XGBoost class-weighted focal (PWC formula)", 4.0, 2.0, "custom"),
}
CALIBRATIONS = ("raw", "platt", "isotonic")
THRESHOLD_RULES = ("fixed_0.5", "validation_policy_cost")


@dataclass(frozen=True)
class RunConfig:
    data: str
    output: str
    seeds: tuple[int, ...]
    rounds: int
    fn_cost: float
    fp_cost: float
    bootstrap_replicates: int
    run_sensitivity: bool
    run_shap: bool
    label_policy: str


def build_household_table(
    raw: pd.DataFrame, label_policy: str = "head"
) -> tuple[pd.DataFrame, dict[str, int]]:
    if label_policy not in {"head", "majority"}:
        raise ValueError("label_policy must be 'head' or 'majority'.")
    required = {"idhogar", "Target", "parentesco1"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    records: list[pd.Series] = []
    inconsistent = 0
    missing_head = 0
    head_mode_disagreement = 0
    tied_binary_mode = 0

    for household_id, group in raw.groupby("idhogar", sort=False, dropna=False):
        heads = group.loc[group["parentesco1"].eq(1)]
        binary_labels = (group["Target"] <= 2).astype(int)
        binary_mode = int(binary_labels.mode().min())
        if heads.empty:
            selected = group.iloc[0]
            missing_head += 1
            target = binary_mode
            target_source = "binary_majority_fallback"
        else:
            selected = heads.iloc[0]
            head_target = int(selected["Target"] <= 2)
            if label_policy == "head":
                target = head_target
                target_source = "household_head"
            else:
                tied = binary_labels.value_counts().max() * 2 == len(binary_labels)
                target = head_target if tied else binary_mode
                target_source = "head_tie_break" if tied else "binary_household_majority"

        inconsistent += int(group["Target"].nunique() > 1)
        tied_binary_mode += int(binary_labels.value_counts().max() * 2 == len(binary_labels))
        if not heads.empty:
            head_mode_disagreement += int(
                int(heads.iloc[0]["Target"] <= 2) != binary_mode
            )

        row = selected.drop(labels=["Target", "Id", "idhogar"], errors="ignore").copy()
        row["household_id"] = household_id
        row["target"] = target
        row["target_source"] = target_source
        row["source_rows"] = len(group)
        row["target_inconsistent"] = int(group["Target"].nunique() > 1)
        records.append(row)

    households = pd.DataFrame(records).reset_index(drop=True)
    if households["household_id"].duplicated().any():
        raise AssertionError("Household extraction produced duplicate household IDs.")
    if households["target"].nunique() != 2:
        raise ValueError("Both target classes must be represented.")

    diagnostics = {
        "input_rows": int(len(raw)),
        "households": int(len(households)),
        "households_with_inconsistent_original_target": inconsistent,
        "households_missing_head_record": missing_head,
        "head_label_differs_from_binary_household_mode": head_mode_disagreement,
        "households_with_tied_binary_mode": tied_binary_mode,
        "label_policy": label_policy,
    }
    return households, diagnostics


def prepare_feature_frame(households: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    excluded = {
        "household_id",
        "target",
        "target_source",
        "source_rows",
        "target_inconsistent",
        "male",
        "area1",
    }
    features = households.drop(columns=[c for c in excluded if c in households.columns]).copy()

    for column in ("dependency", "edjefe", "edjefa"):
        if column in features.columns:
            features[column] = (
                features[column]
                .replace({"yes": 1, "no": 0})
                .pipe(pd.to_numeric, errors="coerce")
            )
    labels = households["target"].astype(int)
    return features, labels


def make_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    numeric = features.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [column for column in features.columns if column not in numeric]
    transformers = []
    if numeric:
        transformers.append(
            (
                "numeric",
                SimpleImputer(strategy="median", keep_empty_features=True),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0)


def objective_derivatives(
    margins: np.ndarray,
    labels: np.ndarray,
    alpha: float,
    gamma: float,
    hessian_floor: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if alpha <= 0 or gamma < 0:
        raise ValueError("alpha must be positive and gamma must be non-negative.")
    p = np.clip(scipy.special.expit(np.asarray(margins, dtype=float)), 1e-12, 1 - 1e-12)
    y = np.asarray(labels, dtype=int)
    log_p = np.log(p)
    log_1mp = np.log1p(-p)

    inner_pos = p - 1.0 + gamma * p * log_p
    grad_pos = alpha * (1.0 - p) ** gamma * inner_pos
    dg_dp_pos = alpha * (
        -gamma * (1.0 - p) ** (gamma - 1.0) * inner_pos
        + (1.0 - p) ** gamma * (1.0 + gamma * (log_p + 1.0))
    )
    hess_pos = dg_dp_pos * p * (1.0 - p)

    inner_neg = p - gamma * (1.0 - p) * log_1mp
    grad_neg = p**gamma * inner_neg
    dg_dp_neg = (
        gamma * p ** (gamma - 1.0) * inner_neg
        + p**gamma * (1.0 + gamma * (log_1mp + 1.0))
    )
    hess_neg = dg_dp_neg * p * (1.0 - p)

    grad = np.where(y == 1, grad_pos, grad_neg)
    hess = np.where(y == 1, hess_pos, hess_neg)
    if hessian_floor is not None:
        hess = np.maximum(hess, hessian_floor)
    return grad, hess


def objective_loss(
    margins: np.ndarray,
    labels: np.ndarray,
    alpha: float,
    gamma: float,
) -> np.ndarray:
    p = np.clip(scipy.special.expit(np.asarray(margins, dtype=float)), 1e-12, 1 - 1e-12)
    y = np.asarray(labels, dtype=int)
    return -(
        alpha * y * (1.0 - p) ** gamma * np.log(p)
        + (1.0 - y) * p**gamma * np.log1p(-p)
    )


def make_focal_objective(alpha: float, gamma: float) -> Callable:
    def objective(predictions: np.ndarray, dmatrix: xgb.DMatrix):
        labels = dmatrix.get_label().astype(int)
        return objective_derivatives(
            predictions, labels, alpha, gamma, hessian_floor=1e-6
        )

    return objective


def sigmoid(values: np.ndarray) -> np.ndarray:
    return scipy.special.expit(np.asarray(values, dtype=float))


def fit_platt(validation_margins: np.ndarray, y_validation: np.ndarray):
    scores = np.asarray(validation_margins, dtype=float)
    labels = np.asarray(y_validation, dtype=float)

    def objective(parameters: np.ndarray) -> float:
        intercept, log_slope = parameters
        logits = intercept + np.exp(log_slope) * scores
        return float(np.mean(np.logaddexp(0.0, logits) - labels * logits))

    fit = scipy.optimize.minimize(
        objective,
        x0=np.array([0.0, 0.0]),
        method="L-BFGS-B",
        bounds=[(None, None), (-12.0, 12.0)],
    )
    if not fit.success:
        raise RuntimeError(f"Platt calibration fit failed: {fit.message}")
    intercept, log_slope = fit.x
    slope = float(np.exp(log_slope))
    return lambda margins: sigmoid(intercept + slope * np.asarray(margins, dtype=float))


def expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    labels = np.asarray(y_true, dtype=int)
    probs = np.clip(np.asarray(probabilities, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, bins + 1)
    assignments = np.minimum(np.digitize(probs, edges[1:-1], right=False), bins - 1)
    error = 0.0
    for index in range(bins):
        mask = assignments == index
        if mask.any():
            error += mask.mean() * abs(labels[mask].mean() - probs[mask].mean())
    return float(error)


def choose_cost_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    fn_cost: float,
    fp_cost: float,
) -> float:
    probs = np.asarray(probabilities, dtype=float)
    labels = np.asarray(y_true, dtype=int)
    unique = np.unique(np.clip(probs, 0.0, 1.0))
    candidates = np.unique(
        np.concatenate(([0.0, 1.0], unique, (unique[:-1] + unique[1:]) / 2.0))
    )
    costs = []
    for threshold in candidates:
        predictions = probs >= threshold
        false_negatives = int(np.sum((labels == 1) & ~predictions))
        false_positives = int(np.sum((labels == 0) & predictions))
        costs.append(fn_cost * false_negatives + fp_cost * false_positives)
    minimum = min(costs)
    return float(max(threshold for threshold, cost in zip(candidates, costs) if cost == minimum))


def calibration_decision_split(
    labels: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(len(labels))
    calibration_indices, decision_indices = train_test_split(
        indices,
        test_size=0.5,
        random_state=seed + 10_000,
        stratify=np.asarray(labels, dtype=int),
    )
    return np.asarray(calibration_indices), np.asarray(decision_indices)


def score_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    fn_cost: float,
    fp_cost: float,
) -> dict[str, float]:
    labels = np.asarray(y_true, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    predictions = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probs)),
        "pr_auc": float(average_precision_score(labels, probs)),
        "brier": float(brier_score_loss(labels, probs)),
        "ece_10_equal_width": expected_calibration_error(labels, probs),
        "exclusion_error_fnr": float(fn / (fn + tp)) if fn + tp else math.nan,
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else math.nan,
        "policy_cost": float(fn_cost * fn + fp_cost * fp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def fit_xgb(
    x_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
    rounds: int,
    alpha: float,
    gamma: float,
) -> xgb.Booster:
    is_custom = gamma > 0
    weights = None if is_custom or alpha == 1 else np.where(y_train == 1, alpha, 1.0)
    dtrain = xgb.DMatrix(x_train, label=y_train, weight=weights)
    params = {
        "max_depth": 6,
        "eta": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "lambda": 1.0,
        "seed": seed,
        "nthread": 1,
        "tree_method": "hist",
        "disable_default_eval_metric": 1,
    }
    if is_custom:
        return xgb.train(
            params,
            dtrain,
            num_boost_round=rounds,
            obj=make_focal_objective(alpha, gamma),
        )
    params["objective"] = "binary:logistic"
    return xgb.train(params, dtrain, num_boost_round=rounds)


def predict_margin(model, x_values: np.ndarray, kind: str) -> np.ndarray:
    if kind == "xgb":
        return np.asarray(
            model.predict(xgb.DMatrix(x_values), output_margin=True), dtype=float
        )
    if kind == "lightgbm":
        x_values = pd.DataFrame(x_values, columns=model.feature_name_)
    probabilities = np.clip(model.predict_proba(x_values)[:, 1], 1e-12, 1 - 1e-12)
    return scipy.special.logit(probabilities)


def split_indices(labels: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    all_indices = np.arange(len(labels))
    train_validation, test = train_test_split(
        all_indices,
        test_size=0.2,
        random_state=seed,
        stratify=labels,
    )
    train, validation = train_test_split(
        train_validation,
        test_size=0.25,
        random_state=seed,
        stratify=labels[train_validation],
    )
    return np.asarray(train), np.asarray(validation), np.asarray(test)


def split_metrics_row(
    seed: int,
    model_id: str,
    display_name: str,
    alpha: float,
    gamma: float,
    calibration: str,
    threshold_rule: str,
    threshold: float,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    fn_cost: float,
    fp_cost: float,
) -> dict:
    return {
        "seed": seed,
        "model_id": model_id,
        "model": display_name,
        "alpha": alpha,
        "gamma": gamma,
        "calibration": calibration,
        "threshold_rule": threshold_rule,
        "threshold": threshold,
        **score_metrics(y_true, probabilities, threshold, fn_cost, fp_cost),
    }


def bootstrap_intervals(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    fn_cost: float,
    fp_cost: float,
    replicates: int,
    seed: int,
) -> list[dict]:
    labels = np.asarray(y_true, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    rng = np.random.default_rng(seed)
    class_indices = [np.flatnonzero(labels == label) for label in (0, 1)]
    metric_names = ("accuracy", "precision", "recall", "f1", "roc_auc", "brier", "ece_10_equal_width")
    values = {name: [] for name in metric_names}
    for _ in range(replicates):
        sample = np.concatenate(
            [rng.choice(indices, size=len(indices), replace=True) for indices in class_indices]
        )
        metrics = score_metrics(labels[sample], probs[sample], threshold, fn_cost, fp_cost)
        for name in metric_names:
            values[name].append(metrics[name])
    return [
        {
            "metric": name,
            "lower_2.5_pct": float(np.quantile(metric_values, 0.025)),
            "upper_97.5_pct": float(np.quantile(metric_values, 0.975)),
            "replicates": replicates,
            "resampling": "stratified household bootstrap conditional on seed-42 test split",
        }
        for name, metric_values in values.items()
    ]


def fairness_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
    protected: np.ndarray,
    attribute: str,
) -> dict:
    labels = np.asarray(y_true, dtype=int)
    predictions = np.asarray(y_pred, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    protected = np.asarray(protected)
    groups = []
    for group_value, group_name in ((0, "group_0"), (1, "group_1")):
        mask = protected == group_value
        if mask.sum() == 0 or len(np.unique(labels[mask])) < 2:
            raise ValueError(f"Cannot calculate {attribute} fairness for {group_name}: insufficient data.")
        tn, fp, fn, tp = confusion_matrix(labels[mask], predictions[mask], labels=[0, 1]).ravel()
        groups.append(
            {
                "attribute": attribute,
                "group": group_name,
                "n": int(mask.sum()),
                "recall_tpr": float(tp / (tp + fn)),
                "fpr": float(fp / (fp + tn)),
                "selection_rate": float(predictions[mask].mean()),
                "ece_10_equal_width": expected_calibration_error(labels[mask], probs[mask]),
            }
        )
    return {
        "groups": groups,
        "equal_opportunity_difference": abs(groups[0]["recall_tpr"] - groups[1]["recall_tpr"]),
        # Mean of the TPR and FPR gaps (average absolute odds difference).
        "average_odds_difference": 0.5
        * (abs(groups[0]["recall_tpr"] - groups[1]["recall_tpr"]) + abs(groups[0]["fpr"] - groups[1]["fpr"])),
        # Equalized-odds gap in the usual sense: the larger of the two gaps.
        "equalized_odds_difference": max(
            abs(groups[0]["recall_tpr"] - groups[1]["recall_tpr"]), abs(groups[0]["fpr"] - groups[1]["fpr"])
        ),
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.ones(len(p_values), dtype=float)
    running_max = 0.0
    count = len(p_values)
    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * p_values[index])
        running_max = max(running_max, candidate)
        adjusted[index] = running_max
    return adjusted.tolist()


def exact_mcnemar(
    y_true: np.ndarray,
    predictions_a: np.ndarray,
    predictions_b: np.ndarray,
) -> dict[str, int | float]:
    labels = np.asarray(y_true, dtype=int)
    pred_a = np.asarray(predictions_a, dtype=int)
    pred_b = np.asarray(predictions_b, dtype=int)
    if not (labels.shape == pred_a.shape == pred_b.shape):
        raise ValueError("Paired McNemar inputs must have equal shapes.")
    a_wrong_b_right = int(np.sum((pred_a != labels) & (pred_b == labels)))
    a_right_b_wrong = int(np.sum((pred_a == labels) & (pred_b != labels)))
    discordant = a_wrong_b_right + a_right_b_wrong
    p_value = (
        float(scipy.stats.binomtest(min(a_wrong_b_right, a_right_b_wrong), discordant, 0.5).pvalue)
        if discordant
        else 1.0
    )
    return {
        "a_incorrect_b_correct": a_wrong_b_right,
        "a_correct_b_incorrect": a_right_b_wrong,
        "discordant_pairs": discordant,
        "exact_two_sided_p": p_value,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_sensitivity(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    rounds: int,
    fn_cost: float,
    fp_cost: float,
    validation_ids: np.ndarray,
    test_ids: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    validation_predictions = []
    test_predictions = []
    for alpha in (1.0, 2.0, 4.0, 8.0):
        for gamma in (0.0, 1.0, 2.0):
            model = fit_xgb(x_train, y_train, seed, rounds, alpha, gamma)
            validation_margins = predict_margin(model, x_validation, "xgb")
            test_margins = predict_margin(model, x_test, "xgb")
            validation_probs = sigmoid(validation_margins)
            test_probs = sigmoid(test_margins)
            _, decision_indices = calibration_decision_split(y_validation, seed)
            threshold = choose_cost_threshold(
                y_validation[decision_indices],
                validation_probs[decision_indices],
                fn_cost,
                fp_cost,
            )
            metrics = score_metrics(y_test, test_probs, threshold, fn_cost, fp_cost)
            rows.append(
                {
                    "alpha": alpha,
                    "gamma": gamma,
                    "threshold_selected_on_validation": threshold,
                    **metrics,
                }
            )
            validation_predictions.append(
                pd.DataFrame(
                    {
                        "household_id": validation_ids[decision_indices],
                        "y_true": y_validation[decision_indices],
                        "alpha": alpha,
                        "gamma": gamma,
                        "probability": validation_probs[decision_indices],
                    }
                )
            )
            test_predictions.append(
                pd.DataFrame(
                    {
                        "household_id": test_ids,
                        "y_true": y_test,
                        "alpha": alpha,
                        "gamma": gamma,
                        "probability": test_probs,
                        "threshold_selected_on_validation": threshold,
                    }
                )
            )
    return (
        pd.DataFrame(rows),
        pd.concat(validation_predictions, ignore_index=True),
        pd.concat(test_predictions, ignore_index=True),
    )


def save_figures(
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    sensitivity: pd.DataFrame,
    output: Path,
    primary_seed: int,
    policy_metrics: pd.DataFrame | None = None,
) -> None:
    if policy_metrics is None:
        primary = metrics[
            (metrics["seed"] == primary_seed)
            & (metrics["threshold_rule"] == "validation_policy_cost")
            & (metrics["calibration"] == "raw")
        ].copy()
    else:
        primary = policy_metrics[
            (policy_metrics["seed"] == primary_seed)
            & (policy_metrics["calibration"] == "raw")
        ].copy()
        model_names = {model_id: spec[0] for model_id, spec in MODEL_SPECS.items()}
        model_names["lightgbm_bce"] = "LightGBM BCE"
        primary["model"] = primary["model_id"].map(model_names)
    if not primary.empty:
        fig, ax = plt.subplots(figsize=(7, 5.2))
        labels = {
            "XGBoost BCE": "XGBoost BCE",
            "XGBoost weighted BCE": "Weighted BCE",
            "XGBoost focal": "Focal",
            "XGBoost class-weighted focal (PWC formula)": "Weighted focal",
            "LightGBM BCE": "LightGBM BCE",
        }
        primary["plot_label"] = primary["model"].map(labels).fillna(primary["model"])
        positions = np.arange(len(primary))
        height = 0.36
        ax.barh(
            positions - height / 2,
            primary["recall"],
            height,
            label="Recall",
        )
        ax.barh(
            positions + height / 2,
            primary["exclusion_error_fnr"],
            height,
            label="FNR (exclusion error)",
        )
        ax.set_yticks(positions, primary["plot_label"])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("Rate")
        ax.set_title(f"Seed-{primary_seed} test outcomes")
        ax.xaxis.grid(True, linestyle=":", linewidth=0.7, alpha=0.7)
        ax.set_axisbelow(True)
        ax.legend(loc="lower right", fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(output / f"performance_seed{primary_seed}.png", dpi=300)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.2))
    model_labels = {
        "xgb_bce": "BCE",
        "xgb_weighted_bce": "Weighted BCE",
        "xgb_focal": "Focal",
        "xgb_weighted_focal": "Weighted focal",
        "lightgbm_bce": "LightGBM",
    }
    for column in [c for c in predictions if c.endswith("_raw")]:
        labels = predictions["y_true"].to_numpy()
        probs = predictions[column].to_numpy(dtype=float)
        positive_rate = []
        mean_predicted = []
        edges = np.linspace(0.0, 1.0, 11)
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (probs >= lo) & (probs < hi if hi < 1 else probs <= hi)
            if mask.any():
                positive_rate.append(labels[mask].mean())
                mean_predicted.append(probs[mask].mean())
        model_id = column.removesuffix("_raw")
        ax.plot(
            mean_predicted,
            positive_rate,
            marker="o",
            markersize=4,
            linewidth=1.4,
            label=model_labels.get(model_id, model_id),
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1)
    ax.set(
        xlabel="Mean predicted probability",
        ylabel="Observed positive fraction",
        title=f"Seed-{primary_seed} test reliability",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.5)
    ax.legend(fontsize=7, ncol=2, loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(output / f"reliability_seed{primary_seed}.png", dpi=300)
    plt.close(fig)

    if not sensitivity.empty:
        panels = (
            ("threshold_selected_on_validation", "Validation threshold", "{:.3f}"),
            ("recall", "Test recall", "{:.3f}"),
            ("exclusion_error_fnr", "Test FNR", "{:.3f}"),
            ("brier", "Test Brier score", "{:.3f}"),
            ("ece_10_equal_width", "Test ECE (10 bins)", "{:.3f}"),
            ("policy_cost", "Test policy cost", "{:.0f}"),
        )
        fig, axes = plt.subplots(2, 3, figsize=(10, 6), constrained_layout=True)
        for ax, (column, title, number_format) in zip(axes.flat, panels):
            pivot = sensitivity.pivot(index="alpha", columns="gamma", values=column)
            image = ax.imshow(pivot.values, aspect="auto", cmap="viridis")
            ax.set_xticks(range(len(pivot.columns)), [str(value) for value in pivot.columns])
            ax.set_yticks(range(len(pivot.index)), [str(value) for value in pivot.index])
            ax.set_xlabel(r"$\gamma$")
            ax.set_ylabel(r"$\alpha$")
            ax.set_title(title, fontsize=10)
            midpoint = float(np.nanmean(pivot.to_numpy()))
            for row_index in range(pivot.shape[0]):
                for column_index in range(pivot.shape[1]):
                    value = float(pivot.iloc[row_index, column_index])
                    color = "black" if abs(value - midpoint) < 0.35 * (float(np.nanmax(pivot.to_numpy())) - float(np.nanmin(pivot.to_numpy()))) else "white"
                    ax.text(
                        column_index,
                        row_index,
                        number_format.format(value),
                        ha="center",
                        va="center",
                        color=color,
                        fontsize=8,
                    )
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        fig.savefig(output / f"policy_sensitivity_seed{primary_seed}.png", dpi=200)
        plt.close(fig)


def run_disjoint_calibration_decision_audit(
    validation_frames: dict[int, pd.DataFrame],
    test_frames: dict[int, pd.DataFrame],
    seeds: tuple[int, ...],
    fn_cost: float,
    fp_cost: float,
    output: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    split_frames = []
    model_ids = tuple(MODEL_SPECS) + ("lightgbm_bce",)
    for seed in seeds:
        validation = validation_frames[seed].reset_index(drop=True)
        test = test_frames[seed].reset_index(drop=True)
        labels_validation = validation["y_true"].to_numpy(dtype=int)
        calibration_idx, decision_idx = calibration_decision_split(
            labels_validation, seed
        )
        split_frames.append(
            pd.DataFrame(
                {
                    "seed": seed,
                    "household_id": validation["household_id"],
                    "role": np.where(
                        np.isin(np.arange(len(validation)), calibration_idx),
                        "calibration",
                        "decision_validation",
                    ),
                }
            )
        )

        for model_id in model_ids:
            raw_column = f"{model_id}_raw"
            validation_probabilities = validation[raw_column].to_numpy(dtype=float)
            test_probabilities = test[raw_column].to_numpy(dtype=float)
            validation_margins = validation[f"{model_id}_margin"].to_numpy(dtype=float)
            test_margins = test[f"{model_id}_margin"].to_numpy(dtype=float)
            calibration_probabilities = validation_probabilities[calibration_idx]
            calibration_margins = validation_margins[calibration_idx]
            calibration_labels = labels_validation[calibration_idx]
            decision_labels = labels_validation[decision_idx]

            calibrated_predictions = {
                "raw": (
                    validation_probabilities[decision_idx],
                    test_probabilities,
                )
            }
            platt_predict = fit_platt(calibration_margins, calibration_labels)
            calibrated_predictions["platt"] = (
                platt_predict(validation_margins[decision_idx]),
                platt_predict(test_margins),
            )
            isotonic = IsotonicRegression(
                y_min=0.0, y_max=1.0, out_of_bounds="clip"
            )
            isotonic.fit(calibration_probabilities, calibration_labels)
            calibrated_predictions["isotonic"] = (
                isotonic.predict(validation_probabilities[decision_idx]),
                isotonic.predict(test_probabilities),
            )

            for calibration, (decision_probabilities, heldout_probabilities) in calibrated_predictions.items():
                threshold = choose_cost_threshold(
                    decision_labels,
                    decision_probabilities,
                    fn_cost,
                    fp_cost,
                )
                metrics = score_metrics(
                    test["y_true"].to_numpy(dtype=int),
                    heldout_probabilities,
                    threshold,
                    fn_cost,
                    fp_cost,
                )
                fixed_threshold_metrics = score_metrics(
                    test["y_true"].to_numpy(dtype=int),
                    heldout_probabilities,
                    0.5,
                    fn_cost,
                    fp_cost,
                )
                rows.append(
                    {
                        "seed": seed,
                        "model_id": model_id,
                        "calibration": calibration,
                        "calibration_households": len(calibration_idx),
                        "calibration_positives": int(calibration_labels.sum()),
                        "decision_validation_households": len(decision_idx),
                        "decision_validation_positives": int(decision_labels.sum()),
                        "test_households": len(test),
                        "threshold": threshold,
                        **{
                            f"fixed05_{name}": value
                            for name, value in fixed_threshold_metrics.items()
                        },
                        **metrics,
                    }
                )

    by_seed = pd.DataFrame(rows)
    summary = (
        by_seed.groupby(["model_id", "calibration"], as_index=False)
        .agg(
            runs=("seed", "nunique"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_sd=("accuracy", "std"),
            recall_mean=("recall", "mean"),
            recall_sd=("recall", "std"),
            exclusion_error_mean=("exclusion_error_fnr", "mean"),
            roc_auc_mean=("roc_auc", "mean"),
            policy_cost_mean=("policy_cost", "mean"),
            brier_mean=("brier", "mean"),
            ece_mean=("ece_10_equal_width", "mean"),
            threshold_mean=("threshold", "mean"),
            fixed05_recall_mean=("fixed05_recall", "mean"),
            fixed05_brier_mean=("fixed05_brier", "mean"),
            fixed05_ece_mean=("fixed05_ece_10_equal_width", "mean"),
        )
    )
    by_seed.to_csv(
        output / "metrics" / "calibration_decision_disjoint_by_seed.csv",
        index=False,
    )
    summary.to_csv(
        output / "metrics" / "calibration_decision_disjoint_summary.csv",
        index=False,
    )
    pd.concat(split_frames, ignore_index=True).to_csv(
        output / "splits" / "calibration_decision_validation_splits.csv",
        index=False,
    )
    return by_seed, summary


def save_disjoint_fairness_audit(
    policy_metrics: pd.DataFrame,
    test_predictions: pd.DataFrame,
    seed: int,
    output: Path,
) -> None:
    seed_metrics = policy_metrics.loc[
        policy_metrics["seed"].eq(seed)
        & policy_metrics["calibration"].eq("raw")
    ]
    labels = test_predictions["y_true"].to_numpy(dtype=int)
    rows = []
    for metric in seed_metrics.itertuples(index=False):
        prediction = (
            test_predictions[f"{metric.model_id}_raw"].to_numpy(dtype=float)
            >= float(metric.threshold)
        ).astype(int)
        probabilities = test_predictions[f"{metric.model_id}_raw"].to_numpy(dtype=float)
        for attribute in ("male", "area1"):
            protected = test_predictions[attribute].to_numpy(dtype=float)
            valid = np.isfinite(protected) & np.isin(protected, [0, 1])
            result = fairness_metrics(
                labels[valid],
                prediction[valid],
                probabilities[valid],
                protected[valid],
                attribute,
            )
            for group in result.pop("groups"):
                rows.append(
                    {
                        "seed": seed,
                        "model_id": metric.model_id,
                        "threshold": float(metric.threshold),
                        **group,
                    }
                )
            rows.append(
                {
                    "seed": seed,
                    "model_id": metric.model_id,
                    "threshold": float(metric.threshold),
                    "attribute": attribute,
                    "group": "difference",
                    **result,
                }
            )
    pd.DataFrame(rows).to_csv(
        output / "metrics" / f"fairness_disjoint_seed{seed}.csv",
        index=False,
    )


def run(config: RunConfig) -> None:
    data_path = Path(config.data).resolve()
    output = Path(config.output).resolve()
    for directory in ("predictions", "metrics", "figures", "splits", "explainability", "models"):
        (output / directory).mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(data_path)
    households, diagnostics = build_household_table(raw, config.label_policy)
    features, labels = prepare_feature_frame(households)
    target = labels.to_numpy()
    ids = households["household_id"].to_numpy()
    preprocess = make_preprocessor(features)

    primary_sensitivity = pd.DataFrame()
    metric_rows: list[dict] = []
    fairness_rows: list[dict] = []
    bootstrap_rows: list[dict] = []
    test_prediction_frames: dict[int, pd.DataFrame] = {}
    validation_prediction_frames: dict[int, pd.DataFrame] = {}
    shap_inputs: tuple[xgb.Booster, np.ndarray, list[str], np.ndarray] | None = None
    primary_test_indices = None

    for seed in config.seeds:
        train_idx, validation_idx, test_idx = split_indices(target, seed)
        split_sets = [set(ids[index]) for index in (train_idx, validation_idx, test_idx)]
        if any(split_sets[i].intersection(split_sets[j]) for i in range(3) for j in range(i + 1, 3)):
            raise AssertionError("Household leakage detected across data splits.")

        preprocessor = make_preprocessor(features)
        x_train = preprocessor.fit_transform(features.iloc[train_idx])
        x_validation = preprocessor.transform(features.iloc[validation_idx])
        x_test = preprocessor.transform(features.iloc[test_idx])
        y_train, y_validation, y_test = target[train_idx], target[validation_idx], target[test_idx]

        pd.DataFrame(
            {
                "household_id": ids,
                "split": np.where(
                    np.isin(np.arange(len(ids)), train_idx),
                    "train",
                    np.where(np.isin(np.arange(len(ids)), validation_idx), "validation", "test"),
                ),
            }
        ).to_csv(output / "splits" / f"household_split_seed{seed}.csv", index=False)

        validation_frame = pd.DataFrame(
            {
                "household_id": ids[validation_idx],
                "y_true": y_validation,
                "male": households.iloc[validation_idx]["male"].to_numpy()
                if "male" in households.columns
                else np.nan,
                "area1": households.iloc[validation_idx]["area1"].to_numpy()
                if "area1" in households.columns
                else np.nan,
            }
        )
        test_frame = pd.DataFrame(
            {
                "household_id": ids[test_idx],
                "y_true": y_test,
                "male": households.iloc[test_idx]["male"].to_numpy()
                if "male" in households.columns
                else np.nan,
                "area1": households.iloc[test_idx]["area1"].to_numpy()
                if "area1" in households.columns
                else np.nan,
            }
        )

        fitted: dict[str, tuple[object, str, float, float, str]] = {}
        for model_id, (display_name, alpha, gamma, kind) in MODEL_SPECS.items():
            model = fit_xgb(x_train, y_train, seed, config.rounds, alpha, gamma)
            fitted[model_id] = (model, "xgb", alpha, gamma, display_name)

        lightgbm = LGBMClassifier(
            objective="binary",
            n_estimators=config.rounds,
            learning_rate=0.05,
            max_depth=6,
            num_leaves=31,
            class_weight=None,
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
        )
        feature_names = [f"feature_{index}" for index in range(x_train.shape[1])]
        lightgbm.fit(pd.DataFrame(x_train, columns=feature_names), y_train)
        fitted["lightgbm_bce"] = (lightgbm, "lightgbm", 1.0, 0.0, "LightGBM BCE")

        for model_id, (model, kind, alpha, gamma, display_name) in fitted.items():
            margins_validation = predict_margin(model, x_validation, kind)
            margins_test = predict_margin(model, x_test, kind)
            raw_validation = sigmoid(margins_validation)
            raw_test = sigmoid(margins_test)
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(raw_validation, y_validation)
            platt_predict = fit_platt(margins_validation, y_validation)
            calibrated_validation = {
                "raw": raw_validation,
                "platt": platt_predict(margins_validation),
                "isotonic": iso.predict(raw_validation),
            }
            calibrated_test = {
                "raw": raw_test,
                "platt": platt_predict(margins_test),
                "isotonic": iso.predict(raw_test),
            }
            test_frame[f"{model_id}_margin"] = margins_test
            validation_frame[f"{model_id}_margin"] = margins_validation

            for calibration in CALIBRATIONS:
                val_probs = calibrated_validation[calibration]
                test_probs = calibrated_test[calibration]
                thresholds = {
                    "fixed_0.5": 0.5,
                    "validation_policy_cost": choose_cost_threshold(
                        y_validation, val_probs, config.fn_cost, config.fp_cost
                    ),
                }
                for threshold_rule, threshold in thresholds.items():
                    metric_rows.append(
                        split_metrics_row(
                            seed,
                            model_id,
                            display_name,
                            alpha,
                            gamma,
                            calibration,
                            threshold_rule,
                            threshold,
                            y_test,
                            test_probs,
                            config.fn_cost,
                            config.fp_cost,
                        )
                    )

                test_frame[f"{model_id}_{calibration}"] = test_probs
                validation_frame[f"{model_id}_{calibration}"] = val_probs
                if seed == config.seeds[0]:
                    cost_threshold = thresholds["validation_policy_cost"]
                    y_pred = (test_probs >= cost_threshold).astype(int)
                    for attribute in ("male", "area1"):
                        if attribute not in households.columns:
                            continue
                        protected = households.iloc[test_idx][attribute].to_numpy()
                        valid = np.isin(protected, [0, 1]) & np.isfinite(protected.astype(float))
                        if valid.sum() == 0:
                            continue
                        result = fairness_metrics(
                            y_test[valid],
                            y_pred[valid],
                            test_probs[valid],
                            protected[valid],
                            attribute,
                        )
                        for group in result.pop("groups"):
                            fairness_rows.append(
                                {
                                    "seed": seed,
                                    "model_id": model_id,
                                    "calibration": calibration,
                                    "threshold": cost_threshold,
                                    **group,
                                }
                            )
                        fairness_rows.append(
                            {
                                "seed": seed,
                                "model_id": model_id,
                                "calibration": calibration,
                                "threshold": cost_threshold,
                                "attribute": attribute,
                                "group": "difference",
                                **result,
                            }
                        )

            if seed == config.seeds[0]:
                if model_id == "xgb_weighted_focal" and config.run_shap:
                    shap_inputs = (
                        model,
                        x_test,
                        list(preprocessor.get_feature_names_out()),
                        ids[test_idx],
                    )
                if kind == "xgb":
                    model.save_model(output / "models" / f"{model_id}_seed{seed}.json")
                else:
                    model.booster_.save_model(
                        str(output / "models" / f"{model_id}_seed{seed}.txt")
                    )

        test_prediction_frames[seed] = test_frame
        validation_prediction_frames[seed] = validation_frame
        test_frame.to_csv(
            output / "predictions" / f"test_predictions_seed{seed}.csv",
            index=False,
        )
        validation_frame.to_csv(
            output / "predictions" / f"validation_predictions_seed{seed}.csv",
            index=False,
        )

        if seed == config.seeds[0]:
            primary_test_indices = test_idx
            import joblib

            joblib.dump(preprocessor, output / "models" / f"preprocessor_seed{seed}.joblib")
            if config.run_sensitivity:
                (
                    primary_sensitivity,
                    sensitivity_validation_predictions,
                    sensitivity_test_predictions,
                ) = run_sensitivity(
                    x_train,
                    y_train,
                    x_validation,
                    y_validation,
                    x_test,
                    y_test,
                    seed,
                    config.rounds,
                    config.fn_cost,
                    config.fp_cost,
                    ids[validation_idx],
                    ids[test_idx],
                )
                primary_sensitivity.to_csv(
                    output / "metrics" / f"policy_sensitivity_seed{seed}.csv",
                    index=False,
                )
                sensitivity_validation_predictions.to_csv(
                    output / "predictions" / f"sensitivity_validation_predictions_seed{seed}.csv",
                    index=False,
                )
                sensitivity_test_predictions.to_csv(
                    output / "predictions" / f"sensitivity_test_predictions_seed{seed}.csv",
                    index=False,
                )

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(
        output / "metrics" / "full_validation_protocol_by_seed.csv",
        index=False,
    )
    summary = (
        metrics.groupby(
            ["model_id", "model", "calibration", "threshold_rule"], as_index=False
        )
        .agg(
            runs=("seed", "nunique"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_sd=("accuracy", "std"),
            recall_mean=("recall", "mean"),
            recall_sd=("recall", "std"),
            exclusion_error_mean=("exclusion_error_fnr", "mean"),
            exclusion_error_sd=("exclusion_error_fnr", "std"),
            roc_auc_mean=("roc_auc", "mean"),
            brier_mean=("brier", "mean"),
            ece_mean=("ece_10_equal_width", "mean"),
            policy_cost_mean=("policy_cost", "mean"),
        )
    )
    summary.to_csv(
        output / "metrics" / "full_validation_protocol_summary.csv",
        index=False,
    )
    disjoint_calibration_metrics, _ = run_disjoint_calibration_decision_audit(
        validation_prediction_frames,
        test_prediction_frames,
        config.seeds,
        config.fn_cost,
        config.fp_cost,
        output,
    )
    save_disjoint_fairness_audit(
        disjoint_calibration_metrics,
        test_prediction_frames[config.seeds[0]],
        config.seeds[0],
        output,
    )

    if primary_test_indices is None:
        raise AssertionError("No primary seed results were generated.")
    primary_seed = config.seeds[0]
    test_predictions = test_prediction_frames[primary_seed]
    validation_predictions = validation_prediction_frames[primary_seed]

    primary = metrics[
        (metrics["seed"] == primary_seed)
        & (metrics["threshold_rule"] == "validation_policy_cost")
        & (metrics["calibration"] == "raw")
    ]
    for _, row in primary.iterrows():
        probability_column = f"{row.model_id}_raw"
        threshold = float(row.threshold)
        bootstrap_rows.extend(
            [
                {"seed": primary_seed, "model_id": row.model_id, **ci}
                for ci in bootstrap_intervals(
                    test_predictions["y_true"].to_numpy(),
                    test_predictions[probability_column].to_numpy(),
                    threshold,
                    config.fn_cost,
                    config.fp_cost,
                    config.bootstrap_replicates,
                    primary_seed,
                )
            ]
        )
    pd.DataFrame(bootstrap_rows).to_csv(
        output / "metrics" / f"bootstrap_ci_full_validation_seed{primary_seed}.csv",
        index=False,
    )
    pd.DataFrame(fairness_rows).to_csv(
        output / "metrics" / f"fairness_full_validation_seed{primary_seed}.csv",
        index=False,
    )

    test_labels = test_predictions["y_true"].to_numpy(dtype=int)
    comparison_models = [
        "xgb_weighted_bce",
        "xgb_focal",
        "xgb_weighted_focal",
        "lightgbm_bce",
    ]

    def paired_test_rows(threshold_rows: pd.DataFrame) -> pd.DataFrame:
        bce_threshold = float(
            threshold_rows.loc[threshold_rows["model_id"].eq("xgb_bce")].iloc[0]["threshold"]
        )
        bce_prediction = (
            test_predictions["xgb_bce_raw"].to_numpy() >= bce_threshold
        ).astype(int)
        paired_rows = []
        for model_id in comparison_models:
            candidate = threshold_rows.loc[
                threshold_rows["model_id"].eq(model_id)
            ].iloc[0]
            candidate_threshold = float(candidate["threshold"])
            candidate_prediction = (
                test_predictions[f"{model_id}_raw"].to_numpy()
                >= candidate_threshold
            ).astype(int)
            paired_rows.append(
                {
                    "comparison": f"xgb_bce vs {model_id}",
                    "paired_test_units": int(len(test_labels)),
                    "bce_threshold": bce_threshold,
                    "candidate_threshold": candidate_threshold,
                    **exact_mcnemar(test_labels, bce_prediction, candidate_prediction),
                }
            )
        adjusted = holm_adjust(
            [row["exact_two_sided_p"] for row in paired_rows]
        )
        for row, p_adjusted in zip(paired_rows, adjusted):
            row["holm_adjusted_p"] = p_adjusted
            row["interpretation_scope"] = (
                "exact paired correctness test on one fixed held-out household split; conditional on this split"
            )
        return pd.DataFrame(paired_rows)

    old_threshold_tests = paired_test_rows(primary)
    old_threshold_tests.to_csv(
        output / "metrics" / f"paired_exact_tests_full_validation_seed{primary_seed}.csv",
        index=False,
    )
    disjoint_primary = disjoint_calibration_metrics.loc[
        disjoint_calibration_metrics["seed"].eq(primary_seed)
        & disjoint_calibration_metrics["calibration"].eq("raw")
    ]
    paired_test_rows(disjoint_primary).to_csv(
        output / "metrics" / f"paired_exact_tests_seed{primary_seed}.csv",
        index=False,
    )

    if config.run_sensitivity and not primary_sensitivity.empty:
        primary_sensitivity.to_csv(
            output / "metrics" / f"policy_sensitivity_seed{primary_seed}.csv",
            index=False,
        )

    if config.run_shap:
        if shap_inputs is None:
            raise RuntimeError("Could not retain the primary-seed class-weighted focal model for SHAP.")
        import shap

        model, x_values, feature_names, test_household_ids = shap_inputs
        explanation = shap.TreeExplainer(model)(x_values)
        shap_values = np.asarray(explanation.values)
        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, -1]
        if shap_values.shape != (len(test_household_ids), len(feature_names)):
            raise ValueError(f"Unexpected SHAP array shape: {shap_values.shape}")
        global_importance = pd.DataFrame(
            {
                "feature": feature_names,
                "mean_absolute_shap": np.abs(shap_values).mean(axis=0),
            }
        ).sort_values("mean_absolute_shap", ascending=False)
        global_importance.to_csv(
            output / "explainability" / f"shap_global_seed{primary_seed}.csv",
            index=False,
        )
        pd.DataFrame(
            shap_values,
            columns=feature_names,
        ).assign(household_id=test_household_ids).to_csv(
            output / "explainability" / f"shap_test_values_seed{primary_seed}.csv",
            index=False,
        )
        shap.summary_plot(
            shap_values,
            x_values,
            feature_names=feature_names,
            max_display=20,
            show=False,
        )
        plt.tight_layout()
        plt.savefig(
            output / "figures" / f"shap_summary_seed{primary_seed}.png",
            dpi=200,
            bbox_inches="tight",
        )
        plt.close()

    diagnostics.update(
        {
            "target_definition": (
                "binary Target<=2 from household head (mode fallback without a head)"
                if config.label_policy == "head"
                else "binary majority Target<=2 within household (head label breaks binary ties)"
            ),
            "household_level_class_prevalence": float(target.mean()),
            "protected_predictors_excluded": ["male", "area1"],
            "split_unit": "one row per idhogar household",
            "seed_splits": len(config.seeds),
            "split_proportions": {"train": 0.60, "validation": 0.20, "test": 0.20},
        }
    )
    pd.DataFrame([diagnostics]).to_csv(output / "metrics" / "dataset_diagnostics.csv", index=False)

    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "xgboost": xgb.__version__,
    }
    try:
        import lightgbm

        versions["lightgbm"] = lightgbm.__version__
    except ImportError:
        versions["lightgbm"] = "unavailable"
    if config.run_shap:
        versions["shap"] = importlib.metadata.version("shap")
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "config": asdict(config),
        "versions": versions,
        "dataset_sha256": sha256_file(data_path),
        "weighted_focal_equals_proposed_pwc": True,
        "note": "The specified PWC equation is exactly class-weighted focal loss; these are not distinct mathematical objectives.",
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    save_figures(
        metrics,
        test_predictions,
        primary_sensitivity,
        output / "figures",
        primary_seed,
        disjoint_calibration_metrics,
    )
    print(f"Completed household-disjoint evaluation. Results: {output}")
    print(f"Households: {len(households)}; split seeds: {config.seeds}; class prevalence: {target.mean():.4f}")
    print("The weighted-focal and proposed-PWC formulas are identical; no separate PWC result is asserted.")


def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/train.csv")
    parser.add_argument("--output", default="reproduced_results")
    parser.add_argument("--seeds", default="42,101,202,303,505")
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--fn-cost", type=float, default=4.0)
    parser.add_argument("--fp-cost", type=float, default=1.0)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--skip-sensitivity", action="store_true")
    parser.add_argument("--with-shap", action="store_true")
    parser.add_argument("--label-policy", choices=("head", "majority"), default="head")
    args = parser.parse_args()
    seeds = tuple(int(value.strip()) for value in args.seeds.split(",") if value.strip())
    if not seeds or args.rounds < 1 or args.bootstrap_replicates < 1:
        parser.error("Provide at least one seed, positive rounds, and positive bootstrap replicates.")
    return RunConfig(
        data=args.data,
        output=args.output,
        seeds=seeds,
        rounds=args.rounds,
        fn_cost=args.fn_cost,
        fp_cost=args.fp_cost,
        bootstrap_replicates=args.bootstrap_replicates,
        run_sensitivity=not args.skip_sensitivity,
        run_shap=args.with_shap,
        label_policy=args.label_policy,
    )


if __name__ == "__main__":
    run(parse_args())

"""Verify that saved metrics, thresholds, and sensitivity results match predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from reproduce_benchmark import (
    build_household_table,
    calibration_decision_split,
    choose_cost_threshold,
    exact_mcnemar,
    fit_platt,
    fairness_metrics,
    holm_adjust,
    score_metrics,
)
from sklearn.isotonic import IsotonicRegression


METRIC_COLUMNS = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "brier",
    "ece_10_equal_width",
    "exclusion_error_fnr",
    "false_positive_rate",
    "policy_cost",
)


def validate(output: Path, data_path: Path) -> dict:
    metadata = json.loads((output / "run_metadata.json").read_text(encoding="utf-8"))
    fn_cost = float(metadata["config"]["fn_cost"])
    fp_cost = float(metadata["config"]["fp_cost"])
    seeds = [int(value) for value in metadata["config"]["seeds"]]
    metrics = pd.read_csv(
        output / "metrics" / "full_validation_protocol_by_seed.csv"
    )
    summary = pd.read_csv(
        output / "metrics" / "full_validation_protocol_summary.csv"
    )
    household_table, _ = build_household_table(
        pd.read_csv(data_path),
        metadata["config"].get("label_policy", "head"),
    )
    expected_ids = set(household_table["household_id"])
    comparisons = 0

    for seed in seeds:
        split = pd.read_csv(output / "splits" / f"household_split_seed{seed}.csv")
        if split["household_id"].duplicated().any() or set(split["household_id"]) != expected_ids:
            raise AssertionError(f"Seed {seed}: split file does not partition all unique households.")
        if split.groupby("household_id")["split"].nunique().max() != 1:
            raise AssertionError(f"Seed {seed}: a household appears in multiple splits.")

        validation = pd.read_csv(
            output / "predictions" / f"validation_predictions_seed{seed}.csv"
        )
        test = pd.read_csv(output / "predictions" / f"test_predictions_seed{seed}.csv")
        if set(validation["household_id"]) & set(test["household_id"]):
            raise AssertionError(f"Seed {seed}: validation and test households overlap.")
        saved_labels = household_table.set_index("household_id")["target"]
        for frame in (validation, test):
            observed = frame.set_index("household_id")["y_true"]
            if not np.array_equal(
                observed.sort_index().to_numpy(),
                saved_labels.loc[observed.sort_index().index].to_numpy(),
            ):
                raise AssertionError(f"Seed {seed}: saved labels do not match household labels.")

        seed_rows = metrics.loc[metrics["seed"].eq(seed)]
        for row in seed_rows.itertuples(index=False):
            column = f"{row.model_id}_{row.calibration}"
            if column not in test or column not in validation:
                raise AssertionError(f"Missing saved probabilities for {column}, seed {seed}.")
            validation_probabilities = validation[column].to_numpy(dtype=float)
            if row.threshold_rule == "fixed_0.5":
                expected_threshold = 0.5
            elif row.threshold_rule == "validation_policy_cost":
                expected_threshold = choose_cost_threshold(
                    validation["y_true"].to_numpy(dtype=int),
                    validation_probabilities,
                    fn_cost,
                    fp_cost,
                )
            else:
                raise AssertionError(f"Unknown threshold rule: {row.threshold_rule}")
            if not np.isclose(row.threshold, expected_threshold, atol=1e-12):
                raise AssertionError(f"Threshold mismatch for {column}, seed {seed}.")
            calculated = score_metrics(
                test["y_true"].to_numpy(dtype=int),
                test[column].to_numpy(dtype=float),
                float(row.threshold),
                fn_cost,
                fp_cost,
            )
            for name in METRIC_COLUMNS:
                if not np.isclose(getattr(row, name), calculated[name], atol=1e-12, equal_nan=True):
                    raise AssertionError(f"Metric mismatch for {name}, {column}, seed {seed}.")
            comparisons += 1

    summary_columns = {
        "accuracy_mean": ("accuracy", "mean"),
        "accuracy_sd": ("accuracy", "std"),
        "recall_mean": ("recall", "mean"),
        "recall_sd": ("recall", "std"),
        "exclusion_error_mean": ("exclusion_error_fnr", "mean"),
        "exclusion_error_sd": ("exclusion_error_fnr", "std"),
        "roc_auc_mean": ("roc_auc", "mean"),
        "brier_mean": ("brier", "mean"),
        "ece_mean": ("ece_10_equal_width", "mean"),
        "policy_cost_mean": ("policy_cost", "mean"),
    }
    group_columns = ["model_id", "model", "calibration", "threshold_rule"]
    calculated_summary = metrics.groupby(group_columns).agg(
        **{
            summary_name: (metric_name, aggregation)
            for summary_name, (metric_name, aggregation) in summary_columns.items()
        }
    ).reset_index()
    joined_summary = summary.merge(
        calculated_summary,
        on=group_columns,
        suffixes=("_saved", "_recomputed"),
        validate="one_to_one",
    )
    for column in summary_columns:
        if not np.allclose(
            joined_summary[f"{column}_saved"],
            joined_summary[f"{column}_recomputed"],
            atol=1e-12,
            equal_nan=True,
        ):
            raise AssertionError(f"Summary aggregation mismatch for {column}.")
    if not np.allclose(
        metrics["recall"] + metrics["exclusion_error_fnr"],
        1.0,
        atol=1e-12,
    ):
        raise AssertionError("Per-split recall and FNR are not complementary.")

    calibration_split_path = (
        output / "splits" / "calibration_decision_validation_splits.csv"
    )
    calibration_rows_path = (
        output / "metrics" / "calibration_decision_disjoint_by_seed.csv"
    )
    calibration_summary_path = (
        output / "metrics" / "calibration_decision_disjoint_summary.csv"
    )
    if not (
        calibration_split_path.exists()
        and calibration_rows_path.exists()
        and calibration_summary_path.exists()
    ):
        raise AssertionError("Separate calibration/decision-validation artifacts are missing.")
    calibration_splits = pd.read_csv(calibration_split_path)
    calibration_rows = pd.read_csv(calibration_rows_path)
    calibration_summary = pd.read_csv(calibration_summary_path)
    calibration_verified = 0
    for seed in seeds:
        validation = pd.read_csv(
            output / "predictions" / f"validation_predictions_seed{seed}.csv"
        )
        test = pd.read_csv(
            output / "predictions" / f"test_predictions_seed{seed}.csv"
        )
        role_frame = calibration_splits.loc[calibration_splits["seed"].eq(seed)]
        if role_frame["household_id"].duplicated().any():
            raise AssertionError(f"Seed {seed}: calibration roles repeat a household.")
        if set(role_frame["household_id"]) != set(validation["household_id"]):
            raise AssertionError(f"Seed {seed}: calibration roles do not cover validation households.")
        roles = role_frame.set_index("household_id")["role"]
        role_by_validation = validation["household_id"].map(roles)
        if role_by_validation.isna().any() or set(role_by_validation) != {
            "calibration",
            "decision_validation",
        }:
            raise AssertionError(f"Seed {seed}: calibration and decision roles are invalid.")
        cal_mask = role_by_validation.eq("calibration").to_numpy()
        decision_mask = role_by_validation.eq("decision_validation").to_numpy()
        if cal_mask.sum() + decision_mask.sum() != len(validation):
            raise AssertionError(f"Seed {seed}: validation role split does not partition rows.")
        expected_calibration_idx, expected_decision_idx = calibration_decision_split(
            validation["y_true"].to_numpy(dtype=int), seed
        )
        expected_calibration_mask = np.zeros(len(validation), dtype=bool)
        expected_calibration_mask[expected_calibration_idx] = True
        expected_decision_mask = np.zeros(len(validation), dtype=bool)
        expected_decision_mask[expected_decision_idx] = True
        if not (
            np.array_equal(cal_mask, expected_calibration_mask)
            and np.array_equal(decision_mask, expected_decision_mask)
        ):
            raise AssertionError(f"Seed {seed}: separate validation split does not match the recorded seed protocol.")
        cal_labels = validation.loc[cal_mask, "y_true"].to_numpy(dtype=int)
        decision_labels = validation.loc[decision_mask, "y_true"].to_numpy(dtype=int)

        rows = calibration_rows.loc[calibration_rows["seed"].eq(seed)]
        for row in rows.itertuples(index=False):
            model_id = row.model_id
            raw_column = f"{model_id}_raw"
            val_probs = validation[raw_column].to_numpy(dtype=float)
            test_probs = test[raw_column].to_numpy(dtype=float)
            val_margins = validation[f"{model_id}_margin"].to_numpy(dtype=float)
            test_margins = test[f"{model_id}_margin"].to_numpy(dtype=float)
            cal_probs = val_probs[cal_mask]
            decision_probs = val_probs[decision_mask]
            if row.calibration == "platt":
                predict = fit_platt(val_margins[cal_mask], cal_labels)
                decision_probs = predict(val_margins[decision_mask])
                test_probs = predict(test_margins)
            elif row.calibration == "isotonic":
                calibrator = IsotonicRegression(
                    y_min=0.0, y_max=1.0, out_of_bounds="clip"
                )
                calibrator.fit(cal_probs, cal_labels)
                decision_probs = calibrator.predict(decision_probs)
                test_probs = calibrator.predict(test_probs)
            elif row.calibration != "raw":
                raise AssertionError(f"Unknown calibration: {row.calibration}.")
            threshold = choose_cost_threshold(
                decision_labels, decision_probs, fn_cost, fp_cost
            )
            if not np.isclose(row.threshold, threshold, atol=1e-12):
                raise AssertionError(
                    f"Disjoint-validation threshold mismatch for {model_id}, {row.calibration}, seed {seed}."
                )
            calculated = score_metrics(
                test["y_true"].to_numpy(dtype=int),
                test_probs,
                threshold,
                fn_cost,
                fp_cost,
            )
            for name in METRIC_COLUMNS:
                if not np.isclose(
                    getattr(row, name),
                    calculated[name],
                    atol=1e-12,
                    equal_nan=True,
                ):
                    raise AssertionError(
                        f"Disjoint-validation metric mismatch for {name}, {model_id}, {row.calibration}, seed {seed}."
                    )
            calibration_verified += 1
            fixed_calculated = score_metrics(
                test["y_true"].to_numpy(dtype=int),
                test_probs,
                0.5,
                fn_cost,
                fp_cost,
            )
            for name, value in fixed_calculated.items():
                if not np.isclose(
                        getattr(row, f"fixed05_{name}"),
                        value,
                        atol=1e-12,
                        equal_nan=True,
                ):
                        raise AssertionError(
                            f"Fixed-threshold audit mismatch for {name}, {model_id}, {row.calibration}, seed {seed}."
                        )
    summary_keys = ["model_id", "calibration"]
    summary_metrics = {
        "accuracy_mean": ("accuracy", "mean"),
        "accuracy_sd": ("accuracy", "std"),
        "recall_mean": ("recall", "mean"),
        "recall_sd": ("recall", "std"),
        "exclusion_error_mean": ("exclusion_error_fnr", "mean"),
        "roc_auc_mean": ("roc_auc", "mean"),
        "policy_cost_mean": ("policy_cost", "mean"),
        "brier_mean": ("brier", "mean"),
        "ece_mean": ("ece_10_equal_width", "mean"),
        "threshold_mean": ("threshold", "mean"),
        "fixed05_recall_mean": ("fixed05_recall", "mean"),
        "fixed05_brier_mean": ("fixed05_brier", "mean"),
        "fixed05_ece_mean": ("fixed05_ece_10_equal_width", "mean"),
    }
    calculated_calibration_summary = calibration_rows.groupby(summary_keys).agg(
        **{
            summary_name: (metric_name, aggregation)
            for summary_name, (metric_name, aggregation) in summary_metrics.items()
        }
    ).reset_index()
    merged_calibration_summary = calibration_summary.merge(
        calculated_calibration_summary,
        on=summary_keys,
        suffixes=("_saved", "_recomputed"),
        validate="one_to_one",
    )
    for column in summary_metrics:
        if not np.allclose(
            merged_calibration_summary[f"{column}_saved"],
            merged_calibration_summary[f"{column}_recomputed"],
            atol=1e-12,
            equal_nan=True,
        ):
            raise AssertionError(
                f"Separate calibration summary aggregation mismatch for {column}."
            )

    primary_seed = seeds[0]
    sensitivity_path = output / "metrics" / f"policy_sensitivity_seed{primary_seed}.csv"
    if sensitivity_path.exists():
        seed = primary_seed
        val = pd.read_csv(output / "predictions" / f"sensitivity_validation_predictions_seed{seed}.csv")
        test = pd.read_csv(output / "predictions" / f"sensitivity_test_predictions_seed{seed}.csv")
        grid = pd.read_csv(sensitivity_path)
        for row in grid.itertuples(index=False):
            val_group = val.loc[val["alpha"].eq(row.alpha) & val["gamma"].eq(row.gamma)]
            test_group = test.loc[test["alpha"].eq(row.alpha) & test["gamma"].eq(row.gamma)]
            threshold = choose_cost_threshold(
                val_group["y_true"].to_numpy(dtype=int),
                val_group["probability"].to_numpy(dtype=float),
                fn_cost,
                fp_cost,
            )
            if not np.isclose(threshold, row.threshold_selected_on_validation, atol=1e-12):
                raise AssertionError(f"Sensitivity threshold mismatch at alpha={row.alpha}, gamma={row.gamma}.")
            calculated = score_metrics(
                test_group["y_true"].to_numpy(dtype=int),
                test_group["probability"].to_numpy(dtype=float),
                threshold,
                fn_cost,
                fp_cost,
            )
            for name in METRIC_COLUMNS:
                if not np.isclose(getattr(row, name), calculated[name], atol=1e-12, equal_nan=True):
                    raise AssertionError(f"Sensitivity metric mismatch for {name}, alpha={row.alpha}, gamma={row.gamma}.")

    paired_path = output / "metrics" / f"paired_exact_tests_seed{seeds[0]}.csv"
    legacy_paired_path = (
        output
        / "metrics"
        / f"paired_exact_tests_full_validation_seed{seeds[0]}.csv"
    )
    test = pd.read_csv(output / "predictions" / f"test_predictions_seed{seeds[0]}.csv")
    labels = test["y_true"].to_numpy(dtype=int)
    paired_sources = (
        (paired_path, calibration_rows, "raw"),
        (
            legacy_paired_path,
            metrics.loc[
                metrics["seed"].eq(seeds[0])
                & metrics["calibration"].eq("raw")
                & metrics["threshold_rule"].eq("validation_policy_cost")
            ],
            None,
        ),
    )
    paired_files_verified = 0
    for path, threshold_source, calibration_filter in paired_sources:
        if not path.exists():
            raise AssertionError(f"Paired test artifact is missing: {path.name}.")
        paired = pd.read_csv(path)
        if calibration_filter is not None:
            threshold_source = threshold_source.loc[
                threshold_source["seed"].eq(seeds[0])
                & threshold_source["calibration"].eq(calibration_filter)
            ]
        elif "seed" in threshold_source:
            threshold_source = threshold_source.loc[
                threshold_source["seed"].eq(seeds[0])
            ]
        threshold_source = threshold_source.set_index("model_id")
        baseline = (
            test["xgb_bce_raw"].to_numpy(dtype=float)
            >= float(threshold_source.loc["xgb_bce", "threshold"])
        ).astype(int)
        expected_p_values = []
        for row in paired.itertuples(index=False):
            candidate_id = row.comparison.removeprefix("xgb_bce vs ")
            candidate = (
                test[f"{candidate_id}_raw"].to_numpy(dtype=float)
                >= float(threshold_source.loc[candidate_id, "threshold"])
            ).astype(int)
            calculated = exact_mcnemar(labels, baseline, candidate)
            for name, value in calculated.items():
                if not np.isclose(getattr(row, name), value, atol=1e-12):
                    raise AssertionError(
                        f"Paired-test mismatch for {name}, {candidate_id}, {path.name}."
                    )
            if row.paired_test_units != len(labels):
                raise AssertionError(
                    f"Paired-test sample-size mismatch for {candidate_id}, {path.name}."
                )
            expected_p_values.append(calculated["exact_two_sided_p"])
        expected_adjusted = holm_adjust(expected_p_values)
        for row, expected in zip(paired.itertuples(index=False), expected_adjusted):
            if not np.isclose(row.holm_adjusted_p, expected, atol=1e-12):
                raise AssertionError(
                    f"Holm-adjusted p-value mismatch for {row.comparison}, {path.name}."
                )
        paired_files_verified += 1

    fairness_path = (
        output / "metrics" / f"fairness_disjoint_seed{seeds[0]}.csv"
    )
    fairness = pd.read_csv(fairness_path)
    fairness_thresholds = calibration_rows.loc[
        calibration_rows["seed"].eq(seeds[0])
        & calibration_rows["calibration"].eq("raw")
    ].set_index("model_id")
    test = pd.read_csv(
        output / "predictions" / f"test_predictions_seed{seeds[0]}.csv"
    )
    fairness_rows_verified = 0
    labels = test["y_true"].to_numpy(dtype=int)
    for model_id, threshold_row in fairness_thresholds.iterrows():
        probabilities = test[f"{model_id}_raw"].to_numpy(dtype=float)
        predictions = (probabilities >= float(threshold_row["threshold"])).astype(int)
        for attribute in ("male", "area1"):
            protected = test[attribute].to_numpy(dtype=float)
            valid = np.isfinite(protected) & np.isin(protected, [0, 1])
            calculated = fairness_metrics(
                labels[valid],
                predictions[valid],
                probabilities[valid],
                protected[valid],
                attribute,
            )
            for group in calculated["groups"]:
                saved = fairness.loc[
                    fairness["model_id"].eq(model_id)
                    & fairness["attribute"].eq(attribute)
                    & fairness["group"].eq(group["group"])
                ].iloc[0]
                for name, value in group.items():
                    if (
                        name in saved.index
                        and isinstance(value, (int, float, np.number))
                        and not np.isclose(
                            float(saved[name]), float(value), atol=1e-12
                        )
                    ):
                        raise AssertionError(
                            f"Fairness metric mismatch for {model_id}, {attribute}, {group['group']}, {name}."
                        )
                fairness_rows_verified += 1
            saved_difference = fairness.loc[
                fairness["model_id"].eq(model_id)
                & fairness["attribute"].eq(attribute)
                & fairness["group"].eq("difference")
            ].iloc[0]
            for name in (
                "equal_opportunity_difference",
                "average_odds_difference",
                "equalized_odds_difference",
            ):
                if not np.isclose(
                    float(saved_difference[name]),
                    float(calculated[name]),
                    atol=1e-12,
                ):
                    raise AssertionError(
                        f"Fairness difference mismatch for {model_id}, {attribute}, {name}."
                    )

    summary = {
        "status": "PASS",
        "metric_rows_verified": comparisons,
        "seeds_verified": seeds,
        "sensitivity_grid_verified": bool(sensitivity_path.exists()),
        "paired_test_files_verified": paired_files_verified,
        "summary_aggregations_verified": len(joined_summary),
        "disjoint_calibration_decision_rows_verified": calibration_verified,
        "fairness_subgroup_rows_verified": fairness_rows_verified,
        "households_in_source": len(expected_ids),
        "statement": (
            "The named full-validation-protocol rows are recomputed from saved predictions; "
            "the separate calibration/decision-validation protocol is verified independently."
        ),
    }
    (output / "metrics" / "consistency_check.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="reproduced_results")
    parser.add_argument("--data", default="data/train.csv")
    args = parser.parse_args()
    result = validate(Path(args.output).resolve(), Path(args.data).resolve())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

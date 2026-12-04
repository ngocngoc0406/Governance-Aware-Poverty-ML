import numpy as np
import pandas as pd

from reproduce_benchmark import (
    build_household_table,
    calibration_decision_split,
    choose_cost_threshold,
    exact_mcnemar,
    objective_derivatives,
    objective_loss,
    score_metrics,
    split_indices,
)


def test_custom_objective_gradient_and_hessian_match_finite_differences():
    margins = np.linspace(-4.0, 4.0, 31)
    step = 1e-5
    for alpha in (1.0, 4.0):
        for gamma in (0.0, 1.0, 2.0, 3.0):
            for label in (0, 1):
                labels = np.full(margins.shape, label, dtype=int)
                gradient, hessian = objective_derivatives(
                    margins, labels, alpha, gamma, hessian_floor=None
                )
                plus_loss = objective_loss(margins + step, labels, alpha, gamma)
                minus_loss = objective_loss(margins - step, labels, alpha, gamma)
                numeric_gradient = (plus_loss - minus_loss) / (2 * step)
                plus = objective_derivatives(
                    margins + step, labels, alpha, gamma, hessian_floor=None
                )[0]
                minus = objective_derivatives(
                    margins - step, labels, alpha, gamma, hessian_floor=None
                )[0]
                numeric_hessian = (plus - minus) / (2 * step)
                assert np.max(np.abs(gradient - numeric_gradient)) < 2e-6
                assert np.max(np.abs(hessian - numeric_hessian)) < 2e-6


def test_household_table_uses_one_record_and_reports_label_anomalies():
    frame = pd.DataFrame(
        {
            "Id": ["a", "b", "c", "d", "e"],
            "idhogar": ["h1", "h1", "h2", "h3", "h3"],
            "Target": [1, 3, 4, 2, 4],
            "parentesco1": [1, 0, 0, 1, 0],
            "male": [1, 0, 1, 0, 1],
            "rooms": [3, 3, 2, 4, 4],
        }
    )
    households, diagnostics = build_household_table(frame)
    assert len(households) == 3
    assert households["household_id"].is_unique
    assert households.loc[households["household_id"].eq("h1"), "target"].item() == 1
    assert households.loc[households["household_id"].eq("h2"), "target_source"].item() == "binary_majority_fallback"
    assert diagnostics["households_with_inconsistent_original_target"] == 2
    assert diagnostics["households_missing_head_record"] == 1


def test_split_indices_are_disjoint_and_cover_all_households():
    labels = np.array([0, 1] * 50)
    train, validation, test = split_indices(labels, 42)
    assert len(set(train) & set(validation)) == 0
    assert len(set(train) & set(test)) == 0
    assert len(set(validation) & set(test)) == 0
    assert sorted(np.concatenate([train, validation, test]).tolist()) == list(range(len(labels)))


def test_cost_threshold_is_selected_from_validation_labels_and_metrics_are_finite():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.6, 0.4, 0.8])
    threshold = choose_cost_threshold(labels, probabilities, fn_cost=4, fp_cost=1)
    assert 0.0 <= threshold <= 1.0
    metrics = score_metrics(labels, probabilities, threshold, fn_cost=4, fp_cost=1)
    assert metrics["policy_cost"] >= 0
    assert metrics["exclusion_error_fnr"] >= 0


def test_exact_mcnemar_counts_discordant_correctness_not_label_disagreements():
    labels = np.array([0, 1, 0, 1, 1])
    predictions_a = np.array([0, 0, 1, 1, 0])
    predictions_b = np.array([1, 1, 1, 0, 0])
    result = exact_mcnemar(labels, predictions_a, predictions_b)
    assert result["a_incorrect_b_correct"] == 1
    assert result["a_correct_b_incorrect"] == 2
    assert result["discordant_pairs"] == 3
    assert result["exact_two_sided_p"] == 1.0


def test_calibration_and_threshold_validation_split_is_disjoint_and_stratified():
    labels = np.array([0] * 80 + [1] * 20)
    calibration, decision = calibration_decision_split(labels, 42)
    assert set(calibration).isdisjoint(decision)
    assert sorted(np.concatenate([calibration, decision]).tolist()) == list(range(100))
    assert labels[calibration].sum() == 10
    assert labels[decision].sum() == 10
    second_calibration, second_decision = calibration_decision_split(labels, 42)
    assert np.array_equal(calibration, second_calibration)
    assert np.array_equal(decision, second_decision)

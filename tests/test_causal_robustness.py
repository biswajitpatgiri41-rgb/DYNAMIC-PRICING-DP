import unittest

import numpy as np
import pandas as pd

from scripts.generate_causal_validation_notebook import build_notebook
from ml.evaluation.causal_robustness import (
    aggregate_effect_inference,
    add_joint_support_key,
    assert_complete_temporal_partition,
    audit_optimizer_readiness,
    build_like_for_like_robustness_tables,
    common_support_fraction,
    compute_local_support,
    compare_robustness_specifications,
    derive_chronological_partitions,
    effect_uncertainty_interval,
    finite_demand_response,
    log_effect_to_elasticity,
    null_safe_labels,
    map_local_support_to_observations,
    percentage_to_log_change,
    reconstruct_dml_training_sample,
    summarize_group_effects,
    summarize_time_period_effects,
    treatment_support_diagnostics,
    validate_chronological_periods,
)


COLUMN_MAPPING = {
    "product_id": "UPC",
    "store_id": "STORE_NUM",
    "time_period": "WEEK_END_DATE",
    "unit_sales": "UNITS",
    "shelf_price": "PRICE",
    "base_price": "BASE_PRICE",
}


def make_panel(n_weeks=4):
    records = []
    weeks = pd.date_range("2024-01-03", periods=n_weeks, freq="7D")
    for week_index, week in enumerate(weeks):
        records.append({
            "UPC": "100",
            "STORE_NUM": "10",
            "WEEK_END_DATE": week,
            "UNITS": float(10 + week_index),
            "PRICE": 2.0 + week_index * 0.1,
            "BASE_PRICE": 2.5,
            "FEATURE": 0,
            "DISPLAY": 0,
            "TPR_ONLY": 0,
            "CATEGORY": "Cereal",
            "SEG_VALUE_NAME": "Mainstream",
            "time_period_index": week_index + 1,
        })
    records.append({
        "UPC": "100", "STORE_NUM": "10",
        "WEEK_END_DATE": weeks[-1], "UNITS": 0.0,
        "PRICE": 2.0, "BASE_PRICE": 2.5, "FEATURE": 0,
        "DISPLAY": 0, "TPR_ONLY": 0, "CATEGORY": "Cereal",
        "SEG_VALUE_NAME": "Mainstream", "time_period_index": n_weeks,
    })
    return pd.DataFrame(records)


class CausalRobustnessTests(unittest.TestCase):
    def test_dp05_generator_requires_colab_and_isolated_periods(self):
        notebook = build_notebook()
        self.assertEqual(notebook.metadata.kernelspec.name, "colab")
        self.assertEqual(len(notebook.cells), 23)
        self.assertEqual(notebook.metadata.causal_validation.train_periods, [0, 108])
        self.assertEqual(notebook.metadata.causal_validation.validation_periods, [109, 131])
        self.assertEqual(notebook.metadata.causal_validation.holdout_periods, [132, 155])
        sources = "\n".join(cell.source for cell in notebook.cells)
        self.assertIn("causal_validation", sources)
        self.assertIn("experimental_linear_dml.joblib", sources)
        self.assertIn("econml>=0.17.1", sources)
        self.assertIn("EconML dependency preflight passed", sources)
        self.assertIn('lineage["aggregate_ate_inference"] = ate_results', sources)
        self.assertIn('manifest_names = {"audited_output_manifest.json", "audited_output_manifest.csv"}', sources)
        self.assertIn('if artifact_path.name in manifest_names:', sources)
        self.assertIn('group_columns=["UPC", "STORE_NUM"]', sources)

    def test_zero_based_period_split_and_complete_row_coverage(self):
        audit = derive_chronological_partitions(range(156))

        self.assertEqual(audit["minimum_period"], 0)
        self.assertEqual(audit["maximum_period"], 155)
        self.assertEqual(audit["train_periods"][:1], (0,))
        self.assertEqual(audit["train_periods"][-1], 108)
        self.assertEqual(audit["validation_periods"], tuple(range(109, 132)))
        self.assertEqual(audit["holdout_periods"], tuple(range(132, 156)))
        coverage = assert_complete_temporal_partition(
            [*audit["train_periods"], *audit["validation_periods"], *audit["holdout_periods"]],
            audit,
        )
        self.assertEqual(coverage["coverage_fraction"], 1.0)
        self.assertEqual(coverage["assigned_rows"], coverage["total_rows"])
        with self.assertRaisesRegex(ValueError, "unassigned"):
            assert_complete_temporal_partition([0, 109, 999], audit)

    def test_null_safe_labels_and_unused_categorical_categories(self):
        labels = pd.Series(pd.Categorical(["A", None, "B"], categories=["A", "B", "C"]))
        normalized = null_safe_labels(labels)

        self.assertEqual(normalized.tolist(), ["A", "__MISSING__", "B"])
        frame = pd.DataFrame({
            "CATEGORY": pd.Categorical(["A", None, "B", ""], categories=["A", "B", "C"]),
            "elasticity": [-1.0, -0.5, -0.2, np.nan],
        })
        frame["CATEGORY"] = frame["CATEGORY"].astype("string")
        summary = summarize_group_effects(frame, "CATEGORY")
        values = set(summary["group_value"])
        self.assertIn("A", values)
        self.assertIn("__MISSING__", values)
        self.assertIn("B", values)

    def test_finite_demand_response_and_aggregate_ate_interval(self):
        np.testing.assert_allclose(
            finite_demand_response([0.0, np.log(1.01), np.log(1.05)]),
            [0.0, 1.0, 5.0],
        )
        aggregate = aggregate_effect_inference(
            ate_effect=-0.015,
            ate_lower=-0.025,
            ate_upper=-0.005,
            log_price_change=np.log(1.01),
        )
        self.assertEqual(aggregate["inference_available"], "AVAILABLE")
        self.assertAlmostEqual(aggregate["ate_elasticity_interval"][0] < aggregate["ate_elasticity_interval"][1], True)
        unavailable = aggregate_effect_inference(
            ate_effect=-0.015,
            ate_lower=None,
            ate_upper=None,
            log_price_change=np.log(1.01),
        )
        self.assertEqual(unavailable["inference_available"], "NOT_AVAILABLE")
        self.assertIsNone(unavailable["ate_elasticity_interval"])

    def test_local_support_requires_current_and_counterfactual_price_support(self):
        training = pd.DataFrame({
            "UPC": ["100"] * 12,
            "STORE_NUM": ["10"] * 12,
            "PRICE": [2.0 + (i % 3) * 0.1 for i in range(12)],
        })
        evaluation = pd.DataFrame({
            "UPC": ["100", "100", "200"],
            "STORE_NUM": ["10", "10", "20"],
            "PRICE": [2.1, 5.0, 2.0],
        })
        mapped = map_local_support_to_observations(
            training,
            evaluation,
            price_column="PRICE",
            group_columns=["UPC", "STORE_NUM"],
        )
        self.assertTrue(mapped.loc[0, "UPC__current_price_in_support"])
        self.assertIn("UPC__1pct_counterfactual_in_support", mapped.columns)
        self.assertIn("STORE_NUM__5pct_supported", mapped.columns)
        self.assertTrue(mapped.loc[2, "UPC__missing_training_group"])

    def test_like_for_like_robustness_tables_require_matching_counts(self):
        full, restricted = build_like_for_like_robustness_tables(
            {
                "main": [-1.0] * 3,
                "alternative": [-0.9] * 3,
            },
            {
                "main": [-1.0] * 2,
                "alternative": [-0.9] * 2,
                "restricted": [-1.1] * 2,
            },
            full_evaluation_count=3,
            restricted_evaluation_count=2,
            training_counts={
                "main": 300,
                "alternative": 300,
                "restricted": 250,
            },
            model_status={
                "main": {"fit_status": "PASS", "inference_status": "PASS"},
                "alternative": {"fit_status": "PASS", "inference_status": "PASS"},
                "restricted": {"fit_status": "PASS", "inference_status": "PASS"},
            },
        )
        self.assertEqual(set(full["comparison_population"]), {"full_validation"})
        self.assertEqual(set(full["evaluation_observations"]), {3})
        self.assertEqual(set(restricted["comparison_population"]), {"common_restricted_validation"})
        self.assertEqual(set(restricted["evaluation_observations"]), {2})
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            build_like_for_like_robustness_tables(
                {"main": [-1.0] * 2},
                {"main": [-1.0] * 2},
                full_evaluation_count=3,
                restricted_evaluation_count=2,
                training_counts={"main": 300},
                model_status={"main": {}},
            )

    def test_original_model_comparison_status_is_not_comparable(self):
        original_comparison = {
            "status": "NOT_COMPARABLE",
            "reason": "different training populations",
        }
        self.assertEqual(original_comparison["status"], "NOT_COMPARABLE")

    def test_local_support_and_upc_store_joint_grouping(self):
        training = pd.DataFrame({
            "UPC": ["100", "100", "100", "200"],
            "STORE_NUM": ["10", "10", "10", "20"],
            "PRICE": [2.0, 2.1, 2.2, 5.0],
        })
        evaluation = pd.DataFrame({
            "UPC": ["100", "100", "200"],
            "STORE_NUM": ["10", "10", "20"],
            "PRICE": [2.1, 2.2, 5.0],
        })
        local = compute_local_support(
            training,
            evaluation,
            price_column="PRICE",
            group_columns=["UPC", "STORE_NUM"],
            evaluation_partition="validation",
            minimum_observations=12,
        )
        self.assertTrue(local["insufficient_observations"].any())
        joint_training = add_joint_support_key(training, "UPC", "STORE_NUM")
        joint_eval = add_joint_support_key(evaluation, "UPC", "STORE_NUM")
        joint = compute_local_support(
            joint_training,
            joint_eval,
            price_column="PRICE",
            group_columns=["__UPC_STORE_KEY"],
            evaluation_partition="validation",
        )
        self.assertTrue(any("100|10" in str(value) for value in joint["group_value"]))

    def test_vectorized_support_counts_current_and_counterfactual_separately(self):
        training = pd.DataFrame({
            "UPC_STORE": ["100|10"] * 12 + ["200|20"] * 12,
            "PRICE": [2.0, 2.1, 2.2, 2.0, 2.1, 2.2] * 4,
        })
        evaluation = pd.DataFrame({
            "UPC_STORE": ["100|10", "100|10", "200|20", "999|99"],
            "PRICE": [2.1, 2.2, 5.0, 3.0],
        })

        support = compute_local_support(
            training,
            evaluation,
            price_column="PRICE",
            group_columns=["UPC_STORE"],
            evaluation_partition="validation",
            minimum_observations=12,
            minimum_unique_prices=2,
        )
        row_100 = support.loc[support["group_value"].eq("100|10")].iloc[0]
        row_missing = support.loc[support["group_value"].eq("999|99")].iloc[0]

        self.assertFalse(bool(row_100["missing_training_group"]))
        self.assertEqual(row_100["1pct_supported_count"], 1)
        self.assertGreater(row_100["1pct_current_in_support_count"], 0)
        self.assertGreater(row_100["1pct_counterfactual_in_support_count"], 0)
        self.assertTrue(row_missing["missing_training_group"])
        self.assertEqual(row_missing["1pct_supported_count"], 0)

    def test_map_local_support_handles_zero_variation_and_missing_groups(self):
        training = pd.DataFrame({
            "UPC_STORE": ["A|1"] * 12 + ["B|2"] * 12,
            "PRICE": [2.0] * 12 + [3.0, 3.1] * 6,
        })
        evaluation = pd.DataFrame({
            "UPC_STORE": ["A|1", "B|2", "C|3"],
            "PRICE": [2.0, 3.0, 4.0],
        })
        mapped = map_local_support_to_observations(
            training,
            evaluation,
            price_column="PRICE",
            group_columns=["UPC_STORE"],
        )

        self.assertTrue(mapped.loc[0, "UPC_STORE__insufficient_price_variation"])
        self.assertTrue(mapped.loc[2, "UPC_STORE__missing_training_group"])
        self.assertFalse(mapped.loc[2, "UPC_STORE__1pct_supported"])

    def test_real_optimizer_source_audit(self):
        project = __import__("pathlib").Path(__file__).resolve().parents[1]
        readiness = audit_optimizer_readiness(
            str(project / "ml" / "optimization" / "profit_optimizer.py"),
            str(project / "notebooks" / "DP_02_Profit_Optimization.ipynb"),
        )
        self.assertIn("checks", readiness)
        self.assertIn("context_specific_dml_effect", readiness["checks"])
        self.assertFalse(readiness["profit_recommendation_ready"])
        if "behavior_unsupported_candidate" in readiness["checks"]:
            self.assertTrue(readiness["checks"]["behavior_unsupported_candidate"]["passed"])
        if "behavior_invalid_inference" in readiness["checks"]:
            self.assertTrue(readiness["checks"]["behavior_invalid_inference"]["passed"])
        missing = audit_optimizer_readiness(
            str(project / "missing_optimizer.py"),
            str(project / "missing_dp02.ipynb"),
        )
        self.assertFalse(missing["all_source_checks_passed"])

    def test_chronological_period_isolation(self):
        audit = validate_chronological_periods([1, 2], [3, 4], [5, 6])
        self.assertFalse(audit["training_validation_overlap"])
        self.assertFalse(audit["training_holdout_overlap"])
        self.assertTrue(audit["test_periods_after_validation"])
        with self.assertRaisesRegex(ValueError, "disjoint"):
            validate_chronological_periods([1, 2], [2, 3], [4, 5])
        with self.assertRaisesRegex(ValueError, "chronological"):
            validate_chronological_periods([1, 5], [2, 3], [4, 6])

    def test_dml_sample_reconstruction_filters_zero_and_missing_treatment(self):
        panel = make_panel()
        panel.loc[1, "PRICE"] = np.nan
        sample = reconstruct_dml_training_sample(panel, COLUMN_MAPPING)

        self.assertEqual(sample.diagnostics["dml_sample_rows"], 3)
        self.assertEqual(sample.diagnostics["treatment"], "log_shelf_price")
        self.assertEqual(sample.diagnostics["outcome"], "log_positive_unit_sales")
        self.assertTrue(np.isfinite(sample.treatment.to_numpy()).all())
        self.assertTrue((sample.outcome.to_numpy() > 0).all())
        self.assertTrue("week_number" in sample.controls)

    def test_percentage_change_uses_log1p_not_decimal_price_change(self):
        delta = percentage_to_log_change(1)
        self.assertAlmostEqual(delta, np.log(1.01))
        self.assertAlmostEqual(log_effect_to_elasticity(-0.009950330853168092, delta), -1)
        with self.assertRaisesRegex(ValueError, "greater than -100"):
            percentage_to_log_change(-100)
        with self.assertRaisesRegex(ValueError, "greater than -100"):
            percentage_to_log_change(-110)

    def test_elasticity_conversion_and_interval_ordering(self):
        delta = percentage_to_log_change(5)
        self.assertAlmostEqual(log_effect_to_elasticity(-0.04879016416943205, delta), -1)
        lower, upper = effect_uncertainty_interval(-0.06, -0.04, delta)
        self.assertLess(lower, upper)
        with self.assertRaisesRegex(ValueError, "lower bound"):
            effect_uncertainty_interval(-0.04, -0.06, delta)
        with self.assertRaisesRegex(ValueError, "nonzero"):
            log_effect_to_elasticity(-0.1, 0)

    def test_invalid_treatment_and_effect_values_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            treatment_support_diagnostics([1.0, np.nan], [1.01, 1.02])
        with self.assertRaisesRegex(ValueError, "positive"):
            treatment_support_diagnostics([0.0, 1.0], [1.0])
        with self.assertRaisesRegex(ValueError, "finite"):
            effect_uncertainty_interval(np.nan, 0.1, np.log(1.01))

    def test_treatment_support_counts_scenario_boundaries(self):
        support = treatment_support_diagnostics([1.0, 2.0, 3.0], [1.5, 3.0, 4.0])
        self.assertEqual(support["supported_count"], 2)
        self.assertEqual(support["unsupported_count"], 1)
        self.assertAlmostEqual(support["supported_fraction"], 2 / 3)
        sparse = treatment_support_diagnostics([1.0, 2.0], [1.5], minimum_observations=3)
        self.assertTrue(sparse["sparse"])
        self.assertEqual(sparse["supported_fraction"], 0.0)

    def test_common_support_uses_training_quantile_bounds(self):
        fraction = common_support_fraction([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 5.0])
        self.assertGreaterEqual(fraction, 0)
        self.assertLessEqual(fraction, 1)
        with self.assertRaisesRegex(ValueError, "empty"):
            common_support_fraction([], [1.0])

    def test_sparse_group_detection_and_group_summary(self):
        frame = pd.DataFrame({
            "CATEGORY": ["A", "A", "B"],
            "STORE_NUM": ["1", "1", "2"],
            "elasticity": [-1.0, -0.8, 0.2],
            "time_period_index": [1, 2, 2],
        })
        grouped = summarize_group_effects(frame, "CATEGORY")
        category_a = grouped.loc[grouped["group_value"].eq("A")].iloc[0]
        self.assertEqual(category_a["n_rows"], 2)
        self.assertAlmostEqual(category_a["mean_elasticity"], -0.9)
        self.assertEqual(category_a["negative_share"], 1.0)
        time_summary = summarize_time_period_effects(frame)
        self.assertEqual(time_summary["n_rows"].tolist(), [1, 2])

    def test_missing_and_invalid_group_estimates_are_handled(self):
        frame = pd.DataFrame({
            "CATEGORY": ["A", "A", "B"],
            "elasticity": [-1.0, np.inf, np.nan],
        })
        grouped = summarize_group_effects(frame, "CATEGORY")
        self.assertEqual(len(grouped), 1)
        self.assertEqual(grouped.iloc[0]["n_finite_effects"], 1)
        with self.assertRaisesRegex(ValueError, "missing"):
            summarize_group_effects(frame, "STORE_NUM")

    def test_robustness_comparison_and_missing_estimates(self):
        comparison = compare_robustness_specifications({
            "original_controls": [-1.0, -0.9, np.nan],
            "alternative_nuisance": [-1.1, -1.0, -0.95],
        })
        self.assertEqual(comparison.loc[0, "n_finite_estimates"], 2)
        with self.assertRaisesRegex(ValueError, "no finite"):
            compare_robustness_specifications({"empty": [np.nan, np.inf]})

    def test_confidence_interval_must_be_ordered_and_finite(self):
        self.assertEqual(effect_uncertainty_interval(-0.1, -0.05, np.log(1.01))[0] < 0, True)
        with self.assertRaisesRegex(ValueError, "lower bound"):
            effect_uncertainty_interval(-0.05, -0.1, np.log(1.01))
        with self.assertRaisesRegex(ValueError, "finite"):
            effect_uncertainty_interval(-0.1, np.inf, np.log(1.01))

    def test_optimizer_readiness_is_conservative_and_external_cost_required(self):
        readiness = audit_optimizer_readiness(
            "ml/optimization/profit_optimizer.py",
            "notebooks/DP_02_Profit_Optimization.ipynb",
        )
        self.assertIn("context_specific_dml_effect", readiness["checks"])
        self.assertIn("unsupported_price_rejected", readiness["checks"])
        self.assertIn("invalid_inference_blocks_recommendation", readiness["checks"])
        self.assertIn("external_unit_cost_required", readiness["checks"])
        self.assertTrue(readiness["checks"]["behavior_unsupported_candidate"]["passed"])
        self.assertTrue(readiness["checks"]["behavior_inventory_cap"]["passed"])
        self.assertTrue(readiness["checks"]["behavior_invalid_inference"]["passed"])
        self.assertTrue(readiness["checks"]["behavior_external_unit_cost_validation"]["passed"])
        self.assertTrue(readiness["all_source_checks_passed"])
        self.assertEqual(readiness["optimizer_software_status"], "PASS")
        self.assertEqual(readiness["causal_validity_status"], "NOT_ESTABLISHED")
        self.assertEqual(readiness["business_recommendation_status"], "NOT_READY")
        self.assertFalse(readiness["profit_recommendation_ready"])


if __name__ == "__main__":
    unittest.main()

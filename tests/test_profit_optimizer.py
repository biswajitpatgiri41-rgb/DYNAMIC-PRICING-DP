import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml.optimization.profit_optimizer import (
    optimize_causal_gross_profit,
    optimize_gross_profit,
)


HISTORICAL_PRICES = np.array(
    [1.49, 1.50, 1.51, 1.99, 2.00, 2.01, 2.49, 2.50, 2.51]
)


class ConstantLogDemandModel:
    def __init__(self, units=100.0):
        self.units = units
        self.seen_features = None

    def predict(self, features):
        self.seen_features = features.copy()
        return np.log1p(np.full(len(features), self.units))


class NonFiniteDemandModel:
    def predict(self, features):
        return np.full(len(features), np.nan)


class LinearLogDemandModel:
    def predict(self, features):
        units = np.maximum(100 - 10 * features["PRICE"].to_numpy(), 0)
        return np.log1p(units)


class NegativeElasticityDML:
    def __init__(self, elasticity=-1.0, interval_radius=0.1):
        self.elasticity = elasticity
        self.interval_radius = interval_radius
        self.seen_context = None
        self.effect_calls = []

    def effect(self, X, T0, T1):
        self.seen_context = np.asarray(X).copy()
        self.effect_calls.append((np.asarray(T0).copy(), np.asarray(T1).copy()))
        return self.elasticity * (np.asarray(T1) - np.asarray(T0))

    def effect_interval(self, X, T0, T1, *, alpha=0.05):
        difference = np.asarray(T1) - np.asarray(T0)
        effect = self.elasticity * difference
        radius = self.interval_radius * np.abs(difference)
        return effect - radius, effect + radius


class NonFiniteDML:
    def effect(self, X, T0, T1):
        return np.array([np.inf])

    def effect_interval(self, X, T0, T1, *, alpha=0.05):
        return np.array([np.nan]), np.array([np.nan])


class InvalidIntervalDML(NegativeElasticityDML):
    def effect_interval(self, X, T0, T1, *, alpha=0.05):
        return np.array([np.nan]), np.array([np.nan])


class CategoryEncoder:
    def __init__(self):
        self.seen_columns = None
        self.seen_values = None

    def transform(self, values):
        self.seen_columns = list(values.columns)
        self.seen_values = values.iloc[0].tolist()
        return np.ones((len(values), 1))


class ProfitOptimizerTests(unittest.TestCase):
    def setUp(self):
        self.demand_model = ConstantLogDemandModel()
        self.dml_model = NegativeElasticityDML()
        self.encoder = CategoryEncoder()
        self.context = pd.DataFrame(
            {"PRICE": [2.0], "BASE_PRICE": [2.4], "lag_unit_sales": [95.0]}
        )
        self.modifiers = pd.DataFrame(
            {"CATEGORY": [" cereal "], "SEG_VALUE_NAME": [None]}
        )

    def optimize(self, **overrides):
        parameters = {
            "demand_model": self.demand_model,
            "dml_model": self.dml_model,
            "effect_modifier_encoder": self.encoder,
            "baseline_context": self.context,
            "effect_modifier_context": self.modifiers,
            "current_price": 2.0,
            "unit_cost": 0.5,
            "candidate_prices": [1.5, 2.0, 2.5],
            "price_column": "PRICE",
            "effect_modifier_columns": ["CATEGORY", "SEG_VALUE_NAME"],
            "historical_prices": HISTORICAL_PRICES,
        }
        parameters.update(overrides)
        return optimize_causal_gross_profit(**parameters)

    def test_baseline_demand_is_predicted_at_observed_current_price(self):
        result = self.optimize(candidate_prices=[2.0])

        self.assertAlmostEqual(result.current_demand, 100.0)
        self.assertEqual(self.demand_model.seen_features["PRICE"].tolist(), [2.0])
        self.assertAlmostEqual(result.current_gross_profit, 150.0)

    def test_current_price_identity_has_zero_effect_and_unchanged_demand(self):
        result = self.optimize(candidate_prices=[2.0])
        candidate = result.candidates.iloc[0]

        self.assertEqual(candidate["dml_log_demand_effect"], 0.0)
        self.assertAlmostEqual(candidate["expected_demand"], result.current_demand)
        self.assertAlmostEqual(
            candidate["expected_gross_profit"], result.current_gross_profit
        )

    def test_negative_elasticity_reduces_demand_after_price_increase(self):
        result = self.optimize()
        current_demand = result.candidates.loc[
            result.candidates["candidate_price"] == 2.0, "expected_demand"
        ].iloc[0]
        higher_price_demand = result.candidates.loc[
            result.candidates["candidate_price"] == 2.5, "expected_demand"
        ].iloc[0]

        self.assertLess(higher_price_demand, current_demand)
        self.assertAlmostEqual(higher_price_demand, 80.0)

    def test_effect_uses_encoded_product_store_modifier_context(self):
        self.optimize()

        self.assertEqual(
            self.encoder.seen_columns, ["CATEGORY", "SEG_VALUE_NAME"]
        )
        self.assertEqual(self.encoder.seen_values, ["cereal", "__UNKNOWN__"])
        self.assertEqual(self.dml_model.seen_context.tolist(), [[1.0]])

    def test_gross_profit_uses_counterfactual_demand_and_unit_cost(self):
        result = self.optimize(candidate_prices=[2.5])
        candidate = result.candidates.iloc[0]

        self.assertAlmostEqual(candidate["expected_demand"], 80.0)
        self.assertAlmostEqual(candidate["expected_revenue"], 200.0)
        self.assertAlmostEqual(candidate["expected_gross_profit"], 160.0)
        self.assertAlmostEqual(candidate["gross_margin_rate"], 0.8)

    def test_minimum_and_maximum_price_restrictions(self):
        result = self.optimize(
            min_price=1.75,
            max_price=2.25,
        )

        rows = result.candidates.set_index("candidate_price")
        self.assertFalse(rows.loc[1.5, "feasible"])
        self.assertTrue(rows.loc[2.0, "feasible"])
        self.assertFalse(rows.loc[2.5, "feasible"])
        self.assertEqual(result.recommended_price, 2.0)

    def test_minimum_gross_margin_restriction(self):
        result = self.optimize(
            unit_cost=1.0,
            min_gross_margin_rate=0.4,
        )

        rows = result.candidates.set_index("candidate_price")
        self.assertFalse(rows.loc[1.5, "feasible"])
        self.assertTrue(rows.loc[2.0, "feasible"])
        self.assertTrue(rows.loc[2.5, "feasible"])

    def test_inventory_caps_expected_fulfilled_units_and_financials(self):
        result = self.optimize(candidate_prices=[2.5], inventory_units=10)
        candidate = result.candidates.iloc[0]

        self.assertEqual(candidate["expected_fulfilled_units"], 10.0)
        self.assertEqual(candidate["expected_revenue"], 25.0)
        self.assertEqual(candidate["expected_gross_profit"], 20.0)
        self.assertEqual(result.current_fulfilled_units, 10.0)

    def test_out_of_support_candidate_is_rejected_not_silently_selected(self):
        result = self.optimize(candidate_prices=[3.0])

        self.assertIsNone(result.recommended_price)
        self.assertFalse(result.candidates.iloc[0]["feasible"])
        self.assertIn("outside observed", result.candidates.iloc[0]["feasibility_status"])
        self.assertEqual(len(self.dml_model.effect_calls), 0)

    def test_support_diagnostics_include_quantiles_and_sparse_flag(self):
        result = self.optimize(candidate_prices=[2.0])

        self.assertEqual(result.support_diagnostics["observation_count"], 9)
        self.assertAlmostEqual(
            result.support_diagnostics["minimum_observed_price"], 1.49
        )
        self.assertIn("p95", result.support_diagnostics["price_quantiles"])
        self.assertTrue(result.support_diagnostics["sparse_history_flag"])

    def test_invalid_unit_cost_is_rejected(self):
        for invalid_cost in [-0.1, np.nan, np.inf, "not-a-cost"]:
            with self.subTest(unit_cost=invalid_cost):
                with self.assertRaisesRegex(ValueError, "unit_cost"):
                    self.optimize(unit_cost=invalid_cost)

    def test_invalid_inventory_is_rejected(self):
        for invalid_inventory in [-1, np.nan, np.inf]:
            with self.subTest(inventory_units=invalid_inventory):
                with self.assertRaisesRegex(ValueError, "inventory_units"):
                    self.optimize(inventory_units=invalid_inventory)

    def test_invalid_margin_threshold_is_rejected(self):
        for invalid_margin in [-0.1, 1.1, np.nan]:
            with self.subTest(min_gross_margin_rate=invalid_margin):
                with self.assertRaisesRegex(ValueError, "min_gross_margin_rate"):
                    self.optimize(min_gross_margin_rate=invalid_margin)

    def test_missing_effect_modifier_column_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            self.optimize(
                effect_modifier_context=pd.DataFrame({"CATEGORY": ["cereal"]})
            )

    def test_no_feasible_candidate_returns_no_recommendation(self):
        result = self.optimize(min_price=3.0)

        self.assertIsNone(result.recommended_price)
        self.assertIsNone(result.recommended_gross_profit)
        self.assertIn("No candidate", result.recommendation_reason)

    def test_non_finite_demand_prediction_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "baseline demand prediction"):
            self.optimize(demand_model=NonFiniteDemandModel())

    def test_non_finite_dml_effect_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-finite effect"):
            self.optimize(dml_model=NonFiniteDML())

    def test_invalid_dml_interval_blocks_causal_recommendation(self):
        result = self.optimize(dml_model=InvalidIntervalDML())

        self.assertIsNone(result.recommended_price)
        self.assertFalse(result.inference_valid)
        self.assertTrue(result.candidates["feasibility_status"].str.contains(
            "interval is unavailable"
        ).all())

    def test_underdetermined_inference_warning_blocks_recommendation(self):
        result = self.optimize(
            inference_warnings=["Inference will be invalid: under-determined covariance."]
        )

        self.assertIsNone(result.recommended_price)
        self.assertFalse(result.inference_valid)
        self.assertTrue((~result.candidates["feasible"]).all())

    def test_rank_deficient_dml_design_blocks_recommendation(self):
        result = self.optimize(final_stage_rank=6, final_stage_columns=7)

        self.assertIsNone(result.recommended_price)
        self.assertFalse(result.inference_valid)
        self.assertIn("rank deficient", result.recommendation_reason)

    def test_valid_inference_is_exposed_on_result(self):
        result = self.optimize(candidate_prices=[2.5])

        self.assertTrue(result.inference_valid)
        self.assertEqual(result.recommended_price, 2.5)

    def test_effect_intervals_transform_to_ordered_demand_sensitivity(self):
        result = self.optimize(candidate_prices=[1.5, 2.5])

        for _, candidate in result.candidates.iterrows():
            self.assertLessEqual(
                candidate["lower_demand_sensitivity"],
                candidate["expected_demand"],
            )
            self.assertLessEqual(
                candidate["expected_demand"],
                candidate["upper_demand_sensitivity"],
            )
        increased = result.candidates.loc[
            result.candidates["candidate_price"] == 2.5
        ].iloc[0]
        self.assertLess(
            increased["lower_demand_sensitivity"],
            increased["upper_demand_sensitivity"],
        )

    def test_conservative_rule_selects_using_lower_profit_sensitivity(self):
        result = self.optimize(decision_rule="conservative_lower_bound")

        self.assertEqual(result.decision_rule, "conservative_lower_bound")
        self.assertTrue(result.candidates.loc[
            result.candidates["is_recommended"], "decision_profit"
        ].iloc[0] <= result.candidates.loc[
            result.candidates["is_recommended"], "expected_gross_profit"
        ].iloc[0])

    def test_percentage_change_is_omitted_when_current_profit_is_not_positive(self):
        result = self.optimize(unit_cost=2.5)

        self.assertLessEqual(result.current_gross_profit, 0)
        self.assertIsNone(result.gross_profit_difference_percent)

    def test_saved_model_interfaces_survive_serialization(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "models.joblib"
            joblib.dump(
                (self.demand_model, self.dml_model, self.encoder), model_path
            )
            demand_model, dml_model, encoder = joblib.load(model_path)
            result = self.optimize(
                demand_model=demand_model,
                dml_model=dml_model,
                effect_modifier_encoder=encoder,
                candidate_prices=[2.0],
            )

        self.assertEqual(result.recommended_price, 2.0)
        self.assertAlmostEqual(result.recommended_demand, 100.0)

    def test_forecast_only_api_remains_available(self):
        result = optimize_gross_profit(
            LinearLogDemandModel(),
            pd.DataFrame({"PRICE": [3.0]}),
            unit_cost=1.0,
            candidate_prices=[4.0, 2.0, 3.0],
            price_column="PRICE",
        )

        self.assertEqual(result.recommended_price, 4.0)
        self.assertAlmostEqual(result.expected_gross_profit, 180.0)


if __name__ == "__main__":
    unittest.main()

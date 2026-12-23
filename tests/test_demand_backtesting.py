import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from ml.evaluation.demand_backtesting import (
    build_prediction_frame,
    compare_to_previous_week,
    compute_group_metrics,
    compute_metrics,
    compute_prediction_calibration,
    compute_weekly_metrics,
    predict_existing_demand,
    reconstruct_model_panel,
    select_test_periods,
    validate_managed_output_directory,
)


COLUMN_MAPPING = {
    "product_id": "UPC",
    "store_id": "STORE_NUM",
    "time_period": "WEEK_END_DATE",
    "unit_sales": "UNITS",
    "shelf_price": "PRICE",
    "base_price": "BASE_PRICE",
    "product_category": "CATEGORY",
    "store_category": "SEG_VALUE_NAME",
}
FEATURE_METADATA = {
    "demand_features": [
        "PRICE",
        "BASE_PRICE",
        "FEATURE",
        "DISPLAY",
        "TPR_ONLY",
        "UPC",
        "STORE_NUM",
        "CATEGORY",
        "SEG_VALUE_NAME",
        "week_number",
        "month",
        "year",
        "lag_unit_sales",
        "lag_shelf_price",
    ]
}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "DP_03_Demand_Backtesting.ipynb"
GENERATOR_PATH = PROJECT_ROOT / "scripts" / "generate_backtesting_notebook.py"


def make_panel(n_weeks=11, products=("100",)):
    records = []
    weeks = pd.date_range("2024-01-03", periods=n_weeks, freq="7D")
    for product_index, product in enumerate(products):
        for week_index, week in enumerate(weeks):
            records.append(
                {
                    "UPC": product,
                    "STORE_NUM": str(10 + product_index),
                    "WEEK_END_DATE": week,
                    "UNITS": float(10 + week_index + product_index),
                    "PRICE": 2.0 + week_index * 0.01,
                    "BASE_PRICE": 2.25,
                    "FEATURE": 0.0,
                    "DISPLAY": 0.0,
                    "TPR_ONLY": 0.0,
                    "CATEGORY": "Cereal",
                    "SEG_VALUE_NAME": "Mainstream",
                }
            )
    return pd.DataFrame(records)


def make_saved_split(periods):
    train_end = int(len(periods) * 0.6)
    validation_end = int(len(periods) * 0.8)
    return {
        "train_periods": periods[:train_end],
        "validation_periods": periods[train_end:validation_end],
        "test_periods": periods[validation_end:],
    }


class DemandBacktestingTests(unittest.TestCase):
    def test_existing_managed_outputs_are_allowed_for_reruns(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            (output_dir / "overall_metrics.json").write_text("{}", encoding="utf-8")
            (output_dir / "actual_vs_predicted.png").write_bytes(b"png")

            validate_managed_output_directory(
                output_dir,
                {"overall_metrics.json", "actual_vs_predicted.png"},
            )

    def test_unmanaged_output_entries_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            (output_dir / "notes.txt").write_text("keep", encoding="utf-8")

            with self.assertRaisesRegex(FileExistsError, "unmanaged entries"):
                validate_managed_output_directory(
                    output_dir,
                    {"overall_metrics.json"},
                )

    def test_reconstructs_calendar_and_training_features_without_mutating_panel(self):
        panel = make_panel(n_weeks=2)
        original = panel.copy(deep=True)

        model_panel = reconstruct_model_panel(panel, COLUMN_MAPPING)

        second_week = pd.Timestamp(panel.loc[1, "WEEK_END_DATE"])
        self.assertEqual(model_panel.loc[1, "week_number"], second_week.isocalendar().week)
        self.assertEqual(model_panel.loc[1, "month"], second_week.month)
        self.assertEqual(model_panel.loc[1, "year"], second_week.year)
        self.assertEqual(model_panel.loc[1, "lag_unit_sales"], panel.loc[0, "UNITS"])
        self.assertEqual(model_panel.loc[1, "lag_shelf_price"], panel.loc[0, "PRICE"])
        pd.testing.assert_frame_equal(panel, original)

    def test_gap_aware_lags_require_consecutive_observed_panel_periods(self):
        panel = make_panel(n_weeks=5, products=("100", "200"))
        panel = panel.loc[
            ~(
                panel["UPC"].eq("100")
                & panel["WEEK_END_DATE"].eq(pd.Timestamp("2024-01-24"))
            )
        ].reset_index(drop=True)

        model_panel = reconstruct_model_panel(panel, COLUMN_MAPPING)
        missing_week_row = model_panel.loc[
            model_panel["UPC"].eq("100")
            & model_panel["WEEK_END_DATE"].eq(pd.Timestamp("2024-01-31"))
        ].iloc[0]

        self.assertTrue(pd.isna(missing_week_row["lag_unit_sales"]))
        self.assertTrue(pd.isna(missing_week_row["lag_shelf_price"]))

    def test_selects_saved_test_periods_and_matches_saved_fraction_boundaries(self):
        model_panel = reconstruct_model_panel(make_panel(), COLUMN_MAPPING)
        model_periods = sorted(
            model_panel.loc[model_panel["lag_unit_sales"].notna(), "time_period_index"]
            .unique()
            .tolist()
        )
        saved_metrics = make_saved_split(model_periods)

        selected = select_test_periods(
            model_panel,
            COLUMN_MAPPING,
            FEATURE_METADATA,
            saved_metrics,
            {
                "split_type": "chronological",
                "train_fraction": 0.6,
                "validation_fraction": 0.2,
                "test_fraction": 0.2,
            },
        )

        self.assertEqual(
            selected.split_audit["test_periods"], saved_metrics["test_periods"]
        )
        self.assertEqual(
            selected.rows["time_period_index"].tolist(),
            saved_metrics["test_periods"],
        )
        self.assertEqual(len(selected.features.columns), len(FEATURE_METADATA["demand_features"]))

    def test_test_mask_has_no_training_period_overlap(self):
        model_panel = reconstruct_model_panel(make_panel(), COLUMN_MAPPING)
        model_periods = sorted(
            model_panel.loc[model_panel["lag_unit_sales"].notna(), "time_period_index"]
            .unique()
            .tolist()
        )
        split = make_saved_split(model_periods)
        selected = select_test_periods(
            model_panel,
            COLUMN_MAPPING,
            FEATURE_METADATA,
            split,
            {
                "split_type": "chronological",
                "train_fraction": 0.6,
                "validation_fraction": 0.2,
                "test_fraction": 0.2,
            },
        )

        self.assertFalse(selected.split_audit["training_test_overlap"])
        self.assertTrue(selected.split_audit["test_periods_after_training"])
        self.assertTrue(
            set(selected.rows["time_period_index"]).isdisjoint(split["train_periods"])
        )

    def test_metrics_compute_mae_rmse_bias_and_median_absolute_error(self):
        metrics = compute_metrics(
            pd.Series([1.0, 2.0, 3.0], index=[4, 5, 6]),
            pd.Series([1.0, 4.0, 2.0], index=[4, 5, 6]),
        )

        self.assertEqual(metrics["mae"], 1.0)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(5.0 / 3.0))
        self.assertAlmostEqual(metrics["mean_prediction_bias"], 1.0 / 3.0)
        self.assertEqual(metrics["median_absolute_error"], 1.0)
        self.assertAlmostEqual(metrics["wape"], 0.5)

    def test_wape_is_unavailable_when_actual_demand_total_is_zero(self):
        metrics = compute_metrics([0.0, 0.0], [1.0, 2.0])

        self.assertIsNone(metrics["wape"])
        self.assertEqual(metrics["n_observations"], 2)

    def test_previous_week_baseline_comparison_uses_actual_lag_sales(self):
        predictions = pd.DataFrame(
            {
                "actual_demand": [10.0, 20.0],
                "predicted_demand": [12.0, 22.0],
                "previous_week_demand": [9.0, 15.0],
            }
        )

        comparison = compare_to_previous_week(predictions)

        self.assertEqual(comparison["lightgbm"]["mae"], 2.0)
        self.assertEqual(comparison["previous_week_baseline"]["mae"], 3.0)
        self.assertEqual(comparison["comparison"]["mae_model_minus_baseline"], -1.0)

    def test_group_and_weekly_metrics_count_rows_and_keep_missing_categories(self):
        predictions = pd.DataFrame(
            {
                "CATEGORY": ["Cereal", None, "Cereal"],
                "SEG_VALUE_NAME": ["Mainstream", "Value", "Mainstream"],
                "STORE_NUM": ["10", "10", "11"],
                "UPC": ["100", "200", "100"],
                "time_period_index": [5, 5, 6],
                "WEEK_END_DATE": pd.to_datetime(
                    ["2024-02-07", "2024-02-07", "2024-02-14"]
                ),
                "actual_demand": [10.0, 5.0, 12.0],
                "predicted_demand": [9.0, 6.0, 11.0],
                "previous_week_demand": [8.0, 4.0, 10.0],
            }
        )

        groups = compute_group_metrics(
            predictions, ["CATEGORY", "SEG_VALUE_NAME", "STORE_NUM", "UPC"]
        )
        weekly = compute_weekly_metrics(predictions)
        missing_category = groups.loc[
            groups["group_name"].eq("CATEGORY")
            & groups["group_value"].eq("__MISSING__")
        ].iloc[0]

        self.assertEqual(missing_category["n_group_rows"], 1)
        self.assertTrue(missing_category["small_sample_warning"])
        self.assertEqual(weekly["n_rows"].tolist(), [2, 1])
        self.assertEqual(weekly["actual_demand_total"].tolist(), [15.0, 12.0])

    def test_invalid_predictions_are_counted_and_row_misalignment_is_rejected(self):
        metrics = compute_metrics([1.0, 2.0, 3.0], [1.0, np.nan, np.inf])
        self.assertEqual(metrics["n_input_observations"], 3)
        self.assertEqual(metrics["n_observations"], 1)
        self.assertEqual(metrics["n_invalid_predictions"], 2)

        with self.assertRaisesRegex(ValueError, "not row-aligned"):
            compute_metrics(
                pd.Series([1.0], index=[1]),
                pd.Series([1.0], index=[2]),
            )

    def test_missing_saved_features_are_rejected(self):
        model_panel = reconstruct_model_panel(make_panel(), COLUMN_MAPPING)
        metadata = {
            "demand_features": [*FEATURE_METADATA["demand_features"], "MISSING_FEATURE"]
        }
        periods = sorted(
            model_panel.loc[model_panel["lag_unit_sales"].notna(), "time_period_index"]
            .unique()
            .tolist()
        )

        with self.assertRaisesRegex(ValueError, "missing saved demand features"):
            select_test_periods(
                model_panel,
                COLUMN_MAPPING,
                metadata,
                make_saved_split(periods),
                {
                    "split_type": "chronological",
                    "train_fraction": 0.6,
                    "validation_fraction": 0.2,
                    "test_fraction": 0.2,
                },
            )

    def test_incomplete_feature_rows_are_reported_and_excluded(self):
        panel = make_panel(n_weeks=11, products=("100", "200"))
        row_mask = (
            panel["UPC"].eq("100")
            & panel["WEEK_END_DATE"].eq(pd.Timestamp("2024-02-07"))
        )
        panel.loc[row_mask, "DISPLAY"] = np.nan
        model_panel = reconstruct_model_panel(panel, COLUMN_MAPPING)
        periods = sorted(
            model_panel.loc[model_panel["lag_unit_sales"].notna(), "time_period_index"]
            .unique()
            .tolist()
        )

        selected = select_test_periods(
            model_panel,
            COLUMN_MAPPING,
            FEATURE_METADATA,
            make_saved_split(periods),
            {
                "split_type": "chronological",
                "train_fraction": 0.6,
                "validation_fraction": 0.2,
                "test_fraction": 0.2,
            },
        )

        self.assertEqual(
            selected.sample_diagnostics["rows_excluded_for_missing_features"], 1
        )
        self.assertEqual(
            selected.sample_diagnostics["model_sample_rows"], len(panel) - 3
        )

    def test_prediction_uses_saved_feature_order_and_training_inverse(self):
        class FakeModel:
            def predict(self, X):
                return np.array([-1.0, np.log1p(5.0)])

        features = pd.DataFrame(
            {"PRICE": [2.0, 2.1]}, index=pd.Index([10, 11], name="source_row_position")
        )
        metadata = {"demand_features": ["PRICE"]}

        predictions = predict_existing_demand(FakeModel(), features, metadata)

        self.assertEqual(predictions.tolist(), [0.0, 5.0])
        with self.assertRaisesRegex(ValueError, "saved feature order"):
            predict_existing_demand(
                FakeModel(),
                features[["PRICE"]].rename(columns={"PRICE": "OTHER"}),
                metadata,
            )

    def test_prediction_frame_rejects_misaligned_actuals_and_predictions(self):
        rows = pd.DataFrame(
            {
                "UPC": ["100", "100"],
                "STORE_NUM": ["10", "10"],
                "WEEK_END_DATE": pd.to_datetime(["2024-01-03", "2024-01-10"]),
                "time_period_index": [1, 2],
                "UNITS": [10.0, 11.0],
                "lag_unit_sales": [9.0, 10.0],
            },
            index=pd.Index([0, 1], name="source_row_position"),
        )
        features = pd.DataFrame({"PRICE": [2.0, 2.1]}, index=rows.index)
        predictions = pd.Series([10.0, 11.0], index=[1, 0])

        with self.assertRaisesRegex(ValueError, "not row-aligned"):
            build_prediction_frame(
                rows,
                features,
                predictions,
                COLUMN_MAPPING,
            )

    def test_calibration_deciles_report_counts_and_invalid_rows(self):
        predictions = pd.DataFrame(
            {
                "actual_demand": list(range(1, 12)),
                "predicted_demand": [*range(1, 11), np.nan],
                "previous_week_demand": list(range(1, 12)),
            }
        )

        calibration = compute_prediction_calibration(predictions, n_bins=5)

        self.assertEqual(calibration["n_rows"].sum(), 10)
        self.assertEqual(calibration["n_invalid_predictions_in_test"].unique().tolist(), [1])
        self.assertEqual(calibration["prediction_decile"].tolist(), [1, 2, 3, 4, 5])

    def test_notebook_generator_custom_output_preserves_default_notebook(self):
        original_bytes = NOTEBOOK_PATH.read_bytes()
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "nested" / "fresh_backtest.ipynb"
            subprocess.run(
                [
                    sys.executable,
                    str(GENERATOR_PATH),
                    "--output",
                    str(output_path),
                ],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            generated = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(generated["metadata"]["kernelspec"]["name"], "colab")
        self.assertEqual(NOTEBOOK_PATH.read_bytes(), original_bytes)


if __name__ == "__main__":
    unittest.main()

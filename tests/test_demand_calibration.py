import unittest

import numpy as np
import pandas as pd

from scripts.generate_calibration_notebook import build_notebook
from ml.evaluation.demand_calibration import (
    apply_calibration,
    choose_calibration_method,
    compare_prediction_methods,
    compute_calibration_diagnostics,
    DemandCalibrator,
    enforce_nonnegative_demand,
    fit_calibrator,
    validate_calibration_periods,
    validate_period_separation,
)


class DemandCalibrationTests(unittest.TestCase):
    def test_colab_notebook_generator_declares_isolated_chronological_experiment(self):
        notebook = build_notebook()
        self.assertEqual(notebook.metadata.kernelspec.name, "colab")
        self.assertEqual(len(notebook.cells), 28)
        self.assertEqual(
            notebook.metadata.calibration_experiment.train_periods, [1, 108]
        )
        self.assertEqual(
            notebook.metadata.calibration_experiment.validation_periods, [109, 131]
        )
        self.assertEqual(
            notebook.metadata.calibration_experiment.test_periods, [132, 155]
        )
        sources = "\n".join(cell.source for cell in notebook.cells)
        self.assertIn("reports/demand_calibration", sources)
        self.assertIn("test_outcomes_used_for_selection", sources)
        self.assertIn("experimental_train_only_candidate.joblib", sources)

    def test_identity_calibration_preserves_nonnegative_predictions(self):
        calibrator = fit_calibrator("identity", [0.0, 4.0], [1.0, 5.0])

        np.testing.assert_array_equal(
            apply_calibration(calibrator, [0.0, 4.0]),
            np.array([0.0, 4.0]),
        )

    def test_nonnegative_enforcement_clips_and_rejects_nonfinite_values(self):
        np.testing.assert_array_equal(
            enforce_nonnegative_demand([-2.0, 0.0, 3.5]),
            np.array([0.0, 0.0, 3.5]),
        )
        with self.assertRaisesRegex(ValueError, "finite"):
            enforce_nonnegative_demand([1.0, np.inf])

    def test_calibrator_rejects_invalid_coefficients_and_fit_counts(self):
        with self.assertRaisesRegex(ValueError, "slope cannot be negative"):
            DemandCalibrator("affine", intercept=0.0, slope=-1.0, n_fit_observations=2)
        with self.assertRaisesRegex(ValueError, "at least one fit observation"):
            DemandCalibrator("identity", intercept=0.0, slope=1.0, n_fit_observations=0)
        with self.assertRaisesRegex(ValueError, "at least one fit observation"):
            DemandCalibrator("identity", intercept=0.0, slope=1.0, n_fit_observations=1.5)

    def test_additive_calibration_fits_validation_mean_residual(self):
        calibrator = fit_calibrator("additive", [2.0, 4.0, 6.0], [4.0, 6.0, 8.0])

        self.assertEqual(calibrator.intercept, 2.0)
        self.assertEqual(calibrator.slope, 1.0)
        np.testing.assert_array_equal(
            apply_calibration(calibrator, [2.0, 4.0]),
            np.array([4.0, 6.0]),
        )

    def test_affine_calibration_recovers_linear_relationship(self):
        calibrator = fit_calibrator("affine", [2.0, 4.0, 6.0], [5.0, 9.0, 13.0])

        self.assertAlmostEqual(calibrator.intercept, 1.0)
        self.assertAlmostEqual(calibrator.slope, 2.0)
        np.testing.assert_array_equal(
            apply_calibration(calibrator, [1.0, 3.0]),
            np.array([3.0, 7.0]),
        )

    def test_calibration_clips_negative_demand_to_zero(self):
        calibrator = fit_calibrator("additive", [10.0, 10.0], [0.0, 2.0])

        np.testing.assert_array_equal(
            apply_calibration(calibrator, [0.0, 10.0]),
            np.array([0.0, 1.0]),
        )

    def test_diagnostics_report_slope_intercept_ratio_and_bias(self):
        diagnostics = compute_calibration_diagnostics([5.0, 9.0, 13.0], [2.0, 4.0, 6.0])

        self.assertEqual(diagnostics["calibration_intercept"], 1.0)
        self.assertEqual(diagnostics["calibration_slope"], 2.0)
        self.assertAlmostEqual(diagnostics["actual_to_predicted_total_ratio"], 27 / 12)
        self.assertEqual(diagnostics["mean_residual_actual_minus_predicted"], 5.0)

    def test_diagnostics_return_unavailable_slope_for_constant_predictions(self):
        diagnostics = compute_calibration_diagnostics([1.0, 2.0], [0.0, 0.0])

        self.assertIsNone(diagnostics["calibration_slope"])
        self.assertIsNone(diagnostics["calibration_intercept"])
        self.assertIsNone(diagnostics["actual_to_predicted_total_ratio"])

    def test_selection_requires_mae_improvement_without_rmse_degradation(self):
        selected, comparison = choose_calibration_method(
            [2.0, 4.0, 8.0, 12.0],
            {
                "identity": [1.0, 3.0, 7.0, 11.0],
                "additive": [2.0, 4.0, 8.0, 12.0],
                "affine": [0.0, 4.0, 8.0, 16.0],
            },
        )

        self.assertEqual(selected, "additive")
        self.assertEqual(set(comparison["method"]), {"identity", "additive", "affine"})

    def test_selection_falls_back_to_identity_if_candidates_worsen_rmse(self):
        selected, _ = choose_calibration_method(
            [0.0, 0.0, 10.0, 10.0],
            {
                "identity": [1.0, 1.0, 9.0, 9.0],
                "additive": [4.0, 4.0, 12.0, 12.0],
                "affine": [0.0, 0.0, 14.0, 14.0],
            },
        )

        self.assertEqual(selected, "identity")

    def test_compare_rejects_row_misalignment(self):
        with self.assertRaisesRegex(ValueError, "not row-aligned"):
            compare_prediction_methods(
                pd.Series([1.0, 2.0], index=[1, 2]),
                {"identity": pd.Series([1.0, 2.0], index=[2, 1])},
            )

    def test_affine_requires_varying_predictions_and_nonnegative_slope(self):
        with self.assertRaisesRegex(ValueError, "varying predictions"):
            fit_calibrator("affine", [2.0, 2.0], [1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "negative slope"):
            fit_calibrator("affine", [1.0, 2.0], [2.0, 1.0])

    def test_invalid_values_lengths_and_methods_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            fit_calibrator("additive", [1.0, np.nan], [2.0, 3.0])
        with self.assertRaisesRegex(ValueError, "different lengths"):
            fit_calibrator("additive", [1.0], [1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "cannot be negative"):
            fit_calibrator("additive", [1.0], [-1.0])
        with self.assertRaisesRegex(ValueError, "Unsupported calibration method"):
            fit_calibrator("quadratic", [1.0], [1.0])
        with self.assertRaisesRegex(ValueError, "finite"):
            apply_calibration(fit_calibrator("identity", [1.0], [1.0]), [np.inf])

    def test_training_validation_test_periods_must_be_disjoint_and_chronological(self):
        audit = validate_period_separation([1, 2], [3, 4], [5, 6])

        self.assertFalse(audit["training_validation_overlap"])
        self.assertFalse(audit["training_test_overlap"])
        self.assertTrue(audit["test_periods_after_validation"])
        with self.assertRaisesRegex(ValueError, "disjoint"):
            validate_period_separation([1, 2], [2, 3], [4, 5])
        with self.assertRaisesRegex(ValueError, "chronological"):
            validate_period_separation([1, 4], [2, 3], [5, 6])
        with self.assertRaisesRegex(ValueError, "finite integer"):
            validate_period_separation([1, 2.5], [3, 4], [5, 6])
        with self.assertRaisesRegex(ValueError, "integer period"):
            validate_period_separation([True, 2], [3, 4], [5, 6])

    def test_calibration_fit_and_selection_must_partition_validation(self):
        audit = validate_calibration_periods(
            train_periods=[1, 2],
            validation_periods=[3, 4, 5, 6],
            calibration_fit_periods=[3, 4],
            selection_periods=[5, 6],
            test_periods=[7, 8],
        )

        self.assertTrue(audit["calibration_within_validation"])
        self.assertFalse(audit["calibration_test_overlap"])
        with self.assertRaisesRegex(ValueError, "partition validation"):
            validate_calibration_periods(
                [1, 2], [3, 4, 5, 6], [3], [5, 6], [7, 8]
            )
        with self.assertRaisesRegex(ValueError, "finite integer"):
            validate_calibration_periods(
                [1, 2], [3, 4, 5, 6], [3, 4.5], [5, 6], [7, 8]
            )


if __name__ == "__main__":
    unittest.main()

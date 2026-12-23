from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
import pandas as pd


CalibrationMethod = Literal["identity", "additive", "affine"]
_METHOD_ORDER: tuple[CalibrationMethod, ...] = ("identity", "additive", "affine")


@dataclass(frozen=True)
class DemandCalibrator:
    """A validation-fitted affine correction in unit-demand space."""

    method: CalibrationMethod
    intercept: float
    slope: float
    n_fit_observations: int

    def __post_init__(self) -> None:
        if self.method not in _METHOD_ORDER:
            raise ValueError(f"Unsupported calibration method: {self.method!r}.")
        if not np.isfinite(self.intercept) or not np.isfinite(self.slope):
            raise ValueError("Calibration coefficients must be finite.")
        if self.slope < 0:
            raise ValueError("Calibration slope cannot be negative.")
        if (
            isinstance(self.n_fit_observations, (bool, np.bool_))
            or not isinstance(self.n_fit_observations, (int, np.integer))
            or self.n_fit_observations < 1
        ):
            raise ValueError("Calibration requires at least one fit observation.")


def _aligned_demand(
    actual: pd.Series | Sequence[float] | np.ndarray,
    predicted: pd.Series | Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(actual, pd.Series) and isinstance(predicted, pd.Series):
        if not actual.index.equals(predicted.index):
            raise ValueError("Actual and predicted demand are not row-aligned.")
    actual_values = np.asarray(actual, dtype=float).reshape(-1)
    predicted_values = np.asarray(predicted, dtype=float).reshape(-1)
    if actual_values.size != predicted_values.size:
        raise ValueError("Actual and predicted demand have different lengths.")
    if actual_values.size == 0:
        raise ValueError("Calibration requires at least one observation.")
    if not np.isfinite(actual_values).all() or not np.isfinite(predicted_values).all():
        raise ValueError("Calibration inputs must contain only finite values.")
    if (actual_values < 0).any():
        raise ValueError("Actual demand cannot be negative.")
    return actual_values, predicted_values


def _period_tuple(name: str, values: Iterable[int]) -> tuple[int, ...]:
    """Validate an iterable of finite integer-valued chronological periods."""
    result: list[int] = []
    for value in values:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must contain integer period values.")
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain integer period values.") from exc
        if not math.isfinite(numeric) or not numeric.is_integer():
            raise ValueError(f"{name} must contain finite integer period values.")
        result.append(int(numeric))
    return tuple(result)


def validate_period_separation(
    train_periods: Iterable[int],
    validation_periods: Iterable[int],
    test_periods: Iterable[int],
) -> dict[str, object]:
    """Require non-overlapping, strictly chronological train/validation/test periods."""
    split = {
        "train_periods": _period_tuple("train_periods", train_periods),
        "validation_periods": _period_tuple("validation_periods", validation_periods),
        "test_periods": _period_tuple("test_periods", test_periods),
    }
    for name, periods in split.items():
        if not periods:
            raise ValueError(f"{name} cannot be empty.")
        if tuple(sorted(set(periods))) != periods:
            raise ValueError(f"{name} must contain unique sorted periods.")
    train = set(split["train_periods"])
    validation = set(split["validation_periods"])
    test = set(split["test_periods"])
    if train & validation or train & test or validation & test:
        raise ValueError("Training, validation, and test periods must be disjoint.")
    if not (
        max(train) < min(validation)
        and max(validation) < min(test)
    ):
        raise ValueError("Training, validation, and test periods must be chronological.")
    return {
        **split,
        "training_validation_overlap": bool(train & validation),
        "training_test_overlap": bool(train & test),
        "validation_test_overlap": bool(validation & test),
        "test_periods_after_validation": max(validation) < min(test),
    }


def validate_calibration_periods(
    train_periods: Iterable[int],
    validation_periods: Iterable[int],
    calibration_fit_periods: Iterable[int],
    selection_periods: Iterable[int],
    test_periods: Iterable[int],
) -> dict[str, object]:
    """Ensure calibration fitting and method selection partition validation only."""
    split = validate_period_separation(train_periods, validation_periods, test_periods)
    validation = set(split["validation_periods"])
    fit = _period_tuple("calibration_fit_periods", calibration_fit_periods)
    selection = _period_tuple("selection_periods", selection_periods)
    if not fit or not selection:
        raise ValueError("Calibration-fit and selection periods cannot be empty.")
    if tuple(sorted(set(fit))) != fit or tuple(sorted(set(selection))) != selection:
        raise ValueError("Calibration-fit and selection periods must be unique and sorted.")
    if set(fit) & set(selection):
        raise ValueError("Calibration-fit and selection periods must be disjoint.")
    if set(fit) | set(selection) != validation:
        raise ValueError("Calibration-fit and selection periods must partition validation.")
    if max(fit) >= min(selection):
        raise ValueError("Calibration-fit periods must precede selection periods.")
    return {
        **split,
        "calibration_fit_periods": fit,
        "selection_periods": selection,
        "calibration_within_validation": True,
        "calibration_test_overlap": False,
    }


def fit_calibrator(
    method: CalibrationMethod,
    validation_predictions: pd.Series | Sequence[float] | np.ndarray,
    validation_actual: pd.Series | Sequence[float] | np.ndarray,
) -> DemandCalibrator:
    """Fit identity, additive-residual, or affine calibration on validation rows."""
    actual, predicted = _aligned_demand(validation_actual, validation_predictions)
    n_observations = int(actual.size)
    if method == "identity":
        intercept, slope = 0.0, 1.0
    elif method == "additive":
        intercept = float(np.mean(actual - predicted))
        slope = 1.0
    elif method == "affine":
        if n_observations < 2:
            raise ValueError("Affine calibration requires at least two observations.")
        centered_predictions = predicted - predicted.mean()
        denominator = float(np.dot(centered_predictions, centered_predictions))
        if denominator <= np.finfo(float).eps * max(1.0, float(np.dot(predicted, predicted))):
            raise ValueError("Affine calibration requires varying predictions.")
        slope = float(
            np.dot(centered_predictions, actual - actual.mean()) / denominator
        )
        if slope < 0:
            raise ValueError("Affine calibration produced a negative slope.")
        intercept = float(actual.mean() - slope * predicted.mean())
    else:
        raise ValueError(f"Unsupported calibration method: {method!r}.")
    return DemandCalibrator(
        method=method,
        intercept=intercept,
        slope=slope,
        n_fit_observations=n_observations,
    )


def apply_calibration(
    calibrator: DemandCalibrator,
    predictions: pd.Series | Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Apply a fitted calibrator and clip negative demand to zero."""
    values = np.asarray(predictions, dtype=float).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError("Predictions to calibrate must be finite.")
    with np.errstate(over="ignore", invalid="ignore"):
        calibrated = calibrator.intercept + calibrator.slope * values
    if not np.isfinite(calibrated).all():
        raise ValueError("Calibration produced non-finite demand predictions.")
    return enforce_nonnegative_demand(calibrated)


def enforce_nonnegative_demand(
    predictions: pd.Series | Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Return finite demand predictions clipped at zero in unit-demand space."""
    values = np.asarray(predictions, dtype=float).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError("Demand predictions must contain only finite values.")
    return np.maximum(values, 0.0)


def compute_calibration_diagnostics(
    actual: pd.Series | Sequence[float] | np.ndarray,
    predicted: pd.Series | Sequence[float] | np.ndarray,
) -> dict[str, int | float | None]:
    """Compute bias, demand ratio, and the OLS calibration line actual ~ predicted."""
    actual_values, predicted_values = _aligned_demand(actual, predicted)
    centered_predictions = predicted_values - predicted_values.mean()
    denominator = float(np.dot(centered_predictions, centered_predictions))
    if denominator <= np.finfo(float).eps * max(
        1.0, float(np.dot(predicted_values, predicted_values))
    ):
        slope: float | None = None
        intercept: float | None = None
    else:
        slope = float(
            np.dot(centered_predictions, actual_values - actual_values.mean())
            / denominator
        )
        intercept = float(actual_values.mean() - slope * predicted_values.mean())
    predicted_total = float(predicted_values.sum())
    return {
        "n_observations": int(actual_values.size),
        "actual_mean": float(actual_values.mean()),
        "predicted_mean": float(predicted_values.mean()),
        "mean_prediction_bias": float((predicted_values - actual_values).mean()),
        "mean_residual_actual_minus_predicted": float(
            (actual_values - predicted_values).mean()
        ),
        "median_residual_actual_minus_predicted": float(
            np.median(actual_values - predicted_values)
        ),
        "actual_to_predicted_total_ratio": (
            float(actual_values.sum() / predicted_total)
            if predicted_total > 0
            else None
        ),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
    }


def compare_prediction_methods(
    actual: pd.Series | Sequence[float] | np.ndarray,
    predictions_by_method: Mapping[
        str, pd.Series | Sequence[float] | np.ndarray
    ],
) -> pd.DataFrame:
    """Return accuracy and calibration diagnostics for aligned prediction methods."""
    if not predictions_by_method:
        raise ValueError("At least one prediction method is required.")
    rows: list[dict[str, int | float | None | str]] = []
    for method, prediction in predictions_by_method.items():
        actual_method, prediction_values = _aligned_demand(actual, prediction)
        errors = prediction_values - actual_method
        absolute_errors = np.abs(errors)
        actual_total = float(np.abs(actual_method).sum())
        row: dict[str, int | float | None | str] = {
            "method": method,
            "n_observations": int(actual_method.size),
            "mae": float(absolute_errors.mean()),
            "rmse": float(np.sqrt(np.square(errors).mean())),
            "wape": (
                float(absolute_errors.sum() / actual_total)
                if actual_total > 0
                else None
            ),
            "mean_prediction_bias": float(errors.mean()),
            "median_absolute_error": float(np.median(absolute_errors)),
        }
        row.update(compute_calibration_diagnostics(actual_method, prediction_values))
        rows.append(row)
    return pd.DataFrame(rows)


def choose_calibration_method(
    validation_actual: pd.Series | Sequence[float] | np.ndarray,
    validation_predictions: Mapping[str, Sequence[float] | np.ndarray],
) -> tuple[CalibrationMethod, pd.DataFrame]:
    """Choose on validation by MAE, requiring RMSE not to exceed identity RMSE."""
    if "identity" not in validation_predictions:
        raise ValueError("Validation candidates must include identity calibration.")
    unsupported = set(validation_predictions) - set(_METHOD_ORDER)
    if unsupported:
        raise ValueError(f"Unsupported validation candidates: {sorted(unsupported)!r}.")
    comparison = compare_prediction_methods(validation_actual, validation_predictions)
    identity = comparison.loc[comparison["method"].eq("identity")].iloc[0]
    eligible = comparison.loc[
        comparison["mae"].lt(float(identity["mae"]))
        & comparison["rmse"].le(float(identity["rmse"]))
    ].copy()
    if eligible.empty:
        return "identity", comparison
    priority = {method: index for index, method in enumerate(_METHOD_ORDER)}
    eligible["_priority"] = eligible["method"].map(priority)
    selected = eligible.sort_values(
        ["mae", "rmse", "_priority"], kind="mergesort"
    ).iloc[0]["method"]
    return selected, comparison

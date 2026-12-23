from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd


_ROW_POSITION = "__backtest_row_position"
_PERIOD_INDEX = "time_period_index"
_LAG_SALES = "lag_unit_sales"
_LAG_PRICE = "lag_shelf_price"
_SPLIT_KEYS = ("train_periods", "validation_periods", "test_periods")


class Regressor(Protocol):
    def predict(self, X: pd.DataFrame) -> Sequence[float] | np.ndarray: ...


@dataclass(frozen=True)
class TestSelection:
    rows: pd.DataFrame
    features: pd.DataFrame
    split_audit: dict[str, Any]
    sample_diagnostics: dict[str, Any]


def validate_managed_output_directory(
    output_dir: Path,
    expected_filenames: Collection[str],
) -> None:
    """Allow reruns to replace owned outputs, but reject unrelated directory contents."""
    if not output_dir.exists():
        return
    if not output_dir.is_dir():
        raise NotADirectoryError(f"Output path is not a directory: {output_dir}")
    expected = set(expected_filenames)
    unexpected = sorted(
        entry.name
        for entry in output_dir.iterdir()
        if entry.name not in expected or not entry.is_file()
    )
    if unexpected:
        raise FileExistsError(
            f"Output directory contains unmanaged entries: {unexpected!r}"
        )


def _mapped_column(
    column_mapping: Mapping[str, Any],
    field: str,
    *,
    required: bool = True,
) -> str | None:
    value = column_mapping.get(field)
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"Preprocessing configuration has no valid {field!r} column.")
    return value


def _feature_order(feature_metadata: Mapping[str, Any]) -> list[str]:
    features = feature_metadata.get("demand_features")
    if not isinstance(features, Sequence) or isinstance(features, str):
        raise ValueError("Feature metadata must contain an ordered demand_features list.")
    ordered = list(features)
    if not ordered or any(not isinstance(item, str) or not item for item in ordered):
        raise ValueError("Saved demand_features must be non-empty column names.")
    if len(set(ordered)) != len(ordered):
        raise ValueError("Saved demand_features contains duplicate columns.")
    return ordered


def _period_values(values: Any, metadata_key: str) -> tuple[int, ...]:
    if not isinstance(values, Sequence) or isinstance(values, str) or not values:
        raise ValueError(f"Saved demand metrics have no {metadata_key!r}.")
    result: list[int] = []
    for value in values:
        numeric = pd.to_numeric(value, errors="coerce")
        if pd.isna(numeric) or not float(numeric).is_integer():
            raise ValueError(f"Saved {metadata_key!r} contains a non-integer period.")
        result.append(int(numeric))
    if len(set(result)) != len(result):
        raise ValueError(f"Saved {metadata_key!r} contains duplicate periods.")
    if result != sorted(result):
        raise ValueError(f"Saved {metadata_key!r} must be chronologically sorted.")
    return tuple(result)


def reconstruct_model_panel(
    panel: pd.DataFrame,
    column_mapping: Mapping[str, Any],
) -> pd.DataFrame:
    """Recreate the training-time calendar and gap-aware lag features."""
    product_col = _mapped_column(column_mapping, "product_id")
    store_col = _mapped_column(column_mapping, "store_id")
    time_col = _mapped_column(column_mapping, "time_period")
    unit_col = _mapped_column(column_mapping, "unit_sales")
    price_col = _mapped_column(column_mapping, "shelf_price")
    base_price_col = _mapped_column(column_mapping, "base_price", required=False)
    assert product_col is not None
    assert store_col is not None
    assert time_col is not None
    assert unit_col is not None
    assert price_col is not None

    required_columns = [product_col, store_col, time_col, unit_col, price_col]
    missing_columns = [column for column in required_columns if column not in panel]
    if missing_columns:
        raise ValueError(f"Clean panel is missing mapped columns: {missing_columns!r}.")
    if base_price_col and base_price_col not in panel:
        raise ValueError(
            f"Clean panel is missing mapped base-price column {base_price_col!r}."
        )
    if _ROW_POSITION in panel.columns:
        raise ValueError(f"Clean panel uses reserved column {_ROW_POSITION!r}.")

    result = panel.copy()
    result[_ROW_POSITION] = np.arange(len(result), dtype=np.int64)
    result[time_col] = pd.to_datetime(result[time_col], errors="coerce")
    if result[time_col].isna().any():
        bad_count = int(result[time_col].isna().sum())
        raise ValueError(f"Clean panel contains {bad_count} invalid time-period values.")

    for column in (product_col, store_col):
        result[column] = result[column].astype("string").str.strip()
    for column in (unit_col, price_col, base_price_col):
        if column:
            result[column] = pd.to_numeric(result[column], errors="coerce")

    if _PERIOD_INDEX in result.columns:
        period_index = pd.to_numeric(result[_PERIOD_INDEX], errors="coerce")
        if period_index.isna().any() or not np.equal(
            period_index.to_numpy(dtype=float),
            np.floor(period_index.to_numpy(dtype=float)),
        ).all():
            raise ValueError("Saved time_period_index must contain finite integers.")
        result[_PERIOD_INDEX] = period_index.astype(np.int64)
        date_to_period = result[[time_col, _PERIOD_INDEX]].drop_duplicates()
        if date_to_period.groupby(time_col)[_PERIOD_INDEX].nunique().gt(1).any():
            raise ValueError("A date maps to multiple saved time_period_index values.")
        if date_to_period.groupby(_PERIOD_INDEX)[time_col].nunique().gt(1).any():
            raise ValueError("A saved time_period_index maps to multiple dates.")
        ordered_periods = (
            date_to_period.sort_values(time_col)[_PERIOD_INDEX].to_numpy(dtype=np.int64)
        )
        if len(ordered_periods) > 1 and np.any(np.diff(ordered_periods) <= 0):
            raise ValueError("Saved time_period_index is not strictly chronological.")
    else:
        unique_periods = pd.Index(result[time_col].drop_duplicates().sort_values())
        period_lookup = {period: index for index, period in enumerate(unique_periods)}
        result[_PERIOD_INDEX] = result[time_col].map(period_lookup).astype(np.int64)

    result["week_number"] = result[time_col].dt.isocalendar().week.astype(int)
    result["month"] = result[time_col].dt.month
    result["year"] = result[time_col].dt.year

    key_columns = [product_col, store_col, time_col]
    if result.duplicated(key_columns).any():
        raise ValueError("Clean panel has duplicate product-store-week rows.")
    ordered = result.sort_values(key_columns, kind="mergesort").copy()
    grouped = ordered.groupby([product_col, store_col], sort=False)
    previous_sales = grouped[unit_col].shift(1)
    previous_price = grouped[price_col].shift(1)
    previous_period = grouped[_PERIOD_INDEX].shift(1)
    consecutive = ordered[_PERIOD_INDEX].sub(previous_period).eq(1)
    ordered[_LAG_SALES] = previous_sales.where(consecutive)
    ordered[_LAG_PRICE] = previous_price.where(consecutive)

    ordered = ordered.sort_values(_ROW_POSITION, kind="mergesort")
    ordered = ordered.set_index(_ROW_POSITION, drop=True)
    ordered.index.name = "source_row_position"
    return ordered


def select_test_periods(
    model_panel: pd.DataFrame,
    column_mapping: Mapping[str, Any],
    feature_metadata: Mapping[str, Any],
    demand_metrics: Mapping[str, Any],
    training_configuration: Mapping[str, Any],
) -> TestSelection:
    """Select the saved chronological test periods and verify the split metadata."""
    features = _feature_order(feature_metadata)
    missing_features = [column for column in features if column not in model_panel]
    if missing_features:
        raise ValueError(
            "Reconstructed panel is missing saved demand features: "
            f"{missing_features!r}."
        )
    product_col = _mapped_column(column_mapping, "product_id")
    store_col = _mapped_column(column_mapping, "store_id")
    time_col = _mapped_column(column_mapping, "time_period")
    unit_col = _mapped_column(column_mapping, "unit_sales")
    assert product_col is not None
    assert store_col is not None
    assert time_col is not None
    assert unit_col is not None

    if training_configuration.get("split_type") != "chronological":
        raise ValueError("Saved training configuration is not chronological.")
    try:
        train_fraction = float(training_configuration["train_fraction"])
        validation_fraction = float(training_configuration["validation_fraction"])
        test_fraction = float(training_configuration["test_fraction"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Saved training split fractions are incomplete or invalid.") from exc
    if (
        min(train_fraction, validation_fraction, test_fraction) <= 0
        or not math.isclose(
            train_fraction + validation_fraction + test_fraction,
            1.0,
            rel_tol=0.0,
            abs_tol=1e-9,
        )
    ):
        raise ValueError("Saved chronological split fractions must sum to 1.")

    X_all = model_panel.loc[:, features].replace([np.inf, -np.inf], np.nan)
    lag_present = model_panel[_LAG_SALES].notna()
    feature_complete = X_all.notna().all(axis=1)
    model_sample_mask = lag_present & feature_complete
    y_all = pd.to_numeric(model_panel[unit_col], errors="coerce")
    invalid_target = model_sample_mask & ~np.isfinite(y_all.to_numpy(dtype=float))
    if invalid_target.any():
        raise ValueError(
            "Training-eligible rows contain invalid unit-sales targets: "
            f"{int(invalid_target.sum())}."
        )

    model_sample = model_panel.loc[model_sample_mask].copy()
    if model_sample.empty:
        raise ValueError("No complete model-ready rows remain after training-time filters.")
    observed_periods = tuple(
        int(value)
        for value in sorted(model_sample[_PERIOD_INDEX].unique().tolist())
    )
    if not observed_periods:
        raise ValueError("No model-ready time periods were found.")

    saved_splits = {
        key: _period_values(demand_metrics.get(key), key) for key in _SPLIT_KEYS
    }
    split_periods = [
        period for key in _SPLIT_KEYS for period in saved_splits[key]
    ]
    if len(set(split_periods)) != len(split_periods):
        raise ValueError("Saved train, validation, and test periods overlap.")
    if set(split_periods) != set(observed_periods):
        raise ValueError(
            "Saved split periods do not exactly cover reconstructed model-ready "
            "periods."
        )

    train_end = int(len(observed_periods) * train_fraction)
    validation_end = int(len(observed_periods) * (train_fraction + validation_fraction))
    expected_splits = {
        "train_periods": observed_periods[:train_end],
        "validation_periods": observed_periods[train_end:validation_end],
        "test_periods": observed_periods[validation_end:],
    }
    if saved_splits != expected_splits:
        raise ValueError(
            "Saved chronological period lists disagree with the saved fractions "
            "and reconstructed model-ready periods."
        )
    train_periods = set(saved_splits["train_periods"])
    validation_periods = set(saved_splits["validation_periods"])
    test_periods = set(saved_splits["test_periods"])
    if not train_periods or not validation_periods or not test_periods:
        raise ValueError("Saved chronological splits must each contain periods.")
    if (
        train_periods & validation_periods
        or train_periods & test_periods
        or validation_periods & test_periods
    ):
        raise ValueError("Chronological train, validation, and test periods overlap.")
    if not (max(train_periods) < min(validation_periods) < max(validation_periods) < min(test_periods)):
        raise ValueError("Saved test periods are not strictly later than training periods.")

    test_mask = model_sample[_PERIOD_INDEX].isin(test_periods)
    test_rows = model_sample.loc[test_mask].copy()
    X_test = (
        test_rows.loc[:, features]
        .replace([np.inf, -np.inf], np.nan)
        .copy()
    )
    if X_test.isna().any().any():
        raise ValueError("Selected test rows contain missing saved demand features.")
    if test_rows.index.has_duplicates:
        raise ValueError("Selected test rows do not have unique source-row identities.")
    if set(test_rows[_PERIOD_INDEX].unique()) & train_periods:
        raise AssertionError("Training periods leaked into the selected test rows.")

    sample_diagnostics: dict[str, Any] = {
        "panel_rows": int(len(model_panel)),
        "rows_with_lag": int(lag_present.sum()),
        "rows_with_complete_features": int((lag_present & feature_complete).sum()),
        "rows_excluded_for_missing_features": int((lag_present & ~feature_complete).sum()),
        "rows_without_previous_week_lag": int((~lag_present).sum()),
        "invalid_targets_in_model_sample": 0,
        "model_sample_rows": int(len(model_sample)),
        "test_rows": int(len(test_rows)),
    }
    split_audit: dict[str, Any] = {
        **{key: list(value) for key, value in saved_splits.items()},
        "model_periods": list(observed_periods),
        "training_test_overlap": bool(train_periods & test_periods),
        "validation_test_overlap": bool(validation_periods & test_periods),
        "test_periods_after_training": max(train_periods) < min(test_periods),
        "n_model_periods": len(observed_periods),
        "n_train_rows": int(model_sample[_PERIOD_INDEX].isin(train_periods).sum()),
        "n_validation_rows": int(model_sample[_PERIOD_INDEX].isin(validation_periods).sum()),
        "n_test_rows": int(len(test_rows)),
    }
    return TestSelection(
        rows=test_rows,
        features=X_test,
        split_audit=split_audit,
        sample_diagnostics=sample_diagnostics,
    )


def predict_existing_demand(
    model: Regressor,
    features: pd.DataFrame,
    feature_metadata: Mapping[str, Any],
) -> pd.Series:
    """Predict log1p demand and apply the training-time expm1/clipping inverse."""
    expected_features = _feature_order(feature_metadata)
    if list(features.columns) != expected_features:
        raise ValueError(
            "Prediction feature columns do not match saved feature order: "
            f"expected {expected_features!r}, found {list(features.columns)!r}."
        )
    if features.index.has_duplicates:
        raise ValueError("Prediction features must retain unique row identities.")
    saved_model_features = getattr(model, "feature_names_in_", None)
    if saved_model_features is not None and list(saved_model_features) != expected_features:
        raise ValueError("Loaded demand model feature order disagrees with metadata.")
    raw_predictions = np.asarray(model.predict(features), dtype=float).reshape(-1)
    if raw_predictions.size != len(features):
        raise ValueError(
            "Demand model returned a prediction count that does not match test rows."
        )
    with np.errstate(over="ignore", invalid="ignore"):
        predictions = np.maximum(np.expm1(raw_predictions), 0.0)
    return pd.Series(predictions, index=features.index, name="predicted_demand")


def build_prediction_frame(
    test_rows: pd.DataFrame,
    test_features: pd.DataFrame,
    predictions: pd.Series,
    column_mapping: Mapping[str, Any],
) -> pd.DataFrame:
    """Combine predictions with aligned actuals, previous-week baseline and context."""
    if not test_rows.index.equals(test_features.index):
        raise ValueError("Test features are not row-aligned with test observations.")
    if not test_rows.index.equals(predictions.index):
        raise ValueError("Predictions are not row-aligned with test observations.")
    product_col = _mapped_column(column_mapping, "product_id")
    store_col = _mapped_column(column_mapping, "store_id")
    time_col = _mapped_column(column_mapping, "time_period")
    unit_col = _mapped_column(column_mapping, "unit_sales")
    category_col = _mapped_column(column_mapping, "product_category", required=False)
    segment_col = _mapped_column(column_mapping, "store_category", required=False)
    assert product_col is not None
    assert store_col is not None
    assert time_col is not None
    assert unit_col is not None

    context_columns = [
        column
        for column in (
            product_col,
            store_col,
            category_col,
            segment_col,
            time_col,
            _PERIOD_INDEX,
        )
        if column is not None and column in test_rows.columns
    ]
    result = test_rows.loc[:, context_columns].copy()
    result.insert(0, "row_position", test_rows.index.to_numpy(dtype=np.int64))
    result["actual_demand"] = pd.to_numeric(
        test_rows[unit_col], errors="coerce"
    ).to_numpy(dtype=float)
    result["predicted_demand"] = predictions.to_numpy(dtype=float)
    result["previous_week_demand"] = pd.to_numeric(
        test_rows[_LAG_SALES], errors="coerce"
    ).to_numpy(dtype=float)
    finite_predictions = np.isfinite(result["predicted_demand"].to_numpy(dtype=float))
    result["residual"] = np.where(
        finite_predictions,
        result["actual_demand"] - result["predicted_demand"],
        np.nan,
    )
    result["previous_week_residual"] = (
        result["actual_demand"] - result["previous_week_demand"]
    )
    return result.reset_index(drop=True)


def compute_metrics(
    actual: pd.Series | Sequence[float] | np.ndarray,
    predicted: pd.Series | Sequence[float] | np.ndarray,
) -> dict[str, int | float | None]:
    """Compute descriptive point-prediction metrics and count invalid predictions."""
    if isinstance(actual, pd.Series) and isinstance(predicted, pd.Series):
        if not actual.index.equals(predicted.index):
            raise ValueError("Actual and predicted Series are not row-aligned.")
    actual_values = np.asarray(actual, dtype=float).reshape(-1)
    predicted_values = np.asarray(predicted, dtype=float).reshape(-1)
    if actual_values.size != predicted_values.size:
        raise ValueError("Actual and predicted values have different lengths.")
    if not np.isfinite(actual_values).all():
        raise ValueError("Actual demand contains missing or non-finite values.")

    valid_predictions = np.isfinite(predicted_values)
    invalid_count = int((~valid_predictions).sum())
    valid_actual = actual_values[valid_predictions]
    valid_predicted = predicted_values[valid_predictions]
    if valid_actual.size == 0:
        return {
            "n_input_observations": int(actual_values.size),
            "n_observations": 0,
            "n_invalid_predictions": invalid_count,
            "mae": None,
            "rmse": None,
            "wape": None,
            "mean_prediction_bias": None,
            "median_absolute_error": None,
        }

    errors = valid_predicted - valid_actual
    absolute_errors = np.abs(errors)
    denominator = float(np.abs(valid_actual).sum())
    return {
        "n_input_observations": int(actual_values.size),
        "n_observations": int(valid_actual.size),
        "n_invalid_predictions": invalid_count,
        "mae": float(absolute_errors.mean()),
        "rmse": float(np.sqrt(np.square(errors).mean())),
        "wape": (
            float(absolute_errors.sum() / denominator) if denominator > 0 else None
        ),
        "mean_prediction_bias": float(errors.mean()),
        "median_absolute_error": float(np.median(absolute_errors)),
    }


def compare_to_previous_week(
    predictions: pd.DataFrame,
) -> dict[str, dict[str, int | float | None]]:
    """Compare model metrics with the actual previous-week-sales baseline."""
    required = ("actual_demand", "predicted_demand", "previous_week_demand")
    missing = [column for column in required if column not in predictions]
    if missing:
        raise ValueError(f"Prediction table is missing columns: {missing!r}.")
    actual = predictions["actual_demand"]
    model_metrics = compute_metrics(actual, predictions["predicted_demand"])
    baseline_metrics = compute_metrics(actual, predictions["previous_week_demand"])
    comparison: dict[str, int | float | None] = {}
    for name in ("mae", "rmse", "wape"):
        model_value = model_metrics[name]
        baseline_value = baseline_metrics[name]
        comparison[f"{name}_model_minus_baseline"] = (
            float(model_value - baseline_value)
            if model_value is not None and baseline_value is not None
            else None
        )
    return {
        "lightgbm": model_metrics,
        "previous_week_baseline": baseline_metrics,
        "comparison": comparison,
    }


def compare_to_saved_metrics(
    overall_metrics: Mapping[str, Any],
    saved_metrics: Mapping[str, Any],
    tolerances: Mapping[str, float] | None = None,
) -> dict[str, dict[str, float | bool | None]]:
    """Report differences from the saved test metrics without changing either."""
    allowed = tolerances or {"MAE": 0.01, "RMSE": 0.02, "WAPE": 0.001}
    current = overall_metrics.get("lightgbm", {})
    comparison: dict[str, dict[str, float | bool | None]] = {}
    for saved_name, current_name in (("MAE", "mae"), ("RMSE", "rmse"), ("WAPE", "wape")):
        expected = saved_metrics.get(saved_name)
        observed = current.get(current_name)
        if expected is None or observed is None:
            comparison[saved_name] = {
                "saved": None if expected is None else float(expected),
                "reconstructed": None if observed is None else float(observed),
                "absolute_difference": None,
                "within_tolerance": None,
            }
            continue
        expected_value = float(expected)
        observed_value = float(observed)
        difference = abs(observed_value - expected_value)
        comparison[saved_name] = {
            "saved": expected_value,
            "reconstructed": observed_value,
            "absolute_difference": difference,
            "within_tolerance": difference <= float(allowed[saved_name]),
        }
    return comparison


def compute_group_metrics(
    predictions: pd.DataFrame,
    group_columns: Sequence[str],
    *,
    small_group_threshold: int = 30,
) -> pd.DataFrame:
    """Compute descriptive model/baseline metrics by each requested segment."""
    if small_group_threshold < 1:
        raise ValueError("small_group_threshold must be positive.")
    rows: list[dict[str, Any]] = []
    for column in group_columns:
        if column not in predictions:
            raise ValueError(f"Prediction table has no grouping column {column!r}.")
        grouped = predictions.copy()
        grouped["_group_value"] = (
            grouped[column].astype("string").fillna("__MISSING__")
        )
        for group_value, group in grouped.groupby(
            "_group_value", sort=True, dropna=False
        ):
            model = compute_metrics(group["actual_demand"], group["predicted_demand"])
            baseline = compute_metrics(
                group["actual_demand"], group["previous_week_demand"]
            )
            result: dict[str, Any] = {
                "group_name": column,
                "group_value": str(group_value),
                "n_group_rows": int(len(group)),
                "small_sample_warning": len(group) < small_group_threshold,
            }
            result.update({f"lightgbm_{key}": value for key, value in model.items()})
            result.update({f"previous_week_{key}": value for key, value in baseline.items()})
            rows.append(result)
    return pd.DataFrame(rows)


def compute_weekly_metrics(
    predictions: pd.DataFrame,
    *,
    period_column: str = _PERIOD_INDEX,
    date_column: str = "WEEK_END_DATE",
) -> pd.DataFrame:
    """Compute weekly model/baseline metrics and actual/predicted demand totals."""
    for column in (
        period_column,
        date_column,
        "actual_demand",
        "predicted_demand",
        "previous_week_demand",
    ):
        if column not in predictions:
            raise ValueError(f"Prediction table has no required column {column!r}.")
    rows: list[dict[str, Any]] = []
    for period, group in predictions.groupby(period_column, sort=True, dropna=False):
        model = compute_metrics(group["actual_demand"], group["predicted_demand"])
        baseline = compute_metrics(
            group["actual_demand"], group["previous_week_demand"]
        )
        predicted = group["predicted_demand"].to_numpy(dtype=float)
        baseline_values = group["previous_week_demand"].to_numpy(dtype=float)
        result: dict[str, Any] = {
            "time_period_index": int(period),
            "week_end_date": pd.to_datetime(group[date_column].iloc[0]).isoformat(),
            "n_rows": int(len(group)),
            "actual_demand_total": float(group["actual_demand"].sum()),
            "predicted_demand_total": (
                float(predicted.sum()) if np.isfinite(predicted).all() else None
            ),
            "previous_week_demand_total": (
                float(baseline_values.sum())
                if np.isfinite(baseline_values).all()
                else None
            ),
        }
        result.update({f"lightgbm_{key}": value for key, value in model.items()})
        result.update({f"previous_week_{key}": value for key, value in baseline.items()})
        rows.append(result)
    return pd.DataFrame(rows)


def compute_prediction_calibration(
    predictions: pd.DataFrame,
    *,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Summarize actual and predicted demand in deterministic prediction deciles."""
    if n_bins < 1:
        raise ValueError("n_bins must be positive.")
    required = ("actual_demand", "predicted_demand", "previous_week_demand")
    missing = [column for column in required if column not in predictions]
    if missing:
        raise ValueError(f"Prediction table is missing columns: {missing!r}.")
    frame = predictions.copy()
    valid = np.isfinite(frame["predicted_demand"].to_numpy(dtype=float))
    invalid_count = int((~valid).sum())
    frame = frame.loc[valid].copy()
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "prediction_decile",
                "n_rows",
                "actual_demand_mean",
                "predicted_demand_mean",
                "actual_demand_total",
                "predicted_demand_total",
                "lightgbm_mae",
                "lightgbm_wape",
                "n_invalid_predictions_in_test",
            ]
        )

    rank = frame["predicted_demand"].rank(method="first", pct=True)
    frame["prediction_decile"] = np.minimum(
        np.ceil(rank.to_numpy(dtype=float) * n_bins), n_bins
    ).astype(int)
    rows: list[dict[str, Any]] = []
    for decile, group in frame.groupby("prediction_decile", sort=True):
        metrics = compute_metrics(group["actual_demand"], group["predicted_demand"])
        rows.append(
            {
                "prediction_decile": int(decile),
                "n_rows": int(len(group)),
                "actual_demand_mean": float(group["actual_demand"].mean()),
                "predicted_demand_mean": float(group["predicted_demand"].mean()),
                "actual_demand_total": float(group["actual_demand"].sum()),
                "predicted_demand_total": float(group["predicted_demand"].sum()),
                "previous_week_demand_mean": float(
                    group["previous_week_demand"].mean()
                ),
                "lightgbm_mae": metrics["mae"],
                "lightgbm_wape": metrics["wape"],
                "n_invalid_predictions_in_test": invalid_count,
            }
        )
    return pd.DataFrame(rows)

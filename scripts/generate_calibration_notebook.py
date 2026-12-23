"""Generate the Colab demand-bias diagnosis and calibration experiment notebook."""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "DP_04_Demand_Calibration.ipynb"
BACKTESTING_MODULE_PATH = PROJECT_ROOT / "ml" / "evaluation" / "demand_backtesting.py"
CALIBRATION_MODULE_PATH = PROJECT_ROOT / "ml" / "evaluation" / "demand_calibration.py"


def build_notebook():
    """Build a self-contained Colab notebook using the project's saved artifacts."""
    notebook = nbf.v4.new_notebook()
    notebook.metadata = {
        "kernelspec": {
            "display_name": "Colab",
            "language": "python",
            "name": "colab",
        },
        "language_info": {"name": "python", "version": "3"},
        "colab": {"name": NOTEBOOK_PATH.name},
    }

    def markdown(source: str) -> None:
        notebook.cells.append(nbf.v4.new_markdown_cell(source))

    def code(source: str) -> None:
        notebook.cells.append(nbf.v4.new_code_cell(source))

    markdown(
        """# DP_04 — Demand Bias Diagnostics and Calibration Experiment

This notebook uses the **existing saved DP_03 test predictions** to diagnose
systematic demand underprediction. It then fits a distinct experimental
LightGBM candidate on periods 1–108 only, uses validation periods 109–131 to
fit and select a simple calibration, and evaluates the frozen choice once on
periods 132–155.

The original saved LightGBM model, DP_03 predictions, previous-week baseline,
training metrics, DML results, and earlier notebook outputs are read-only.
Nothing in this experiment promotes or replaces the original model.

The evaluation remains historical and conditional: realized same-week price
and promotion fields are among the predictors. It is not necessarily an
unconditional future forecast. Residual patterns are descriptive and do not
establish causes, causal price effects, policy lift, or profit improvement."""
    )

    markdown(
        """## 1. Connect to Google Colab and mount the existing Drive project

Run this notebook with the hosted Google Colab runtime. The notebook stops
when Colab is unavailable; it does not fall back to local data or retrain the
original model."""
    )
    code(
        """import sys

try:
    import google.colab
    from google.colab import drive
except ImportError as exc:
    raise RuntimeError(
        "Connect DP_04 to the Google Colab hosted runtime. Local Python is not supported."
    ) from exc

print("Google Colab runtime confirmed.")
print("Python:", sys.version.split()[0])
drive.mount("/content/drive", force_remount=False)
print("Google Drive mounted.")"""
    )

    markdown(
        """## 2. Load the existing real panel, original model metadata, and DP_03 outputs

The saved test predictions are the untouched benchmark. Their actual outcomes
are used only for diagnosis and final reporting—not to fit or choose a
calibration method. DP_03 output files are never written by this notebook."""
    )
    code(
        """from pathlib import Path
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from lightgbm import LGBMRegressor
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROJECT_DRIVE = Path("/content/drive/MyDrive/Dynamic_Pricing_DP")
PANEL_PATH = (
    PROJECT_DRIVE / "datasets" / "processed" / "clean_product_store_week_panel.parquet"
)
DEMAND_MODEL_PATH = (
    PROJECT_DRIVE / "artifacts" / "demand_model" / "lightgbm_demand.joblib"
)
FEATURE_METADATA_PATH = (
    PROJECT_DRIVE / "artifacts" / "evaluation" / "feature_column_metadata.joblib"
)
PREPROCESSING_PATH = (
    PROJECT_DRIVE / "metadata" / "preprocessing_configuration.joblib"
)
DEMAND_METRICS_PATH = (
    PROJECT_DRIVE / "artifacts" / "evaluation" / "demand_metrics.json"
)
TRAINING_CONFIGURATION_PATH = (
    PROJECT_DRIVE / "metadata" / "training_configuration.joblib"
)
BACKTEST_DIR = PROJECT_DRIVE / "reports" / "demand_backtesting"
ORIGINAL_TEST_PREDICTIONS_PATH = BACKTEST_DIR / "test_predictions.parquet"
ORIGINAL_BACKTEST_METRICS_PATH = BACKTEST_DIR / "overall_metrics.json"
OUTPUT_DIR = PROJECT_DRIVE / "reports" / "demand_calibration"

required_paths = [
    PANEL_PATH,
    DEMAND_MODEL_PATH,
    FEATURE_METADATA_PATH,
    PREPROCESSING_PATH,
    DEMAND_METRICS_PATH,
    TRAINING_CONFIGURATION_PATH,
    ORIGINAL_TEST_PREDICTIONS_PATH,
    ORIGINAL_BACKTEST_METRICS_PATH,
]
missing_paths = [str(path) for path in required_paths if not path.is_file()]
if missing_paths:
    raise FileNotFoundError(
        "Required saved training/backtesting files are missing:\\n- "
        + "\\n- ".join(missing_paths)
    )

panel = pd.read_parquet(PANEL_PATH)
demand_model = joblib.load(DEMAND_MODEL_PATH)  # Read-only benchmark; never fit or dump it.
feature_metadata = joblib.load(FEATURE_METADATA_PATH)
column_mapping = joblib.load(PREPROCESSING_PATH)
demand_metrics = json.loads(DEMAND_METRICS_PATH.read_text(encoding="utf-8"))
training_configuration = joblib.load(TRAINING_CONFIGURATION_PATH)
original_test_predictions = pd.read_parquet(ORIGINAL_TEST_PREDICTIONS_PATH)
original_backtest_metrics = json.loads(
    ORIGINAL_BACKTEST_METRICS_PATH.read_text(encoding="utf-8")
)

feature_order = list(feature_metadata["demand_features"])
print("Clean panel rows:", len(panel))
print("Saved model type:", type(demand_model).__name__)
print("Saved feature count:", len(feature_order))
print("Saved train/validation/test periods:", [
    (values[0], values[-1], len(values))
    for values in (
        demand_metrics["train_periods"],
        demand_metrics["validation_periods"],
        demand_metrics["test_periods"],
    )
])
print("Existing DP_03 test prediction rows:", len(original_test_predictions))
print("Existing DP_03 output directory:", BACKTEST_DIR)
print("New calibration output directory:", OUTPUT_DIR)"""
    )

    markdown(
        """## 3. Load the tested feature-reconstruction and calibration utilities

The following cells embed the exact project modules at notebook-generation
time. This keeps the Colab notebook reproducible without requiring a Git clone
or changing the Drive artifacts."""
    )
    code(BACKTESTING_MODULE_PATH.read_text(encoding="utf-8"))
    code(CALIBRATION_MODULE_PATH.read_text(encoding="utf-8"))

    markdown(
        """## 4. Reconstruct the saved model-ready sample and verify the original test rows

This reproduces DP_03's row filters, feature order, chronological boundaries,
and source-row identities. The original Parquet predictions must align exactly
with periods 132–155 before any experiment proceeds."""
    )
    code(
        """model_panel = reconstruct_model_panel(panel, column_mapping)
test_selection = select_test_periods(
    model_panel,
    column_mapping,
    feature_metadata,
    demand_metrics,
    training_configuration,
)

unit_column = column_mapping["unit_sales"]
time_column = column_mapping["time_period"]
product_column = column_mapping["product_id"]
store_column = column_mapping["store_id"]
category_column = column_mapping.get("product_category")
store_segment_column = column_mapping.get("store_category")
if not category_column or not store_segment_column:
    raise ValueError("Saved column mapping must include product category and store segment.")

X_all = model_panel.loc[:, feature_order].replace([np.inf, -np.inf], np.nan)
eligible_mask = model_panel["lag_unit_sales"].notna() & X_all.notna().all(axis=1)
model_sample = model_panel.loc[eligible_mask].copy()
X_model = X_all.loc[eligible_mask].copy()
y_model = pd.Series(
    pd.to_numeric(model_sample[unit_column], errors="raise").to_numpy(dtype=float),
    index=model_sample.index,
    name="actual_demand",
)

train_periods = tuple(int(value) for value in demand_metrics["train_periods"])
validation_periods = tuple(int(value) for value in demand_metrics["validation_periods"])
test_periods = tuple(int(value) for value in demand_metrics["test_periods"])
split_audit = validate_period_separation(train_periods, validation_periods, test_periods)
if train_periods != tuple(range(1, 109)):
    raise ValueError("Expected the saved training periods to be exactly 1–108.")
if validation_periods != tuple(range(109, 132)):
    raise ValueError("Expected the saved validation periods to be exactly 109–131.")
if test_periods != tuple(range(132, 156)):
    raise ValueError("Expected the saved test periods to be exactly 132–155.")
if len(panel) != 524_931 or len(model_sample) != 482_901:
    raise ValueError(
        f"Unexpected panel/model sample size: {len(panel):,}/{len(model_sample):,}."
    )

train_mask = model_sample["time_period_index"].isin(train_periods)
validation_mask = model_sample["time_period_index"].isin(validation_periods)
test_rows = test_selection.rows.copy()
X_train = X_model.loc[train_mask].copy()
X_validation = X_model.loc[validation_mask].copy()
X_test = test_selection.features.copy()
y_train = y_model.loc[train_mask].copy()
y_validation = y_model.loc[validation_mask].copy()
y_test = y_model.loc[test_rows.index].copy()

if not X_train.index.equals(y_train.index) or not X_validation.index.equals(y_validation.index):
    raise ValueError("Training or validation features and outcomes are misaligned.")
if not X_test.index.equals(y_test.index):
    raise ValueError("Candidate test features and actual outcomes are misaligned.")
if len(X_test) != len(original_test_predictions):
    raise ValueError("Reconstructed test rows do not match saved DP_03 prediction count.")

original_indexed = original_test_predictions.set_index("row_position", verify_integrity=True)
if set(original_indexed.index) != set(test_rows.index):
    raise ValueError("Saved DP_03 predictions do not match reconstructed test row identities.")
original_test_frame = original_indexed.loc[test_rows.index].copy()
original_test_frame["row_position"] = original_test_frame.index.to_numpy(dtype=np.int64)
if not np.array_equal(
    original_test_frame["actual_demand"].to_numpy(dtype=float),
    y_test.to_numpy(dtype=float),
):
    raise ValueError("Saved DP_03 actual demand differs from reconstructed test outcomes.")
if not np.array_equal(
    original_test_frame["previous_week_demand"].to_numpy(dtype=float),
    test_rows["lag_unit_sales"].to_numpy(dtype=float),
):
    raise ValueError("Saved previous-week baseline differs from reconstructed lag values.")
if not np.isfinite(original_test_frame["predicted_demand"].to_numpy(dtype=float)).all():
    raise ValueError("Saved DP_03 predictions contain non-finite values; investigate first.")

persisted_overall_metrics = original_backtest_metrics.get("overall_metrics", {})
if not {"lightgbm", "previous_week_baseline"}.issubset(persisted_overall_metrics):
    raise ValueError("DP_03 overall_metrics.json is missing saved model/baseline metrics.")
original_saved_benchmark_metrics = compute_metrics(
    original_test_frame["actual_demand"], original_test_frame["predicted_demand"]
)
saved_previous_week_metrics = compute_metrics(
    original_test_frame["actual_demand"], original_test_frame["previous_week_demand"]
)
benchmark_metric_keys = (
    "mae", "rmse", "wape", "mean_prediction_bias", "median_absolute_error"
)
for metric_key in benchmark_metric_keys:
    for method_name, current_values in (
        ("lightgbm", original_saved_benchmark_metrics),
        ("previous_week_baseline", saved_previous_week_metrics),
    ):
        saved_value = persisted_overall_metrics[method_name].get(metric_key)
        current_value = current_values.get(metric_key)
        if saved_value is None or current_value is None:
            if saved_value is not current_value:
                raise ValueError(
                    f"DP_03 {method_name} {metric_key} availability changed."
                )
        elif not np.isclose(float(saved_value), float(current_value), rtol=0.0, atol=1e-10):
            raise ValueError(
                f"DP_03 {method_name} {metric_key} does not reproduce: "
                f"saved={saved_value}, reconstructed={current_value}."
            )
saved_training_metric_reproduction = compare_to_saved_metrics(
    {"lightgbm": original_saved_benchmark_metrics}, demand_metrics
)
saved_training_metric_reproduction_passed = all(
    result.get("within_tolerance") is True
    for result in saved_training_metric_reproduction.values()
)
if not saved_training_metric_reproduction_passed:
    raise ValueError(
        "Reconstructed original DP_03 predictions no longer reproduce the "
        "saved DP_01 MAE/RMSE/WAPE within the backtest tolerances."
    )
if original_backtest_metrics.get("metric_reproduction_within_tolerance") is not True:
    raise ValueError("Saved DP_03 benchmark JSON does not record successful metric reproduction.")

for context_column in (category_column, store_segment_column, store_column, product_column, time_column):
    if context_column not in original_test_frame.columns:
        original_test_frame[context_column] = test_rows[context_column].to_numpy()
original_test_frame["time_period_index"] = test_rows["time_period_index"].to_numpy(dtype=int)
original_test_frame["residual"] = (
    original_test_frame["actual_demand"] - original_test_frame["predicted_demand"]
)
original_test_frame["absolute_error"] = original_test_frame["residual"].abs()

print("Model-ready rows:", len(model_sample))
print("Training rows (periods 1–108):", len(X_train))
print("Validation rows (periods 109–131):", len(X_validation))
print("Untouched DP_03 test rows (periods 132–155):", len(original_test_frame))
if len(original_test_frame) != 73_266:
    raise ValueError(f"Unexpected saved test observation count: {len(original_test_frame):,}.")
print("Split audit:", split_audit)
print("Saved DP_03 LightGBM/previous-week metrics reproduced exactly:", benchmark_metric_keys)
print("Original training metric reproduction audit:", saved_training_metric_reproduction)
print("Original training metric reproduction passed:", saved_training_metric_reproduction_passed)
print("Saved test row identities and actual/baseline alignment: verified")"""
    )

    markdown(
        """## 5. Diagnose the original saved model's underprediction

Residual is defined as `actual_demand − predicted_demand`; positive values
therefore indicate underprediction. Every group summary includes its sample
count. Store and UPC rows are descriptive even when individual groups are
small; `small_sample_warning` flags groups below 30 observations."""
    )
    code(
        """def summarize_bias_groups(
    frame: pd.DataFrame,
    column: str,
    diagnostic_level: str,
    *,
    small_group_threshold: int = 30,
) -> pd.DataFrame:
    if column not in frame.columns:
        raise ValueError(f"Missing diagnostic grouping column: {column!r}")
    rows = []
    labels = frame[column].astype("string").fillna("__MISSING__")
    for value, row_index in labels.groupby(labels, sort=True).groups.items():
        group = frame.loc[row_index]
        actual = group["actual_demand"].to_numpy(dtype=float)
        predicted = group["predicted_demand"].to_numpy(dtype=float)
        residual = actual - predicted
        metrics = compute_metrics(actual, predicted)
        calibration = compute_calibration_diagnostics(actual, predicted)
        rows.append({
            "diagnostic_level": diagnostic_level,
            "group_name": column,
            "group_value": str(value),
            "n_rows": int(len(group)),
            "small_sample_warning": bool(len(group) < small_group_threshold),
            "actual_demand_mean": float(actual.mean()),
            "predicted_demand_mean": float(predicted.mean()),
            "mean_residual_actual_minus_predicted": float(residual.mean()),
            "median_residual_actual_minus_predicted": float(np.median(residual)),
            "underprediction_share": float(np.mean(residual > 0)),
            "residual_p05": float(np.quantile(residual, 0.05)),
            "residual_p95": float(np.quantile(residual, 0.95)),
            "max_absolute_error": float(np.max(np.abs(residual))),
            "actual_to_predicted_total_ratio": calibration["actual_to_predicted_total_ratio"],
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
            "wape": metrics["wape"],
            "calibration_intercept": calibration["calibration_intercept"],
            "calibration_slope": calibration["calibration_slope"],
        })
    return pd.DataFrame(rows)


def summarize_prediction_deciles(
    frame: pd.DataFrame,
    prediction_column: str,
    method_name: str,
    *,
    n_bins: int = 10,
) -> pd.DataFrame:
    work = frame[["actual_demand", prediction_column]].copy()
    work["prediction"] = work[prediction_column].to_numpy(dtype=float)
    work["prediction_decile"] = np.minimum(
        np.ceil(work["prediction"].rank(method="first", pct=True).to_numpy() * n_bins),
        n_bins,
    ).astype(int)
    rows = []
    for decile, group in work.groupby("prediction_decile", sort=True):
        residual = group["actual_demand"] - group["prediction"]
        rows.append({
            "diagnostic_level": "prediction_decile",
            "method": method_name,
            "prediction_decile": int(decile),
            "n_rows": int(len(group)),
            "actual_demand_mean": float(group["actual_demand"].mean()),
            "predicted_demand_mean": float(group["prediction"].mean()),
            "mean_residual_actual_minus_predicted": float(residual.mean()),
            "median_residual_actual_minus_predicted": float(residual.median()),
            "underprediction_share": float((residual > 0).mean()),
        })
    return pd.DataFrame(rows)


group_diagnostics = pd.concat(
    [
        summarize_bias_groups(original_test_frame, category_column, "category"),
        summarize_bias_groups(original_test_frame, store_segment_column, "store_segment"),
        summarize_bias_groups(original_test_frame, store_column, "store"),
        summarize_bias_groups(original_test_frame, product_column, "UPC"),
        summarize_bias_groups(original_test_frame, "time_period_index", "week"),
    ],
    ignore_index=True,
)

weekly_diagnostics = compute_weekly_metrics(
    original_test_frame,
    period_column="time_period_index",
    date_column=time_column,
)
weekly_bias = weekly_diagnostics[[
    "time_period_index", "week_end_date", "n_rows", "actual_demand_total",
    "predicted_demand_total", "lightgbm_mean_prediction_bias", "lightgbm_mae",
    "lightgbm_rmse", "lightgbm_wape",
]].copy()
weekly_bias["diagnostic_level"] = "week"
weekly_bias["mean_residual_actual_minus_predicted"] = -weekly_bias[
    "lightgbm_mean_prediction_bias"
]

original_deciles = summarize_prediction_deciles(
    original_test_frame, "predicted_demand", "original_saved_lightgbm"
)
actual_rank_frame = original_test_frame.copy()
actual_rank_frame["actual_demand_decile"] = np.minimum(
    np.ceil(
        actual_rank_frame["actual_demand"].rank(method="first", pct=True).to_numpy() * 10
    ),
    10,
).astype(int)
actual_demand_deciles = actual_rank_frame.groupby("actual_demand_decile").agg(
    n_rows=("actual_demand", "size"),
    actual_demand_mean=("actual_demand", "mean"),
    predicted_demand_mean=("predicted_demand", "mean"),
    mean_residual_actual_minus_predicted=("residual", "mean"),
    median_residual_actual_minus_predicted=("residual", "median"),
).reset_index()
actual_demand_deciles.insert(0, "diagnostic_level", "actual_demand_decile")

residual = original_test_frame["residual"].to_numpy(dtype=float)
actual = original_test_frame["actual_demand"].to_numpy(dtype=float)
predicted = original_test_frame["predicted_demand"].to_numpy(dtype=float)
original_calibration = compute_calibration_diagnostics(actual, predicted)
original_accuracy = compute_metrics(actual, predicted)
residual_summary = {
    "n_observations": int(len(residual)),
    "mean_residual_actual_minus_predicted": float(np.mean(residual)),
    "median_residual_actual_minus_predicted": float(np.median(residual)),
    "residual_std": float(np.std(residual, ddof=1)),
    "residual_quantiles": {
        str(q): float(np.quantile(residual, q)) for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
    },
    "underprediction_share": float(np.mean(residual > 0)),
    "overprediction_share": float(np.mean(residual < 0)),
    "zero_residual_share": float(np.mean(residual == 0)),
    "correlation_residual_vs_predicted": float(np.corrcoef(residual, predicted)[0, 1]),
    "correlation_residual_vs_actual": float(np.corrcoef(residual, actual)[0, 1]),
    "max_underprediction_units": float(np.max(residual)),
    "max_overprediction_units": float(np.min(residual)),
    "max_absolute_error_units": float(np.max(np.abs(residual))),
    "calibration": original_calibration,
    "accuracy": original_accuracy,
}

extreme_columns = [
    "row_position", product_column, store_column, category_column,
    store_segment_column, time_column, "time_period_index", "actual_demand",
    "predicted_demand", "residual", "absolute_error",
]
extreme_under = original_test_frame.nlargest(25, "residual").loc[:, extreme_columns].copy()
extreme_under["extreme_type"] = "largest_underprediction"
extreme_over = original_test_frame.nsmallest(25, "residual").loc[:, extreme_columns].copy()
extreme_over["extreme_type"] = "largest_overprediction"
extreme_errors = pd.concat([extreme_under, extreme_over], ignore_index=True)

bias_diagnostics = pd.concat(
    [group_diagnostics, original_deciles, actual_demand_deciles],
    ignore_index=True,
    sort=False,
)
print("Original saved-model accuracy and calibration:")
display(pd.DataFrame([{
    **original_accuracy,
    **original_calibration,
}]))
print("Category and store-segment bias:")
display(group_diagnostics.loc[
    group_diagnostics["diagnostic_level"].isin(["category", "store_segment"])
].sort_values(["diagnostic_level", "n_rows"], ascending=[True, False]))
print("Most underpredicted stores (descriptive):")
display(group_diagnostics.loc[group_diagnostics["diagnostic_level"].eq("store")]
        .sort_values("mean_residual_actual_minus_predicted", ascending=False).head(10))
print("Most underpredicted UPCs (descriptive):")
display(group_diagnostics.loc[group_diagnostics["diagnostic_level"].eq("UPC")]
        .sort_values("mean_residual_actual_minus_predicted", ascending=False).head(10))
print("Residual distribution summary:", residual_summary)
print("Weekly bias:")
display(weekly_bias)
print("Mean residual by original prediction decile:")
display(original_deciles)
print("Mean residual by actual-demand decile:")
display(actual_demand_deciles)
print("Largest absolute residuals:")
display(extreme_errors.sort_values("absolute_error", ascending=False).head(20))"""
    )

    markdown(
        """## 6. Diagnose the original model's calibration shape

The calibration line is the descriptive OLS relationship
`actual_demand = intercept + slope × predicted_demand`. An ideal line has
intercept 0 and slope 1. The actual-to-predicted total ratio is above 1 when
the model underpredicts total demand. These are descriptive statistics—not
causal explanations."""
    )
    code(
        """calibration_interpretation = {
    "calibration_intercept": original_calibration["calibration_intercept"],
    "calibration_slope": original_calibration["calibration_slope"],
    "actual_to_predicted_total_ratio": original_calibration[
        "actual_to_predicted_total_ratio"
    ],
    "mean_residual_actual_minus_predicted": original_calibration[
        "mean_residual_actual_minus_predicted"
    ],
    "median_residual_actual_minus_predicted": original_calibration[
        "median_residual_actual_minus_predicted"
    ],
}
display(pd.DataFrame([calibration_interpretation]))

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(residual, bins=60)
ax.axvline(0, linestyle="--", linewidth=1)
ax.set(title="Original saved-model residual distribution", xlabel="Actual − predicted demand (units)", ylabel="Observations")
fig.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(predicted, residual, s=7, alpha=0.15)
ax.axhline(0, linestyle="--", linewidth=1)
ax.set(title="Original residuals versus predicted demand", xlabel="Predicted demand (units)", ylabel="Actual − predicted (units)")
fig.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(original_deciles["prediction_decile"], original_deciles["actual_demand_mean"], marker="o", label="Actual mean")
ax.plot(original_deciles["prediction_decile"], original_deciles["predicted_demand_mean"], marker="s", label="Predicted mean")
ax.set(title="Original actual versus predicted by prediction decile", xlabel="Prediction decile", ylabel="Mean demand (units)")
ax.legend()
fig.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(weekly_bias["time_period_index"], weekly_bias["mean_residual_actual_minus_predicted"], marker="o")
ax.axhline(0, linestyle="--", linewidth=1)
ax.set(title="Original weekly mean residual", xlabel="Chronological period", ylabel="Actual − predicted (units)")
fig.tight_layout()
plt.show()"""
    )

    markdown(
        """## 7. Build the separate train-only LightGBM experimental candidate

The candidate uses the saved feature order and the same `ColumnTransformer`,
OneHotEncoder behavior, LightGBM seed, and selected hyperparameters from DP_01.
It is fitted on periods 1–108 only. No validation or test outcomes enter model
fitting. The original saved pipeline is never fitted or overwritten."""
    )
    code(
        """categorical_features = [
    column for column in ["UPC", "STORE_NUM", "CATEGORY", "SEG_VALUE_NAME"]
    if column in X_model.columns
]
numeric_features = [column for column in X_model.columns if column not in categorical_features]

candidate_preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("numeric", "passthrough", numeric_features),
    ],
)
candidate_model = Pipeline([
    ("preprocessor", candidate_preprocessor),
    ("model", LGBMRegressor(
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )),
])

candidate_model.fit(X_train, np.log1p(y_train.to_numpy(dtype=float)))
print("Experimental candidate fitted rows:", len(X_train))
print("Candidate fitted period range:", min(train_periods), "to", max(train_periods))
print("Candidate hyperparameters:", {
    "n_estimators": 500,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "random_state": 42,
})
assert set(model_sample.loc[X_train.index, "time_period_index"].unique()).issubset(set(train_periods))
assert not (set(train_periods) & set(validation_periods))
assert not (set(train_periods) & set(test_periods))"""
    )

    markdown(
        """## 8. Investigate the LightGBM feature-name warning safely

The saved notebook warning is nonfatal. This audit checks the fitted pipeline's
preprocessor output type, transformed feature names, and LightGBM estimator's
fitted feature names. A DataFrame inference path is used only when the names
match exactly and its predictions equal the ordinary pipeline predictions on
a fixed diagnostic sample. Otherwise the original pipeline path is retained;
no warning is globally disabled."""
    )
    code(
        """def transformed_frame_for_fitted_estimator(
    pipeline: Pipeline,
    features: pd.DataFrame,
) -> tuple[pd.DataFrame | None, str]:
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    fitted_names = getattr(estimator, "feature_names_in_", None)
    if fitted_names is None:
        return None, "estimator has no feature_names_in_ metadata"
    try:
        transformed_names = list(preprocessor.get_feature_names_out())
    except Exception as exc:
        return None, f"preprocessor cannot expose transformed names: {exc}"
    fitted_names = list(fitted_names)
    if transformed_names != fitted_names:
        return None, "preprocessor transformed names differ from estimator fitted names"
    try:
        transformed = preprocessor.transform(features)
        if transformed.shape[1] != len(fitted_names):
            return None, "transformed feature count differs from fitted feature-name count"
        if sparse.issparse(transformed):
            frame = pd.DataFrame.sparse.from_spmatrix(
                transformed, index=features.index, columns=fitted_names
            )
        elif isinstance(transformed, pd.DataFrame):
            frame = transformed.copy()
            frame.index = features.index
            frame.columns = fitted_names
        else:
            frame = pd.DataFrame(transformed, index=features.index, columns=fitted_names)
    except Exception as exc:
        return None, f"preprocessor transform or named-frame construction failed: {exc}"
    return frame, "transformed features retain exact fitted feature-name order"


def audit_feature_name_warning(pipeline: Pipeline, sample: pd.DataFrame) -> dict[str, object]:
    with warnings.catch_warnings(record=True) as ordinary_warnings:
        warnings.simplefilter("always")
        ordinary = np.asarray(pipeline.predict(sample), dtype=float).reshape(-1)
    transformed_frame, reason = transformed_frame_for_fitted_estimator(pipeline, sample)
    result = {
        "pipeline_type": type(pipeline).__name__,
        "preprocessor_type": type(pipeline.named_steps["preprocessor"]).__name__,
        "estimator_type": type(pipeline.named_steps["model"]).__name__,
        "estimator_has_feature_names_in": getattr(
            pipeline.named_steps["model"], "feature_names_in_", None
        ) is not None,
        "ordinary_pipeline_warning_messages": [str(item.message) for item in ordinary_warnings],
        "transformed_dataframe_path_available": transformed_frame is not None,
        "transformed_dataframe_path_reason": reason,
        "safe_dataframe_inference": False,
        "prediction_max_absolute_difference": None,
        "direct_inference_warning_messages": [],
    }
    if transformed_frame is None:
        return result
    try:
        with warnings.catch_warnings(record=True) as direct_warnings:
            warnings.simplefilter("always")
            direct = np.asarray(
                pipeline.named_steps["model"].predict(transformed_frame), dtype=float
            ).reshape(-1)
    except Exception as exc:
        result["transformed_dataframe_path_reason"] = (
            f"direct DataFrame inference is not supported by the fitted estimator: {exc}"
        )
        return result
    if direct.shape != ordinary.shape:
        result["transformed_dataframe_path_reason"] = "prediction shapes differ"
        return result
    max_difference = float(np.max(np.abs(direct - ordinary))) if len(direct) else 0.0
    feature_name_warnings = [
        str(item.message) for item in direct_warnings
        if "feature name" in str(item.message).lower()
    ]
    safe = bool(
        np.allclose(direct, ordinary, rtol=0.0, atol=1e-12)
        and not feature_name_warnings
    )
    result.update({
        "safe_dataframe_inference": safe,
        "prediction_max_absolute_difference": max_difference,
        "direct_inference_warning_messages": [str(item.message) for item in direct_warnings],
        "transformed_dataframe_path_reason": (
            "exact feature-name order and predictions verified" if safe
            else "direct inference did not match the ordinary pipeline exactly enough"
        ),
    })
    return result


def predict_pipeline_log_demand(
    pipeline: Pipeline,
    features: pd.DataFrame,
    *,
    safe_dataframe_inference: bool,
) -> np.ndarray:
    if safe_dataframe_inference:
        transformed_frame, reason = transformed_frame_for_fitted_estimator(pipeline, features)
        if transformed_frame is None:
            raise RuntimeError(f"Previously verified inference path is no longer valid: {reason}")
        values = pipeline.named_steps["model"].predict(transformed_frame)
    else:
        values = pipeline.predict(features)
    return np.asarray(values, dtype=float).reshape(-1)


warning_sample = X_test.iloc[:64].copy()
original_warning_audit = audit_feature_name_warning(demand_model, warning_sample)
candidate_warning_audit = audit_feature_name_warning(candidate_model, warning_sample)
warning_audit = {
    "historical_warning_source": "DP_01 model predictions and the saved notebook output recorded the sklearn feature-name warning; the fitted artifact internals are inspected below.",
    "original_saved_model": original_warning_audit,
    "experimental_candidate": candidate_warning_audit,
    "global_warning_suppression_used": False,
    "feature_order_changed": False,
}
original_ordinary_warnings = []
with warnings.catch_warnings(record=True) as caught_original_warnings:
    warnings.simplefilter("always")
    original_ordinary_log_test = predict_pipeline_log_demand(
        demand_model, X_test, safe_dataframe_inference=False
    )
original_ordinary_warnings = [str(item.message) for item in caught_original_warnings]
original_ordinary_units_test = enforce_nonnegative_demand(
    np.expm1(original_ordinary_log_test)
)
ordinary_saved_max_difference = float(np.max(np.abs(
    original_ordinary_units_test
    - original_test_frame["predicted_demand"].to_numpy(dtype=float)
)))
original_safe_path_audit = {
    "ordinary_pipeline_vs_saved_dp03_max_abs_difference_units": ordinary_saved_max_difference,
    "ordinary_pipeline_warning_messages": original_ordinary_warnings,
    "full_test_dataframe_path_checked": False,
    "full_test_dataframe_path_prediction_max_abs_difference_units": None,
    "full_test_dataframe_path_warning_messages": [],
    "full_test_dataframe_path_verified_safe": False,
}
if original_warning_audit["safe_dataframe_inference"]:
    original_safe_warnings = []
    with warnings.catch_warnings(record=True) as caught_safe_warnings:
        warnings.simplefilter("always")
        original_safe_log_test = predict_pipeline_log_demand(
            demand_model, X_test, safe_dataframe_inference=True
        )
    original_safe_warnings = [str(item.message) for item in caught_safe_warnings]
    original_safe_units_test = enforce_nonnegative_demand(np.expm1(original_safe_log_test))
    safe_max_difference = float(np.max(np.abs(
        original_safe_units_test - original_ordinary_units_test
    )))
    saved_max_difference = float(np.max(np.abs(
        original_safe_units_test
        - original_test_frame["predicted_demand"].to_numpy(dtype=float)
    )))
    original_safe_path_audit.update({
        "full_test_dataframe_path_checked": True,
        "full_test_dataframe_path_prediction_max_abs_difference_units": safe_max_difference,
        "full_test_dataframe_path_saved_dp03_max_abs_difference_units": saved_max_difference,
        "full_test_dataframe_path_warning_messages": original_safe_warnings,
        "full_test_dataframe_path_verified_safe": bool(
            safe_max_difference <= 1e-12
            and saved_max_difference <= 1e-10
            and not original_safe_warnings
        ),
    })
warning_audit["original_saved_model"]["full_test_prediction_reproduction"] = original_safe_path_audit
print("Feature-name warning audit:")
print(json.dumps(warning_audit, indent=2, default=str))"""
    )

    markdown(
        """## 9. Generate candidate validation predictions and select calibration using validation only

The 23 validation periods are divided chronologically: periods 109–119 fit the
calibration coefficients; periods 120–131 select among identity, additive, and
affine corrections. The later validation block is not used to fit those
coefficients. Selection prefers lower MAE and requires RMSE not to exceed the
identity candidate. If no adjustment passes, identity is selected.

After method selection, the selected form's coefficients are refitted on all
validation periods 109–131 for the final untouched test evaluation. No test
outcome is passed to the selector or calibration fitter."""
    )
    code(
        """candidate_validation_log = predict_pipeline_log_demand(
    candidate_model, X_validation,
    safe_dataframe_inference=bool(candidate_warning_audit["safe_dataframe_inference"]),
)
candidate_test_log = predict_pipeline_log_demand(
    candidate_model, X_test,
    safe_dataframe_inference=bool(candidate_warning_audit["safe_dataframe_inference"]),
)
candidate_validation_predictions = enforce_nonnegative_demand(np.expm1(candidate_validation_log))
candidate_test_predictions = enforce_nonnegative_demand(np.expm1(candidate_test_log))

validation_period_values = sorted(validation_periods)
calibration_fit_periods = tuple(validation_period_values[: len(validation_period_values) // 2])
selection_periods = tuple(validation_period_values[len(validation_period_values) // 2 :])
calibration_split_audit = validate_calibration_periods(
    train_periods=train_periods,
    validation_periods=validation_periods,
    calibration_fit_periods=calibration_fit_periods,
    selection_periods=selection_periods,
    test_periods=test_periods,
)
validation_period_by_row = model_sample.loc[X_validation.index, "time_period_index"]
fit_mask = validation_period_by_row.isin(calibration_fit_periods)
selection_mask = validation_period_by_row.isin(selection_periods)
if not fit_mask.any() or not selection_mask.any():
    raise ValueError("Calibration-fit or method-selection validation rows are empty.")

validation_predictions_by_method = {"identity": candidate_validation_predictions[selection_mask.to_numpy()]}
early_calibrators = {
    "identity": fit_calibrator(
        "identity",
        candidate_validation_predictions[fit_mask.to_numpy()],
        y_validation.loc[validation_period_by_row.index[fit_mask]].to_numpy(dtype=float),
    ),
    "additive": fit_calibrator(
        "additive",
        candidate_validation_predictions[fit_mask.to_numpy()],
        y_validation.loc[validation_period_by_row.index[fit_mask]].to_numpy(dtype=float),
    ),
    "affine": fit_calibrator(
        "affine",
        candidate_validation_predictions[fit_mask.to_numpy()],
        y_validation.loc[validation_period_by_row.index[fit_mask]].to_numpy(dtype=float),
    ),
}
for method in ("additive", "affine"):
    validation_predictions_by_method[method] = apply_calibration(
        early_calibrators[method],
        candidate_validation_predictions[selection_mask.to_numpy()],
    )

selection_actual = y_validation.loc[validation_period_by_row.index[selection_mask]].to_numpy(dtype=float)
selected_method, validation_selection_metrics = choose_calibration_method(
    selection_actual,
    validation_predictions_by_method,
)
validation_selection_metrics = validation_selection_metrics.copy()
validation_selection_metrics["selection_period_start"] = min(selection_periods)
validation_selection_metrics["selection_period_end"] = max(selection_periods)
validation_selection_metrics["selection_observations"] = int(selection_mask.sum())
validation_selection_metrics["calibration_fit_period_start"] = min(calibration_fit_periods)
validation_selection_metrics["calibration_fit_period_end"] = max(calibration_fit_periods)
validation_selection_metrics["calibration_fit_observations"] = int(fit_mask.sum())

# Refit each simple calibrator on the full validation window only after choosing
# the method. These coefficients are frozen before reading test outcomes.
final_validation_actual = y_validation.to_numpy(dtype=float)
final_validation_calibrators = {
    method: fit_calibrator(method, candidate_validation_predictions, final_validation_actual)
    for method in ("identity", "additive", "affine")
}
selected_calibrator = final_validation_calibrators[selected_method]
calibration_parameters = {
    "selected_method": selected_method,
    "selection_rule": "Validation selection MAE must improve over identity and RMSE must not exceed identity; otherwise identity.",
    "calibration_fit_periods_for_selection": list(calibration_fit_periods),
    "method_selection_periods": list(selection_periods),
    "final_coefficient_fit_periods": list(validation_periods),
    "final_calibrators": {
        method: {
            "method": calibrator.method,
            "intercept": calibrator.intercept,
            "slope": calibrator.slope,
            "n_fit_observations": calibrator.n_fit_observations,
        }
        for method, calibrator in final_validation_calibrators.items()
    },
    "test_outcomes_used_for_selection": False,
}

validation_fit_metrics = validation_selection_metrics.copy()
validation_fit_metrics["selected_by_validation_only"] = validation_fit_metrics["method"].eq(selected_method)
print("Calibration split audit:", calibration_split_audit)
print("Validation method selection results:")
display(validation_fit_metrics)
print("Method selected before test evaluation:", selected_method)
print("Full-validation refitted selected coefficients:", calibration_parameters["final_calibrators"][selected_method])
assert calibration_parameters["test_outcomes_used_for_selection"] is False"""
    )

    markdown(
        """## 10. Apply frozen calibration candidates to the untouched test periods

The test-period actual values are now used for evaluation only. The original
DP_03 LightGBM predictions and previous-week baseline are copied from the
existing saved Parquet file. The train-only experimental candidate is
evaluated with identity, additive, affine, and the validation-selected method.
The selector is not called again."""
    )
    code(
        """test_actual = original_test_frame["actual_demand"].to_numpy(dtype=float)
test_prediction_candidates = {
    "original_saved_lightgbm": original_test_frame["predicted_demand"].to_numpy(dtype=float),
    "experimental_candidate_identity": candidate_test_predictions,
    "experimental_candidate_additive": apply_calibration(
        final_validation_calibrators["additive"], candidate_test_predictions
    ),
    "experimental_candidate_affine": apply_calibration(
        final_validation_calibrators["affine"], candidate_test_predictions
    ),
    "experimental_candidate_selected": apply_calibration(
        selected_calibrator, candidate_test_predictions
    ),
    "previous_week_baseline": original_test_frame["previous_week_demand"].to_numpy(dtype=float),
}
test_comparison_metrics = compare_prediction_methods(test_actual, test_prediction_candidates)
test_comparison_metrics["test_outcomes_used_for_selection"] = False

test_decile_tables = []
for method_name, values in test_prediction_candidates.items():
    method_frame = pd.DataFrame({"actual_demand": test_actual, "predicted": values})
    method_frame["prediction_decile"] = np.minimum(
        np.ceil(method_frame["predicted"].rank(method="first", pct=True).to_numpy() * 10),
        10,
    ).astype(int)
    for decile, group in method_frame.groupby("prediction_decile", sort=True):
        decile_residual = group["actual_demand"] - group["predicted"]
        decile_metrics = compute_metrics(group["actual_demand"], group["predicted"])
        test_decile_tables.append({
            "method": method_name,
            "prediction_decile": int(decile),
            "n_rows": int(len(group)),
            "actual_demand_mean": float(group["actual_demand"].mean()),
            "predicted_demand_mean": float(group["predicted"].mean()),
            "mean_residual_actual_minus_predicted": float(decile_residual.mean()),
            "median_residual_actual_minus_predicted": float(decile_residual.median()),
            "underprediction_share": float((decile_residual > 0).mean()),
            "mae": decile_metrics["mae"],
            "rmse": decile_metrics["rmse"],
            "wape": decile_metrics["wape"],
        })
test_prediction_deciles = pd.DataFrame(test_decile_tables)

calibrated_test_predictions = original_test_frame.copy()
calibrated_test_predictions["experimental_candidate_raw_demand"] = candidate_test_predictions
for method in ("identity", "additive", "affine"):
    calibrated_test_predictions[f"experimental_candidate_{method}"] = test_prediction_candidates[
        "experimental_candidate_identity" if method == "identity"
        else f"experimental_candidate_{method}"
    ]
calibrated_test_predictions["experimental_candidate_selected"] = test_prediction_candidates[
    "experimental_candidate_selected"
]
calibrated_test_predictions["selected_calibration_method"] = selected_method
calibrated_test_predictions["test_period"] = calibrated_test_predictions["time_period_index"]

test_metrics_by_method = test_comparison_metrics.set_index("method")
original_test_metrics = test_metrics_by_method.loc["original_saved_lightgbm"]
selected_test_metrics = test_metrics_by_method.loc["experimental_candidate_selected"]
baseline_test_metrics = test_metrics_by_method.loc["previous_week_baseline"]
candidate_identity_metrics = test_metrics_by_method.loc["experimental_candidate_identity"]

print("Untouched test-period comparison (132–155):")
display(test_comparison_metrics)
print("Selected candidate test calibration:")
display(pd.DataFrame([{
    "method": "experimental_candidate_selected",
    **compute_calibration_diagnostics(
        test_actual, test_prediction_candidates["experimental_candidate_selected"]
    ),
}]))
print("Test-period candidate deciles:")
display(test_prediction_deciles.loc[
    test_prediction_deciles["method"].isin([
        "original_saved_lightgbm", "experimental_candidate_selected", "previous_week_baseline"
    ])
])
assert len(calibrated_test_predictions) == len(original_test_predictions)
assert np.array_equal(
    calibrated_test_predictions["predicted_demand"].to_numpy(dtype=float),
    original_indexed.loc[test_rows.index, "predicted_demand"].to_numpy(dtype=float),
)"""
    )

    markdown(
        """## 11. Visualize candidate comparisons and prepare the report

Accuracy and calibration are different: MAE/RMSE/WAPE measure prediction
error, while bias, actual-to-predicted ratio, calibration slope, and intercept
measure systematic agreement. A correction is not retained merely because it
moves average bias toward zero if it damages predictive accuracy."""
    )
    code(
        """selected_test_calibration = compute_calibration_diagnostics(
    test_actual, test_prediction_candidates["experimental_candidate_selected"]
)
original_test_calibration = compute_calibration_diagnostics(
    test_actual, test_prediction_candidates["original_saved_lightgbm"]
)

accuracy_improved = bool(
    float(selected_test_metrics["mae"]) < float(original_test_metrics["mae"])
    and float(selected_test_metrics["rmse"]) < float(original_test_metrics["rmse"])
)
calibration_improved = bool(
    abs(float(selected_test_calibration["mean_prediction_bias"]))
    < abs(float(original_test_calibration["mean_prediction_bias"]))
    and abs(float(selected_test_calibration["calibration_slope"]) - 1.0)
    <= abs(float(original_test_calibration["calibration_slope"]) - 1.0)
    and abs(float(selected_test_calibration["calibration_intercept"]))
    <= abs(float(original_test_calibration["calibration_intercept"]))
    and abs(float(selected_test_calibration["actual_to_predicted_total_ratio"]) - 1.0)
    <= abs(float(original_test_calibration["actual_to_predicted_total_ratio"]) - 1.0)
)
not_materially_worse_accuracy = bool(
    float(selected_test_metrics["mae"]) <= float(candidate_identity_metrics["mae"])
    and float(selected_test_metrics["rmse"]) <= float(candidate_identity_metrics["rmse"])
)
not_worse_than_original_accuracy = bool(
    float(selected_test_metrics["mae"]) <= float(original_test_metrics["mae"])
    and float(selected_test_metrics["rmse"]) <= float(original_test_metrics["rmse"])
)
retain_as_separate_experimental_candidate = bool(
    selected_method != "identity"
    and not_materially_worse_accuracy
    and not_worse_than_original_accuracy
    and calibration_improved
    and abs(float(selected_test_calibration["mean_prediction_bias"]))
    < abs(float(compute_calibration_diagnostics(
        test_actual, candidate_test_predictions
    )["mean_prediction_bias"]))
)

fig, ax = plt.subplots(figsize=(9, 5))
plot_methods = [
    "original_saved_lightgbm",
    "experimental_candidate_identity",
    "experimental_candidate_additive",
    "experimental_candidate_affine",
    "experimental_candidate_selected",
    "previous_week_baseline",
]
plot_metrics = test_metrics_by_method.loc[plot_methods]
ax.bar(plot_metrics.index, plot_metrics["mae"])
ax.set(title="Untouched test MAE by prediction method", ylabel="MAE (units)")
ax.tick_params(axis="x", rotation=35)
fig.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(plot_metrics.index, plot_metrics["mean_prediction_bias"])
ax.axhline(0, linestyle="--", linewidth=1)
ax.set(title="Untouched test mean prediction bias", ylabel="Predicted − actual (units)")
ax.tick_params(axis="x", rotation=35)
fig.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(8, 5))
for method_name in ["original_saved_lightgbm", "experimental_candidate_selected"]:
    group = test_prediction_deciles.loc[test_prediction_deciles["method"].eq(method_name)]
    ax.plot(group["prediction_decile"], group["actual_demand_mean"], marker="o", label=f"{method_name}: actual")
    ax.plot(group["prediction_decile"], group["predicted_demand_mean"], marker="s", label=f"{method_name}: predicted")
ax.set(title="Test actual/predicted means by method-specific decile", xlabel="Prediction decile", ylabel="Mean demand (units)")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

print("Accuracy improved on untouched test:", accuracy_improved)
print("Calibration improved on untouched test:", calibration_improved)
print("Selected candidate no worse than original MAE and RMSE:", not_worse_than_original_accuracy)
print("Retain as separate experimental candidate:", retain_as_separate_experimental_candidate)
print("No production promotion or original-model replacement is authorized.")"""
    )

    markdown(
        """## 12. Save calibration outputs to a new, isolated Drive folder

Only files owned by this calibration experiment may be replaced on rerun.
DP_01, DP_02, DP_03, their saved reports, their saved test metrics, and the
original LightGBM pipeline are not output destinations. The separate
train-only model is saved under the calibration report directory with an
explicit experimental name."""
    )
    code(
        """EXPECTED_OUTPUT_NAMES = {
    "demand_calibration_report.md",
    "validation_calibration_metrics.csv",
    "validation_calibration_metrics.json",
    "test_comparison_metrics.csv",
    "test_comparison_metrics.json",
    "bias_diagnostics.csv",
    "test_prediction_decile_diagnostics.csv",
    "calibrated_test_predictions.parquet",
    "calibration_parameters.json",
    "bias_residual_distribution.json",
    "extreme_residuals.csv",
    "experimental_train_only_candidate.joblib",
    "residual_distribution.png",
    "residuals_vs_predicted.png",
    "original_prediction_deciles.png",
    "weekly_prediction_bias.png",
    "test_method_mae_comparison.png",
    "test_method_bias_comparison.png",
    "test_method_decile_calibration.png",
}
validate_managed_output_directory(OUTPUT_DIR, EXPECTED_OUTPUT_NAMES)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

validation_metrics_path = OUTPUT_DIR / "validation_calibration_metrics.csv"
validation_json_path = OUTPUT_DIR / "validation_calibration_metrics.json"
test_metrics_path = OUTPUT_DIR / "test_comparison_metrics.csv"
test_json_path = OUTPUT_DIR / "test_comparison_metrics.json"
bias_path = OUTPUT_DIR / "bias_diagnostics.csv"
decile_path = OUTPUT_DIR / "test_prediction_decile_diagnostics.csv"
predictions_path = OUTPUT_DIR / "calibrated_test_predictions.parquet"
parameters_path = OUTPUT_DIR / "calibration_parameters.json"
residual_summary_path = OUTPUT_DIR / "bias_residual_distribution.json"
extreme_path = OUTPUT_DIR / "extreme_residuals.csv"
candidate_model_path = OUTPUT_DIR / "experimental_train_only_candidate.joblib"

validation_metrics_path.write_text(
    validation_fit_metrics.to_csv(index=False), encoding="utf-8"
)
validation_json_path.write_text(
    validation_fit_metrics.to_json(orient="records", indent=2), encoding="utf-8"
)
test_comparison_metrics.to_csv(test_metrics_path, index=False)
test_comparison_metrics.to_csv(test_metrics_path, index=False)
test_json_path.write_text(test_comparison_metrics.to_json(orient="records", indent=2), encoding="utf-8")
bias_diagnostics.to_csv(bias_path, index=False)
test_prediction_deciles.to_csv(decile_path, index=False)
calibrated_test_predictions.to_parquet(predictions_path, index=False)
parameters_path.write_text(json.dumps(calibration_parameters, indent=2), encoding="utf-8")
residual_summary_path.write_text(json.dumps(residual_summary, indent=2), encoding="utf-8")
extreme_errors.to_csv(extreme_path, index=False)
joblib.dump(candidate_model, candidate_model_path)

figure_paths = []
def save_figure(fig, filename):
    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=160, bbox_inches="tight")
    figure_paths.append(path)
    plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(residual, bins=60)
ax.axvline(0, linestyle="--", linewidth=1)
ax.set(title="Original saved-model residual distribution", xlabel="Actual − predicted units", ylabel="Rows")
save_figure(fig, "residual_distribution.png")

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(predicted, residual, s=7, alpha=0.15)
ax.axhline(0, linestyle="--", linewidth=1)
ax.set(title="Original residuals versus predictions", xlabel="Predicted units", ylabel="Actual − predicted units")
save_figure(fig, "residuals_vs_predicted.png")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(original_deciles["prediction_decile"], original_deciles["actual_demand_mean"], marker="o", label="Actual")
ax.plot(original_deciles["prediction_decile"], original_deciles["predicted_demand_mean"], marker="s", label="Predicted")
ax.set(title="Original prediction-decile calibration", xlabel="Prediction decile", ylabel="Mean units")
ax.legend()
save_figure(fig, "original_prediction_deciles.png")

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(weekly_bias["time_period_index"], weekly_bias["mean_residual_actual_minus_predicted"], marker="o")
ax.axhline(0, linestyle="--", linewidth=1)
ax.set(title="Original weekly mean residual", xlabel="Chronological period", ylabel="Actual − predicted units")
save_figure(fig, "weekly_prediction_bias.png")

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(plot_metrics.index, plot_metrics["mae"])
ax.set(title="Untouched test MAE by prediction method", ylabel="MAE (units)")
ax.tick_params(axis="x", rotation=35)
save_figure(fig, "test_method_mae_comparison.png")

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(plot_metrics.index, plot_metrics["mean_prediction_bias"])
ax.axhline(0, linestyle="--", linewidth=1)
ax.set(title="Untouched test mean prediction bias", ylabel="Predicted − actual units")
ax.tick_params(axis="x", rotation=35)
save_figure(fig, "test_method_bias_comparison.png")

fig, ax = plt.subplots(figsize=(8, 5))
for method_name in ["original_saved_lightgbm", "experimental_candidate_selected"]:
    group = test_prediction_deciles.loc[test_prediction_deciles["method"].eq(method_name)]
    ax.plot(group["prediction_decile"], group["actual_demand_mean"], marker="o", label=f"{method_name}: actual")
    ax.plot(group["prediction_decile"], group["predicted_demand_mean"], marker="s", label=f"{method_name}: predicted")
ax.set(title="Test actual/predicted means by method-specific decile", xlabel="Prediction decile", ylabel="Mean units")
ax.legend(fontsize=8)
save_figure(fig, "test_method_decile_calibration.png")

report_lines = [
    "# Demand Bias Diagnostics and Calibration Experiment",
    "",
    "## Scope and data separation",
    "",
    "- Original model: saved DP_01 LightGBM pipeline; loaded read-only.",
    "- Experimental model: separate LightGBM pipeline fitted only on periods 1–108.",
    "- Calibration coefficients for method selection: validation periods 109–119.",
    "- Calibration method selection: validation periods 120–131.",
    "- Final calibration coefficients: refitted on validation periods 109–131 after method selection.",
    "- Final evaluation: untouched test periods 132–155.",
    "- Test outcomes used to select or fit calibration: **False**.",
    "- Original DP_03 Parquet predictions and metrics were loaded, not overwritten.",
    "",
    "This is a historical conditional prediction evaluation using realized same-week price and promotion fields and previous-week lag features. It is not necessarily an unconditional future forecast.",
    "",
    "## Original saved-model bias diagnosis",
    "",
    f"- Observations: {len(original_test_frame):,}",
    f"- Mean residual (actual − predicted): {original_calibration['mean_residual_actual_minus_predicted']:.6f}",
    f"- Median residual (actual − predicted): {original_calibration['median_residual_actual_minus_predicted']:.6f}",
    f"- Actual mean demand: {original_calibration['actual_mean']:.6f}",
    f"- Predicted mean demand: {original_calibration['predicted_mean']:.6f}",
    f"- Mean prediction bias (predicted − actual): {original_calibration['mean_prediction_bias']:.6f}",
    f"- Actual-to-predicted total ratio: {original_calibration['actual_to_predicted_total_ratio']:.6f}",
    f"- Calibration intercept: {original_calibration['calibration_intercept']}",
    f"- Calibration slope: {original_calibration['calibration_slope']}",
    f"- Share of rows underpredicted: {residual_summary['underprediction_share']:.4%}",
    f"- Residual standard deviation: {residual_summary['residual_std']:.6f}",
    "",
    "### Category and store segment",
    "",
    "| Level | Group | N | Mean residual (actual − predicted) | Underprediction share | MAE | RMSE |",
    "|---|---|---:|---:|---:|---:|---:|",
]
for row in group_diagnostics.loc[group_diagnostics["diagnostic_level"].isin(["category", "store_segment"])].to_dict(orient="records"):
    report_lines.append(
        f"| {row['diagnostic_level']} | {row['group_value']} | {row['n_rows']} | {row['mean_residual_actual_minus_predicted']:.4f} | {row['underprediction_share']:.2%} | {row['mae']:.4f} | {row['rmse']:.4f} |"
    )
report_lines.extend([
    "",
    "Store- and UPC-level results, all weekly rows, residual quantiles, prediction-decile results, and the largest positive/negative errors are included in `bias_diagnostics.csv`, `bias_residual_distribution.json`, and `extreme_residuals.csv`. Small samples are explicitly flagged in the diagnostics CSV.",
    "",
    "### Potential mechanisms and interpretation",
    "",
    "The original demand model was trained on `log1p(unit_sales)` and inverted with `expm1` without an explicit retransformation/smearing correction. Because `expm1` is nonlinear, directly inverting a fitted log-scale prediction can understate an original-scale conditional mean when residual variance is nonzero. This is a plausible mechanism, not a proven root cause. Segment patterns, nonstationarity, feature availability, high-demand tails, and model misspecification are also descriptive hypotheses—not causal findings.",
    "",
    "Prediction accuracy (MAE/RMSE/WAPE) measures the size of errors. Calibration measures systematic agreement between predicted and observed levels (bias, total ratio, slope, and intercept). Better calibration does not guarantee better point accuracy.",
    "",
    "## Validation calibration selection",
    "",
    f"- Calibration coefficient-fit periods: {min(calibration_fit_periods)}–{max(calibration_fit_periods)}.",
    f"- Method-selection periods: {min(selection_periods)}–{max(selection_periods)}.",
    f"- Method selected using validation only: **{selected_method}**.",
    "- Selection requirement: lower MAE than identity and RMSE no greater than identity; otherwise identity.",
    "- Isotonic calibration was not added: the initial experiment is limited to the three prespecified low-complexity methods, and the chronological validation window has only 23 distinct weekly periods. More flexible calibration would need a separately justified design.",
    "",
    "```text",
    validation_fit_metrics.to_string(index=False),
    "```",
    "",
    "## Untouched test-period comparison",
    "",
    "```text",
    test_comparison_metrics.to_string(index=False),
    "```",
    "",
    f"Selected candidate test MAE: {float(selected_test_metrics['mae']):.6f}.",
    f"Selected candidate test RMSE: {float(selected_test_metrics['rmse']):.6f}.",
    f"Selected candidate test WAPE: {float(selected_test_metrics['wape']):.6%}.",
    f"Selected candidate test mean prediction bias: {float(selected_test_metrics['mean_prediction_bias']):.6f}.",
    f"Selected candidate test calibration slope/intercept: {selected_test_calibration['calibration_slope']} / {selected_test_calibration['calibration_intercept']}.",
    f"Selected candidate improves test MAE and RMSE versus the original saved model: **{accuracy_improved}**.",
    f"Selected candidate improves the defined test calibration checks: **{calibration_improved}**.",
    f"Selected candidate is no worse than the original saved model on test MAE and RMSE: **{not_worse_than_original_accuracy}**.",
    f"Retain as a separate research candidate: **{retain_as_separate_experimental_candidate}**.",
    "",
    "The test results are a final evaluation only. They were not passed to the validation selector, and they must not be used to reselect or refit the calibration.",
    "",
    "## Feature-name warning audit",
    "",
    "```json",
    json.dumps(warning_audit, indent=2, default=str),
    "```",
    "",
    "A DataFrame-based estimator inference path is used only when transformed feature names match the estimator's fitted names exactly and predictions match the ordinary pipeline path within 1e-12. Otherwise the original pipeline inference is retained. No global warning suppression or feature reordering is used.",
    "",
    "## Decision and limitations",
    "",
    "- This calibration remains a separate experimental artifact. It is not promoted or deployed.",
    "- No DML causal statement, policy-lift estimate, price recommendation, or profit-improvement claim is made.",
    "- Residual associations do not establish causal explanations.",
    "- Realized same-week price and promotion fields mean the evaluation is conditional on observed historical information.",
    "- The original saved LightGBM model, DP_01/DP_02/DP_03 notebooks, backtesting predictions, and original training/test metrics are not modified by this notebook.",
    "",
    "## Files written",
    "",
    *[f"- `{name}`" for name in sorted(EXPECTED_OUTPUT_NAMES)],
])
report_path = OUTPUT_DIR / "demand_calibration_report.md"
report_path.write_text("\\n".join(report_lines) + "\\n", encoding="utf-8")

print("Saved calibration experiment outputs to:", OUTPUT_DIR)
for path in sorted(OUTPUT_DIR.iterdir()):
    print("-", path.name, path.stat().st_size, "bytes")
print("Selected validation method:", selected_method)
print("Retain as separate experimental candidate:", retain_as_separate_experimental_candidate)"""
    )

    markdown(
        """## 13. Final reproducibility assertions

The saved-model prediction vector and previous-week baseline remain identical
to the existing DP_03 file. The selected method and its final coefficients
were frozen using validation outcomes before this test comparison. Outputs
are confined to the new `reports/demand_calibration/` folder."""
    )
    code(
        """assert calibration_parameters["test_outcomes_used_for_selection"] is False
assert selected_method in {"identity", "additive", "affine"}
assert set(calibration_parameters["final_coefficient_fit_periods"]) == set(validation_periods)
assert not (set(calibration_parameters["final_coefficient_fit_periods"]) & set(test_periods))
assert np.array_equal(
    calibrated_test_predictions["predicted_demand"].to_numpy(dtype=float),
    original_test_frame["predicted_demand"].to_numpy(dtype=float),
)
assert np.array_equal(
    calibrated_test_predictions["previous_week_demand"].to_numpy(dtype=float),
    original_test_frame["previous_week_demand"].to_numpy(dtype=float),
)
assert (calibrated_test_predictions["experimental_candidate_selected"] >= 0).all()
assert candidate_model_path.is_file()
assert report_path.is_file() and report_path.stat().st_size > 0
print("Leakage separation verified; original test predictions and baseline preserved.")
print("Final report:", report_path)
print("Experimental candidate model:", candidate_model_path)
print("No model promotion performed.")"""
    )

    notebook.metadata["calibration_experiment"] = {
        "train_periods": [1, 108],
        "validation_periods": [109, 131],
        "test_periods": [132, 155],
        "calibration_fit_periods": [109, 119],
        "method_selection_periods": [120, 131],
        "original_model_mutated": False,
        "test_outcomes_used_for_selection": False,
    }
    return notebook


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the Colab demand calibration experiment notebook."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=NOTEBOOK_PATH,
        help="destination for the generated notebook",
    )
    output_path = parser.parse_args().output
    notebook = build_notebook()
    nbf.validate(notebook)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, output_path)
    print(f"Created {output_path} ({len(notebook.cells)} cells)")


if __name__ == "__main__":
    main()
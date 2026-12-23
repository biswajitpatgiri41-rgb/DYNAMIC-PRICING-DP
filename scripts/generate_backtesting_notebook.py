import argparse
from pathlib import Path

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "DP_03_Demand_Backtesting.ipynb"
EVALUATION_MODULE_PATH = PROJECT_ROOT / "ml" / "evaluation" / "demand_backtesting.py"


def build_notebook():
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

    def markdown(source):
        notebook.cells.append(nbf.v4.new_markdown_cell(source))

    def code(source):
        notebook.cells.append(nbf.v4.new_code_cell(source))

    markdown("""# DP_03 — Historical Demand Evaluation

This notebook evaluates the existing saved LightGBM demand model against the
saved chronological test periods. It uses actual clean-panel outcomes and an
actual previous-week-sales baseline. It does not retrain LightGBM or DML, run a
price optimization, or estimate policy lift.

The evaluation is a **historical conditional demand evaluation**: predictions
use realized same-week price and promotion fields together with rolling
previous-week sales. It is not an unconditional future forecast in which every
input was necessarily available in advance.""")

    markdown("""## Section 2 — Connect to Google Colab and mount Drive

Run only on the hosted Google Colab runtime. This notebook stops if
`google.colab` is unavailable; it does not switch to a local Python kernel and
does not install or upgrade packages.""")
    code("""import sys

try:
    import google.colab
    from google.colab import drive
except ImportError as exc:
    raise RuntimeError(
        "Connect this notebook to the Google Colab hosted runtime. "
        "Local Python is not supported."
    ) from exc

print("Google Colab runtime confirmed.")
print("Python:", sys.version.split()[0])
drive.mount("/content/drive", force_remount=False)
print("Google Drive mounted at /content/drive.")""")

    markdown("""## Section 3 — Load the real processed panel

Read the existing clean panel from the Drive project. The row count is reported
and compared with the previously verified 524,931-row dataset.""")
    code("""from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

PROJECT_DRIVE = Path("/content/drive/MyDrive/Dynamic_Pricing_DP")
PANEL_PATH = (
    PROJECT_DRIVE
    / "datasets"
    / "processed"
    / "clean_product_store_week_panel.parquet"
)

if not PANEL_PATH.is_file():
    raise FileNotFoundError(f"Clean panel not found: {PANEL_PATH}")

panel = pd.read_parquet(PANEL_PATH)
EXPECTED_PANEL_ROWS = 524_931
print("Clean panel rows:", len(panel))
print("Previously verified row count matches:", len(panel) == EXPECTED_PANEL_ROWS)
print("Panel columns:", len(panel.columns))""")

    markdown("""## Section 4 — Load the existing model and saved metadata

Load, but do not fit, the saved LightGBM pipeline. The test period boundaries
come from `demand_metrics.json`; the chronological split fractions come from
`training_configuration.joblib`. Feature order and source-column mapping come
from their saved metadata. DML metadata is read only to document its validation
design; this notebook does not use DML for test-period predictions.""")
    code("""import json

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
DML_RESULTS_PATH = (
    PROJECT_DRIVE / "artifacts" / "evaluation" / "dml_elasticity_results.json"
)
OUTPUT_DIR = PROJECT_DRIVE / "reports" / "demand_backtesting"

required_paths = [
    DEMAND_MODEL_PATH,
    FEATURE_METADATA_PATH,
    PREPROCESSING_PATH,
    DEMAND_METRICS_PATH,
    TRAINING_CONFIGURATION_PATH,
    DML_RESULTS_PATH,
]
missing_paths = [str(path) for path in required_paths if not path.is_file()]
if missing_paths:
    raise FileNotFoundError(
        "Required saved demand-evaluation artifacts are missing:\\n- "
        + "\\n- ".join(missing_paths)
    )

demand_model = joblib.load(DEMAND_MODEL_PATH)
feature_metadata = joblib.load(FEATURE_METADATA_PATH)
column_mapping = joblib.load(PREPROCESSING_PATH)
demand_metrics = json.loads(DEMAND_METRICS_PATH.read_text(encoding="utf-8"))
training_configuration = joblib.load(TRAINING_CONFIGURATION_PATH)
dml_results = json.loads(DML_RESULTS_PATH.read_text(encoding="utf-8"))
feature_order = list(feature_metadata["demand_features"])
dml_cross_fitting = dml_results.get("cross_fitting", "not recorded")

if not callable(getattr(demand_model, "predict", None)):
    raise TypeError("Saved demand model does not provide predict().")
if training_configuration.get("split_type") != "chronological":
    raise ValueError("Saved demand training configuration is not chronological.")
if "GroupKFold" not in str(dml_cross_fitting):
    raise ValueError(
        "Saved DML metadata does not document the expected GroupKFold design."
    )

print("Loaded demand model:", type(demand_model).__name__)
print("Loaded feature order:", feature_order)
print("Loaded column mapping:", column_mapping)
print("Saved LightGBM configuration:", demand_metrics.get("selected_configuration"))
print(
    "Saved chronological fractions:",
    {
        key: training_configuration[key]
        for key in ("train_fraction", "validation_fraction", "test_fraction")
    },
)
print("Saved test periods:", demand_metrics["test_periods"])
print("Saved model test metrics:", {
    key: demand_metrics[key] for key in ("MAE", "RMSE", "WAPE")
})
print("Saved previous-week baseline metrics:", {
    key: demand_metrics.get(key)
    for key in ("baseline_MAE", "baseline_RMSE")
})
print("Saved DML cross-fitting:", dml_cross_fitting)""")

    markdown("""## Section 5 — Reconstruct training-time features

The following cell contains the reusable project evaluation module. Its
reconstruction follows the training pipeline: sorted observed periods,
ISO-week/month/year features, string-normalized product/store IDs, and
product-store lags retained only when the previous row is in the immediately
preceding observed panel period.""")
    code(EVALUATION_MODULE_PATH.read_text(encoding="utf-8"))
    code("""model_panel = reconstruct_model_panel(panel, column_mapping)
print("Reconstructed panel rows:", len(model_panel))
print("Model-ready features in saved order:", feature_order)
print(
    "Generated calendar and lag columns:",
    [
        column
        for column in ("time_period_index", "week_number", "month", "year",
                       "lag_unit_sales", "lag_shelf_price")
        if column in model_panel
    ],
)""")

    markdown("""## Section 6 — Recreate the saved chronological test split

The evaluator derives row eligibility using the saved feature order and
training-time complete-feature rule. It then verifies the saved period lists
against the saved split fractions and reconstructed model-ready periods. No
period boundary is hardcoded in the evaluation logic.""")
    code("""test_selection = select_test_periods(
    model_panel,
    column_mapping,
    feature_metadata,
    demand_metrics,
    training_configuration,
)
test_rows = test_selection.rows
X_test = test_selection.features

print("Reconstructed split:", test_selection.split_audit)
print("Model-sample diagnostics:", test_selection.sample_diagnostics)
print("Test feature shape:", X_test.shape)
print("Test feature order matches saved metadata:", list(X_test.columns) == feature_order)""")

    markdown("""## Section 7 — Verify test-period isolation

Check that the test periods are exactly those saved by training, occur after
the training periods, and do not overlap train or validation periods.""")
    code("""split_audit = test_selection.split_audit
assert not split_audit["training_test_overlap"]
assert not split_audit["validation_test_overlap"]
assert split_audit["test_periods_after_training"]
assert list(sorted(test_rows["time_period_index"].unique())) == split_audit["test_periods"]

print("Test-period isolation: passed")
print(
    "Training periods:",
    split_audit["train_periods"][0],
    "through",
    split_audit["train_periods"][-1],
)
print(
    "Validation periods:",
    split_audit["validation_periods"][0],
    "through",
    split_audit["validation_periods"][-1],
)
print(
    "Test periods:",
    split_audit["test_periods"][0],
    "through",
    split_audit["test_periods"][-1],
)""")

    markdown("""## Section 8 — Predict test-period demand

Use the loaded pipeline without fitting or modifying it. Invert the saved
`log1p(unit_sales)` target exactly as training did:
`np.maximum(np.expm1(model.predict(X_test)), 0)`.""")
    code("""test_predictions = predict_existing_demand(
    demand_model,
    X_test,
    feature_metadata,
)
prediction_frame = build_prediction_frame(
    test_rows,
    X_test,
    test_predictions,
    column_mapping,
)
invalid_prediction_mask = ~np.isfinite(
    prediction_frame["predicted_demand"].to_numpy(dtype=float)
)
print("Test rows predicted:", len(prediction_frame))
print("Invalid LightGBM predictions:", int(invalid_prediction_mask.sum()))
print("Predictions aligned to actual rows:", len(prediction_frame) == len(test_rows))
display(prediction_frame.head())""")

    markdown("""## Section 9 — Compare with the previous-week baseline

The naive baseline is the actual previous-week unit sales already represented
by the reconstructed gap-aware `lag_unit_sales` feature. No test-period actual
is used to tune or refit the LightGBM model.""")
    code("""overall_metrics = compare_to_previous_week(prediction_frame)
saved_metric_comparison = compare_to_saved_metrics(
    overall_metrics,
    demand_metrics,
)

print("LightGBM versus actual previous-week baseline:")
display(pd.DataFrame(overall_metrics).T)
print("Reconstructed versus saved LightGBM test metrics:")
display(pd.DataFrame(saved_metric_comparison).T)""")

    markdown("""## Section 10 — Overall performance

Report MAE, RMSE, WAPE, mean prediction bias, median absolute error, evaluated
count, and invalid-prediction count for both LightGBM and the previous-week
baseline. WAPE is unavailable when total actual demand is zero.""")
    code("""overall_table = pd.DataFrame(
    [
        {"model": model_name, **metrics}
        for model_name, metrics in overall_metrics.items()
        if model_name in ("lightgbm", "previous_week_baseline")
    ]
)
display(overall_table)
metric_reproduction_passed = all(
    item["within_tolerance"] is True
    for item in saved_metric_comparison.values()
)
print("Saved metric reproduction within configured tolerances:", metric_reproduction_passed)
print("Tolerance comparison:", saved_metric_comparison)""")

    markdown("""## Section 11 — Category, store-segment, store, and product performance

Metrics are descriptive and include sample counts. Groups with fewer than 30
test rows are explicitly marked small; do not interpret their metrics as
statistically reliable.""")
    code("""group_columns = [
    column_mapping.get("product_category"),
    column_mapping.get("store_category"),
    column_mapping.get("store_id"),
    column_mapping.get("product_id"),
]
group_columns = [
    column for column in group_columns if column and column in prediction_frame
]
group_metrics = compute_group_metrics(prediction_frame, group_columns)
print("Group metric rows:", len(group_metrics))
display(
    group_metrics.loc[
        group_metrics["group_name"].isin(
            [column_mapping.get("product_category"), column_mapping.get("store_category")]
        )
    ].sort_values(["group_name", "n_group_rows"], ascending=[True, False])
)
display(
    group_metrics.loc[group_metrics["group_name"].eq(column_mapping.get("store_id"))]
    .sort_values("n_group_rows", ascending=False)
    .head(20)
)""")

    markdown("""## Section 12 — Weekly performance and prediction calibration

Weekly metrics report actual versus predicted total demand alongside MAE, RMSE,
and WAPE. Calibration bins are formed from ranked test predictions; counts and
invalid predictions remain explicit.""")
    code("""time_column = column_mapping["time_period"]
weekly_metrics = compute_weekly_metrics(
    prediction_frame,
    period_column="time_period_index",
    date_column=time_column,
)
prediction_calibration = compute_prediction_calibration(prediction_frame)

display(weekly_metrics)
display(prediction_calibration)""")

    markdown("""## Section 13 — Test-period diagnostics

Every figure below uses actual test-period rows and their saved-model
predictions; no illustrative or synthetic values are used.""")
    code("""EXPECTED_OUTPUT_NAMES = {
    "demand_backtesting_report.md",
    "overall_metrics.json",
    "group_metrics.csv",
    "weekly_metrics.csv",
    "prediction_calibration.csv",
    "test_predictions.parquet",
    "actual_vs_predicted.png",
    "residual_distribution.png",
    "residuals_vs_predicted.png",
    "weekly_mae_wape.png",
    "category_performance.png",
    "store_segment_comparison.png",
    "prediction_decile_calibration.png",
    "model_vs_previous_week_baseline.png",
}
validate_managed_output_directory(OUTPUT_DIR, EXPECTED_OUTPUT_NAMES)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
figure_paths = []


def save_figure(fig, filename):
    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    figure_paths.append(path)
    display(fig)
    plt.close(fig)


valid = np.isfinite(prediction_frame["predicted_demand"].to_numpy(dtype=float))
plot_rows = prediction_frame.loc[valid].copy()

fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(
    plot_rows["actual_demand"],
    plot_rows["predicted_demand"],
    alpha=0.15,
    s=8,
)
axis_max = max(
    float(plot_rows["actual_demand"].max()),
    float(plot_rows["predicted_demand"].max()),
)
ax.plot([0, axis_max], [0, axis_max], linestyle="--", color="black", linewidth=1)
ax.set(title="Actual vs predicted test demand", xlabel="Actual units", ylabel="Predicted units")
save_figure(fig, "actual_vs_predicted.png")

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(plot_rows["residual"].dropna(), bins=50, color="#4472C4", alpha=0.85)
ax.axvline(0, color="black", linestyle="--", linewidth=1)
ax.set(title="Test residual distribution", xlabel="Actual - predicted units", ylabel="Rows")
save_figure(fig, "residual_distribution.png")

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(
    plot_rows["predicted_demand"],
    plot_rows["residual"],
    alpha=0.15,
    s=8,
)
ax.axhline(0, color="black", linestyle="--", linewidth=1)
ax.set(title="Residuals vs predicted demand", xlabel="Predicted units", ylabel="Actual - predicted")
save_figure(fig, "residuals_vs_predicted.png")

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(
    weekly_metrics["week_end_date"],
    weekly_metrics["lightgbm_mae"],
    marker="o",
    label="Weekly MAE",
)
ax.set_ylabel("MAE (units)")
ax.tick_params(axis="x", rotation=60)
ax2 = ax.twinx()
ax2.plot(
    weekly_metrics["week_end_date"],
    weekly_metrics["lightgbm_wape"],
    marker="s",
    color="#ED7D31",
    label="Weekly WAPE",
)
ax2.set_ylabel("WAPE")
ax.set_title("Weekly test error")
handles1, labels1 = ax.get_legend_handles_labels()
handles2, labels2 = ax2.get_legend_handles_labels()
ax.legend(handles1 + handles2, labels1 + labels2, loc="upper left")
save_figure(fig, "weekly_mae_wape.png")

category_column = column_mapping.get("product_category")
category_rows = group_metrics.loc[
    group_metrics["group_name"].eq(category_column)
].sort_values("n_group_rows", ascending=False)
fig, ax = plt.subplots(figsize=(10, 5))
positions = np.arange(len(category_rows))
ax.bar(
    positions - 0.2,
    category_rows["lightgbm_mae"],
    width=0.4,
    label="LightGBM",
)
ax.bar(
    positions + 0.2,
    category_rows["previous_week_mae"],
    width=0.4,
    label="Previous-week baseline",
)
ax.set_xticks(positions, category_rows["group_value"], rotation=45, ha="right")
ax.set(title="Category-level MAE", ylabel="MAE (units)")
ax.legend()
save_figure(fig, "category_performance.png")

segment_column = column_mapping.get("store_category")
segment_rows = group_metrics.loc[
    group_metrics["group_name"].eq(segment_column)
].sort_values("n_group_rows", ascending=False)
fig, ax = plt.subplots(figsize=(10, 5))
positions = np.arange(len(segment_rows))
ax.bar(
    positions - 0.2,
    segment_rows["lightgbm_mae"],
    width=0.4,
    label="LightGBM",
)
ax.bar(
    positions + 0.2,
    segment_rows["previous_week_mae"],
    width=0.4,
    label="Previous-week baseline",
)
ax.set_xticks(positions, segment_rows["group_value"], rotation=45, ha="right")
ax.set(title="Store-segment comparison", ylabel="MAE (units)")
ax.legend()
save_figure(fig, "store_segment_comparison.png")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(
    prediction_calibration["prediction_decile"],
    prediction_calibration["actual_demand_mean"],
    marker="o",
    label="Actual mean",
)
ax.plot(
    prediction_calibration["prediction_decile"],
    prediction_calibration["predicted_demand_mean"],
    marker="s",
    label="Predicted mean",
)
ax.set(
    title="Actual vs predicted demand by prediction decile",
    xlabel="Prediction decile",
    ylabel="Mean unit sales",
)
ax.legend()
save_figure(fig, "prediction_decile_calibration.png")

metric_names = [
    ("mae", "MAE"),
    ("rmse", "RMSE"),
    ("wape", "WAPE"),
]
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, (metric_name, label) in zip(axes, metric_names):
    values = [
        overall_metrics["lightgbm"][metric_name],
        overall_metrics["previous_week_baseline"][metric_name],
    ]
    ax.bar(["LightGBM", "Previous week"], values, color=["#4472C4", "#A5A5A5"])
    ax.set_title(label)
    ax.tick_params(axis="x", rotation=25)
fig.suptitle("LightGBM vs previous-week baseline")
save_figure(fig, "model_vs_previous_week_baseline.png")

print("Saved diagnostic figures:", [path.name for path in figure_paths])""")

    markdown("""## Section 14 — Interpretation and limitations

- The DML model used five-fold `GroupKFold` grouped by `time_period_index`,
  not a chronological holdout. Its training data covers the historical period.
  It has **no out-of-time causal validation** on this LightGBM test period.
- This evaluation tests the predictive LightGBM model only. It does not
  empirically validate counterfactual price effects.
- Inputs include realized same-week price, base price, feature/display/TPR
  indicators, and previous-week observed sales. This is a historical
  **conditional** prediction evaluation, not necessarily a deployable forecast
  made before those inputs are known.
- Do not infer policy lift or realized incremental profit from these metrics.
  Actual profit needs observed costs and accounting; hypothetical optimized
  profit is a separate model-based scenario.
- Segment metrics are descriptive. Groups marked small are not statistically
  reliable.""")

    markdown("""## Section 15 — Save evaluation outputs

All files are written under the new
`MyDrive/Dynamic_Pricing_DP/reports/demand_backtesting/` directory. The
training metrics, model files, causal results, and DP_01/DP_02 notebooks are
not written by this section. Reruns replace only these backtesting outputs;
unrelated existing files in the directory are left untouched and block saving.""")
    code("""import json

validate_managed_output_directory(OUTPUT_DIR, EXPECTED_OUTPUT_NAMES)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
predictions_path = OUTPUT_DIR / "test_predictions.parquet"
overall_path = OUTPUT_DIR / "overall_metrics.json"
groups_path = OUTPUT_DIR / "group_metrics.csv"
weekly_path = OUTPUT_DIR / "weekly_metrics.csv"
calibration_path = OUTPUT_DIR / "prediction_calibration.csv"
report_path = OUTPUT_DIR / "demand_backtesting_report.md"

prediction_frame.to_parquet(predictions_path, index=False)
group_metrics.to_csv(groups_path, index=False)
weekly_metrics.to_csv(weekly_path, index=False)
prediction_calibration.to_csv(calibration_path, index=False)

invalid_prediction_count = int(
    (~np.isfinite(prediction_frame["predicted_demand"].to_numpy(dtype=float))).sum()
)
overall_payload = {
    "panel_rows": int(len(panel)),
    "expected_panel_rows": EXPECTED_PANEL_ROWS,
    "feature_order": feature_order,
    "split_audit": split_audit,
    "sample_diagnostics": test_selection.sample_diagnostics,
    "overall_metrics": overall_metrics,
    "saved_metric_comparison": saved_metric_comparison,
    "metric_reproduction_within_tolerance": metric_reproduction_passed,
    "invalid_prediction_count": invalid_prediction_count,
    "dml_cross_fitting": dml_cross_fitting,
    "causal_out_of_time_validation": False,
    "policy_lift_evaluated": False,
}
overall_path.write_text(
    json.dumps(overall_payload, indent=2, allow_nan=False),
    encoding="utf-8",
)

lightgbm_metrics = overall_metrics["lightgbm"]
baseline_metrics = overall_metrics["previous_week_baseline"]
report_lines = [
    "# Historical Demand Backtesting Report",
    "",
    "## Scope",
    "",
    "This is a historical conditional predictive evaluation of the existing "
    "saved LightGBM demand model. It is not causal validation, a policy-lift "
    "estimate, or a profit optimization.",
    "",
    "Realized same-week price and promotion fields and rolling previous-week "
    "sales are included as model inputs. Consequently, this is not necessarily "
    "an unconditional future forecast with all predictors available in advance.",
    "",
    "## Data and split",
    "",
    f"- Clean panel rows: {len(panel):,}",
    f"- Model-ready rows: {test_selection.sample_diagnostics['model_sample_rows']:,}",
    f"- Test observations: {len(prediction_frame):,}",
    f"- Saved train periods: {split_audit['train_periods'][0]}–{split_audit['train_periods'][-1]}",
    f"- Saved validation periods: {split_audit['validation_periods'][0]}–{split_audit['validation_periods'][-1]}",
    f"- Saved test periods: {split_audit['test_periods'][0]}–{split_audit['test_periods'][-1]}",
    f"- Invalid predictions: {invalid_prediction_count:,}",
    f"- Test-period isolation: {not split_audit['training_test_overlap'] and not split_audit['validation_test_overlap']}",
    "",
    "## Overall predictive performance",
    "",
    "| Metric | Saved LightGBM | Reconstructed LightGBM | Previous-week baseline |",
    "|---|---:|---:|---:|",
]
for metric_name, label in (
    ("mae", "MAE"),
    ("rmse", "RMSE"),
    ("wape", "WAPE"),
    ("mean_prediction_bias", "Mean prediction bias"),
    ("median_absolute_error", "Median absolute error"),
):
    saved_key = {"mae": "MAE", "rmse": "RMSE", "wape": "WAPE"}.get(metric_name)
    saved_value = demand_metrics.get(saved_key) if saved_key else None
    report_lines.append(
        f"| {label} | {saved_value if saved_value is not None else 'n/a'} "
        f"| {lightgbm_metrics[metric_name] if lightgbm_metrics[metric_name] is not None else 'n/a'} "
        f"| {baseline_metrics[metric_name] if baseline_metrics[metric_name] is not None else 'n/a'} |"
    )
report_lines.extend(
    [
        "",
        f"Reconstructed saved-metric comparison within tolerance: **{metric_reproduction_passed}**.",
        "The comparison uses fixed tolerances of 0.01 MAE units, 0.02 RMSE units, "
        "and 0.001 absolute WAPE. Values are reported as calculated; they are "
        "not adjusted to match the saved metrics.",
        "",
        "## Causal and commercial limitations",
        "",
        f"The saved DML metadata records: `{dml_cross_fitting}`. This is "
        "five-fold week-grouped cross-fitting, not chronological holdout; its "
        "training data spans the historical period. No out-of-time DML "
        "validation was performed on the LightGBM test period, and no "
        "counterfactual price effect was tested here.",
        "",
        "No real-world policy lift, incremental profit, or price recommendation "
        "is calculated. Observed demand prediction is distinct from causal "
        "scenario optimization and from realized profit. Cost and inventory "
        "inputs are not available in this evaluation.",
        "",
        "Group and weekly tables are descriptive. Groups with fewer than 30 "
        "rows are flagged and should not be treated as statistically reliable.",
        "",
        "## Output files",
        "",
        *[f"- `{path.name}`" for path in (
            overall_path,
            groups_path,
            weekly_path,
            calibration_path,
            predictions_path,
            *figure_paths,
        )],
    ]
)
report_path.write_text("\\n".join(report_lines) + "\\n", encoding="utf-8")

print("Saved backtesting outputs to:", OUTPUT_DIR)
for path in (
    report_path,
    overall_path,
    groups_path,
    weekly_path,
    calibration_path,
    predictions_path,
    *figure_paths,
):
    print("-", path.name, path.stat().st_size, "bytes")""")

    return notebook


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the Colab historical demand backtesting notebook."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=NOTEBOOK_PATH,
        help="destination for the generated notebook",
    )
    output_path = parser.parse_args().output
    notebook = build_notebook()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, output_path)
    print(f"Created {output_path}")


if __name__ == "__main__":
    main()

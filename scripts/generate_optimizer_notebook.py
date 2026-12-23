import argparse
from pathlib import Path
import textwrap

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OPTIMIZER_SOURCE = PROJECT_ROOT / "ml" / "optimization" / "profit_optimizer.py"
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "DP_02_Profit_Optimization.ipynb"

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


def guarded_code(source: str, message: str) -> str:
    body = textwrap.indent(source.strip("\n"), "    ")
    return (
        "if scenario_ready:\n"
        + body
        + "\nelse:\n"
        + f"    print({message!r})"
    )


markdown("""# Section 1 — Project introduction

## Dynamic Pricing — Constraint-Aware Causal Profit Optimization

This notebook combines the saved LightGBM demand forecast at the observed current price with context-specific price effects from the saved EconML LinearDML model. It searches only the supplied candidate prices and applies observed product/store price support plus the business constraints you provide.

The demand model is predictive; DML estimates an observational conditional price response under identification assumptions. Neither model proves what a real intervention will cause. A recommendation is blocked if the DML inference gate fails or no candidate is feasible.""")

markdown("""## Section 2 — Load trained artifacts

Run this using the connected Google Colab runtime. It mounts the existing Google Drive project and loads, but does not retrain, the saved models and metadata. Missing files or incompatible metadata stop the workflow.""")

code("""from pathlib import Path
import json
import warnings
import joblib
import numpy as np
import pandas as pd

try:
    from google.colab import drive
except ImportError as exc:
    raise RuntimeError(
        "Connect this notebook to the Google Colab hosted runtime; local Python is not supported."
    ) from exc

drive.mount("/content/drive", force_remount=False)
PROJECT_DRIVE = Path("/content/drive/MyDrive/Dynamic_Pricing_DP")
PANEL_PATH = PROJECT_DRIVE / "datasets" / "processed" / "clean_product_store_week_panel.parquet"
DML_MODEL_PATH = PROJECT_DRIVE / "artifacts" / "causal_model" / "linear_dml.joblib"
MODIFIER_ENCODER_PATH = PROJECT_DRIVE / "artifacts" / "causal_model" / "dml_effect_modifier_encoder.joblib"
DEMAND_MODEL_PATH = PROJECT_DRIVE / "artifacts" / "demand_model" / "lightgbm_demand.joblib"
BASELINE_MODEL_PATH = PROJECT_DRIVE / "artifacts" / "evaluation" / "baseline_loglog_model.joblib"
FEATURE_METADATA_PATH = PROJECT_DRIVE / "artifacts" / "evaluation" / "feature_column_metadata.joblib"
PREPROCESSING_PATH = PROJECT_DRIVE / "metadata" / "preprocessing_configuration.joblib"
DML_RESULTS_PATH = PROJECT_DRIVE / "artifacts" / "evaluation" / "dml_elasticity_results.json"
DEMAND_METRICS_PATH = PROJECT_DRIVE / "artifacts" / "evaluation" / "demand_metrics.json"
VERSIONS_PATH = PROJECT_DRIVE / "metadata" / "library_versions.json"
REPORT_DIR = PROJECT_DRIVE / "reports"

required_paths = [
    PANEL_PATH,
    DML_MODEL_PATH,
    MODIFIER_ENCODER_PATH,
    DEMAND_MODEL_PATH,
    BASELINE_MODEL_PATH,
    FEATURE_METADATA_PATH,
    PREPROCESSING_PATH,
    DML_RESULTS_PATH,
    DEMAND_METRICS_PATH,
    VERSIONS_PATH,
]
missing_paths = [str(path) for path in required_paths if not path.is_file()]
if missing_paths:
    raise FileNotFoundError(
        "Required trained artifact/data files are missing:\\n- "
        + "\\n- ".join(missing_paths)
    )

dml_model = joblib.load(DML_MODEL_PATH)
effect_modifier_encoder = joblib.load(MODIFIER_ENCODER_PATH)
demand_model = joblib.load(DEMAND_MODEL_PATH)
baseline_model = joblib.load(BASELINE_MODEL_PATH)
feature_metadata = joblib.load(FEATURE_METADATA_PATH)
column_mapping = joblib.load(PREPROCESSING_PATH)
dml_results = json.loads(DML_RESULTS_PATH.read_text(encoding="utf-8"))
demand_metrics = json.loads(DEMAND_METRICS_PATH.read_text(encoding="utf-8"))
model_versions = json.loads(VERSIONS_PATH.read_text(encoding="utf-8"))
panel = pd.read_parquet(PANEL_PATH)

prediction_features = list(feature_metadata["demand_features"])
modifier_columns = list(feature_metadata["dml_effect_modifier_fields"])
expected_modifiers = {"CATEGORY", "SEG_VALUE_NAME"}
if set(modifier_columns) != expected_modifiers:
    raise ValueError(
        "Saved DML modifier metadata must contain CATEGORY and SEG_VALUE_NAME; "
        f"found {modifier_columns!r}."
    )
if dml_results.get("effect_modifier_columns") != modifier_columns:
    raise ValueError(
        "DML result metadata and feature-column metadata disagree on modifier order."
    )
if feature_metadata.get("target") != column_mapping.get("unit_sales"):
    raise ValueError("Saved target metadata does not match the preprocessing mapping.")
if feature_metadata.get("treatment") != "log_shelf_price":
    raise ValueError("Saved DML treatment is not log_shelf_price.")
if feature_metadata.get("outcome") != "log_positive_unit_sales":
    raise ValueError("Saved DML outcome is not log_positive_unit_sales.")
if not callable(getattr(demand_model, "predict", None)):
    raise TypeError("Loaded demand model does not provide predict().")
if not callable(getattr(dml_model, "effect", None)):
    raise TypeError("Loaded DML model does not provide effect().")
if not callable(getattr(dml_model, "effect_interval", None)):
    raise TypeError("Loaded DML model does not provide effect_interval().")
if not callable(getattr(effect_modifier_encoder, "transform", None)):
    raise TypeError("Loaded modifier encoder does not provide transform().")

panel_rows_loaded = len(panel)
print("Loaded panel rows:", panel_rows_loaded)
print("Loaded causal model:", type(dml_model).__name__)
print("Loaded modifier encoder:", type(effect_modifier_encoder).__name__)
print("Loaded demand model:", type(demand_model).__name__)
print("Saved effect-modifier order:", modifier_columns)
print("Saved demand feature order:", prediction_features)
print("Training model versions:", model_versions)
print("DML final-stage design:", dml_results["final_stage_design"])
print("DML inference warnings:", dml_results.get("inference_warnings", []))
print("Demand target:", demand_metrics.get("target"))

smoke_price_column = column_mapping["shelf_price"]
smoke_rows = panel.dropna(subset=[smoke_price_column, *modifier_columns])
smoke_rows = smoke_rows.loc[smoke_rows[smoke_price_column].gt(0)]
if smoke_rows.empty:
    raise ValueError("No complete positive-price row is available for the DML load smoke test.")
smoke_row = smoke_rows.iloc[[0]]
smoke_modifiers = smoke_row[modifier_columns].copy()
for column in modifier_columns:
    smoke_modifiers[column] = (
        smoke_modifiers[column]
        .astype("string")
        .fillna("__UNKNOWN__")
        .str.strip()
        .replace("", "__UNKNOWN__")
        .astype(str)
    )
smoke_encoded = effect_modifier_encoder.transform(smoke_modifiers)
if hasattr(smoke_encoded, "toarray"):
    smoke_encoded = smoke_encoded.toarray()
smoke_price = float(smoke_row.iloc[0][smoke_price_column])
smoke_treatment = np.asarray([np.log(smoke_price)])
with warnings.catch_warnings(record=True) as smoke_warnings:
    warnings.simplefilter("always")
    smoke_effect = np.asarray(
        dml_model.effect(
            X=smoke_encoded,
            T0=smoke_treatment,
            T1=smoke_treatment,
        ),
        dtype=float,
    ).reshape(-1)
    smoke_lower, smoke_upper = dml_model.effect_interval(
        X=smoke_encoded,
        T0=smoke_treatment,
        T1=smoke_treatment,
        alpha=0.05,
    )
smoke_warning_messages = [str(item.message) for item in smoke_warnings]
if any(
    "under-determined" in message.lower()
    or "underdetermined" in message.lower()
    or "inference will be invalid" in message.lower()
    for message in smoke_warning_messages
):
    raise RuntimeError(
        "Saved DML artifact emitted an invalid-inference warning in its "
        "current-price identity smoke test."
    )
if smoke_effect.size != 1 or not np.isfinite(smoke_effect[0]):
    raise ValueError("Saved DML artifact returned an invalid identity effect.")
if not np.isclose(smoke_effect[0], 0.0, rtol=0.0, atol=1e-10):
    raise RuntimeError("Saved DML artifact failed the current-price identity.")
smoke_bounds = np.asarray(
    [smoke_lower, smoke_upper], dtype=float
).reshape(2, -1)
if (
    smoke_bounds.shape[1] != 1
    or not np.isfinite(smoke_bounds).all()
    or smoke_bounds[0, 0] > smoke_bounds[1, 0]
):
    raise ValueError("Saved DML artifact returned invalid identity intervals.")
print("Saved DML current-price identity smoke test: passed; effect=0.")""")

code(OPTIMIZER_SOURCE.read_text(encoding="utf-8"))

markdown("""### Section 2.5 — Discover eligible product/store pairs

This table is derived from the loaded clean panel. A pair is eligible when its latest positive-price row has every saved demand feature, and it has at least 12 historical positive-price observations. Twelve matches the optimizer's existing sparse-history threshold; it is a screening rule, not proof of causal overlap. The table shows up to 25 pairs.""")

code("""
scenario_ready = False
product_store_ready = False

product_col = column_mapping["product_id"]
store_col = column_mapping["store_id"]
time_col = column_mapping["time_period"]
unit_col = column_mapping["unit_sales"]
price_col = column_mapping["shelf_price"]
MIN_DISCOVERY_HISTORY = 12

generated_features = {
    "week_number", "month", "year", "lag_unit_sales", "lag_shelf_price"
}
required_columns = {
    product_col,
    store_col,
    time_col,
    unit_col,
    price_col,
    *[feature for feature in prediction_features if feature not in generated_features],
    *modifier_columns,
}
missing_columns = sorted(required_columns - set(panel.columns))
if missing_columns:
    raise ValueError(
        "Clean panel is missing required source/model columns: "
        + ", ".join(missing_columns)
    )

panel_scenario = panel.copy()
panel_scenario[product_col] = panel_scenario[product_col].astype("string").str.strip()
panel_scenario[store_col] = panel_scenario[store_col].astype("string").str.strip()
panel_scenario[time_col] = pd.to_datetime(panel_scenario[time_col], errors="coerce")
panel_scenario[price_col] = pd.to_numeric(
    panel_scenario[price_col], errors="coerce"
)
panel_scenario = panel_scenario.dropna(
    subset=[product_col, store_col, time_col]
).copy()
panel_scenario = panel_scenario.loc[
    panel_scenario[product_col].ne("") & panel_scenario[store_col].ne("")
].copy()
if "time_period_index" not in panel_scenario:
    period_lookup = (
        panel_scenario[time_col]
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )
    period_to_index = {period: index for index, period in period_lookup.items()}
    panel_scenario["time_period_index"] = panel_scenario[time_col].map(period_to_index)
panel_scenario["time_period_index"] = pd.to_numeric(
    panel_scenario["time_period_index"], errors="coerce"
)

panel_scenario["week_number"] = panel_scenario[time_col].dt.isocalendar().week.astype(int)
panel_scenario["month"] = panel_scenario[time_col].dt.month
panel_scenario["year"] = panel_scenario[time_col].dt.year
panel_scenario = panel_scenario.sort_values(
    [product_col, store_col, time_col]
).copy()
group_keys = [product_col, store_col]
panel_scenario["_previous_sales"] = panel_scenario.groupby(group_keys)[unit_col].shift(1)
panel_scenario["_previous_period"] = panel_scenario.groupby(group_keys)[
    "time_period_index"
].shift(1)
panel_scenario["_previous_price"] = panel_scenario.groupby(group_keys)[price_col].shift(1)
consecutive_week = (
    panel_scenario["time_period_index"] - panel_scenario["_previous_period"] == 1
)
panel_scenario["lag_unit_sales"] = panel_scenario["_previous_sales"].where(
    consecutive_week
)
panel_scenario["lag_shelf_price"] = panel_scenario["_previous_price"].where(
    consecutive_week
)
panel_scenario = panel_scenario.drop(
    columns=["_previous_sales", "_previous_period", "_previous_price"]
)

clean_features = panel_scenario[prediction_features].replace(
    [np.inf, -np.inf], np.nan
)
complete_feature_rows = clean_features.notna().all(axis=1)
price_values = panel_scenario[price_col].to_numpy(dtype=float, na_value=np.nan)
positive_price_mask = pd.Series(
    np.isfinite(price_values) & (price_values > 0),
    index=panel_scenario.index,
)
positive_price_rows = panel_scenario.loc[positive_price_mask].copy()
group_keys = [product_col, store_col]
price_support = positive_price_rows.groupby(
    group_keys, as_index=False, sort=False
).agg(
    historical_min_price=(price_col, "min"),
    historical_max_price=(price_col, "max"),
    historical_positive_price_observations=(price_col, "size"),
)
eligible_context_rows = panel_scenario.loc[
    complete_feature_rows & positive_price_mask
].sort_values(time_col)
latest_context_rows = eligible_context_rows.groupby(
    group_keys, sort=False, as_index=False
).tail(1)
eligible_product_stores = latest_context_rows.merge(
    price_support,
    on=group_keys,
    how="inner",
    validate="one_to_one",
)
eligible_product_stores = eligible_product_stores.loc[
    eligible_product_stores["historical_positive_price_observations"]
    >= MIN_DISCOVERY_HISTORY
].copy()
discovery_table = eligible_product_stores[
    [
        product_col,
        store_col,
        "CATEGORY",
        "SEG_VALUE_NAME",
        time_col,
        price_col,
        "historical_min_price",
        "historical_max_price",
        "historical_positive_price_observations",
    ]
].rename(
    columns={
        product_col: "UPC",
        store_col: "STORE_NUM",
        time_col: "latest_context_date",
        price_col: "latest_observed_price",
    }
)
discovery_table = discovery_table.sort_values(
    [
        "historical_positive_price_observations",
        "latest_context_date",
        "UPC",
        "STORE_NUM",
    ],
    ascending=[False, False, True, True],
).head(25).reset_index(drop=True)
print(
    "Eligible product/store pairs:",
    len(eligible_product_stores),
    "| minimum positive-price history:",
    MIN_DISCOVERY_HISTORY,
)
display(discovery_table)""")

markdown("""## Section 3 — Select product and store

Choose a UPC and its corresponding store number from the discovery table above. The selected context is the latest row with all saved LightGBM features and a positive observed price. Calendar and lag features use the same consecutive-week rule as training. Missing or ineligible selections leave the scenario disabled; they do not raise a traceback.""")

code("""PRODUCT_UPC = None
STORE_NUM = None
scenario_ready = False
product_store_ready = False

missing_selection = [
    name
    for name, value in {"PRODUCT_UPC": PRODUCT_UPC, "STORE_NUM": STORE_NUM}.items()
    if value is None or (isinstance(value, str) and not value.strip())
]
if missing_selection:
    print(
        "SKIPPED: set these real inputs from the discovery table: "
        + ", ".join(missing_selection)
    )
    display(discovery_table)
else:
    product_key = str(PRODUCT_UPC).strip()
    store_key = str(STORE_NUM).strip()
    selected_pair = discovery_table.loc[
        discovery_table["UPC"].eq(product_key)
        & discovery_table["STORE_NUM"].eq(store_key)
    ]
    if selected_pair.empty:
        print(
            "SKIPPED: the UPC/store pair is not in the eligible "
            "discovery table; choose a listed pair."
        )
        display(discovery_table)
    else:
        product_store_rows = panel_scenario.loc[
            panel_scenario[product_col].eq(product_key)
            & panel_scenario[store_col].eq(store_key)
        ].copy()
        context_rows = panel_scenario.loc[
            product_store_rows.index.intersection(
                panel_scenario.index[
                    complete_feature_rows & positive_price_mask
                ]
            )
        ].sort_values(time_col)
        context_row = context_rows.iloc[-1]
        context = context_rows.iloc[[-1]][prediction_features].copy()
        current_price = float(context_row[price_col])
        effect_modifier_context = context_row[modifier_columns].to_frame().T
        observed_prices = positive_price_rows.loc[
            positive_price_rows[product_col].eq(product_key)
            & positive_price_rows[store_col].eq(store_key),
            price_col,
        ].to_numpy(dtype=float)

        product_category = context_row["CATEGORY"]
        store_segment = context_row["SEG_VALUE_NAME"]
        historical_average_price = float(observed_prices.mean())
        historical_min_price = float(observed_prices.min())
        historical_max_price = float(observed_prices.max())
        historical_average_demand = float(
            product_store_rows[unit_col].dropna().astype(float).mean()
        )
        selection_summary = pd.Series(
            {
                "UPC": product_key,
                "STORE_NUM": store_key,
                "Product category": product_category,
                "Store segment": store_segment,
                "Context date": context_row[time_col],
                "Current observed price": current_price,
                "Historical average price": historical_average_price,
                "Historical average weekly units": historical_average_demand,
                "Historical positive-price range": (
                    historical_min_price, historical_max_price
                ),
                "Historical positive-price observations": int(observed_prices.size),
            },
            name="Selected product/store",
        )
        display(selection_summary.to_frame())
        print("Observed current context features:")
        display(context)
        product_store_ready = True""")

markdown("""## Section 4 — Configure the business scenario

Required real inputs are `PRODUCT_UPC` and its matching `STORE_NUM` from the discovery table, actual user-supplied `UNIT_COST` per unit in the dataset's price units, and numeric `CANDIDATE_PRICES` inside that pair's observed price range. Unit cost is never inferred from `SPEND`, `BASE_PRICE`, or another dataset field. Optional constraints are `MIN_PRICE`, `MAX_PRICE`, `INVENTORY_UNITS`, and `MIN_GROSS_MARGIN_RATE`; omitted inventory means the results are unconstrained by stock.""")

code("""UNIT_COST = None
CANDIDATE_PRICES = None
MIN_PRICE = None
MAX_PRICE = None
INVENTORY_UNITS = None
MIN_GROSS_MARGIN_RATE = None
DECISION_RULE = "point_estimate"

scenario_ready = False
if not product_store_ready:
    print("SKIPPED: select an eligible real UPC/store pair in Section 3 first.")
else:
    missing_scenario = [
        name
        for name, value in {
            "UNIT_COST": UNIT_COST,
            "CANDIDATE_PRICES": CANDIDATE_PRICES,
        }.items()
        if value is None
    ]
    if missing_scenario:
        print(
            "SKIPPED: supply actual business inputs: "
            + ", ".join(missing_scenario)
        )
    else:
        try:
            if isinstance(UNIT_COST, (bool, np.bool_)):
                raise TypeError("unit cost must not be a boolean")
            unit_cost_value = float(UNIT_COST)
            candidate_price_values = np.asarray(CANDIDATE_PRICES, dtype=float)
        except (TypeError, ValueError, OverflowError):
            print("SKIPPED: unit cost and candidate prices must be numeric.")
        else:
            if (
                not np.isfinite(unit_cost_value)
                or unit_cost_value < 0
                or candidate_price_values.ndim != 1
                or candidate_price_values.size == 0
                or not np.isfinite(candidate_price_values).all()
                or (candidate_price_values <= 0).any()
                or np.unique(candidate_price_values).size != candidate_price_values.size
            ):
                print(
                    "SKIPPED: provide a finite nonnegative unit cost "
                    "and a nonempty list of unique positive candidate prices."
                )
            elif (
                (candidate_price_values < historical_min_price).any()
                or (candidate_price_values > historical_max_price).any()
            ):
                print(
                    "SKIPPED: every candidate price must be within "
                    f"the observed range [{historical_min_price}, {historical_max_price}]."
                )
            else:
                UNIT_COST = unit_cost_value
                CANDIDATE_PRICES = candidate_price_values.tolist()
                scenario_ready = True
                print("Business inputs validated; scenario is ready.")
                if INVENTORY_UNITS is None:
                    print(
                        "Inventory constraint: not supplied; results are "
                        "unconstrained by stock."
                    )
                else:
                    print("Inventory constraint:", INVENTORY_UNITS, "units.")
                print("Approved price bounds:", MIN_PRICE, "to", MAX_PRICE)
                print("Minimum gross margin rate:", MIN_GROSS_MARGIN_RATE)
                print("Decision rule:", DECISION_RULE)""")

code("""scenario_output_paths = [
    REPORT_DIR / "optimization_plots",
    REPORT_DIR / "profit_optimization_candidates.csv",
    REPORT_DIR / "DP_optimization_report.md",
]

def snapshot_optimization_outputs(paths):
    snapshot = {}
    for path in paths:
        if path.is_dir():
            entries = {}
            for child in sorted(path.rglob("*")):
                child_stat = child.stat()
                entries[str(child.relative_to(path))] = {
                    "is_directory": child.is_dir(),
                    "size_bytes": child_stat.st_size,
                    "modified_ns": child_stat.st_mtime_ns,
                }
            path_stat = path.stat()
            snapshot[str(path)] = {
                "exists": True,
                "is_directory": True,
                "modified_ns": path_stat.st_mtime_ns,
                "entries": entries,
            }
        elif path.is_file():
            path_stat = path.stat()
            snapshot[str(path)] = {
                "exists": True,
                "is_directory": False,
                "size_bytes": path_stat.st_size,
                "modified_ns": path_stat.st_mtime_ns,
            }
        else:
            snapshot[str(path)] = {"exists": False}
    return snapshot

optimization_outputs_before = snapshot_optimization_outputs(scenario_output_paths)
print("Optimization output paths before Sections 5-10:")
print(json.dumps(optimization_outputs_before, indent=2, sort_keys=True))""")

markdown("""## Section 5 — Estimate baseline demand at the current price

The saved LightGBM pipeline predicts `log1p(unit_sales)`. Its inverse transform is evaluated only on the latest observed context, including its current observed `PRICE`; no direct LightGBM candidate-price prediction is used as the causal counterfactual.

No validation residuals or saved smearing factor are available for this fitted model. The notebook therefore does not invent a retransformation correction; `expm1` baseline estimates may have retransformation bias, which remains a limitation.""")

code(guarded_code("""baseline_log1p = np.asarray(demand_model.predict(context), dtype=float).reshape(-1)
if baseline_log1p.size != 1 or not np.isfinite(baseline_log1p[0]):
    raise ValueError("The saved demand model returned an invalid baseline prediction.")
if baseline_log1p[0] > np.log(np.finfo(float).max) - 1:
    raise ValueError("Baseline prediction is too large to invert safely.")
baseline_units = float(max(np.expm1(baseline_log1p[0]), 0.0))
print("Context date:", context_row[time_col])
print("Observed current price:", current_price)
print("Predicted baseline log1p(units):", float(baseline_log1p[0]))
print("Predicted baseline units at current price:", baseline_units)
print("Retransformation correction: none; validation residuals were not saved.")""",
    "SKIPPED: valid product/store and business inputs are required.",
))

markdown("""## Section 6 — Estimate context-specific causal demand scenarios

For each supplied candidate, the saved modifier encoder transforms the selected row's `CATEGORY` and `SEG_VALUE_NAME` in the exact metadata order. LinearDML estimates the change in log demand from `log(current_price)` to `log(candidate_price)`. Non-price features are held fixed.

Counterfactual demand is `baseline_units * exp(DML log-demand effect)`. The lower and upper demand sensitivities transform the conditional DML effect interval while holding baseline demand fixed. These intervals express DML effect uncertainty only, not LightGBM baseline forecast uncertainty or a complete prediction interval.""")

markdown("""## Section 7 — Apply support and business constraints

The optimizer rejects out-of-support and locally sparse candidates, enforces approved price and gross-margin bounds, and caps fulfilled units only when inventory is supplied. The default objective uses central expected gross profit; `DECISION_RULE = "conservative_lower_bound"` selects by the lower-bound gross-profit sensitivity instead. Neither rule converts observational estimates into guaranteed outcomes.""")

code(guarded_code("""optimization = optimize_causal_gross_profit(
    demand_model=demand_model,
    dml_model=dml_model,
    effect_modifier_encoder=effect_modifier_encoder,
    baseline_context=context,
    effect_modifier_context=effect_modifier_context,
    current_price=current_price,
    unit_cost=UNIT_COST,
    candidate_prices=CANDIDATE_PRICES,
    price_column=price_col,
    effect_modifier_columns=modifier_columns,
    historical_prices=observed_prices,
    min_price=MIN_PRICE,
    max_price=MAX_PRICE,
    inventory_units=INVENTORY_UNITS,
    min_gross_margin_rate=MIN_GROSS_MARGIN_RATE,
    decision_rule=DECISION_RULE,
    inference_warnings=dml_results.get("inference_warnings", []),
    final_stage_rank=dml_results["final_stage_design"]["matrix_rank"],
    final_stage_columns=dml_results["final_stage_design"]["columns_including_intercept"],
)

print("Current price, demand, revenue, gross profit and margin:")
print(
    current_price,
    optimization.current_demand,
    optimization.current_revenue,
    optimization.current_gross_profit,
    optimization.current_gross_margin_rate,
)
print("Product/store price-support diagnostics:")
print(json.dumps(optimization.support_diagnostics, indent=2))
print("Candidate comparison:")
display(optimization.candidates)
if optimization.recommended_price is None:
    print("No causal recommendation:", optimization.recommendation_reason)
else:
    print("Recommended feasible candidate:", optimization.recommended_price)
    print("Expected demand:", optimization.recommended_demand)
    print("Expected fulfilled units:", optimization.recommended_fulfilled_units)
    print("Expected revenue:", optimization.recommended_revenue)
    print("Expected gross profit:", optimization.recommended_gross_profit)
    print("Gross-profit difference from current:", optimization.gross_profit_difference)
    print("Gross-margin rate:", optimization.recommended_gross_margin_rate)
print("DML inference valid:", optimization.inference_valid)
print("Inference warnings:", list(optimization.inference_warnings))""",
    "SKIPPED: no validated real pricing scenario is ready.",
))

markdown("""## Section 8 — Visualize candidate and uncertainty sensitivity

The figures use only the selected real scenario, saved to Google Drive. They display candidate point estimates, conditional DML effect sensitivity, the current-price comparison, and price-grid gross-profit sensitivity across the context-specific DML elasticity interval.""")

code(guarded_code("""import matplotlib.pyplot as plt

scenario_dir = REPORT_DIR / "optimization_plots"
scenario_dir.mkdir(parents=True, exist_ok=True)
candidate_table = optimization.candidates.sort_values("candidate_price").copy()
candidate_prices = candidate_table["candidate_price"].to_numpy(dtype=float)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(candidate_prices, candidate_table["expected_demand"], marker="o")
if optimization.inference_valid:
    ax.fill_between(
        candidate_prices,
        candidate_table["lower_demand_sensitivity"].to_numpy(dtype=float),
        candidate_table["upper_demand_sensitivity"].to_numpy(dtype=float),
        alpha=0.2,
        label="DML effect sensitivity",
    )
else:
    ax.text(
        0.5,
        0.95,
        "DML inference invalid; no causal recommendation",
        transform=ax.transAxes,
        ha="center",
        va="top",
    )
ax.axvline(current_price, linestyle="--", color="black", label="Current price")
ax.set(title="Candidate price vs causally adjusted demand", xlabel="Price", ylabel="Expected units")
ax.legend()
fig.tight_layout()
fig.savefig(scenario_dir / "01_price_vs_demand.png", dpi=150)
plt.show()

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(candidate_prices, candidate_table["expected_revenue"], marker="o")
ax.axvline(current_price, linestyle="--", color="black", label="Current price")
ax.set(title="Candidate price vs expected revenue", xlabel="Price", ylabel="Revenue")
ax.legend()
fig.tight_layout()
fig.savefig(scenario_dir / "02_price_vs_revenue.png", dpi=150)
plt.show()

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(candidate_prices, candidate_table["expected_gross_profit"], marker="o", label="Point estimate")
if optimization.inference_valid:
    ax.plot(
        candidate_prices,
        candidate_table["lower_gross_profit_sensitivity"],
        linestyle=":",
        label="Lower DML sensitivity",
    )
    ax.plot(
        candidate_prices,
        candidate_table["upper_gross_profit_sensitivity"],
        linestyle=":",
        label="Upper DML sensitivity",
    )
ax.axvline(current_price, linestyle="--", color="black", label="Current price")
ax.set(title="Candidate price vs expected gross profit", xlabel="Price", ylabel="Gross profit")
ax.legend()
fig.tight_layout()
fig.savefig(scenario_dir / "03_price_vs_gross_profit.png", dpi=150)
plt.show()

fig, ax = plt.subplots(figsize=(7, 5))
comparison_labels = ["Current price"]
comparison_profit = [optimization.current_gross_profit]
if optimization.recommended_price is not None:
    comparison_labels.append("Recommended price")
    comparison_profit.append(optimization.recommended_gross_profit)
    ax.bar(comparison_labels, comparison_profit, color=["#64748b", "#0f766e"])
else:
    ax.bar(comparison_labels, comparison_profit, color=["#64748b"])
    ax.text(
        0.5,
        0.95,
        "No feasible causal recommendation",
        transform=ax.transAxes,
        ha="center",
        va="top",
    )
ax.set(title="Current vs recommended gross profit", ylabel="Gross profit")
fig.tight_layout()
fig.savefig(scenario_dir / "04_current_vs_recommended.png", dpi=150)
plt.show()

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(candidate_prices, candidate_table["expected_demand"], marker="o", label="Point demand")
if optimization.inference_valid:
    ax.fill_between(
        candidate_prices,
        candidate_table["lower_demand_sensitivity"].to_numpy(dtype=float),
        candidate_table["upper_demand_sensitivity"].to_numpy(dtype=float),
        alpha=0.25,
        label="Conditional DML effect interval",
    )
else:
    ax.text(
        0.5,
        0.95,
        "DML inference invalid; interval omitted",
        transform=ax.transAxes,
        ha="center",
        va="top",
    )
ax.set(title="DML demand sensitivity by candidate", xlabel="Price", ylabel="Expected units")
ax.legend()
fig.tight_layout()
fig.savefig(scenario_dir / "05_dml_demand_uncertainty.png", dpi=150)
plt.show()

finite_elasticities = candidate_table.loc[
    np.isfinite(candidate_table["dml_elasticity"])
    & np.isfinite(candidate_table["dml_elasticity_lower"])
    & np.isfinite(candidate_table["dml_elasticity_upper"])
]
fig, ax = plt.subplots(figsize=(8, 5))
if not optimization.inference_valid or finite_elasticities.empty:
    ax.text(0.5, 0.5, "DML elasticity interval unavailable", ha="center", va="center")
else:
    elasticity_row = finite_elasticities.iloc[0]
    price_grid = np.linspace(historical_min_price, historical_max_price, 100)
    for label, elasticity in (
        ("Lower DML elasticity", elasticity_row["dml_elasticity_lower"]),
        ("Point DML elasticity", elasticity_row["dml_elasticity"]),
        ("Upper DML elasticity", elasticity_row["dml_elasticity_upper"]),
    ):
        grid_demand = baseline_units * np.exp(
            float(elasticity) * np.log(price_grid / current_price)
        )
        grid_fulfilled = (
            grid_demand
            if INVENTORY_UNITS is None
            else np.minimum(grid_demand, float(INVENTORY_UNITS))
        )
        ax.plot(
            price_grid,
            (price_grid - float(UNIT_COST)) * grid_fulfilled,
            label=label,
        )
ax.set(
    title="Gross-profit sensitivity to context-specific DML elasticity",
    xlabel="Price within observed support",
    ylabel="Gross profit",
)
ax.legend()
fig.tight_layout()
fig.savefig(scenario_dir / "06_gross_profit_elasticity_sensitivity.png", dpi=150)
plt.show()

candidate_csv = REPORT_DIR / "profit_optimization_candidates.csv"
optimization.candidates.to_csv(candidate_csv, index=False)
print("Saved candidate comparison:", candidate_csv)
print("Saved figures:", scenario_dir)""",
    "SKIPPED: no validated real pricing scenario; no plots or CSV were generated.",
))

markdown("""## Section 9 — Interpret the real scenario

The next cell reports the selected candidate, demand and financial changes, binding restrictions, DML uncertainty sensitivity, and whether the best candidate changes under the lower-bound decision rule. No recommendation is asserted when the inference or feasibility gates fail.""")

code(guarded_code("""print("Decision:", optimization.recommendation_reason)
print("Current expected demand:", optimization.current_demand)
print("Current expected revenue:", optimization.current_revenue)
print("Current gross profit:", optimization.current_gross_profit)
if optimization.recommended_price is None:
    print("Recommended price: none")
else:
    demand_change = optimization.recommended_demand - optimization.current_demand
    demand_change_pct = (
        demand_change / optimization.current_demand * 100
        if optimization.current_demand > 0 else None
    )
    revenue_change = optimization.recommended_revenue - optimization.current_revenue
    print("Recommended demand:", optimization.recommended_demand)
    print("Demand change:", demand_change, "| percent:", demand_change_pct)
    print("Recommended revenue:", optimization.recommended_revenue)
    print("Revenue change:", revenue_change)
    print("Recommended gross profit:", optimization.recommended_gross_profit)
    print("Gross-profit change:", optimization.gross_profit_difference)
    print("Absolute gross-profit difference:", optimization.absolute_gross_profit_difference)
    print("Gross-profit percent difference:", optimization.gross_profit_difference_percent)
    print("Recommended gross-margin rate:", optimization.recommended_gross_margin_rate)

infeasible = optimization.candidates.loc[
    ~optimization.candidates["business_feasible"],
    ["candidate_price", "feasibility_status"],
]
print("Candidates rejected by support/business constraints:")
display(infeasible)
print("Product/store price support:", json.dumps(optimization.support_diagnostics, indent=2))
if optimization.support_diagnostics["sparse_history_flag"]:
    print("Limitation: this product/store has fewer than 12 historical positive-price observations.")
print("Stock constraint:", "unconstrained" if INVENTORY_UNITS is None else INVENTORY_UNITS)

point_candidates = optimization.candidates.loc[optimization.candidates["business_feasible"]]
if not optimization.inference_valid:
    print("Elasticity decision sensitivity: unavailable; DML inference is invalid.")
elif optimization.recommended_price is not None and not point_candidates.empty:
    point_winner = point_candidates.loc[
        point_candidates["expected_gross_profit"].idxmax(), "candidate_price"
    ]
    lower_candidates = point_candidates.dropna(
        subset=["lower_gross_profit_sensitivity"]
    )
    if lower_candidates.empty:
        print("Elasticity decision sensitivity: unavailable; lower-bound intervals are missing.")
    else:
        lower_winner = lower_candidates.loc[
            lower_candidates["lower_gross_profit_sensitivity"].idxmax(),
            "candidate_price",
        ]
        print("Point-estimate best price:", point_winner)
        print("Lower-bound sensitivity best price:", lower_winner)
        print(
            "Decision sensitivity:",
            "same candidate" if point_winner == lower_winner else "candidate changes; not robust to DML effect uncertainty",
        )
print(
    "Uncertainty caveat: DML effect intervals do not include LightGBM baseline "
    "forecast uncertainty or all sources of business-profit uncertainty."
)""",
    "SKIPPED: no validated real pricing scenario to interpret.",
))

markdown("""## Section 10 — Save the scenario report

The report is written only after a real product/store, cost, candidate list, saved-model execution, and support/constraint evaluation have completed. A missing or infeasible recommendation is reported as such; no synthetic scenario or fabricated profit claim is written.""")

code(guarded_code("""if "optimization" not in globals():
    raise RuntimeError("Run the real scenario and optimization sections before reporting.")

report_path = REPORT_DIR / "DP_optimization_report.md"
candidate_summary = optimization.candidates.to_csv(index=False)
report_lines = [
    "# Dynamic Pricing Optimization Report",
    "",
    "## Scenario inputs",
    f"- Product UPC: {PRODUCT_UPC}",
    f"- Store number: {STORE_NUM}",
    f"- Context date: {context_row[time_col]}",
    f"- Current observed price: {current_price}",
    f"- Unit cost (user supplied): {UNIT_COST}",
    f"- Candidate prices: {list(CANDIDATE_PRICES)}",
    f"- Approved price bounds: {MIN_PRICE} to {MAX_PRICE}",
    f"- Inventory units: {INVENTORY_UNITS}",
    f"- Minimum gross-margin rate: {MIN_GROSS_MARGIN_RATE}",
    f"- Decision rule: {DECISION_RULE}",
    "",
    "## Model artifacts and versions",
    f"- DML model: {DML_MODEL_PATH}",
    f"- Effect-modifier encoder: {MODIFIER_ENCODER_PATH}",
    f"- LightGBM demand model: {DEMAND_MODEL_PATH}",
    f"- Saved training versions: `{json.dumps(model_versions, sort_keys=True)}`",
    "",
    "## Demand and support",
    f"- Baseline forecast at current price: {optimization.current_demand:.6f} units.",
    f"- Baseline gross profit at current price: {optimization.current_gross_profit:.6f}.",
    f"- Product/store support diagnostics: `{json.dumps(optimization.support_diagnostics, sort_keys=True)}`",
    f"- DML inference warnings: `{list(optimization.inference_warnings)}`",
    "",
    "## Optimization result",
    f"- Status: {optimization.recommendation_reason}",
    f"- DML inference valid: {optimization.inference_valid}",
    f"- Recommended candidate: {optimization.recommended_price}",
    f"- Expected demand: {optimization.recommended_demand}",
    f"- Expected fulfilled units: {optimization.recommended_fulfilled_units}",
    f"- Expected revenue: {optimization.recommended_revenue}",
    f"- Expected gross profit: {optimization.recommended_gross_profit}",
    f"- Gross-profit difference from current: {optimization.gross_profit_difference}",
    f"- Gross-profit percent difference: {optimization.gross_profit_difference_percent}",
    "",
    "## Candidate comparisons",
    "```csv",
    candidate_summary.rstrip(),
    "```",
    "",
    "## Saved visualizations",
    f"- Directory: {scenario_dir}",
    "",
    "## Assumptions and limitations",
    "- LightGBM supplies baseline demand at the current observed price; its target is log1p(unit_sales).",
    "- DML uses the saved log-positive-sales outcome and context-specific CATEGORY/SEG_VALUE_NAME modifiers.",
    "- DML intervals express conditional treatment-effect uncertainty only and exclude baseline forecast uncertainty.",
    "- No validation-derived retransformation smearing factor was saved; expm1 results are uncorrected.",
    "- Product/store historical support is local and does not prove local causal overlap.",
    "- Observational identification requires conditional exchangeability and adequate overlap; unobserved confounding and positive-sales selection may remain.",
    "- Unit cost is user-supplied. The dataset does not supply manufacturing cost or inventory.",
    "- Gross profit excludes fixed/operating costs, stockout effects when inventory is absent, and customer-protection policies.",
    "- The result is a finite-grid scenario, not a continuous global optimum or a guaranteed causal outcome.",
    "",
    "This report was generated by an executed real-input scenario; synthetic test results are excluded.",
]
report_path.write_text("\\n".join(report_lines) + "\\n", encoding="utf-8")
print("Saved optimization report:", report_path)""",
    "SKIPPED: no validated real pricing scenario; no report was generated.",
))

markdown("""### Smoke-test output audit

This read-only check compares the existing optimization plots directory, candidate CSV, and report before and after Sections 5–10. It does not create, replace, or delete those artifacts.""")

code("""if "optimization_outputs_before" not in globals():
    print("Output audit unavailable: run Section 4 before the guarded cells.")
else:
    optimization_outputs_after = snapshot_optimization_outputs(
        scenario_output_paths
    )
    changed_output_paths = [
        path
        for path in scenario_output_paths
        if optimization_outputs_before[str(path)]
        != optimization_outputs_after[str(path)]
    ]
    if changed_output_paths:
        print("Optimization output paths changed during Sections 5-10:")
        for path in changed_output_paths:
            print(
                str(path),
                "before:",
                optimization_outputs_before[str(path)],
                "after:",
                optimization_outputs_after[str(path)],
            )
    else:
        print(
            "Optimization output audit: unchanged; no plots, candidate CSV, "
            "or optimization report were created or overwritten."
        )
    print(json.dumps(optimization_outputs_after, indent=2, sort_keys=True))""")

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=NOTEBOOK_PATH,
        help="destination for the generated notebook",
    )
    output_path = parser.parse_args().output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        nbf.write(notebook, handle)
    print(f"Created {output_path}")


if __name__ == "__main__":
    main()

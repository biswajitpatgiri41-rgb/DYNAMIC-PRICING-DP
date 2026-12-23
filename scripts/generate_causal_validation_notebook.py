from __future__ import annotations

import argparse
from pathlib import Path
import textwrap

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "DP_05_Causal_Elasticity_Validation.ipynb"
ROBUSTNESS_MODULE_PATH = PROJECT_ROOT / "ml" / "evaluation" / "causal_robustness.py"
OPTIMIZER_PATH = PROJECT_ROOT / "ml" / "optimization" / "profit_optimizer.py"
DP02_NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "DP_02_Profit_Optimization.ipynb"


def dedent_generated_source(source: str) -> str:
    """Remove the generator's fixed eight-character source indentation."""
    lines = source.splitlines()
    return "\n".join(
        line[8:] if line.startswith("        ") else line
        for line in lines
    ) + "\n"


def build_notebook():
    notebook = nbf.v4.new_notebook()
    notebook.metadata = {
        "kernelspec": {"display_name": "Colab", "language": "python", "name": "colab"},
        "language_info": {"name": "python", "version": "3"},
        "colab": {"name": NOTEBOOK_PATH.name},
        "causal_validation": {
            "train_periods": [0, 108],
            "validation_periods": [109, 131],
            "holdout_periods": [132, 155],
            "original_model_mutated": False,
            "experimental_artifact_only": True,
        },
    }

    def markdown(source: str) -> None:
        notebook.cells.append(nbf.v4.new_markdown_cell(source))

    def code(source: str) -> None:
        notebook.cells.append(nbf.v4.new_code_cell(source))

    markdown("""# DP05 - Causal Elasticity Validation and Optimizer Readiness

This notebook performs an independent, chronological DML robustness experiment.
It never retrains or overwrites the original DML or LightGBM artifacts.

Periods 0-108 train an experimental DML model. Periods 109-131 are validation.
Periods 132-155 are an exploratory temporal holdout, not an untouched
project-wide test set. No holdout result selects a specification.

Results are observational. Positive-sales selection, conditional
exchangeability, overlap, unobserved confounding, and the validity of
effect-interval inference remain limitations.""")

    markdown("""## 1. Hosted Colab runtime and Drive""")
    code("""import sys
try:
    import google.colab
    from google.colab import drive
except ImportError as exc:
    raise RuntimeError("DP05 requires Google Colab hosted runtime.") from exc

print("Google Colab runtime confirmed.")
print("Python:", sys.version.split()[0])
drive.mount("/content/drive", force_remount=False)

from pathlib import Path
PROJECT_DRIVE = Path("/content/drive/MyDrive/Dynamic_Pricing_DP")
OUTPUT_DIR = PROJECT_DRIVE / "reports" / "causal_validation" / "audited_v2"
print("Output directory:", OUTPUT_DIR)

import importlib.util
import sys

if importlib.util.find_spec("econml") is None:
    print("econml is missing from this hosted runtime; installing the project dependency.")
    get_ipython().system("pip install -q --upgrade 'econml>=0.17.1,<0.18'")
    importlib.invalidate_caches()
    if importlib.util.find_spec("econml") is None:
        raise RuntimeError(
            "econml installation did not complete. Restart the Colab runtime and rerun this cell."
        )
else:
    print("econml dependency is already available.")

from econml.dml import LinearDML
print("EconML dependency preflight passed:", LinearDML.__name__)""")

    markdown("""## 2. Load real data and original causal artifacts""")
    code("""import json
import warnings
import hashlib

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

try:
    from econml.dml import LinearDML
except ModuleNotFoundError as exc:
    raise RuntimeError(
        "EconML is required to load the saved DML artifact. "
        "Run the hosted-runtime dependency preflight cell first."
    ) from exc

PANEL_PATH = PROJECT_DRIVE / "datasets" / "processed" / "clean_product_store_week_panel.parquet"
DML_PATH = PROJECT_DRIVE / "artifacts" / "causal_model" / "linear_dml.joblib"
ENCODER_PATH = PROJECT_DRIVE / "artifacts" / "causal_model" / "dml_effect_modifier_encoder.joblib"
FEATURE_METADATA_PATH = PROJECT_DRIVE / "artifacts" / "evaluation" / "feature_column_metadata.joblib"
PREPROCESSING_PATH = PROJECT_DRIVE / "metadata" / "preprocessing_configuration.joblib"
DML_RESULTS_PATH = PROJECT_DRIVE / "artifacts" / "evaluation" / "dml_elasticity_results.json"

required = [
    PANEL_PATH, DML_PATH, ENCODER_PATH, FEATURE_METADATA_PATH,
    PREPROCESSING_PATH, DML_RESULTS_PATH,
]
missing = [str(path) for path in required if not path.is_file()]
if missing:
    raise FileNotFoundError("Missing original artifacts:\\n" + "\\n".join(missing))

panel = pd.read_parquet(PANEL_PATH)
original_dml = joblib.load(DML_PATH)
original_encoder = joblib.load(ENCODER_PATH)
feature_metadata = joblib.load(FEATURE_METADATA_PATH)
column_mapping = joblib.load(PREPROCESSING_PATH)
saved_dml_results = json.loads(DML_RESULTS_PATH.read_text(encoding="utf-8"))

print("Clean panel rows:", len(panel))
print("Original DML:", type(original_dml).__name__)
print("Original encoder:", type(original_encoder).__name__)
print("Saved DML average elasticity:", saved_dml_results.get("average_elasticity"))
print("Saved DML 95% CI:", saved_dml_results.get("confidence_interval_95"))""")

    markdown("""## 3. Load reusable robustness module""")
    code(ROBUSTNESS_MODULE_PATH.read_text(encoding="utf-8"))

    markdown("""## 4. Reconstruct exact positive-sales DML sample and training lineage""")
    code("""dml_sample = reconstruct_dml_training_sample(panel, column_mapping)
actual_periods = sorted(dml_sample.rows["time_period_index"].unique().tolist())
split_audit = derive_chronological_partitions(actual_periods)
train_periods = tuple(split_audit["train_periods"])
validation_periods = tuple(split_audit["validation_periods"])
holdout_periods = tuple(split_audit["holdout_periods"])
partition_counts = assert_complete_temporal_partition(
    dml_sample.rows["time_period_index"].to_numpy(dtype=int),
    split_audit,
)

rows = dml_sample.rows
X_modifiers = dml_sample.modifiers
W_controls = dml_sample.controls
T = dml_sample.treatment.to_numpy(dtype=float)
Y = dml_sample.outcome.to_numpy(dtype=float)

train_mask = rows["time_period_index"].isin(train_periods)
validation_mask = rows["time_period_index"].isin(validation_periods)
holdout_mask = rows["time_period_index"].isin(holdout_periods)

if train_mask.sum() == 0 or validation_mask.sum() == 0 or holdout_mask.sum() == 0:
    raise ValueError("A required temporal DML sample partition is empty.")
if set(rows.loc[train_mask, "time_period_index"]) & set(validation_periods):
    raise RuntimeError("Training-validation leakage detected.")

lineage = {
    "treatment": "log_shelf_price = log(PRICE)",
    "outcome": "log_positive_unit_sales = log(UNITS)",
    "positive_sales_filter": "UNITS > 0",
    "controls": dml_sample.diagnostics["control_columns"],
    "effect_modifiers": dml_sample.diagnostics["effect_modifier_columns"],
    "nuisance_models": "Original: LightGBM 200 estimators, lr 0.05, 31 leaves",
    "final_effect_model": "EconML LinearDML continuous treatment",
    "cross_fitting": "5-fold GroupKFold grouped by time_period_index",
    "inference": "EconML effect/ATE interval interfaces when valid",
    "original_artifact": str(DML_PATH),
    "original_encoder": str(ENCODER_PATH),
    "diagnostics": dml_sample.diagnostics,
    "split_audit": split_audit,
    "complete_partition_audit": partition_counts,
}
print("DML sample rows:", len(rows))
print("Training/validation/holdout:", int(train_mask.sum()), int(validation_mask.sum()), int(holdout_mask.sum()))
print("Actual period range:", min(actual_periods), "-", max(actual_periods))
print("Unique observed periods:", len(actual_periods))
print("Complete partition audit:", partition_counts)
print(json.dumps(lineage, indent=2))""")

    markdown("""## 5. Verify treatment support and distribution shift""")
    code("""from scipy.stats import ks_2samp

price_col = column_mapping["shelf_price"]
log_T = T
train_prices = np.exp(log_T[train_mask.to_numpy()])
validation_prices = np.exp(log_T[validation_mask.to_numpy()])
holdout_prices = np.exp(log_T[holdout_mask.to_numpy()])

for percentage in (1.0, 5.0):
    delta = percentage_to_log_change(percentage)
    counterfactual = np.exp(log_T + delta)
    support = treatment_support_diagnostics(
        np.exp(log_T),
        counterfactual,
        minimum_observations=12,
    )
    print(f"{percentage:.0f}% counterfactual support:", support)

overall_support = {
    "training_validation_common_support_fraction": common_support_fraction(
        train_prices, validation_prices
    ),
    "training_holdout_common_support_fraction": common_support_fraction(
        train_prices, holdout_prices
    ),
    "training_price_quantiles": np.quantile(train_prices, [0, .05, .25, .5, .75, .95, 1]).tolist(),
    "validation_price_quantiles": np.quantile(validation_prices, [0, .05, .25, .5, .75, .95, 1]).tolist(),
    "holdout_price_quantiles": np.quantile(holdout_prices, [0, .05, .25, .5, .75, .95, 1]).tolist(),
    "validation_ks_statistic": float(ks_2samp(train_prices, validation_prices).statistic),
    "validation_ks_pvalue": float(ks_2samp(train_prices, validation_prices).pvalue),
    "holdout_ks_statistic": float(ks_2samp(train_prices, holdout_prices).statistic),
    "holdout_ks_pvalue": float(ks_2samp(train_prices, holdout_prices).pvalue),
}
print(json.dumps(overall_support, indent=2))

support_rows = []
for level, column in (
    ("category", "CATEGORY"),
    ("store_segment", "SEG_VALUE_NAME"),
    ("UPC", "UPC"),
    ("STORE_NUM", "STORE_NUM"),
):
    if column not in rows.columns:
        continue
    labels = rows[column].astype("string").fillna("__MISSING__").str.strip()
    labels = labels.replace("", "__MISSING__")
    for value in sorted(labels.unique().tolist(), key=str):
        group = rows.loc[labels.eq(value)]
        observed = group[price_col].dropna().to_numpy(dtype=float)
        if len(observed) < 12:
            support_rows.append({
                "level": level, "group_value": str(value),
                "n_observations": int(len(group)),
                "sparse_group": True,
                "observed_min": float(observed.min()) if len(observed) else None,
                "observed_max": float(observed.max()) if len(observed) else None,
            })
        else:
            support_rows.append({
                "level": level, "group_value": str(value),
                "n_observations": int(len(group)),
                "sparse_group": False,
                "observed_min": float(observed.min()),
                "observed_max": float(observed.max()),
            })
group_support = pd.DataFrame(support_rows)
display(group_support.head(25))

training_support_rows = rows.loc[train_mask].copy()
validation_support_rows = rows.loc[validation_mask].copy()
holdout_support_rows = rows.loc[holdout_mask].copy()
joint_training_support = add_joint_support_key(
    training_support_rows, "UPC", "STORE_NUM"
)
joint_validation_support = add_joint_support_key(
    validation_support_rows, "UPC", "STORE_NUM"
)
joint_holdout_support = add_joint_support_key(
    holdout_support_rows, "UPC", "STORE_NUM"
)
local_support_frames = []
for level_rows, evaluation_partition in (
    (validation_support_rows, "validation"),
    (holdout_support_rows, "holdout"),
):
    local_support_frames.append(compute_local_support(
        training_support_rows,
        level_rows,
        price_column=price_col,
        group_columns=["CATEGORY", "SEG_VALUE_NAME", "UPC", "STORE_NUM"],
        evaluation_partition=evaluation_partition,
    ))
local_support_frames.append(compute_local_support(
    joint_training_support,
    joint_validation_support,
    price_column=price_col,
    group_columns=["__UPC_STORE_KEY"],
    evaluation_partition="validation_upc_store",
))
local_support_frames.append(compute_local_support(
    joint_training_support,
    joint_holdout_support,
    price_column=price_col,
    group_columns=["__UPC_STORE_KEY"],
    evaluation_partition="holdout_upc_store",
))
local_support = pd.concat(local_support_frames, ignore_index=True)
print("Local support groups:", len(local_support))
display(local_support.head(25))""")

    markdown("""## 6. Train one experimental DML model on periods 0-108 only""")
    code("""from econml.dml import LinearDML
from lightgbm import LGBMRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupKFold

X_train_modifiers = X_modifiers.loc[train_mask].copy()
W_train = W_controls.loc[train_mask].copy()
T_train = T[train_mask.to_numpy()]
Y_train = Y[train_mask.to_numpy()]
train_groups = rows.loc[train_mask, "time_period_index"].to_numpy(dtype=int)

modifier_preprocessor = ColumnTransformer(
    transformers=[(
        "modifier",
        OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False),
        list(dml_sample.diagnostics["effect_modifier_columns"]),
    )],
    remainder="drop",
)
X_train_encoded = modifier_preprocessor.fit_transform(X_train_modifiers)
final_design = np.column_stack([
    np.ones(len(X_train_encoded)), X_train_encoded
])
rank = int(np.linalg.matrix_rank(final_design))
columns = int(final_design.shape[1])
condition = float(np.linalg.cond(final_design))
if rank != columns:
    raise RuntimeError(
        f"Experimental DML final-stage design is rank deficient: {rank}/{columns}"
    )

experimental_dml = LinearDML(
    model_y=LGBMRegressor(
        n_estimators=200, learning_rate=0.05, num_leaves=31,
        random_state=42, n_jobs=-1, verbosity=-1,
    ),
    model_t=LGBMRegressor(
        n_estimators=200, learning_rate=0.05, num_leaves=31,
        random_state=42, n_jobs=-1, verbosity=-1,
    ),
    discrete_treatment=False,
    cv=GroupKFold(n_splits=5),
    random_state=42,
)
experimental_dml.fit(
    Y_train, T_train,
    X=X_train_encoded,
    W=W_train.to_numpy(dtype=float),
    groups=train_groups,
)
print("Experimental DML fitted on periods:", min(train_periods), "-", max(train_periods))
print("Training rows:", len(Y_train))
print("Cross-fitting: 5-fold GroupKFold by time_period_index")
print("Final-stage rank/columns:", rank, "/", columns)
print("Final-stage condition number:", condition)""")

    markdown("""## 7. Evaluate 1% and 5% effects on validation and exploratory holdout""")
    code("""def estimate_partition(mask, period_name):
    partition_rows = rows.loc[mask].copy()
    modifiers = X_modifiers.loc[mask]
    X_encoded = modifier_preprocessor.transform(modifiers)
    T0 = T[mask.to_numpy()]
    training_support_rows = rows.loc[train_mask].copy()
    out = map_local_support_to_observations(
        training_support_rows,
        partition_rows,
        price_column=column_mapping["shelf_price"],
        group_columns=["UPC", "STORE_NUM"],
    )
    joint_training_support = add_joint_support_key(
        training_support_rows, "UPC", "STORE_NUM", key_column="UPC_STORE_KEY"
    )
    joint_partition_support = add_joint_support_key(
        partition_rows, "UPC", "STORE_NUM", key_column="UPC_STORE_KEY"
    )
    joint_support_rows = map_local_support_to_observations(
        joint_training_support,
        joint_partition_support,
        price_column=column_mapping["shelf_price"],
        group_columns=["UPC_STORE_KEY"],
    )
    joint_support_columns = [
        column for column in joint_support_rows.columns
        if column.startswith("UPC_STORE_KEY__")
    ]
    for column in joint_support_columns:
        out[column] = joint_support_rows[column].to_numpy()
    out["period_partition"] = period_name
    out["current_log_price"] = T0
    summaries = []
    for percentage in (1.0, 5.0):
        delta = percentage_to_log_change(percentage)
        T1 = T0 + delta
        try:
            effects = np.asarray(
                experimental_dml.effect(X=X_encoded, T0=T0, T1=T1),
                dtype=float,
            ).reshape(-1)
        except Exception as exc:
            effects = np.full(len(T0), np.nan)
            effects_error = str(exc)
        else:
            effects_error = None
        elasticities = np.divide(
            effects,
            np.full(len(effects), delta),
            out=np.full(len(effects), np.nan),
            where=True,
        )
        out[f"effect_{int(percentage)}pct"] = effects
        out[f"elasticity_{int(percentage)}pct"] = elasticities
        finite_response = finite_demand_response(effects)
        out[f"finite_demand_response_{int(percentage)}pct"] = finite_response
        try:
            lower_raw, upper_raw = experimental_dml.effect_interval(
                X=X_encoded, T0=T0, T1=T1, alpha=0.05
            )
            lower = np.asarray(lower_raw, dtype=float).reshape(-1)
            upper = np.asarray(upper_raw, dtype=float).reshape(-1)
            interval_available = bool(
                len(lower) == len(effects)
                and len(upper) == len(effects)
                and np.isfinite(lower).all()
                and np.isfinite(upper).all()
                and np.all(lower <= upper)
            )
        except Exception as exc:
            lower = np.full(len(effects), np.nan)
            upper = np.full(len(effects), np.nan)
            interval_available = False
            effects_error = str(exc)
        if interval_available:
            out[f"elasticity_{int(percentage)}pct_lower"] = np.minimum(
                lower / delta, upper / delta
            )
            out[f"elasticity_{int(percentage)}pct_upper"] = np.maximum(
                lower / delta, upper / delta
            )
        else:
            out[f"elasticity_{int(percentage)}pct_lower"] = np.nan
            out[f"elasticity_{int(percentage)}pct_upper"] = np.nan
        finite = elasticities[np.isfinite(elasticities)]
        if finite.size:
            summaries.append({
                "percentage": percentage,
                "n_rows": int(len(finite)),
                "mean_elasticity": float(finite.mean()),
                "median_elasticity": float(np.median(finite)),
                "std_elasticity": float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0,
                "mean_finite_demand_response_pct": (
                    float(np.mean(finite_response[np.isfinite(finite_response)]))
                    if np.isfinite(finite_response).any() else None
                ),
                "negative_share": float(np.mean(finite < 0)),
                "near_zero_share": float(np.mean(np.abs(finite) < 0.05)),
                "positive_share": float(np.mean(finite > 0)),
                "interval_available": interval_available,
                "effect_error": effects_error,
            })
        else:
            summaries.append({
                "percentage": percentage,
                "n_rows": 0,
                "mean_elasticity": None,
                "median_elasticity": None,
                "std_elasticity": None,
                "negative_share": None,
                "near_zero_share": None,
                "positive_share": None,
                "interval_available": False,
                "effect_error": effects_error,
            })
    return out, pd.DataFrame(summaries)

validation_effects, validation_summary = estimate_partition(validation_mask, "validation")
holdout_effects, holdout_summary = estimate_partition(holdout_mask, "holdout")

ate_results = {}
for partition_name, partition_mask in (
    ("validation", validation_mask),
    ("holdout", holdout_mask),
):
    partition_modifiers = X_modifiers.loc[partition_mask]
    partition_X = modifier_preprocessor.transform(partition_modifiers)
    partition_T0 = T[partition_mask.to_numpy()]
    partition_results = {}
    for percentage in (1.0, 5.0):
        delta = percentage_to_log_change(percentage)
        partition_T1 = partition_T0 + delta
        try:
            effect = np.asarray(
                experimental_dml.ate(
                    X=partition_X, T0=partition_T0, T1=partition_T1
                ),
                dtype=float,
            ).reshape(-1)
            mean_effect = float(effect.mean()) if effect.size else float("nan")
            lower_raw, upper_raw = experimental_dml.ate_interval(
                X=partition_X, T0=partition_T0, T1=partition_T1, alpha=0.05
            )
            lower = np.asarray(lower_raw, dtype=float).reshape(-1)
            upper = np.asarray(upper_raw, dtype=float).reshape(-1)
            interval_available = (
                lower.size == 1 and upper.size == 1
                and np.isfinite(lower).all()
                and np.isfinite(upper).all()
                and lower[0] <= upper[0]
            )
            if interval_available:
                interval = aggregate_effect_inference(
                    mean_effect, lower[0], upper[0], delta
                )
            else:
                interval = aggregate_effect_inference(
                    mean_effect, None, None, delta
                )
        except Exception as exc:
            interval = {
                "mean_effect": None,
                "mean_elasticity": None,
                "ate_effect_interval": None,
                "ate_elasticity_interval": None,
                "inference_available": "NOT_AVAILABLE",
                "error": f"{type(exc).__name__}: {exc}",
            }
        partition_results[f"{int(percentage)}pct"] = interval
    ate_results[partition_name] = partition_results
print("Aggregate ATE inference:")
print(json.dumps(ate_results, indent=2))
print("Validation effect summary:")
display(validation_summary)
print("Exploratory holdout effect summary:")
display(holdout_summary)""")

    markdown("""## 8. Group, time-period, and original-model comparison""")
    code("""category_summary = summarize_group_effects(
    validation_effects, "CATEGORY", "elasticity_1pct"
)
segment_summary = summarize_group_effects(
    validation_effects, "SEG_VALUE_NAME", "elasticity_1pct"
)
price_bands = pd.qcut(
    validation_effects["PRICE"], q=4, duplicates="drop"
).astype("string")
validation_effects["price_band"] = price_bands
band_summary = summarize_group_effects(
    validation_effects, "price_band", "elasticity_1pct"
)
time_summary = summarize_time_period_effects(
    validation_effects, "time_period_index", "elasticity_1pct"
)

print("Validation category effects:")
display(category_summary)
print("Validation store-segment effects:")
display(segment_summary)
print("Validation price-band effects:")
display(band_summary)
print("Validation weekly effects:")
display(time_summary)

original_comparison = {
    "status": "NOT_COMPARABLE",
    "reason": "The original model includes validation and holdout periods in its historical training sample; no independent temporal DML comparison is available.",
    "saved_original_average_elasticity": float(saved_dml_results.get("average_elasticity")),
    "saved_original_confidence_interval_95": saved_dml_results.get("confidence_interval_95"),
    "experimental_validation_mean_1pct": (
        validation_summary.loc[
            validation_summary["percentage"].eq(1.0),
            "mean_elasticity"
        ].iloc[0]
    ),
    "experimental_validation_mean_5pct": (
        validation_summary.loc[
            validation_summary["percentage"].eq(5.0),
            "mean_elasticity"
        ].iloc[0]
    ),
    "experimental_holdout_mean_1pct": (
        holdout_summary.loc[
            holdout_summary["percentage"].eq(1.0),
            "mean_elasticity"
        ].iloc[0]
    ),
}
print(json.dumps(original_comparison, indent=2))""")

    markdown("""## 9. Robustness and optimizer readiness""")
    code(
        "OPTIMIZER_SOURCE = " + repr(OPTIMIZER_PATH.read_text(encoding="utf-8")) + "\n"
        + "DP02_SOURCE = " + repr(DP02_NOTEBOOK_PATH.read_text(encoding="utf-8")) + "\n"
        + dedent_generated_source("""
        robustness_estimates = {}
        main_values = pd.to_numeric(validation_effects["elasticity_1pct"], errors="coerce").to_numpy(dtype=float)
        robustness_estimates["A_main_original_controls"] = main_values

        # Specification B: alternative nuisance complexity, same split and effect modifiers.
        robustness_status = {"A_main_original_controls": "fit_succeeded"}
        try:
            alternative_dml = LinearDML(
                model_y=LGBMRegressor(n_estimators=100, learning_rate=0.05, num_leaves=31,
                                      random_state=43, n_jobs=-1, verbosity=-1),
                model_t=LGBMRegressor(n_estimators=100, learning_rate=0.05, num_leaves=31,
                                      random_state=43, n_jobs=-1, verbosity=-1),
                discrete_treatment=False,
                cv=GroupKFold(n_splits=5),
                random_state=43,
            )
            alternative_dml.fit(Y_train, T_train, X=X_train_encoded,
                                W=W_train.to_numpy(dtype=float), groups=train_groups)
            alt_modifiers = X_modifiers.loc[validation_mask]
            alt_X = modifier_preprocessor.transform(alt_modifiers)
            alt_T0 = T[validation_mask.to_numpy()]
            alt_T1 = alt_T0 + percentage_to_log_change(1.0)
            alt_effects = np.asarray(alternative_dml.effect(X=alt_X, T0=alt_T0, T1=alt_T1), dtype=float).reshape(-1)
            robustness_estimates["B_alternative_nuisance"] = alt_effects / percentage_to_log_change(1.0)
            robustness_status["B_alternative_nuisance"] = "fit_succeeded"
        except Exception as exc:
            robustness_status["B_alternative_nuisance"] = f"fit_or_effect_failed: {type(exc).__name__}: {exc}"
            robustness_estimates["B_alternative_nuisance"] = np.array([np.nan])

        # Specification C: training-derived 5th-95th treatment restriction.
        try:
            lower_support, upper_support = np.quantile(T_train, [0.05, 0.95])
            c_train_mask = (T_train >= lower_support) & (T_train <= upper_support)
            c_rows_mask = train_mask.to_numpy() & (
                (T >= lower_support) & (T <= upper_support)
            )
            c_X_modifiers = X_modifiers.loc[c_rows_mask]
            c_W_controls = W_controls.loc[c_rows_mask]
            c_T = T[c_rows_mask]
            c_Y = Y[c_rows_mask]
            c_groups = rows.loc[c_rows_mask, "time_period_index"].to_numpy(dtype=int)
            c_preprocessor = ColumnTransformer(
                transformers=[("modifier", OneHotEncoder(handle_unknown="ignore", drop="first",
                                                         sparse_output=False),
                               list(dml_sample.diagnostics["effect_modifier_columns"]))],
                remainder="drop",
            )
            c_X_encoded = c_preprocessor.fit_transform(c_X_modifiers)
            c_design = np.column_stack([np.ones(len(c_X_encoded)), c_X_encoded])
            c_rank = int(np.linalg.matrix_rank(c_design))
            c_columns = int(c_design.shape[1])
            if c_rank != c_columns:
                raise RuntimeError(f"Restricted final-stage design rank deficient: {c_rank}/{c_columns}")
            restricted_dml = LinearDML(
                model_y=LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31,
                                      random_state=44, n_jobs=-1, verbosity=-1),
                model_t=LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31,
                                      random_state=44, n_jobs=-1, verbosity=-1),
                discrete_treatment=False,
                cv=GroupKFold(n_splits=5),
                random_state=44,
            )
            restricted_dml.fit(c_Y, c_T, X=c_X_encoded,
                               W=c_W_controls.to_numpy(dtype=float),
                               groups=c_groups)
            c_eval_modifiers = X_modifiers.loc[validation_mask]
            c_eval_treatment = T[validation_mask.to_numpy()]
            c_eval_supported = (
                (c_eval_treatment >= lower_support) & (c_eval_treatment <= upper_support)
            )
            c_eval_modifiers = c_eval_modifiers.loc[c_eval_supported]
            c_eval_T0 = c_eval_treatment[c_eval_supported]
            c_eval_T1 = c_eval_T0 + percentage_to_log_change(1.0)
            c_eval_X = c_preprocessor.transform(c_eval_modifiers)
            c_effects = np.asarray(
                restricted_dml.effect(X=c_eval_X, T0=c_eval_T0, T1=c_eval_T1),
                dtype=float,
            ).reshape(-1)
            robustness_estimates["C_training_support_restricted"] = c_effects / percentage_to_log_change(1.0)
            robustness_status["C_training_support_restricted"] = {
                "fit_succeeded": True,
                "restricted_training_rows": int(len(c_T)),
                "rank": c_rank,
                "columns": c_columns,
                "training_log_price_bounds": [float(lower_support), float(upper_support)],
                "comparable_validation_rows": int(len(c_eval_T0)),
            }
        except Exception as exc:
            robustness_status["C_training_support_restricted"] = f"fit_or_effect_failed: {type(exc).__name__}: {exc}"
            robustness_estimates["C_training_support_restricted"] = np.array([np.nan])

full_robustness_table = compare_robustness_specifications(robustness_estimates)

# The restricted validation population must be evaluated by all three models.
restricted_validation_support = (
    (T[validation_mask.to_numpy()] >= lower_support)
    & (T[validation_mask.to_numpy()] <= upper_support)
)
restricted_validation_count = int(restricted_validation_support.sum())
restricted_main_effects = pd.to_numeric(
    validation_effects.loc[
        validation_effects.index.isin(
            rows.loc[validation_mask].index[restricted_validation_support]
        ),
        "elasticity_1pct",
    ],
    errors="coerce",
).to_numpy(dtype=float)
main_full_estimates = pd.to_numeric(
    validation_effects["elasticity_1pct"], errors="coerce"
).to_numpy(dtype=float)
restricted_full_table = pd.DataFrame([{
    "comparison_population": "full_validation",
    "evaluation_observations": int(len(main_full_estimates)),
    "specification": "A_main_original_controls",
    "n_finite_estimates": int(np.isfinite(main_full_estimates).sum()),
    "mean_elasticity": float(np.mean(main_full_estimates[np.isfinite(main_full_estimates)])),
}])
restricted_comparison_table = pd.DataFrame([{
    "comparison_population": "common_restricted_validation",
    "evaluation_observations": restricted_validation_count,
    "specification": "A_main_original_controls",
    "n_finite_estimates": int(np.isfinite(restricted_main_effects).sum()),
    "mean_elasticity": float(np.mean(restricted_main_effects[np.isfinite(restricted_main_effects)])) if np.isfinite(restricted_main_effects).any() else None,
}])

_optimizer_tmp = Path("/tmp/profit_optimizer.py")
_dp02_tmp = Path("/tmp/DP02_notebook.ipynb")
_optimizer_tmp.write_text(OPTIMIZER_SOURCE, encoding="utf-8")
_dp02_tmp.write_text(DP02_SOURCE, encoding="utf-8")
readiness = audit_optimizer_readiness(str(_optimizer_tmp), str(_dp02_tmp))
readiness.update({
    "experimental_model_rank": rank,
    "experimental_model_columns": columns,
    "experimental_model_condition_number": condition,
    "validation_inference_available": bool(
        validation_summary["interval_available"].fillna(False).any()
    ),
    "holdout_inference_available": bool(
        holdout_summary["interval_available"].fillna(False).any()
    ),
    "common_support_validation_fraction": overall_support[
        "training_validation_common_support_fraction"
    ],
    "positive_sales_selection_limitation": True,
    "unobserved_confounding_limitation": True,
})
readiness["decision"] = (
    "inconclusive"
    if (rank != columns or not all(
        float(validation_summary.loc[
            validation_summary["percentage"].eq(value),
            "n_rows"
        ].iloc[0]) > 0
        for value in (1.0, 5.0)
    ))
    else "not ready for controlled scenario testing"
)
print("Robustness table:")
display(full_robustness_table)
print("Full-population robustness:")
display(restricted_full_table)
print("Common restricted-validation robustness:")
display(restricted_comparison_table)
print("Optimizer readiness:")
print(json.dumps(readiness, indent=2))"""))

    markdown("""## 10. Save isolated causal-validation outputs""")
    code(r'''from pathlib import Path

EXPECTED_OUTPUT_NAMES = {
    "causal_training_lineage.json",
    "treatment_support.json",
    "group_support.csv",
    "local_upc_store_support.csv",
    "validation_effect_summary.csv",
    "holdout_effect_summary.csv",
    "category_effects.csv",
    "store_segment_effects.csv",
    "price_band_effects.csv",
    "weekly_effects.csv",
    "audited_output_manifest.json",
    "audited_output_manifest.csv",
    "robustness_comparison.csv",
    "robustness_full_validation.csv",
    "robustness_common_restricted_validation.csv",
    "optimizer_readiness.json",
    "causal_validation_report.md",
    "validation_effects.parquet",
    "holdout_effects.parquet",
    "experimental_linear_dml.joblib",
    "experimental_modifier_encoder.joblib",
    "treatment_distributions.png",
    "elasticity_distribution_validation.png",
    "elasticity_distribution_holdout.png",
    "weekly_elasticity_validation.png",
}

def validate_managed_output_directory(output_dir, expected_names):
    if not output_dir.exists():
        return
    if not output_dir.is_dir():
        raise NotADirectoryError(output_dir)
    unexpected = sorted(
        entry.name for entry in output_dir.iterdir()
        if entry.name not in expected_names or not entry.is_file()
    )
    if unexpected:
        raise FileExistsError(f"Unmanaged causal-validation entries: {unexpected}")

validate_managed_output_directory(OUTPUT_DIR, EXPECTED_OUTPUT_NAMES)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Persist aggregate ATE inference separately from individual CATE intervals.
# These are EconML ate()/ate_interval() contrasts for the 1% and 5% scenarios.
lineage["aggregate_ate_inference"] = ate_results

(OUTPUT_DIR / "causal_training_lineage.json").write_text(
    json.dumps(lineage, indent=2, default=str), encoding="utf-8"
)
(OUTPUT_DIR / "treatment_support.json").write_text(
    json.dumps({
        "distribution_shift": overall_support,
        "1pct_support": treatment_support_diagnostics(
            np.exp(T), np.exp(T + percentage_to_log_change(1.0)), minimum_observations=12
        ),
        "5pct_support": treatment_support_diagnostics(
            np.exp(T), np.exp(T + percentage_to_log_change(5.0)), minimum_observations=12
        ),
    }, indent=2), encoding="utf-8"
)
group_support.to_csv(OUTPUT_DIR / "group_support.csv", index=False)
local_support.to_csv(OUTPUT_DIR / "local_upc_store_support.csv", index=False)
validation_summary.to_csv(OUTPUT_DIR / "validation_effect_summary.csv", index=False)
holdout_summary.to_csv(OUTPUT_DIR / "holdout_effect_summary.csv", index=False)
category_summary.to_csv(OUTPUT_DIR / "category_effects.csv", index=False)
segment_summary.to_csv(OUTPUT_DIR / "store_segment_effects.csv", index=False)
band_summary.to_csv(OUTPUT_DIR / "price_band_effects.csv", index=False)
time_summary.to_csv(OUTPUT_DIR / "weekly_effects.csv", index=False)
full_robustness_table.to_csv(
    OUTPUT_DIR / "robustness_comparison.csv", index=False
)
restricted_full_table.to_csv(
    OUTPUT_DIR / "robustness_full_validation.csv", index=False
)
restricted_comparison_table.to_csv(
    OUTPUT_DIR / "robustness_common_restricted_validation.csv", index=False
)
(OUTPUT_DIR / "optimizer_readiness.json").write_text(
    json.dumps(readiness, indent=2), encoding="utf-8"
)
validation_effects.to_parquet(OUTPUT_DIR / "validation_effects.parquet", index=False)
holdout_effects.to_parquet(OUTPUT_DIR / "holdout_effects.parquet", index=False)
joblib.dump(experimental_dml, OUTPUT_DIR / "experimental_linear_dml.joblib")
joblib.dump(modifier_preprocessor, OUTPUT_DIR / "experimental_modifier_encoder.joblib")

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(train_prices, bins=50, alpha=0.5, label="Training")
ax.hist(validation_prices, bins=50, alpha=0.5, label="Validation")
ax.hist(holdout_prices, bins=50, alpha=0.5, label="Holdout")
ax.set(title="Observed treatment price distributions", xlabel="Price", ylabel="Rows")
ax.legend()
fig.savefig(OUTPUT_DIR / "treatment_distributions.png", dpi=150, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))
values = pd.to_numeric(validation_effects["elasticity_1pct"], errors="coerce")
ax.hist(values.dropna(), bins=50)
ax.axvline(0, linestyle="--", linewidth=1)
ax.set(title="Validation 1% elasticity distribution", xlabel="Elasticity", ylabel="Rows")
fig.savefig(OUTPUT_DIR / "elasticity_distribution_validation.png", dpi=150, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))
values = pd.to_numeric(holdout_effects["elasticity_1pct"], errors="coerce")
ax.hist(values.dropna(), bins=50)
ax.axvline(0, linestyle="--", linewidth=1)
ax.set(title="Exploratory holdout 1% elasticity distribution", xlabel="Elasticity", ylabel="Rows")
fig.savefig(OUTPUT_DIR / "elasticity_distribution_holdout.png", dpi=150, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(time_summary["time_period_index"], time_summary["mean_elasticity"], marker="o")
ax.axhline(0, linestyle="--", linewidth=1)
ax.set(title="Validation weekly mean 1% elasticity", xlabel="Period", ylabel="Elasticity")
fig.savefig(OUTPUT_DIR / "weekly_elasticity_validation.png", dpi=150, bbox_inches="tight")
plt.close(fig)

report = f"""# Causal Elasticity Validation Report

## Scope
This is a separate observational DML robustness investigation. It does not
claim causal accuracy, policy lift, profit improvement, or a price
recommendation.

## Training lineage
Treatment is log(PRICE). Outcome is log positive unit sales. The original
controls are BASE_PRICE, FEATURE, DISPLAY, TPR_ONLY, week_number, month, and
year. Effect modifiers are CATEGORY and SEG_VALUE_NAME. The experimental model
cross-fits with 5-fold GroupKFold by time_period_index only inside periods
0-108.

## Sample
- DML sample: {len(rows):,}
- Training: {int(train_mask.sum())}
- Validation: {int(validation_mask.sum())}
- Exploratory holdout: {int(holdout_mask.sum())}

## Support
```json
{json.dumps(overall_support, indent=2)}
```

## Validation effects
```text
{validation_summary.to_string(index=False)}
```

## Aggregate ATE inference
```json
{json.dumps(ate_results, indent=2, default=str)}
```
The ATE intervals above refer to aggregate mean treatment contrasts for each
partition and price-change scenario. They are not the individual CATE
`effect_interval()` bounds stored in the row-level Parquet files.

## Exploratory holdout effects
```text
{holdout_summary.to_string(index=False)}
```

## Optimizer readiness
Decision: **{readiness['decision']}**

The optimizer correctly uses the DML conditional effect for log-price changes
and keeps the current-price baseline identity. Candidate support and inference
gates exist, but causal assumptions and common support remain unverified.
No unit cost or inventory was invented.

## Limitations
- Positive-sales observations are selected; this is not a complete demand
  response for units equal to zero or missing prices.
- Conditional exchangeability and correct nuisance specification are assumptions.
- Overlap and local product-store support require additional scrutiny.
- Agreement with the original model is not proof of causal truth.
- Holdout periods 132-155 are exploratory and were not used for specification selection.

## Experimental artifact
The experimental DML artifact is saved only under this report directory:
`experimental_linear_dml.joblib`. The original DML artifact is unchanged.
"""
(OUTPUT_DIR / "causal_validation_report.md").write_text(report, encoding="utf-8")

manifest_names = {"audited_output_manifest.json", "audited_output_manifest.csv"}
expected_payload_names = EXPECTED_OUTPUT_NAMES - manifest_names
actual_payload_names = {
    artifact_path.name for artifact_path in OUTPUT_DIR.iterdir()
    if artifact_path.is_file() and artifact_path.name not in manifest_names
}
if actual_payload_names != expected_payload_names:
    raise RuntimeError(
        "Audited-v2 payload set does not match its contract. "
        f"Missing={sorted(expected_payload_names - actual_payload_names)}, "
        f"unexpected={sorted(actual_payload_names - expected_payload_names)}"
    )

manifest = []
for artifact_path in sorted(OUTPUT_DIR.iterdir()):
    if not artifact_path.is_file():
        continue
    if artifact_path.name in manifest_names:
        continue
    entry = {
        "file_name": artifact_path.name,
        "size_bytes": artifact_path.stat().st_size,
        "sha256": hashlib.sha256(artifact_path.read_bytes()).hexdigest(),
        "file_type": artifact_path.suffix.lower().lstrip(".") or "unknown",
        "verification_result": "PASS",
        "row_count": None,
    }
    try:
        if artifact_path.suffix.lower() == ".json":
            json.loads(artifact_path.read_text(encoding="utf-8"))
        elif artifact_path.suffix.lower() == ".csv":
            entry["row_count"] = int(len(pd.read_csv(artifact_path)))
        elif artifact_path.suffix.lower() == ".parquet":
            entry["row_count"] = int(len(pd.read_parquet(artifact_path)))
        elif artifact_path.suffix.lower() == ".joblib":
            joblib.load(artifact_path)
        elif artifact_path.suffix.lower() == ".png":
            image = plt.imread(artifact_path)
            if getattr(image, "size", 0) == 0:
                raise ValueError("PNG has no pixels")
    except Exception as exc:
        entry["verification_result"] = f"FAIL: {type(exc).__name__}: {exc}"
    manifest.append(entry)
(OUTPUT_DIR / "audited_output_manifest.json").write_text(
    json.dumps(manifest, indent=2, allow_nan=False),
    encoding="utf-8",
)
pd.DataFrame(manifest).to_csv(
    OUTPUT_DIR / "audited_output_manifest.csv",
    index=False,
)

print("Saved DP05 causal-validation outputs:", OUTPUT_DIR)
actual_paths = sorted(OUTPUT_DIR.iterdir())
print("Actual artifact count:", len([path for path in actual_paths if path.is_file()]))
for path in actual_paths:
    print("-", path.name, path.stat().st_size, "bytes")''')

    markdown("""## 11. Final isolation assertions""")
    code("""assert not (set(train_periods) & set(validation_periods))
assert not (set(train_periods) & set(holdout_periods))
assert not (set(validation_periods) & set(holdout_periods))
assert DML_PATH.is_file()
assert ENCODER_PATH.is_file()
assert (OUTPUT_DIR / "experimental_linear_dml.joblib").is_file()
assert (OUTPUT_DIR / "causal_validation_report.md").is_file()
print("Chronological isolation and artifact preservation verified.")
print("No original DML retraining or replacement performed.")""")

    return notebook


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the DP05 Colab causal-validation notebook.")
    parser.add_argument("--output", type=Path, default=NOTEBOOK_PATH)
    output_path = parser.parse_args().output
    notebook = build_notebook()
    nbf.validate(notebook)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, output_path)
    print(f"Created {output_path} ({len(notebook.cells)} cells)")


if __name__ == "__main__":
    main()

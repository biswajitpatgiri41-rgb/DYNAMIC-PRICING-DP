from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any
from pathlib import Path
import ast
import importlib.util
import sys

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DMLTrainingSample:
    rows: pd.DataFrame
    treatment: pd.Series
    outcome: pd.Series
    controls: pd.DataFrame
    modifiers: pd.DataFrame
    diagnostics: dict[str, Any]


def validate_chronological_periods(
    train_periods: Iterable[int],
    validation_periods: Iterable[int],
    holdout_periods: Iterable[int],
) -> dict[str, Any]:
    def ordered(name: str, values: Iterable[int]) -> tuple[int, ...]:
        result: list[int] = []
        for value in values:
            if isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{name} must contain integer periods.")
            numeric = float(value)
            if not math.isfinite(numeric) or not numeric.is_integer():
                raise ValueError(f"{name} must contain finite integer periods.")
            result.append(int(numeric))
        if not result or tuple(sorted(set(result))) != tuple(result):
            raise ValueError(f"{name} must be non-empty, unique, and sorted.")
        return tuple(result)

    train = ordered("train_periods", train_periods)
    validation = ordered("validation_periods", validation_periods)
    holdout = ordered("holdout_periods", holdout_periods)
    train_set, validation_set, holdout_set = set(train), set(validation), set(holdout)
    if train_set & validation_set or train_set & holdout_set or validation_set & holdout_set:
        raise ValueError("Training, validation, and holdout periods must be disjoint.")
    if not max(train) < min(validation) < max(validation) < min(holdout):
        raise ValueError("DML temporal periods must be strictly chronological.")
    return {
        "train_periods": train,
        "validation_periods": validation,
        "holdout_periods": holdout,
        "training_validation_overlap": False,
        "training_holdout_overlap": False,
        "validation_holdout_overlap": False,
        "test_periods_after_validation": max(validation) < min(holdout),
    }


def derive_chronological_partitions(
    periods: Iterable[int],
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> dict[str, Any]:
    """Derive 70/15/15 chronological partitions from the actual period values."""
    ordered = tuple(sorted({int(period) for period in periods}))
    if not ordered:
        raise ValueError("No observed periods are available.")
    if min(ordered) < 0 or not all(isinstance(period, int) for period in ordered):
        raise ValueError("Period indexes must be nonnegative integers.")
    if train_fraction <= 0 or validation_fraction <= 0:
        raise ValueError("Split fractions must be positive.")
    test_fraction = 1.0 - train_fraction - validation_fraction
    if test_fraction <= 0 or not math.isclose(
        train_fraction + validation_fraction + test_fraction, 1.0
    ):
        raise ValueError("Split fractions must sum to one.")
    train_end = int(len(ordered) * train_fraction)
    validation_end = int(len(ordered) * (train_fraction + validation_fraction))
    train = tuple(ordered[:train_end])
    validation = tuple(ordered[train_end:validation_end])
    holdout = tuple(ordered[validation_end:])
    if not train or not validation or not holdout:
        raise ValueError("The chronological split produced an empty partition.")
    audit = validate_chronological_periods(train, validation, holdout)
    audit.update({
        "observed_period_count": len(ordered),
        "minimum_period": ordered[0],
        "maximum_period": ordered[-1],
        "train_fraction": train_fraction,
        "validation_fraction": validation_fraction,
        "holdout_fraction": test_fraction,
    })
    return audit


def assert_complete_temporal_partition(
    row_periods: Sequence[int],
    audit: Mapping[str, Any],
) -> dict[str, Any]:
    """Assert every row belongs to exactly one temporal partition."""
    values = np.asarray(row_periods)
    if values.size == 0:
        raise ValueError("No DML row periods are available.")
    if not np.isfinite(values.astype(float)).all():
        raise ValueError("DML row periods must be finite.")
    train = set(audit["train_periods"])
    validation = set(audit["validation_periods"])
    holdout = set(audit["holdout_periods"])
    partition_sets = (train, validation, holdout)
    if len(set().union(*partition_sets)) != sum(len(part) for part in partition_sets):
        raise ValueError("Temporal partitions overlap.")
    assigned = np.array([
        sum(int(value in partition) for partition in partition_sets) == 1
        for value in values
    ])
    unassigned = sorted(set(values[~assigned].tolist()))
    if unassigned:
        raise ValueError(f"DML rows use unassigned periods: {unassigned!r}.")
    covered = set(values.tolist())
    all_periods = set().union(*partition_sets)
    if not covered.issubset(all_periods):
        raise ValueError("A DML period is missing from every partition.")
    counts = {
        "train_rows": int(sum(value in train for value in values)),
        "validation_rows": int(sum(value in validation for value in values)),
        "holdout_rows": int(sum(value in holdout for value in values)),
    }
    counts["total_rows"] = int(values.size)
    counts["assigned_rows"] = int(assigned.sum())
    counts["coverage_fraction"] = float(assigned.mean())
    counts["unassigned_periods"] = unassigned
    if counts["coverage_fraction"] != 1.0:
        raise ValueError("Not every eligible DML observation was assigned.")
    return counts


def reconstruct_dml_training_sample(
    panel: pd.DataFrame,
    column_mapping: Mapping[str, Any],
) -> DMLTrainingSample:
    product_col = column_mapping.get("product_id")
    store_col = column_mapping.get("store_id")
    time_col = column_mapping.get("time_period")
    unit_col = column_mapping.get("unit_sales")
    price_col = column_mapping.get("shelf_price")
    base_price_col = column_mapping.get("base_price")
    required_mapping = (product_col, store_col, time_col, unit_col, price_col)
    if not all(isinstance(value, str) and value for value in required_mapping):
        raise ValueError("DML column mapping is incomplete.")
    required = [product_col, store_col, time_col, unit_col, price_col]
    missing = [column for column in required if column not in panel.columns]
    if missing:
        raise ValueError(f"DML sample is missing mapped columns: {missing!r}.")

    data = panel.copy()
    data[time_col] = pd.to_datetime(data[time_col], errors="coerce")
    if data[time_col].isna().any():
        raise ValueError("DML sample contains invalid time periods.")
    for column in (product_col, store_col):
        data[column] = data[column].astype("string").str.strip()
    for column in (unit_col, price_col):
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if "time_period_index" in data.columns:
        period = pd.to_numeric(data["time_period_index"], errors="coerce")
        if period.isna().any() or not np.isfinite(period.to_numpy(dtype=float)).all():
            raise ValueError("time_period_index contains invalid values.")
        data["time_period_index"] = period.astype(np.int64)
    else:
        ordered_periods = pd.Index(data[time_col].drop_duplicates().sort_values())
        lookup = {week: index for index, week in enumerate(ordered_periods)}
        data["time_period_index"] = data[time_col].map(lookup).astype(np.int64)

    data["week_number"] = data[time_col].dt.isocalendar().week.astype(int)
    data["month"] = data[time_col].dt.month
    data["year"] = data[time_col].dt.year
    data["log_shelf_price"] = np.where(
        np.asarray(pd.to_numeric(data[price_col], errors="coerce"), dtype=float) > 0,
        np.log(pd.to_numeric(data[price_col], errors="coerce")),
        np.nan,
    )
    data["FEATURE"] = pd.to_numeric(data.get("FEATURE"), errors="coerce")
    data["DISPLAY"] = pd.to_numeric(data.get("DISPLAY"), errors="coerce")
    data["TPR_ONLY"] = pd.to_numeric(data.get("TPR_ONLY"), errors="coerce")
    data["BASE_PRICE"] = pd.to_numeric(
        data.get(base_price_col if isinstance(base_price_col, str) else "BASE_PRICE"),
        errors="coerce",
    )

    positive = data.loc[
        (pd.to_numeric(data[unit_col], errors="coerce") > 0)
        & np.isfinite(data["log_shelf_price"])
    ].copy()
    positive["log_unit_sales"] = np.log(
        pd.to_numeric(positive[unit_col], errors="coerce")
    )

    control_columns = [
        "BASE_PRICE", "FEATURE", "DISPLAY", "TPR_ONLY",
        "week_number", "month", "year",
    ]
    control_columns = [column for column in control_columns if column in positive.columns]
    controls = positive.loc[:, control_columns].copy()
    for column in control_columns:
        controls[column] = pd.to_numeric(controls[column], errors="coerce")
        if controls[column].isna().all():
            controls[column] = 0.0
        else:
            controls[column] = controls[column].fillna(controls[column].median())

    modifier_columns = [
        column for column in ("CATEGORY", "SEG_VALUE_NAME") if column in positive.columns
    ]
    modifiers = positive.loc[:, modifier_columns].copy()
    for column in modifier_columns:
        modifiers[column] = (
            modifiers[column].astype("string").fillna("__UNKNOWN__")
            .str.strip().replace("", "__UNKNOWN__").astype(str)
        )

    treatment = pd.Series(
        positive["log_shelf_price"].to_numpy(dtype=float),
        index=positive.index,
        name="log_shelf_price",
    )
    outcome = pd.Series(
        positive["log_unit_sales"].to_numpy(dtype=float),
        index=positive.index,
        name="log_unit_sales",
    )
    positive_units = pd.to_numeric(panel[unit_col], errors="coerce") > 0
    positive_prices = pd.to_numeric(panel[price_col], errors="coerce")
    missing_positive_treatment_excluded = int(
        (positive_units & (~np.isfinite(positive_prices) | (positive_prices <= 0))).sum()
    )
    diagnostics = {
        "clean_panel_rows": int(len(panel)),
        "zero_sales_excluded": int((pd.to_numeric(panel[unit_col], errors="coerce") == 0).sum()),
        "positive_sales_rows": int((pd.to_numeric(panel[unit_col], errors="coerce") > 0).sum()),
        "missing_positive_treatment_excluded": missing_positive_treatment_excluded,
        "dml_sample_rows": int(len(positive)),
        "control_columns": control_columns,
        "effect_modifier_columns": modifier_columns,
        "treatment": "log_shelf_price",
        "outcome": "log_positive_unit_sales",
        "positive_sales_filter": "UNITS > 0",
        "missing_value_controls": "median for numeric controls; all-missing control set to zero",
    }
    return DMLTrainingSample(
        rows=positive,
        treatment=treatment,
        outcome=outcome,
        controls=controls,
        modifiers=modifiers,
        diagnostics=diagnostics,
    )


def percentage_to_log_change(percentage: float) -> float:
    if isinstance(percentage, (bool, np.bool_)):
        raise ValueError("Percentage change must be numeric.")
    try:
        value = float(percentage)
    except (TypeError, ValueError) as exc:
        raise ValueError("Percentage change must be numeric.") from exc
    if not np.isfinite(value) or value <= -100:
        raise ValueError("Percentage change must be finite and greater than -100.")
    return float(np.log1p(value / 100.0))


def log_effect_to_elasticity(log_demand_effect: float, log_price_change: float) -> float:
    effect = float(log_demand_effect)
    change = float(log_price_change)
    if not np.isfinite(effect) or not np.isfinite(change):
        raise ValueError("Log-demand effect and log-price change must be finite.")
    if abs(change) <= np.finfo(float).eps:
        raise ValueError("Log-price change must be nonzero.")
    return effect / change


def effect_uncertainty_interval(
    lower_effect: float,
    upper_effect: float,
    log_price_change: float,
) -> tuple[float, float]:
    lower = float(lower_effect)
    upper = float(upper_effect)
    change = float(log_price_change)
    if not np.isfinite(lower) or not np.isfinite(upper) or not np.isfinite(change):
        raise ValueError("Effect bounds and log-price change must be finite.")
    if lower > upper:
        raise ValueError("Confidence-interval lower bound exceeds upper bound.")
    values = sorted((
        log_effect_to_elasticity(lower, change),
        log_effect_to_elasticity(upper, change),
    ))
    return values[0], values[1]


def treatment_support_diagnostics(
    observed_prices: Sequence[float],
    counterfactual_prices: Sequence[float],
    *,
    minimum_observations: int = 1,
) -> dict[str, Any]:
    observed = np.asarray(observed_prices, dtype=float).reshape(-1)
    counterfactual = np.asarray(counterfactual_prices, dtype=float).reshape(-1)
    if minimum_observations < 1:
        raise ValueError("minimum_observations must be positive.")
    if observed.size == 0 or counterfactual.size == 0:
        raise ValueError("Observed and counterfactual price arrays cannot be empty.")
    if not np.isfinite(observed).all() or not np.isfinite(counterfactual).all():
        raise ValueError("Price support arrays must contain only finite values.")
    if (observed <= 0).any() or (counterfactual <= 0).any():
        raise ValueError("Prices must be positive.")
    if observed.size < minimum_observations:
        return {
            "observation_count": int(observed.size),
            "minimum_observations": int(minimum_observations),
            "sparse": True,
            "supported_fraction": 0.0,
            "supported_count": 0,
            "unsupported_count": int(counterfactual.size),
            "observed_min": float(observed.min()),
            "observed_max": float(observed.max()),
        }
    supported = (counterfactual >= observed.min()) & (counterfactual <= observed.max())
    return {
        "observation_count": int(observed.size),
        "minimum_observations": int(minimum_observations),
        "sparse": bool(observed.size < minimum_observations),
        "supported_fraction": float(supported.mean()),
        "supported_count": int(supported.sum()),
        "unsupported_count": int((~supported).sum()),
        "observed_min": float(observed.min()),
        "observed_max": float(observed.max()),
        "counterfactual_min": float(counterfactual.min()),
        "counterfactual_max": float(counterfactual.max()),
    }


def common_support_fraction(
    training_prices: Sequence[float],
    evaluation_prices: Sequence[float],
) -> float:
    train = np.asarray(training_prices, dtype=float).reshape(-1)
    evaluation = np.asarray(evaluation_prices, dtype=float).reshape(-1)
    if train.size == 0 or evaluation.size == 0:
        raise ValueError("Training and evaluation price arrays cannot be empty.")
    if not np.isfinite(train).all() or not np.isfinite(evaluation).all():
        raise ValueError("Price arrays must contain only finite values.")
    if (train <= 0).any() or (evaluation <= 0).any():
        raise ValueError("Prices must be positive.")
    lower, upper = float(np.quantile(train, 0.05)), float(np.quantile(train, 0.95))
    return float(((evaluation >= lower) & (evaluation <= upper)).mean())


def null_safe_labels(values: pd.Series) -> pd.Series:
    """Normalize missing and empty labels without categorical .groups access."""
    if not isinstance(values, pd.Series):
        raise ValueError("Group labels must be supplied as a pandas Series.")
    return (
        values.astype("string")
        .fillna("__MISSING__")
        .str.strip()
        .replace("", "__MISSING__")
        .astype("string")
    )


def compute_local_support(
    training_rows: pd.DataFrame,
    evaluation_rows: pd.DataFrame,
    *,
    price_column: str,
    group_columns: Sequence[str],
    evaluation_partition: str,
    minimum_observations: int = 12,
    minimum_unique_prices: int = 2,
) -> pd.DataFrame:
    """Compute training-only, group-local price support for 1% and 5% changes.

    This implementation uses grouped training/evaluation statistics and joins
    them to evaluation rows. It never repeatedly filters the full training set
    for each UPC-store value.
    """
    for frame_name, frame in (
        ("training", training_rows), ("evaluation", evaluation_rows)
    ):
        if not isinstance(frame, pd.DataFrame):
            raise ValueError(f"{frame_name} rows must be a pandas DataFrame.")
        if price_column not in frame:
            raise ValueError(f"{frame_name} rows are missing price column {price_column!r}.")
    if minimum_observations < 1 or minimum_unique_prices < 1:
        raise ValueError("Support thresholds must be positive.")
    price_values = pd.to_numeric(
        training_rows[price_column], errors="coerce"
    ).to_numpy(dtype=float)
    if not np.isfinite(price_values).all() or (price_values <= 0).any():
        raise ValueError("Training prices must be finite and positive.")

    all_columns = set(group_columns)
    if not all_columns.issubset(training_rows.columns):
        raise ValueError("Training rows are missing one or more support group columns.")
    if not all_columns.issubset(evaluation_rows.columns):
        raise ValueError("Evaluation rows are missing one or more support group columns.")

    eval_prices = pd.to_numeric(evaluation_rows[price_column], errors="coerce")
    train_prices = pd.to_numeric(training_rows[price_column], errors="coerce")

    output: list[dict[str, Any]] = []
    for level in group_columns:
        train_labels = null_safe_labels(training_rows[level])
        eval_labels = null_safe_labels(evaluation_rows[level])
        training_stats = (
            pd.DataFrame({
                "__support_group": train_labels,
                "__training_price": train_prices,
            })
            .dropna(subset=["__training_price"])
            .groupby("__support_group", sort=True, observed=True)["__training_price"]
            .agg(
                training_observation_count="size",
                training_unique_price_count="nunique",
                training_observed_min="min",
                training_observed_max="max",
            )
            .reset_index()
        )
        training_quantiles = (
            pd.DataFrame({
                "__support_group": train_labels,
                "__training_price": train_prices,
            })
            .dropna(subset=["__training_price"])
            .groupby("__support_group", sort=True, observed=True)["__training_price"]
            .quantile([0.05, 0.95])
            .unstack()
            .rename(columns={0.05: "training_p05", 0.95: "training_p95"})
            .reset_index()
        )
        training_stats = training_stats.merge(
            training_quantiles, on="__support_group", how="left"
        )

        eval_frame = pd.DataFrame({
            "__support_group": eval_labels,
            "__eval_row": np.arange(len(evaluation_rows), dtype=np.int64),
            "__current_price": eval_prices.to_numpy(dtype=float),
        })
        eval_joined = eval_frame.merge(
            training_stats,
            on="__support_group",
            how="left",
        )

        eval_joined["missing_training_group"] = (
            eval_joined["training_observation_count"].isna()
        )
        eval_joined["training_observation_count"] = (
            eval_joined["training_observation_count"].fillna(0).astype(np.int64)
        )
        eval_joined["training_unique_price_count"] = (
            eval_joined["training_unique_price_count"].fillna(0).astype(np.int64)
        )
        eval_joined["insufficient_observations"] = (
            eval_joined["training_observation_count"] < minimum_observations
        )
        eval_joined["insufficient_price_variation"] = (
            eval_joined["training_unique_price_count"] < minimum_unique_prices
        )
        eval_joined["sparse_group"] = (
            eval_joined["insufficient_observations"]
            | eval_joined["insufficient_price_variation"]
        )
        eval_joined["current_price_in_training_range"] = (
            ~eval_joined["missing_training_group"]
            & ~eval_joined["sparse_group"]
            & eval_joined["__current_price"].ge(
                eval_joined["training_observed_min"]
            )
            & eval_joined["__current_price"].le(
                eval_joined["training_observed_max"]
            )
        )
        for percentage in (1.0, 5.0):
            candidate = eval_joined["__current_price"] * (
                1.0 + percentage / 100.0
            )
            candidate_inside = (
                candidate.ge(eval_joined["training_observed_min"])
                & candidate.le(eval_joined["training_observed_max"])
            )
            eval_joined[f"{int(percentage)}pct_current_in_support"] = (
                eval_joined["current_price_in_training_range"]
            )
            eval_joined[f"{int(percentage)}pct_counterfactual_in_support"] = (
                ~eval_joined["missing_training_group"]
                & ~eval_joined["sparse_group"]
                & candidate_inside
            )
            eval_joined[f"{int(percentage)}pct_supported"] = (
                eval_joined[f"{int(percentage)}pct_current_in_support"]
                & eval_joined[f"{int(percentage)}pct_counterfactual_in_support"]
            )

        supported_columns = [
            "__support_group",
            "evaluation_partition",
            "training_observation_count",
            "training_unique_price_count",
            "sparse_group",
            "insufficient_observations",
            "insufficient_price_variation",
            "missing_training_group",
            "training_observed_min",
            "training_observed_max",
            "training_p05",
            "training_p95",
            "1pct_supported",
            "5pct_supported",
        ]
        eval_joined["evaluation_partition"] = evaluation_partition

        summaries = (
            eval_joined.groupby("__support_group", sort=True, observed=True)
            .agg(
                training_observation_count=("training_observation_count", "first"),
                training_unique_price_count=("training_unique_price_count", "first"),
                sparse_group=("sparse_group", "first"),
                insufficient_observations=("insufficient_observations", "first"),
                insufficient_price_variation=("insufficient_price_variation", "first"),
                missing_training_group=("missing_training_group", "first"),
                training_observed_min=("training_observed_min", "first"),
                training_observed_max=("training_observed_max", "first"),
                training_p05=("training_p05", "first"),
                training_p95=("training_p95", "first"),
                **{
                    "1pct_supported_count": ("1pct_supported", "sum"),
                    "5pct_supported_count": ("5pct_supported", "sum"),
                    "1pct_current_in_support_count": ("1pct_current_in_support", "sum"),
                    "5pct_current_in_support_count": ("5pct_current_in_support", "sum"),
                    "1pct_counterfactual_in_support_count": ("1pct_counterfactual_in_support", "sum"),
                    "5pct_counterfactual_in_support_count": ("5pct_counterfactual_in_support", "sum"),
                    "1pct_unsupported_count": (
                        "1pct_supported",
                        lambda values: int((~values.astype(bool)).sum()),
                    ),
                    "5pct_unsupported_count": (
                        "5pct_supported",
                        lambda values: int((~values.astype(bool)).sum()),
                    ),
                },
            )
            .reset_index()
        )
        summaries["evaluation_partition"] = evaluation_partition
        summaries["support_level"] = level
        summaries = summaries.rename(columns={"__support_group": "group_value"})
        n_eval = eval_joined.groupby("__support_group", observed=True).size()
        summaries["evaluation_observation_count"] = summaries["group_value"].map(n_eval)
        for percentage in (1, 5):
            supported_count = f"{percentage}pct_supported_count"
            unsupported_count = f"{percentage}pct_unsupported_count"
            summaries[f"{percentage}pct_supported_fraction"] = (
                summaries[supported_count].astype(float)
                / summaries["evaluation_observation_count"].astype(float)
            )
        output.extend(summaries.to_dict(orient="records"))
    return pd.DataFrame(output)


def add_joint_support_key(
    rows: pd.DataFrame,
    left_column: str,
    right_column: str,
    *,
    key_column: str = "__UPC_STORE_KEY",
) -> pd.DataFrame:
    """Add a null-safe UPC-store group key while preserving source rows."""
    if left_column not in rows or right_column not in rows:
        raise ValueError("UPC-store key requires both source identifier columns.")
    result = rows.copy()
    left = null_safe_labels(result[left_column])
    right = null_safe_labels(result[right_column])
    result[key_column] = left.astype(str) + "|" + right.astype(str)
    return result


def map_local_support_to_observations(
    training_rows: pd.DataFrame,
    evaluation_rows: pd.DataFrame,
    *,
    price_column: str,
    group_columns: Sequence[str],
    minimum_observations: int = 12,
    minimum_unique_prices: int = 2,
) -> pd.DataFrame:
    """Map current/counterfactual support flags back to each evaluation row."""
    if price_column not in training_rows or price_column not in evaluation_rows:
        raise ValueError("Local support requires the price column in both frames.")
    missing = [column for column in group_columns if column not in training_rows or column not in evaluation_rows]
    if missing:
        raise ValueError(f"Local support is missing group columns: {missing!r}.")

    result = evaluation_rows.copy()
    train_price = pd.to_numeric(training_rows[price_column], errors="coerce")
    if not np.isfinite(train_price.to_numpy(dtype=float)).all() or (train_price <= 0).any():
        raise ValueError("Training prices must be finite and positive.")

    result["__row_position"] = np.arange(len(result), dtype=np.int64)
    for level in group_columns:
        result_key = null_safe_labels(result[level])
        train_key = null_safe_labels(training_rows[level])
        stats = (
            pd.DataFrame({
                "__support_group": train_key,
                "__training_price": train_price,
            })
            .dropna(subset=["__training_price"])
            .groupby("__support_group", sort=True, observed=True)["__training_price"]
            .agg(
                training_observation_count="size",
                training_unique_price_count="nunique",
                training_observed_min="min",
                training_observed_max="max",
            )
            .reset_index()
        )
        joined = pd.DataFrame({
            "__row_position": result["__row_position"],
            "__support_group": result_key,
        }).merge(stats, on="__support_group", how="left")
        joined = joined.set_index("__row_position")
        result[f"{level}__training_observation_count"] = joined["training_observation_count"].reindex(result["__row_position"]).fillna(0).astype(np.int64).to_numpy()
        result[f"{level}__training_unique_price_count"] = joined["training_unique_price_count"].reindex(result["__row_position"]).fillna(0).astype(np.int64).to_numpy()
        result[f"{level}__training_observed_min"] = joined["training_observed_min"].reindex(result["__row_position"]).to_numpy(dtype=float)
        result[f"{level}__training_observed_max"] = joined["training_observed_max"].reindex(result["__row_position"]).to_numpy(dtype=float)
        sparse = (
            (result[f"{level}__training_observation_count"] < minimum_observations)
            | (result[f"{level}__training_unique_price_count"] < minimum_unique_prices)
        )
        missing_training = joined["training_observation_count"].reindex(result["__row_position"]).isna().to_numpy()
        result[f"{level}__missing_training_group"] = missing_training
        result[f"{level}__sparse_group"] = sparse.to_numpy()
        result[f"{level}__insufficient_price_variation"] = (
            result[f"{level}__training_unique_price_count"] < minimum_unique_prices
        ).to_numpy()

        current = pd.to_numeric(result[price_column], errors="coerce").to_numpy(dtype=float)
        minimum = result[f"{level}__training_observed_min"].to_numpy(dtype=float)
        maximum = result[f"{level}__training_observed_max"].to_numpy(dtype=float)
        current_inside = (
            ~missing_training
            & ~sparse.to_numpy()
            & np.isfinite(minimum)
            & np.isfinite(maximum)
            & (current >= minimum)
            & (current <= maximum)
        )
        result[f"{level}__current_price_in_support"] = current_inside
        for percentage in (1.0, 5.0):
            candidate = current * (1.0 + percentage / 100.0)
            candidate_inside = (
                ~missing_training
                & ~sparse.to_numpy()
                & np.isfinite(minimum)
                & np.isfinite(maximum)
                & (candidate >= minimum)
                & (candidate <= maximum)
            )
            result[f"{level}__{int(percentage)}pct_current_in_support"] = current_inside
            result[f"{level}__{int(percentage)}pct_counterfactual_in_support"] = candidate_inside
            result[f"{level}__{int(percentage)}pct_supported"] = (
                current_inside & candidate_inside
            )
    result = result.drop(columns=["__row_position"])
    return result


def finite_demand_response(log_demand_effect: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert log-demand effects to finite 100*(exp(effect)-1) responses."""
    values = np.asarray(log_demand_effect, dtype=float).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError("Log-demand effects must be finite.")
    with np.errstate(over="ignore", invalid="ignore"):
        response = 100.0 * (np.exp(values) - 1.0)
    if not np.isfinite(response).all():
        raise ValueError("Finite demand-response conversion produced non-finite values.")
    return response


def aggregate_effect_inference(
    ate_effect: float,
    ate_lower: float | None,
    ate_upper: float | None,
    log_price_change: float,
) -> dict[str, float | str | None]:
    """Convert genuine ATE log-effect interval to elasticity; never fabricate intervals."""
    effect = float(ate_effect)
    change = float(log_price_change)
    if not np.isfinite(effect) or not np.isfinite(change) or abs(change) <= np.finfo(float).eps:
        raise ValueError("ATE effect and log-price change must be finite and nonzero.")
    mean_elasticity = log_effect_to_elasticity(effect, change)
    if ate_lower is None or ate_upper is None:
        return {
            "mean_effect": effect,
            "mean_elasticity": mean_elasticity,
            "ate_effect_interval": None,
            "ate_elasticity_interval": None,
            "inference_available": "NOT_AVAILABLE",
        }
    lower, upper = effect_uncertainty_interval(float(ate_lower), float(ate_upper), change)
    return {
        "mean_effect": effect,
        "mean_elasticity": mean_elasticity,
        "ate_effect_interval": [float(ate_lower), float(ate_upper)],
        "ate_elasticity_interval": [lower, upper],
        "inference_available": "AVAILABLE",
    }


def summarize_group_effects(
    frame: pd.DataFrame,
    group_column: str,
    elasticity_column: str = "elasticity",
) -> pd.DataFrame:
    if group_column not in frame or elasticity_column not in frame:
        raise ValueError("Effect summary frame is missing a required column.")
    rows: list[dict[str, Any]] = []
    labels = null_safe_labels(frame[group_column])
    for value in sorted(labels.unique().tolist(), key=str):
        index = labels.eq(value)
        values = pd.to_numeric(
            frame.loc[index, elasticity_column], errors="coerce"
        ).to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            continue
        rows.append({
            "group_name": group_column,
            "group_value": str(value),
            "n_rows": int(len(frame.loc[index])),
            "n_finite_effects": int(finite.size),
            "mean_elasticity": float(finite.mean()),
            "median_elasticity": float(np.median(finite)),
            "standard_deviation": float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0,
            "negative_share": float(np.mean(finite < 0)),
            "near_zero_share": float(np.mean(np.abs(finite) < 0.05)),
            "positive_share": float(np.mean(finite > 0)),
        })
    return pd.DataFrame(rows)


def summarize_time_period_effects(
    frame: pd.DataFrame,
    period_column: str = "time_period_index",
    elasticity_column: str = "elasticity",
) -> pd.DataFrame:
    if period_column not in frame or elasticity_column not in frame:
        raise ValueError("Time-effect summary frame is missing a required column.")
    rows: list[dict[str, Any]] = []
    for period, group in frame.groupby(period_column, sort=True):
        values = pd.to_numeric(
            group[elasticity_column], errors="coerce"
        ).to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            continue
        rows.append({
            "time_period_index": int(period),
            "n_rows": int(len(group)),
            "n_finite_effects": int(finite.size),
            "mean_elasticity": float(finite.mean()),
            "median_elasticity": float(np.median(finite)),
            "standard_deviation": float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0,
        })
    return pd.DataFrame(rows)


def compare_robustness_specifications(
    estimates: Mapping[str, Sequence[float]],
) -> pd.DataFrame:
    if not estimates:
        raise ValueError("At least one robustness specification is required.")
    rows: list[dict[str, Any]] = []
    for name, values in estimates.items():
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            raise ValueError(f"Robustness specification {name!r} has no finite estimates.")
        rows.append({
            "specification": name,
            "n_finite_estimates": int(finite.size),
            "mean_elasticity": float(finite.mean()),
            "median_elasticity": float(np.median(finite)),
            "standard_deviation": float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0,
        })
    return pd.DataFrame(rows)


def build_like_for_like_robustness_tables(
    full_estimates: Mapping[str, Sequence[float]],
    restricted_estimates: Mapping[str, Sequence[float]],
    *,
    full_evaluation_count: int,
    restricted_evaluation_count: int,
    training_counts: Mapping[str, int],
    model_status: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build full-population and common-population robustness tables."""
    if full_evaluation_count < 1 or restricted_evaluation_count < 1:
        raise ValueError("Robustness evaluation populations must be non-empty.")
    full_rows: list[dict[str, Any]] = []
    restricted_rows: list[dict[str, Any]] = []
    for name, values in full_estimates.items():
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        if finite.size != full_evaluation_count:
            raise ValueError(
                f"Full-population estimate count mismatch for {name}: "
                f"{finite.size} versus {full_evaluation_count}."
            )
        status = model_status.get(name, {})
        full_rows.append({
            "comparison_population": "full_validation",
            "evaluation_observations": full_evaluation_count,
            "training_observations": int(training_counts.get(name, 0)),
            "specification": name,
            "mean_elasticity": float(finite.mean()),
            "median_elasticity": float(np.median(finite)),
            "standard_deviation": float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0,
            "n_finite_estimates": int(finite.size),
            "fit_status": status.get("fit_status", "NOT_VERIFIED"),
            "inference_status": status.get("inference_status", "NOT_VERIFIED"),
        })
    for name, values in restricted_estimates.items():
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        if finite.size != restricted_evaluation_count:
            raise ValueError(
                f"Restricted-population estimate count mismatch for {name}: "
                f"{finite.size} versus {restricted_evaluation_count}."
            )
        status = model_status.get(name, {})
        restricted_rows.append({
            "comparison_population": "common_restricted_validation",
            "evaluation_observations": restricted_evaluation_count,
            "training_observations": int(training_counts.get(name, 0)),
            "specification": name,
            "mean_elasticity": float(finite.mean()),
            "median_elasticity": float(np.median(finite)),
            "standard_deviation": float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0,
            "n_finite_estimates": int(finite.size),
            "fit_status": status.get("fit_status", "NOT_VERIFIED"),
            "inference_status": status.get("inference_status", "NOT_VERIFIED"),
        })
    return pd.DataFrame(full_rows), pd.DataFrame(restricted_rows)


def audit_optimizer_readiness(
    optimizer_module_path: str,
    notebook_path: str,
) -> dict[str, Any]:
    """Inspect actual optimizer source and DP02 source rather than assuming safety."""
    module_path = Path(optimizer_module_path)
    dp02_path = Path(notebook_path)
    checks: dict[str, dict[str, Any]] = {}

    def inspect_source(path: Path, label: str) -> str:
        if not path.is_file():
            checks[label] = {
                "passed": False,
                "status": "failed",
                "evidence": f"Source file is missing: {path}",
            }
            return ""
        try:
            return path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            checks[label] = {
                "passed": False,
                "status": "failed",
                "evidence": f"Could not read source: {exc}",
            }
            return ""

    module_source = inspect_source(module_path, "optimizer_module_readable")
    notebook_source = inspect_source(dp02_path, "dp02_notebook_readable")

    if module_source:
        try:
            tree = ast.parse(module_source)
            ast_ok = True
        except SyntaxError as exc:
            tree = None
            ast_ok = False
            checks["optimizer_source_parses"] = {
                "passed": False,
                "status": "failed",
                "evidence": str(exc),
            }
        if ast_ok:
            checks["optimizer_source_parses"] = {
                "passed": True,
                "status": "passed",
                "evidence": "Python AST parsing succeeded.",
            }
            patterns = {
                "context_specific_dml_effect": ("dml_model.effect(", "X=encoded_context"),
                "current_price_identity": ("is_current_price", "DML current-price identity"),
                "unsupported_price_rejected": ("outside observed product/store price support",),
                "invalid_inference_blocks_recommendation": ("inference_block_reasons",),
                "external_unit_cost_required": ("unit_cost", "_finite_number(unit_cost"),
                "inventory_handling": ("inventory_units", "min(demand"),
                "minimum_maximum_price": ("min_price", "max_price"),
                "conservative_lower_bound": ("conservative_lower_bound", "gross_profit_lower"),
                "no_recommendation_when_invalid": ("inference_block_reasons", "recommended_price = None"),
            }
            for name, needles in patterns.items():
                evidence = [needle for needle in needles if needle in module_source]
                checks[name] = {
                    "passed": len(evidence) == len(needles),
                    "status": "passed" if len(evidence) == len(needles) else "failed",
                    "evidence": (
                        "Matched source markers: " + ", ".join(evidence)
                        if evidence else "Required implementation markers were absent."
                    ),
                }
            # A real behavior probe verifies that the implementation rejects
            # unsupported inputs instead of relying only on source text.
            behavior: dict[str, dict[str, Any]] = {}
            try:
                spec = importlib.util.spec_from_file_location(
                    "_dp05_profit_optimizer_audit", module_path
                )
                if spec is None or spec.loader is None:
                    raise ImportError("Could not create module spec.")
                audit_module = importlib.util.module_from_spec(spec)
                # Dataclasses resolve annotations through sys.modules while the
                # module body executes. Register the temporary module first;
                # otherwise Python 3.13 can raise an AttributeError here.
                sys.modules[spec.name] = audit_module
                spec.loader.exec_module(audit_module)

                class Demand:
                    def predict(self, features):
                        return np.log1p(np.full(len(features), 100.0))

                class DML:
                    def effect(self, X, T0, T1):
                        return -1.0 * (np.asarray(T1) - np.asarray(T0))

                    def effect_interval(self, X, T0, T1, *, alpha=0.05):
                        effect = -1.0 * (np.asarray(T1) - np.asarray(T0))
                        return effect - 0.1 * abs(effect), effect + 0.1 * abs(effect)

                class Encoder:
                    def transform(self, values):
                        return np.ones((len(values), 1))

                baseline = pd.DataFrame({"PRICE": [2.0]})
                modifiers = pd.DataFrame({"CATEGORY": ["Cereal"], "SEG_VALUE_NAME": ["Mainstream"]})
                common = {
                    "demand_model": Demand(),
                    "dml_model": DML(),
                    "effect_modifier_encoder": Encoder(),
                    "baseline_context": baseline,
                    "effect_modifier_context": modifiers,
                    "current_price": 2.0,
                    "unit_cost": 0.5,
                    "price_column": "PRICE",
                    "effect_modifier_columns": ["CATEGORY", "SEG_VALUE_NAME"],
                    "historical_prices": [1.5, 1.95, 2.0, 2.02, 2.04, 2.05, 2.5],
                }

                unsupported = audit_module.optimize_causal_gross_profit(
                    **common, candidate_prices=[3.0]
                )
                behavior["unsupported_candidate"] = {
                    "passed": unsupported.recommended_price is None
                    and "outside observed" in unsupported.candidates.iloc[0]["feasibility_status"],
                    "status": (
                        "passed"
                        if unsupported.recommended_price is None
                        and "outside observed" in unsupported.candidates.iloc[0]["feasibility_status"]
                        else "failed"
                    ),
                    "evidence": unsupported.candidates.iloc[0]["feasibility_status"],
                }

                inventory = audit_module.optimize_causal_gross_profit(
                    **common, candidate_prices=[2.0], inventory_units=10.0
                )
                inventory_row = inventory.candidates.iloc[0]
                behavior["inventory_cap"] = {
                    "passed": float(inventory_row["expected_fulfilled_units"]) == 10.0,
                    "status": (
                        "passed"
                        if float(inventory_row["expected_fulfilled_units"]) == 10.0
                        else "failed"
                    ),
                    "evidence": f"fulfilled_units={inventory_row['expected_fulfilled_units']}",
                }

                invalid = audit_module.optimize_causal_gross_profit(
                    **common,
                    candidate_prices=[2.0],
                    inference_warnings=["Inference will be invalid: under-determined covariance."],
                )
                behavior["invalid_inference"] = {
                    "passed": not invalid.inference_valid
                    and invalid.recommended_price is None,
                    "status": (
                        "passed"
                        if not invalid.inference_valid and invalid.recommended_price is None
                        else "failed"
                    ),
                    "evidence": "recommended_price=None and inference_valid=False",
                }
                try:
                    audit_module.optimize_causal_gross_profit(
                        **{**common, "unit_cost": -1.0}, candidate_prices=[2.0]
                    )
                    behavior["external_unit_cost_validation"] = {
                        "passed": False,
                        "status": "failed",
                        "evidence": "Negative unit cost was accepted.",
                    }
                except ValueError:
                    behavior["external_unit_cost_validation"] = {
                        "passed": True,
                        "status": "passed",
                        "evidence": "Negative unit cost raised ValueError.",
                    }
            except Exception as exc:
                behavior["behavior_probe"] = {
                    "passed": False,
                    "status": "NOT_VERIFIED",
                    "evidence": f"{type(exc).__name__}: {exc}",
                }
            checks.update(
                {f"behavior_{name}": detail for name, detail in behavior.items()}
            )
    if notebook_source:
        notebook_markers = {
            "dp02_calls_causal_optimizer": "optimize_causal_gross_profit(" in notebook_source,
            "dp02_requires_external_unit_cost": "UNIT_COST" in notebook_source,
            "dp02_blocks_missing_scenario": "scenario_ready" in notebook_source,
        }
        for name, passed in notebook_markers.items():
            checks[name] = {
                "passed": passed,
                "status": "passed" if passed else "failed",
                "evidence": "Marker found in embedded/notebook source." if passed
                else "Required marker was absent.",
            }

    all_passed = all(
        check["passed"] for check in checks.values()
    ) if checks else False
    return {
        "optimizer_module_exists": module_path.is_file(),
        "dp02_notebook_exists": dp02_path.is_file(),
        "optimizer_module_path": str(module_path),
        "optimizer_notebook_path": str(dp02_path),
        "checks": checks,
        "all_source_checks_passed": all_passed,
        "optimizer_software_status": "PASS" if all_passed else "CONDITIONAL",
        "causal_validity_status": "NOT_ESTABLISHED",
        "business_recommendation_status": "NOT_READY",
        "profit_recommendation_ready": False,
        "decision": (
            "software checks passed; causal validity is not established"
            if all_passed
            else "not ready; source evidence is missing or failed"
        ),
    }

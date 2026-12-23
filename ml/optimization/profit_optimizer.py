from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
import pandas as pd


class Log1pDemandModel(Protocol):
    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Return predictions on the log1p(unit_sales) scale."""


class ConditionalPriceEffectModel(Protocol):
    def effect(
        self, X: np.ndarray, T0: np.ndarray, T1: np.ndarray
    ) -> np.ndarray:
        """Return conditional changes in the log-demand outcome."""

    def effect_interval(
        self,
        X: np.ndarray,
        T0: np.ndarray,
        T1: np.ndarray,
        *,
        alpha: float = 0.05,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return conditional lower and upper effect confidence bounds."""


class EffectModifierEncoder(Protocol):
    def transform(self, values: pd.DataFrame) -> np.ndarray:
        """Encode raw modifier columns using the fitted training encoder."""


@dataclass(frozen=True)
class ProfitOptimizationResult:
    candidates: pd.DataFrame
    recommended_price: float
    predicted_units: float
    expected_gross_profit: float


@dataclass(frozen=True)
class CausalProfitOptimizationResult:
    candidates: pd.DataFrame
    current_price: float
    current_demand: float
    current_fulfilled_units: float
    current_revenue: float
    current_gross_profit: float
    current_gross_margin_rate: float
    recommended_price: float | None
    recommended_demand: float | None
    recommended_fulfilled_units: float | None
    recommended_revenue: float | None
    recommended_gross_profit: float | None
    recommended_gross_margin_rate: float | None
    gross_profit_difference: float | None
    absolute_gross_profit_difference: float | None
    gross_profit_difference_percent: float | None
    decision_rule: str
    recommendation_reason: str
    support_diagnostics: Mapping[str, object]
    inference_valid: bool
    inference_warnings: tuple[str, ...]


def _finite_number(value: object, name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number.")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number.") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} must be a finite number.")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return number


def _single_prediction(values: object, *, name: str) -> float:
    try:
        result = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must return numeric predictions.") from exc
    if result.size != 1:
        raise ValueError(f"{name} must return exactly one prediction.")
    value = float(result.reshape(-1)[0])
    if not np.isfinite(value):
        raise ValueError(f"{name} returned a non-finite prediction.")
    return value


def _normalize_modifier_context(
    context: pd.DataFrame, modifier_columns: Sequence[str]
) -> pd.DataFrame:
    if not isinstance(context, pd.DataFrame) or len(context) != 1:
        raise ValueError("effect_modifier_context must be a one-row DataFrame.")
    if not modifier_columns:
        raise ValueError("effect_modifier_columns must not be empty.")
    if len(set(modifier_columns)) != len(modifier_columns):
        raise ValueError("effect_modifier_columns must not contain duplicates.")
    missing = [column for column in modifier_columns if column not in context]
    if missing:
        raise ValueError(
            "effect_modifier_context is missing required columns: "
            + ", ".join(missing)
        )

    normalized = context.loc[:, list(modifier_columns)].copy()
    for column in modifier_columns:
        normalized[column] = (
            normalized[column]
            .astype("string")
            .fillna("__UNKNOWN__")
            .str.strip()
            .replace("", "__UNKNOWN__")
            .astype(str)
        )
    return normalized


def _encode_effect_modifiers(
    encoder: EffectModifierEncoder, context: pd.DataFrame
) -> np.ndarray:
    if not callable(getattr(encoder, "transform", None)):
        raise TypeError("effect_modifier_encoder must provide transform().")
    encoded = encoder.transform(context)
    if hasattr(encoded, "toarray"):
        encoded = encoded.toarray()
    try:
        encoded_array = np.asarray(encoded, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Effect-modifier encoder returned non-numeric values.") from exc
    if encoded_array.ndim != 2 or encoded_array.shape[0] != 1:
        raise ValueError(
            "Effect-modifier encoder must return one two-dimensional encoded row."
        )
    if encoded_array.shape[1] == 0 or not np.isfinite(encoded_array).all():
        raise ValueError("Effect-modifier encoder returned invalid encoded values.")
    return encoded_array


def _effect_scalar(values: object, *, name: str) -> float:
    try:
        result = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must return a numeric effect.") from exc
    if result.size != 1:
        raise ValueError(f"{name} must return exactly one effect value.")
    value = float(result.reshape(-1)[0])
    if not np.isfinite(value):
        raise ValueError(f"{name} returned a non-finite effect.")
    return value


def _interval_scalar(values: object, *, name: str) -> float:
    try:
        result = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must return a numeric bound.") from exc
    if result.size != 1:
        raise ValueError(f"{name} must return exactly one bound.")
    return float(result.reshape(-1)[0])


def _scaled_demand(baseline_units: float, log_demand_effect: float) -> float:
    if baseline_units == 0:
        return 0.0
    log_units = np.log(baseline_units) + log_demand_effect
    if log_units > np.log(np.finfo(float).max):
        raise ValueError("DML demand effect is too large to exponentiate safely.")
    return float(np.exp(log_units))


def _gross_margin(price: float, unit_cost: float) -> float:
    return (price - unit_cost) / price


def _is_invalid_inference_warning(message: str) -> bool:
    lowered = message.lower()
    return any(
        phrase in lowered
        for phrase in (
            "under-determined",
            "underdetermined",
            "inference will be invalid",
            "covariance is singular",
            "covariance matrix is singular",
        )
    )


def _effect_and_interval(
    dml_model: ConditionalPriceEffectModel,
    encoded_context: np.ndarray,
    current_log_price: float,
    target_log_price: float,
    *,
    alpha: float,
) -> tuple[float, float, float, tuple[str, ...]]:
    treatment_start = np.asarray([current_log_price], dtype=float)
    treatment_end = np.asarray([target_log_price], dtype=float)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        effect = _effect_scalar(
            dml_model.effect(
                X=encoded_context,
                T0=treatment_start,
                T1=treatment_end,
            ),
            name="dml_model.effect",
        )
        lower_raw, upper_raw = dml_model.effect_interval(
            X=encoded_context,
            T0=treatment_start,
            T1=treatment_end,
            alpha=alpha,
        )
    warning_messages = tuple(dict.fromkeys(str(item.message) for item in caught))
    lower = _interval_scalar(
        lower_raw, name="dml_model.effect_interval lower bound"
    )
    upper = _interval_scalar(
        upper_raw, name="dml_model.effect_interval upper bound"
    )
    if np.isfinite(lower) and np.isfinite(upper) and lower > upper:
        raise ValueError("dml_model.effect_interval returned reversed bounds.")
    if not np.isfinite(lower) or not np.isfinite(upper):
        return effect, float("nan"), float("nan"), warning_messages
    return effect, lower, upper, warning_messages


def optimize_gross_profit(
    demand_model: Log1pDemandModel,
    context: pd.DataFrame,
    *,
    unit_cost: float,
    candidate_prices: Sequence[float],
    price_column: str,
) -> ProfitOptimizationResult:
    """Forecast-only optimizer using direct demand predictions at each price.

    This legacy path is predictive, not causal. New pricing analysis should use
    :func:`optimize_causal_gross_profit` instead.
    """
    if not callable(getattr(demand_model, "predict", None)):
        raise TypeError("demand_model must provide a callable predict method.")
    if not isinstance(context, pd.DataFrame) or len(context) != 1:
        raise ValueError("context must be a one-row pandas DataFrame.")
    if price_column not in context.columns:
        raise ValueError(f"context is missing price column {price_column!r}.")
    if context.isna().any().any():
        raise ValueError("context cannot contain missing feature values.")
    cost = _finite_number(unit_cost, "unit_cost", minimum=0)
    try:
        prices = np.asarray(candidate_prices, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("candidate_prices must contain numeric values.") from exc
    if prices.ndim != 1 or prices.size == 0:
        raise ValueError("candidate_prices must be a non-empty one-dimensional sequence.")
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("candidate prices must be finite and greater than zero.")
    if np.unique(prices).size != prices.size:
        raise ValueError("candidate prices must not contain duplicates.")
    prices = np.sort(prices)
    candidate_features = pd.concat(
        [context.copy() for _ in range(prices.size)],
        ignore_index=True,
    )
    candidate_features.loc[:, price_column] = prices
    try:
        log_demand = np.asarray(demand_model.predict(candidate_features), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("demand_model returned non-numeric predictions.") from exc
    if log_demand.ndim != 1 or log_demand.size != prices.size:
        raise ValueError(
            "demand_model.predict must return one log1p-demand value per candidate."
        )
    if not np.isfinite(log_demand).all():
        raise ValueError("demand_model returned non-finite log1p-demand predictions.")
    if (log_demand > np.log(np.finfo(float).max) - 1).any():
        raise ValueError("demand_model returned predictions too large to invert safely.")

    predicted_units = np.maximum(np.expm1(log_demand), 0)
    gross_profit = (prices - cost) * predicted_units
    if not np.isfinite(gross_profit).all():
        raise ValueError("Expected gross profit is non-finite for the supplied inputs.")
    best_profit = gross_profit.max()
    tied_indices = np.flatnonzero(
        np.isclose(gross_profit, best_profit, rtol=1e-12, atol=1e-12)
    )
    best_index = int(tied_indices[0])
    candidates = pd.DataFrame(
        {
            "candidate_price": prices,
            "predicted_units": predicted_units,
            "unit_cost": cost,
            "expected_gross_profit": gross_profit,
            "is_recommended": np.arange(prices.size) == best_index,
        }
    )
    return ProfitOptimizationResult(
        candidates=candidates,
        recommended_price=float(prices[best_index]),
        predicted_units=float(predicted_units[best_index]),
        expected_gross_profit=float(gross_profit[best_index]),
    )


def optimize_causal_gross_profit(
    demand_model: Log1pDemandModel,
    dml_model: ConditionalPriceEffectModel,
    effect_modifier_encoder: EffectModifierEncoder,
    baseline_context: pd.DataFrame,
    effect_modifier_context: pd.DataFrame,
    *,
    current_price: float,
    unit_cost: float,
    candidate_prices: Sequence[float],
    price_column: str,
    effect_modifier_columns: Sequence[str],
    historical_prices: Sequence[float],
    min_price: float | None = None,
    max_price: float | None = None,
    inventory_units: float | None = None,
    min_gross_margin_rate: float | None = None,
    decision_rule: Literal[
        "point_estimate", "conservative_lower_bound"
    ] = "point_estimate",
    inference_warnings: Sequence[str] = (),
    final_stage_rank: int | None = None,
    final_stage_columns: int | None = None,
    alpha: float = 0.05,
) -> CausalProfitOptimizationResult:
    """Optimize gross profit using LightGBM baseline demand and conditional DML effects.

    Baseline demand is predicted at the observed current price. The saved
    modifier encoder and DML model then estimate context-specific changes in
    log demand for each candidate. Effect intervals describe DML effect
    uncertainty only and are not full demand or profit prediction intervals.
    """
    if not callable(getattr(demand_model, "predict", None)):
        raise TypeError("demand_model must provide a callable predict method.")
    if not callable(getattr(dml_model, "effect", None)):
        raise TypeError("dml_model must provide a callable effect method.")
    if not callable(getattr(dml_model, "effect_interval", None)):
        raise TypeError("dml_model must provide a callable effect_interval method.")
    if not callable(getattr(effect_modifier_encoder, "transform", None)):
        raise TypeError("effect_modifier_encoder must provide transform().")
    if not isinstance(baseline_context, pd.DataFrame) or len(baseline_context) != 1:
        raise ValueError("baseline_context must be a one-row pandas DataFrame.")
    if price_column not in baseline_context.columns:
        raise ValueError(f"baseline_context is missing price column {price_column!r}.")
    if baseline_context.isna().any().any():
        raise ValueError("baseline_context cannot contain missing feature values.")
    current = _finite_number(current_price, "current_price", minimum=np.finfo(float).eps)
    cost = _finite_number(unit_cost, "unit_cost", minimum=0)
    observed_current = _finite_number(
        baseline_context.iloc[0][price_column],
        f"baseline_context[{price_column!r}]",
        minimum=np.finfo(float).eps,
    )
    if not np.isclose(observed_current, current, rtol=1e-10, atol=1e-12):
        raise ValueError(
            "baseline_context must represent the observed current_price."
        )
    if decision_rule not in {"point_estimate", "conservative_lower_bound"}:
        raise ValueError(
            "decision_rule must be 'point_estimate' or 'conservative_lower_bound'."
        )
    alpha_value = _finite_number(alpha, "alpha", minimum=np.finfo(float).eps)
    if alpha_value >= 1:
        raise ValueError("alpha must be less than 1.")

    lower_bound = (
        None
        if min_price is None
        else _finite_number(min_price, "min_price", minimum=np.finfo(float).eps)
    )
    upper_bound = (
        None
        if max_price is None
        else _finite_number(max_price, "max_price", minimum=np.finfo(float).eps)
    )
    if lower_bound is not None and upper_bound is not None and lower_bound > upper_bound:
        raise ValueError("min_price must not exceed max_price.")
    inventory = (
        None
        if inventory_units is None
        else _finite_number(inventory_units, "inventory_units", minimum=0)
    )
    margin_threshold = (
        None
        if min_gross_margin_rate is None
        else _finite_number(min_gross_margin_rate, "min_gross_margin_rate")
    )
    if margin_threshold is not None and not 0 <= margin_threshold <= 1:
        raise ValueError("min_gross_margin_rate must be between 0 and 1.")

    try:
        prices = np.asarray(candidate_prices, dtype=float)
        observed_prices = np.asarray(historical_prices, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Candidate and historical prices must be numeric.") from exc
    if prices.ndim != 1 or prices.size == 0:
        raise ValueError("candidate_prices must be a non-empty one-dimensional sequence.")
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("candidate prices must be finite and greater than zero.")
    if np.unique(prices).size != prices.size:
        raise ValueError("candidate prices must not contain duplicates.")
    if observed_prices.ndim != 1 or observed_prices.size == 0:
        raise ValueError("historical_prices must contain observed positive prices.")
    if not np.isfinite(observed_prices).all() or (observed_prices <= 0).any():
        raise ValueError("historical_prices must contain only finite positive prices.")
    prices = np.sort(prices)
    observed_min = float(observed_prices.min())
    observed_max = float(observed_prices.max())
    if current < observed_min or current > observed_max:
        raise ValueError(
            "current_price must lie within the selected product/store's observed "
            "positive-price support."
        )

    normalized_modifiers = _normalize_modifier_context(
        effect_modifier_context, effect_modifier_columns
    )
    encoded_context = _encode_effect_modifiers(
        effect_modifier_encoder, normalized_modifiers
    )

    try:
        baseline_log1p = _single_prediction(
            demand_model.predict(baseline_context.copy()),
            name="demand_model.predict",
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Could not produce a valid baseline demand prediction.") from exc
    if baseline_log1p > np.log(np.finfo(float).max) - 1:
        raise ValueError("Baseline demand prediction is too large to invert safely.")
    baseline_units = float(max(np.expm1(baseline_log1p), 0))
    if not np.isfinite(baseline_units):
        raise ValueError("Baseline demand prediction produced non-finite units.")

    training_warnings = tuple(str(message) for message in inference_warnings)
    runtime_warnings: list[str] = []
    inference_block_reasons: list[str] = []
    if any(_is_invalid_inference_warning(message) for message in training_warnings):
        inference_block_reasons.append(
            "training metadata reports invalid or underdetermined DML inference"
        )
    if (
        final_stage_rank is not None
        and final_stage_columns is not None
        and final_stage_rank != final_stage_columns
    ):
        inference_block_reasons.append(
            f"DML final-stage design is rank deficient "
            f"({final_stage_rank}/{final_stage_columns})"
        )

    current_log_price = float(np.log(current))
    q05, q25, q50, q75, q95 = np.quantile(
        observed_prices, [0.05, 0.25, 0.50, 0.75, 0.95]
    )
    sparse_history = observed_prices.size < 12
    candidate_rows: list[dict[str, object]] = []
    for price in prices:
        price_value = float(price)
        margin_rate = _gross_margin(price_value, cost)
        local_count = int(
            np.sum(np.abs(observed_prices - price_value) <= price_value * 0.05)
        )
        tail_region = bool(price_value < q05 or price_value > q95)
        business_reasons: list[str] = []
        if price_value < observed_min or price_value > observed_max:
            business_reasons.append("outside observed product/store price support")
        if local_count < 3:
            business_reasons.append(
                "fewer than 3 historical prices within 5% of this candidate"
            )
        if lower_bound is not None and price_value < lower_bound:
            business_reasons.append("below approved minimum price")
        if upper_bound is not None and price_value > upper_bound:
            business_reasons.append("above approved maximum price")
        if margin_threshold is not None and margin_rate < margin_threshold:
            business_reasons.append("below minimum gross-margin rate")
        if business_reasons:
            candidate_rows.append(
                {
                    "candidate_price": price_value,
                    "dml_log_demand_effect": np.nan,
                    "dml_effect_lower": np.nan,
                    "dml_effect_upper": np.nan,
                    "dml_elasticity": np.nan,
                    "dml_elasticity_lower": np.nan,
                    "dml_elasticity_upper": np.nan,
                    "expected_demand": np.nan,
                    "lower_demand_sensitivity": np.nan,
                    "upper_demand_sensitivity": np.nan,
                    "expected_fulfilled_units": np.nan,
                    "lower_fulfilled_units": np.nan,
                    "upper_fulfilled_units": np.nan,
                    "expected_revenue": np.nan,
                    "expected_gross_profit": np.nan,
                    "lower_gross_profit_sensitivity": np.nan,
                    "upper_gross_profit_sensitivity": np.nan,
                    "gross_margin_rate": margin_rate,
                    "historical_prices_within_5_percent": local_count,
                    "support_tail_region": tail_region,
                    "business_feasible": False,
                    "feasible": False,
                    "feasibility_status": "; ".join(business_reasons),
                    "decision_profit": np.nan,
                    "is_recommended": False,
                }
            )
            continue

        log_price = float(np.log(price_value))
        effect, effect_lower, effect_upper, call_warnings = _effect_and_interval(
            dml_model,
            encoded_context,
            current_log_price,
            log_price,
            alpha=alpha_value,
        )
        runtime_warnings.extend(call_warnings)
        if not np.isfinite(effect_lower) or not np.isfinite(effect_upper):
            reason = "DML conditional effect interval is unavailable or non-finite"
            if reason not in inference_block_reasons:
                inference_block_reasons.append(reason)
        is_current_price = bool(np.isclose(price_value, current, rtol=1e-12, atol=1e-12))
        if is_current_price:
            if not np.isclose(effect, 0.0, rtol=0.0, atol=1e-10):
                raise RuntimeError(
                    "DML current-price identity failed: effect at current price "
                    "must be zero."
                )
            effect = 0.0
            effect_lower = 0.0
            effect_upper = 0.0

        interval_available = np.isfinite(effect_lower) and np.isfinite(effect_upper)
        if interval_available:
            demand_lower = _scaled_demand(baseline_units, effect_lower)
            demand_upper = _scaled_demand(baseline_units, effect_upper)
            demand_lower, demand_upper = min(demand_lower, demand_upper), max(
                demand_lower, demand_upper
            )
        else:
            demand_lower = float("nan")
            demand_upper = float("nan")
        demand = _scaled_demand(baseline_units, effect)
        fulfilled = demand if inventory is None else min(demand, inventory)
        fulfilled_lower = (
            demand_lower
            if inventory is None or not interval_available
            else min(demand_lower, inventory)
        )
        fulfilled_upper = (
            demand_upper
            if inventory is None or not interval_available
            else min(demand_upper, inventory)
        )
        revenue = price_value * fulfilled
        gross_profit = (price_value - cost) * fulfilled
        if interval_available:
            interval_profit_values = (
                (price_value - cost) * fulfilled_lower,
                (price_value - cost) * fulfilled_upper,
            )
            gross_profit_lower = float(min(interval_profit_values))
            gross_profit_upper = float(max(interval_profit_values))
        else:
            gross_profit_lower = float("nan")
            gross_profit_upper = float("nan")

        log_price_change = log_price - current_log_price
        if is_current_price:
            elasticity = float("nan")
            elasticity_lower = float("nan")
            elasticity_upper = float("nan")
        elif abs(log_price_change) > 1e-12:
            elasticity = effect / log_price_change
            interval_elasticities = (
                effect_lower / log_price_change,
                effect_upper / log_price_change,
            )
            elasticity_lower = float(min(interval_elasticities))
            elasticity_upper = float(max(interval_elasticities))
        else:
            elasticity = float("nan")
            elasticity_lower = float("nan")
            elasticity_upper = float("nan")

        if any(
            _is_invalid_inference_warning(message) for message in call_warnings
        ) and "DML emitted an invalid-inference warning" not in inference_block_reasons:
            inference_block_reasons.append(
                "DML emitted an invalid-inference warning for one or more candidates"
            )
        business_feasible = True
        candidate_feasible = business_feasible and not inference_block_reasons
        if decision_rule == "conservative_lower_bound" and not interval_available:
            candidate_feasible = False

        row_reasons: list[str] = []
        if inference_block_reasons:
            row_reasons.extend(inference_block_reasons)
        if decision_rule == "conservative_lower_bound" and not interval_available:
            row_reasons.append("DML lower-bound uncertainty is unavailable")
        decision_profit = (
            gross_profit_lower
            if decision_rule == "conservative_lower_bound"
            else gross_profit
        )
        if not interval_available and decision_rule == "conservative_lower_bound":
            decision_profit = float("nan")
        candidate_rows.append(
            {
                "candidate_price": price_value,
                "dml_log_demand_effect": effect,
                "dml_effect_lower": effect_lower,
                "dml_effect_upper": effect_upper,
                "dml_elasticity": elasticity,
                "dml_elasticity_lower": elasticity_lower,
                "dml_elasticity_upper": elasticity_upper,
                "expected_demand": demand,
                "lower_demand_sensitivity": demand_lower,
                "upper_demand_sensitivity": demand_upper,
                "expected_fulfilled_units": fulfilled,
                "lower_fulfilled_units": fulfilled_lower,
                "upper_fulfilled_units": fulfilled_upper,
                "expected_revenue": revenue,
                "expected_gross_profit": gross_profit,
                "lower_gross_profit_sensitivity": gross_profit_lower,
                "upper_gross_profit_sensitivity": gross_profit_upper,
                "gross_margin_rate": margin_rate,
                "historical_prices_within_5_percent": local_count,
                "support_tail_region": tail_region,
                "business_feasible": business_feasible,
                "feasible": candidate_feasible,
                "feasibility_status": (
                    "feasible" if candidate_feasible else "; ".join(row_reasons)
                ),
                "decision_profit": decision_profit,
                "is_recommended": False,
            }
        )

    candidates = pd.DataFrame(candidate_rows)
    if inference_block_reasons:
        candidates.loc[:, "feasible"] = False
        candidates.loc[:, "feasibility_status"] = candidates[
            "feasibility_status"
        ].map(
            lambda status: (
                status + "; " if status != "feasible" else ""
            )
            + "; ".join(dict.fromkeys(inference_block_reasons))
        )
    eligible = candidates.loc[candidates["feasible"]]
    if eligible.empty:
        recommended_row = None
        recommendation_reason = (
            "; ".join(dict.fromkeys(inference_block_reasons))
            if inference_block_reasons
            else "No candidate satisfies price support and business constraints."
        )
    else:
        best_profit = eligible["decision_profit"].max()
        tied = eligible.loc[
            np.isclose(
                eligible["decision_profit"].to_numpy(dtype=float),
                best_profit,
                rtol=1e-12,
                atol=1e-12,
            )
        ]
        recommended_row = tied.sort_values("candidate_price").iloc[0]
        candidates.loc[
            candidates["candidate_price"].eq(recommended_row["candidate_price"]),
            "is_recommended",
        ] = True
        recommendation_reason = (
            "Maximizes expected gross profit among feasible candidates."
            if decision_rule == "point_estimate"
            else "Maximizes lower-bound gross-profit sensitivity among feasible candidates."
        )

    current_fulfilled = (
        baseline_units if inventory is None else min(baseline_units, inventory)
    )
    current_revenue = current * current_fulfilled
    current_gross_profit = (current - cost) * current_fulfilled
    current_margin_rate = _gross_margin(current, cost)
    if recommended_row is None:
        recommended_price = None
        recommended_demand = None
        recommended_fulfilled = None
        recommended_revenue = None
        recommended_gross_profit = None
        recommended_margin = None
        profit_difference = None
        absolute_difference = None
        profit_difference_percent = None
    else:
        recommended_price = float(recommended_row["candidate_price"])
        recommended_demand = float(recommended_row["expected_demand"])
        recommended_fulfilled = float(recommended_row["expected_fulfilled_units"])
        recommended_revenue = float(recommended_row["expected_revenue"])
        recommended_gross_profit = float(recommended_row["expected_gross_profit"])
        recommended_margin = float(recommended_row["gross_margin_rate"])
        profit_difference = recommended_gross_profit - current_gross_profit
        absolute_difference = abs(profit_difference)
        profit_difference_percent = (
            profit_difference / current_gross_profit * 100
            if current_gross_profit > 0
            else None
        )

    support_diagnostics: dict[str, object] = {
        "observation_count": int(observed_prices.size),
        "unique_price_count": int(np.unique(observed_prices).size),
        "minimum_observed_price": observed_min,
        "maximum_observed_price": observed_max,
        "price_quantiles": {
            "p05": float(q05),
            "p25": float(q25),
            "p50": float(q50),
            "p75": float(q75),
            "p95": float(q95),
        },
        "current_price_in_observed_support": True,
        "sparse_history_flag": sparse_history,
        "local_support_rule": (
            "At least 3 observations within 5% of a candidate are required; "
            "prices outside the 5th-95th percentile are flagged as tail-region."
        ),
    }
    all_warnings = tuple(dict.fromkeys(training_warnings + tuple(runtime_warnings)))
    return CausalProfitOptimizationResult(
        candidates=candidates,
        current_price=current,
        current_demand=baseline_units,
        current_fulfilled_units=float(current_fulfilled),
        current_revenue=float(current_revenue),
        current_gross_profit=float(current_gross_profit),
        current_gross_margin_rate=float(current_margin_rate),
        recommended_price=recommended_price,
        recommended_demand=recommended_demand,
        recommended_fulfilled_units=recommended_fulfilled,
        recommended_revenue=recommended_revenue,
        recommended_gross_profit=recommended_gross_profit,
        recommended_gross_margin_rate=recommended_margin,
        gross_profit_difference=(
            None if profit_difference is None else float(profit_difference)
        ),
        absolute_gross_profit_difference=(
            None if absolute_difference is None else float(absolute_difference)
        ),
        gross_profit_difference_percent=(
            None
            if profit_difference_percent is None
            else float(profit_difference_percent)
        ),
        decision_rule=decision_rule,
        recommendation_reason=recommendation_reason,
        support_diagnostics=support_diagnostics,
        inference_valid=not inference_block_reasons,
        inference_warnings=all_warnings,
    )

import math
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    upc: str = Field(min_length=1)
    store_num: str = Field(min_length=1)
    current_price: float = Field(gt=0)
    observed_week: date
    base_price: float = Field(gt=0)
    lag_unit_sales: float = Field(ge=0)
    lag_shelf_price: float = Field(gt=0)
    feature: float = Field(ge=0, le=1)
    display: float = Field(ge=0, le=1)
    tpr_only: float = Field(ge=0, le=1)
    category: str = Field(min_length=1)
    segment: str = Field(min_length=1)

    @field_validator("upc", "store_num", "category", "segment")
    @classmethod
    def identifiers_are_trimmed(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Identifiers must not be empty.")
        return cleaned

    @field_validator(
        "current_price", "base_price", "lag_unit_sales", "lag_shelf_price",
        "feature", "display", "tpr_only",
    )
    @classmethod
    def numeric_features_are_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Numeric demand features must be finite.")
        return value

    @field_validator("feature", "display", "tpr_only")
    @classmethod
    def promotion_flags_are_binary(cls, value: float) -> float:
        if value not in (0.0, 1.0):
            raise ValueError("FEATURE, DISPLAY and TPR_ONLY must be 0 or 1.")
        return value


class EffectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    upc: str | None = Field(default=None, min_length=1)
    store_num: str | None = Field(default=None, min_length=1)
    partition: Literal["validation", "holdout"]
    contrast: Literal["1pct", "5pct"]
    current_price: float | None = Field(default=None, gt=0)
    category: str | None = None
    segment: str | None = None


class ConditionalEffectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    current_price: float = Field(gt=0)
    target_price: float = Field(gt=0)
    category: str = Field(min_length=1)
    segment: str = Field(min_length=1)

    @field_validator("category", "segment")
    @classmethod
    def modifier_values_are_trimmed(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Modifier values must not be empty.")
        return cleaned

    @field_validator("current_price", "target_price")
    @classmethod
    def prices_are_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Prices must be finite.")
        return value


class SupportCheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    upc: str = Field(min_length=1)
    store_num: str = Field(min_length=1)
    current_price: float = Field(gt=0)
    candidate_prices: list[float] = Field(min_length=1, max_length=50)

    @field_validator("upc", "store_num")
    @classmethod
    def identifiers_are_trimmed(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Identifiers must not be empty.")
        return cleaned

    @field_validator("candidate_prices")
    @classmethod
    def valid_candidate_prices(cls, values: list[float]) -> list[float]:
        if len(set(values)) != len(values):
            raise ValueError("Candidate prices must be unique.")
        if any(price <= 0 or not math.isfinite(price) for price in values):
            raise ValueError("Candidate prices must be finite and positive.")
        return values


class ScenarioRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    upc: str = Field(min_length=1)
    store_num: str = Field(min_length=1)
    current_price: float = Field(gt=0)
    unit_cost: float | None = Field(default=None, ge=0)
    candidate_prices: list[float] = Field(min_length=1, max_length=50)
    min_price: float | None = Field(default=None, gt=0)
    max_price: float | None = Field(default=None, gt=0)
    min_gross_margin_rate: float | None = Field(default=None, ge=0, le=1)
    inventory_units: float | None = Field(default=None, ge=0)
    currency: str = "USD"
    business_source: str | None = None
    effective_date: str | None = None

    @field_validator("upc", "store_num")
    @classmethod
    def identifiers_are_trimmed(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Identifiers must not be empty.")
        return cleaned

    @field_validator("candidate_prices")
    @classmethod
    def valid_scenario_candidates(cls, values: list[float]) -> list[float]:
        if len(set(values)) != len(values):
            raise ValueError("Candidate prices must be unique.")
        if any(price <= 0 or not math.isfinite(price) for price in values):
            raise ValueError("Candidate prices must be finite and positive.")
        return values

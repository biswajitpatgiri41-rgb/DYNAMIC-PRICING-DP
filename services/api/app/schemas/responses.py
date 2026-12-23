from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ForecastResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["available", "blocked", "demo"]
    run_id: str
    mode: Literal["demo", "real"]
    upc: str
    store_num: str
    predicted_units: float | None = None
    model_version: str | None = None
    provenance: dict = Field(default_factory=dict)
    missing_features: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ConditionalEffectResponse(BaseModel):
    status: Literal["available", "blocked"]
    run_id: str
    current_price: float
    target_price: float
    log_demand_effect: float | None = None
    effect_interval: list[float] | None = None
    log_price_change: float | None = None
    finite_shock_elasticity: float | None = None
    model_version: str | None = None
    warnings: list[str] = Field(default_factory=list)


class EffectResponse(BaseModel):
    status: Literal["available", "blocked", "demo"]
    run_id: str
    partition: str
    contrast: str
    ate_effect: float | None = None
    ate_elasticity: float | None = None
    ate_effect_interval: list[float] | None = None
    ate_elasticity_interval: list[float] | None = None
    inference_available: Literal["AVAILABLE", "NOT_AVAILABLE"] | None = None
    evaluation_observations: int | None = None
    warnings: list[str] = Field(default_factory=list)


class SupportCheckResponse(BaseModel):
    status: Literal["available", "blocked", "demo"]
    run_id: str
    upc_supported: bool | None = None
    store_supported: bool | None = None
    joint_supported: bool | None = None
    candidate_support: list[dict] = Field(default_factory=list)
    historical_observation_count: int | None = None
    unique_price_count: int | None = None
    observed_min_price: float | None = None
    observed_max_price: float | None = None
    missing_artifact: str | None = None
    warnings: list[str] = Field(default_factory=list)


class ScenarioResponse(BaseModel):
    status: Literal["available", "blocked", "demo"]
    run_id: str
    profit_recommendation_ready: bool = False
    recommended_price: None = None
    candidates: list[dict] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

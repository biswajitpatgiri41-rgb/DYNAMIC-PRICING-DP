from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded"]
    mode: Literal["demo", "real"]
    profit_recommendation_ready: bool = False
    message: str


class ModelStatus(BaseModel):
    name: str
    role: str
    status: Literal["available", "missing", "unverified"]
    path: str | None = None
    sha256: str | None = None
    size_bytes: int | None = None
    paired_artifact: str | None = None
    pair_verification: str = "blocked"
    compatibility: str = "unverified"
    expected_sha256: str | None = None
    manifest_integrity: str = "not_checked"
    warnings: list[str] = Field(default_factory=list)
    present: str = "ABSENT"
    readable: str = "UNVERIFIED"
    hash_verified: str = "UNVERIFIED"
    pair_verified: str = "UNVERIFIED"
    compatible: str = "UNVERIFIED"
    inference_ready: str = "BLOCKED"


class ModelRegistryResponse(BaseModel):
    mode: Literal["demo", "real"]
    profit_recommendation_ready: bool = False
    models: list[ModelStatus]
    warnings: list[str] = Field(default_factory=list)


class ResearchSummaryResponse(BaseModel):
    verified: bool
    profit_recommendation_ready: bool = False
    causal_validity: Literal["NOT_ESTABLISHED"] = "NOT_ESTABLISHED"
    business_readiness: Literal["NOT_READY"] = "NOT_READY"
    optimizer_software: Literal["PASS"] = "PASS"
    population: dict[str, int]
    aggregate_results: list[dict]
    provenance: dict
    limitations: list[str]

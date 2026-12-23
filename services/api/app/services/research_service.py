from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import uuid
import json

from app.core.config import Settings
from app.services.artifact_registry import ArtifactRegistry
from app.database import PostgresRunStore
from app.storage import LocalReadOnlyArtifactStorage
from app.services.demand_inference import DemandInferenceService
from app.services.dml_inference import DMLInferenceService


class JsonLinesRunStore:
    def __init__(self, audit_dir: Path) -> None:
        self.audit_dir = audit_dir
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        self.audit_file = self.audit_dir / "analytical_runs.jsonl"

    def create(self, payload: dict[str, Any]) -> str:
        run_id = str(uuid.uuid4())
        record = {
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            **payload,
        }
        with self.audit_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return run_id

    def get(self, run_id: str) -> dict[str, Any] | None:
        if not run_id or "/" in run_id or "\\" in run_id:
            return None
        if not self.audit_file.is_file():
            return None
        try:
            with self.audit_file.open("r", encoding="utf-8") as handle:
                for line in handle:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if record.get("run_id") == run_id:
                        return record
        except OSError:
            return None
        return None

    def persistence_health(self) -> dict[str, str]:
        try:
            self.audit_dir.mkdir(parents=True, exist_ok=True)
            probe = self.audit_dir / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return {"database": "not_applicable", "migration": "not_applicable", "audit": "jsonl"}
        except OSError as exc:
            return {"database": "not_applicable", "migration": "not_applicable", "audit": "unavailable", "error": type(exc).__name__}


class Phase7Service:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        if settings.environment == "production":
            if not settings.database_url:
                raise RuntimeError("Production mode requires DP_DATABASE_URL.")
            if settings.operating_mode not in {"research_only", "degraded"}:
                raise RuntimeError("Production operating mode must be 'research_only' or 'degraded'.")
            if settings.demo_mode:
                raise RuntimeError("Production mode cannot run with DP_DEMO_MODE=true.")
            if settings.artifact_root is None or not settings.artifact_root.is_dir():
                raise RuntimeError("Production mode requires a mounted DP_ARTIFACT_ROOT directory.")
            required_oidc = (
                settings.oidc_issuer,
                settings.oidc_audience,
                settings.oidc_jwks_url,
                settings.oidc_client_id,
                settings.oidc_authorize_url,
                settings.oidc_token_url,
                settings.oidc_redirect_uri,
            )
            if not all(required_oidc):
                raise RuntimeError("Production mode requires complete OIDC issuer, API audience, JWKS, client, authorization, token and redirect configuration.")
            https_urls = (
                settings.oidc_issuer,
                settings.oidc_jwks_url,
                settings.oidc_authorize_url,
                settings.oidc_token_url,
                settings.oidc_redirect_uri,
            )
            if any(not value.startswith("https://") for value in https_urls if value):
                raise RuntimeError("Production OIDC issuer, JWKS, authorization, token and redirect URLs must use HTTPS.")
            safe_algorithms = {"RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384"}
            if not settings.oidc_allowed_algorithms or not set(settings.oidc_allowed_algorithms).issubset(safe_algorithms):
                raise RuntimeError("DP_OIDC_ALLOWED_ALGORITHMS must contain only supported asymmetric signing algorithms.")
        registry_root = settings.artifact_root
        self.storage = LocalReadOnlyArtifactStorage(registry_root)
        self.registry = ArtifactRegistry(
            registry_root,
            demo_mode=settings.demo_mode or registry_root is None,
            trusted_sha256=settings.trusted_model_sha256,
        )
        self.dml_inference = DMLInferenceService(
            registry_root,
            settings.trusted_model_sha256,
            require_trusted_hash=settings.environment == "production",
            enabled=(not settings.demo_mode and registry_root is not None),
        )
        self.demand_inference = DemandInferenceService(
            registry_root,
            settings.trusted_model_sha256,
            require_trusted_hash=settings.environment == "production",
            enabled=(not settings.demo_mode and registry_root is not None),
        )
        if settings.database_url:
            self.runs = PostgresRunStore(settings.database_url)
            if settings.environment == "production":
                self.runs.verify_migrations()
        else:
            if settings.environment == "production":
                raise RuntimeError("Production mode requires DP_DATABASE_URL.")
            self.runs = JsonLinesRunStore(settings.audit_dir)

    def health(self) -> dict[str, Any]:
        mode = self.registry.mode
        degraded = mode == "real" and (
            not self.demand_inference.ready or not self.dml_inference.ready
        )
        return {
            "status": "degraded" if degraded else "healthy",
            "mode": mode,
            "profit_recommendation_ready": False,
            "message": "DEMO MODE: no real model inference is enabled."
            if mode == "demo"
            else (
                "Demand inference is available after local artifact compatibility checks."
                if self.demand_inference.ready and self.dml_inference.ready
                else f"Demand: {self.demand_inference.reason}; DML: {self.dml_inference.reason}"
            ),
        }

    def models(self) -> dict[str, Any]:
        records, warnings = self.registry.inspect()
        served_artifacts: dict[str, tuple[Any, bool]] = {
            "lightgbm_demand.joblib": (self.demand_inference, False),
            "linear_dml.joblib": (self.dml_inference, True),
            "dml_effect_modifier_encoder.joblib": (self.dml_inference, True),
        }
        for record in records:
            served = served_artifacts.get(record["name"])
            if served is None:
                continue
            service, paired = served
            if not service.ready:
                continue
            # Runtime compatibility is established by the dedicated loader;
            # independent provenance remains a separate readiness dimension.
            trusted = bool(service.trusted_hash_verified)
            record.update({
                "status": "available" if trusted else "unverified",
                "readable": "READABLE",
                "compatibility": "compatible",
                "compatible": "COMPATIBLE",
                "inference_ready": "READY",
                "pair_verification": "verified" if paired else "not_required",
                "pair_verified": "PAIR_VERIFIED" if paired else "NOT_REQUIRED",
                "warnings": [] if trusted else [
                    "Runtime deserialization and interface checks passed, but independent trusted artifact provenance is not established."
                ],
            })
        if self.registry.mode == "real" and any(record["status"] != "available" for record in records):
            warnings.append("Some artifacts remain untrusted or are not loaded for serving; inspect each artifact's runtime and provenance fields separately.")
        return {
            "mode": self.registry.mode,
            "profit_recommendation_ready": False,
            "models": records,
            "warnings": warnings,
        }

    def research_summary(self) -> dict[str, Any]:
        lineage = self.registry.research_lineage()
        aggregate = []
        if lineage is not None:
            inferred = lineage.get("aggregate_ate_inference")
            if isinstance(inferred, dict):
                for partition in ("validation", "holdout"):
                    for contrast in ("1pct", "5pct"):
                        result = inferred.get(partition, {}).get(contrast)
                        if isinstance(result, dict):
                            aggregate.append({
                                "partition": partition,
                                "contrast": contrast,
                                **result,
                                "provenance_status": "NOT_INDEPENDENTLY_VERIFIED",
                            })

        if not aggregate:
            # Genuine published Phase 6.6 results; never presented as live model output.
            aggregate = [
                {"partition": "validation", "contrast": "1pct", "ate_effect": -0.015598599996195148, "ate_elasticity": -1.5676463653697217, "ate_effect_interval": [-0.017209397304380373, -0.013987802688009922], "ate_elasticity_interval": [-1.7295301591806946, -1.4057625715587487], "inference_available": "AVAILABLE", "evaluation_observations": 80507, "status": "AVAILABLE", "error": None, "source": "reported_phase6_6_external_record_integrity_not_verified", "live_model_output": False, "provenance_status": "NOT_INDEPENDENTLY_VERIFIED"},
                {"partition": "validation", "contrast": "5pct", "ate_effect": -0.076485723526002, "ate_elasticity": -1.5676463653697192, "ate_effect_interval": [-0.0843840604024194, -0.0685873866495846], "ate_elasticity_interval": [-1.729530159180888, -1.4057625715585507], "inference_available": "AVAILABLE", "evaluation_observations": 80507, "status": "AVAILABLE", "error": None, "source": "reported_phase6_6_external_record_integrity_not_verified", "live_model_output": False, "provenance_status": "NOT_INDEPENDENTLY_VERIFIED"},
                {"partition": "holdout", "contrast": "1pct", "ate_effect": -0.015496135244345113, "ate_elasticity": -1.5573487427718349, "ate_effect_interval": [-0.017181354229770757, -0.013810916258919469], "ate_elasticity_interval": [-1.726711853435546, -1.3879856321081239], "inference_available": "AVAILABLE", "evaluation_observations": 79556, "status": "AVAILABLE", "error": None, "source": "reported_phase6_6_external_record_integrity_not_verified", "live_model_output": False, "provenance_status": "NOT_INDEPENDENTLY_VERIFIED"},
                {"partition": "holdout", "contrast": "5pct", "ate_effect": -0.07598330082889627, "ate_elasticity": -1.557348742771833, "ate_effect_interval": [-0.08424655480243375, -0.0677200468553588], "ate_elasticity_interval": [-1.7267118534357353, -1.387985632107931], "inference_available": "AVAILABLE", "evaluation_observations": 79556, "status": "AVAILABLE", "error": None, "source": "reported_phase6_6_external_record_integrity_not_verified", "live_model_output": False, "provenance_status": "NOT_INDEPENDENTLY_VERIFIED"},
            ]

        return {
            "verified": False,
            "profit_recommendation_ready": False,
            "causal_validity": "NOT_ESTABLISHED",
            "business_readiness": "NOT_READY",
            "optimizer_software": "PASS",
            "population": {
                "training_rows": 364863,
                "validation_rows": 80507,
                "holdout_rows": 79556,
                "dml_rows": 524926,
            },
            "aggregate_results": aggregate,
            "provenance": {
                "source": "reported_phase6_6_record_not_independently_verified" if lineage is None else "audited_v2_lineage_integrity_not_independently_verified",
                "mode": self.registry.mode,
                "external_csv_sha256": "c910c087eacc2fe6d80940505f8535a0260f6e9c64616cf3a97e662905f19000",
                "external_csv_hash_status": "MATCH_REPORTED_NOT_RECHECKED",
                "external_json_sha256": None,
                "external_json_hash_status": "NOT_VERIFIED",
            },
            "limitations": [
                "Observational DML does not prove causal validity.",
                "Holdout is exploratory, not a second untouched confirmatory test.",
                "Effect intervals are conditional and do not include forecast or business uncertainty.",
                "Real unit cost and inventory are not available in the research artifacts.",
            ],
        }

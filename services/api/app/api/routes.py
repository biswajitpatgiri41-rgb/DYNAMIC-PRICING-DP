from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import JSONResponse

from app.schemas.common import HealthResponse, ModelRegistryResponse, ResearchSummaryResponse
from app.schemas.requests import (
    EffectRequest,
    ForecastRequest,
    ConditionalEffectRequest,
    ScenarioRequest,
    SupportCheckRequest,
)
from app.schemas.responses import (
    EffectResponse,
    ConditionalEffectResponse,
    ForecastResponse,
    ScenarioResponse,
    SupportCheckResponse,
)
from app.services.research_service import Phase7Service
from app.auth import Identity, require_roles
from app.services.demand_inference import DemandInferenceError
from app.services.dml_inference import DMLInferenceError


def create_router(service: Phase7Service) -> APIRouter:
    router = APIRouter(prefix="/api/v1")

    @router.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(**service.health())

    @router.get("/ready")
    def readiness():
        models, _ = service.registry.inspect()
        persistence = service.runs.persistence_health()
        artifact_storage = service.storage.health()
        artifacts_verified = (
            service.demand_inference.ready
            and service.demand_inference.trusted_hash_verified
            and service.dml_inference.ready
            and service.dml_inference.trusted_hash_verified
        )

        details = {
            "database": persistence["database"],
            "migration": persistence["migration"],
            "audit_persistence": persistence["audit"],
            "artifacts": "available" if any(model["present"] == "PRESENT" for model in models) else "missing",
            "artifact_storage": artifact_storage,
            "artifact_integrity": "verified" if artifacts_verified else "not_verified",
            "model_inference": "available" if (service.demand_inference.ready and service.dml_inference.ready) else "blocked",
            "demand_model_reason": service.demand_inference.reason,
            "dml_model_reason": service.dml_inference.reason,
            "profit_recommendation_ready": False,
        }
        if service.settings.environment == "production":
            ready = (
                persistence["database"] == "connected"
                and persistence["migration"] == "current"
                and persistence["audit"] == "postgresql"
                and artifact_storage["status"] == "AVAILABLE"
                and service.registry.mode == "real"
                and artifacts_verified
            )
            details["status"] = "ready" if ready else "not_ready"
            return JSONResponse(status_code=200 if ready else 503, content=details)
        details["status"] = "degraded_demo" if service.registry.mode == "demo" else "ready"
        return details

    @router.get("/auth/config")
    def auth_config() -> dict:
        settings = service.settings
        return {
            "authentication_required": settings.environment == "production",
            "provider": "oidc" if settings.oidc_issuer else None,
            "issuer_configured": bool(settings.oidc_issuer),
            "roles": ["administrator", "analyst", "read_only_viewer"],
            "client_id": settings.oidc_client_id,
            "authorize_url": settings.oidc_authorize_url,
            "token_url": settings.oidc_token_url,
            "logout_url": settings.oidc_logout_url,
            "redirect_uri": settings.oidc_redirect_uri,
        }

    @router.get("/auth/me")
    def auth_me(identity: Identity | None = Depends(require_roles("read_only_viewer", "analyst", "administrator"))) -> dict:
        if identity is None:
            return {"authenticated": False, "role": None}
        return {"authenticated": True, "subject": identity.subject, "role": identity.role}

    @router.get("/models", response_model=ModelRegistryResponse)
    def models(_identity: Identity | None = Depends(require_roles("read_only_viewer", "analyst", "administrator"))) -> ModelRegistryResponse:
        return ModelRegistryResponse(**service.models())

    @router.get("/research/summary", response_model=ResearchSummaryResponse)
    def research_summary(_identity: Identity | None = Depends(require_roles("read_only_viewer", "analyst", "administrator"))) -> ResearchSummaryResponse:
        return ResearchSummaryResponse(**service.research_summary())

    @router.post("/forecast", response_model=ForecastResponse)
    def forecast(request: ForecastRequest, _identity: Identity | None = Depends(require_roles("analyst", "administrator"))) -> ForecastResponse:
        if not service.demand_inference.ready:
            is_demo = service.registry.mode == "demo"
            warnings = [
                "DEMO MODE: no real demand value has been produced."
                if is_demo else "Live demand inference is blocked by model validation or trust requirements.",
                service.demand_inference.reason,
            ]
            run_id = service.runs.create({
                "endpoint": "forecast",
                "request": request.model_dump(mode="json"),
                "mode": service.registry.mode,
                "result_status": "blocked",
                "warnings": warnings,
                "blocked_reasons": [service.demand_inference.reason],
                "output_summary": {"predicted_units": None},
            })
            return ForecastResponse(
                status="demo" if is_demo else "blocked",
                run_id=run_id,
                mode=service.registry.mode,
                upc=request.upc,
                store_num=request.store_num,
                predicted_units=None,
                model_version=None,
                provenance={"source": "no_live_model", "artifact": "lightgbm_demand.joblib"},
                missing_features=[],
                warnings=warnings,
            )
        try:
            predicted_units = service.demand_inference.predict(request)
        except DemandInferenceError as exc:
            warnings = [str(exc)]
            run_id = service.runs.create({
                "endpoint": "forecast",
                "request": request.model_dump(mode="json"),
                "mode": "real",
                "result_status": "blocked",
                "warnings": warnings,
                "blocked_reasons": warnings,
                "output_summary": {"predicted_units": None},
            })
            return ForecastResponse(
                status="blocked", run_id=run_id, mode="real", upc=request.upc,
                store_num=request.store_num, warnings=warnings,
            )
        warnings = [
            "Prediction is conditional on user-supplied same-week price, promotion and lag features.",
            "The target is log1p(unit_sales), inverted with expm1 and zero clipping; no smearing correction is applied.",
            "This historical predictive model does not estimate causal price effects or profit impact.",
        ]
        run_id = service.runs.create({
            "endpoint": "forecast",
            "request": request.model_dump(mode="json"),
            "mode": "real",
            "model_version": service.demand_inference.sha256[:16] if service.demand_inference.sha256 else None,
            "artifact_hashes": service.demand_inference.artifact_hashes,
            "result_status": "available",
            "warnings": warnings,
            "blocked_reasons": [],
            "output_summary": {"predicted_units": predicted_units},
        })
        return ForecastResponse(
            status="available",
            run_id=run_id,
            mode="real",
            upc=request.upc,
            store_num=request.store_num,
            predicted_units=predicted_units,
            model_version=service.demand_inference.sha256[:16] if service.demand_inference.sha256 else None,
            provenance={
                "artifact": "lightgbm_demand.joblib",
                "artifact_sha256": service.demand_inference.sha256,
                "artifact_hashes": service.demand_inference.artifact_hashes,
                "feature_count": 14,
                "target": "log1p(unit_sales)",
                "inverse_transform": "expm1 with zero clipping",
                "trusted_hash_verified": service.demand_inference.trusted_hash_verified,
            },
            warnings=warnings,
        )

    @router.post("/research/effect", response_model=EffectResponse)
    def effect(request: EffectRequest, _identity: Identity | None = Depends(require_roles("read_only_viewer", "analyst", "administrator"))) -> EffectResponse:
        summary = service.research_summary()
        match = next(
            (
                row
                for row in summary["aggregate_results"]
                if row["partition"] == request.partition
                and row["contrast"] == request.contrast
            ),
            None,
        )
        if service.registry.mode == "demo":
            warnings = [
                "DEMO MODE: reported Phase 6.6 research record; no live model inference.",
                "The external manifest provenance is not independently verified in this deployment.",
                "Observational DML does not establish causal validity.",
            ]
            run_id = service.runs.create({
                "endpoint": "research_effect",
                "request": request.model_dump(mode="json"),
                "mode": "demo",
                "result_status": "sourced_record",
                "warnings": warnings,
                "blocked_reasons": ["no live DML inference"],
                "output_summary": {"ate_elasticity": match["ate_elasticity"] if match else None},
            })
            return EffectResponse(
                status="demo",
                run_id=run_id,
                partition=request.partition,
                contrast=request.contrast,
                ate_effect=match["ate_effect"] if match else None,
                ate_elasticity=match["ate_elasticity"] if match else None,
                ate_effect_interval=match["ate_effect_interval"] if match else None,
                ate_elasticity_interval=match["ate_elasticity_interval"] if match else None,
                inference_available=match["inference_available"] if match else "NOT_AVAILABLE",
                evaluation_observations=match["evaluation_observations"] if match else None,
                warnings=warnings,
            )
        if match is None:
            raise HTTPException(status_code=503, detail="Reported aggregate ATE record is unavailable.")
        run_id = service.runs.create({
            "endpoint": "research_effect",
            "request": request.model_dump(mode="json"),
            "mode": "real",
            "result_status": "available",
            "warnings": ["Observational DML does not establish causal validity."],
            "blocked_reasons": [],
            "output_summary": {"ate_elasticity": match["ate_elasticity"]},
        })
        return EffectResponse(
            status="available",
            run_id=run_id,
            partition=request.partition,
            contrast=request.contrast,
            ate_effect=match["ate_effect"],
            ate_elasticity=match["ate_elasticity"],
            ate_effect_interval=match["ate_effect_interval"],
            ate_elasticity_interval=match["ate_elasticity_interval"],
            inference_available=match["inference_available"],
            evaluation_observations=match["evaluation_observations"],
            warnings=[
                "Observational DML does not establish causal validity.",
                "The source record's external manifest provenance is not independently verified in this deployment.",
            ],
        )

    @router.post("/research/effect/conditional", response_model=ConditionalEffectResponse)
    def conditional_effect(
        request: ConditionalEffectRequest,
        _identity: Identity | None = Depends(require_roles("read_only_viewer", "analyst", "administrator")),
    ) -> ConditionalEffectResponse:
        request_payload = request.model_dump(mode="json")
        if not service.dml_inference.ready:
            warnings = [
                "Live conditional DML inference is blocked; no effect estimate was produced.",
                service.dml_inference.reason,
                "Causal validity is NOT_ESTABLISHED.",
            ]
            run_id = service.runs.create({
                "endpoint": "conditional_dml_effect",
                "request": request_payload,
                "mode": service.registry.mode,
                "result_status": "blocked",
                "warnings": warnings,
                "blocked_reasons": [service.dml_inference.reason],
                "output_summary": {"log_demand_effect": None},
            })
            return ConditionalEffectResponse(
                status="blocked",
                run_id=run_id,
                current_price=request.current_price,
                target_price=request.target_price,
                warnings=warnings,
            )

        try:
            estimate = service.dml_inference.estimate(
                category=request.category,
                segment=request.segment,
                current_price=request.current_price,
                target_price=request.target_price,
            )
        except DMLInferenceError as exc:
            warnings = [
                str(exc),
                "Causal validity is NOT_ESTABLISHED; this output is not a price recommendation.",
            ]
            run_id = service.runs.create({
                "endpoint": "conditional_dml_effect",
                "request": request_payload,
                "mode": service.registry.mode,
                "result_status": "blocked",
                "warnings": warnings,
                "blocked_reasons": warnings,
                "output_summary": {"log_demand_effect": None},
            })
            return ConditionalEffectResponse(
                status="blocked",
                run_id=run_id,
                current_price=request.current_price,
                target_price=request.target_price,
                warnings=warnings,
            )

        warnings = [
            "This is an observational conditional DML estimate; causal validity is NOT_ESTABLISHED.",
            "Local product/store price support is not assessed by this endpoint.",
            "The finite-shock elasticity is a contrast ratio, not a validated causal or policy effect.",
            "No profit calculation or price recommendation is produced.",
        ]
        run_id = service.runs.create({
            "endpoint": "conditional_dml_effect",
            "request": request_payload,
            "mode": service.registry.mode,
            "model_version": service.dml_inference.sha256[:16] if service.dml_inference.sha256 else None,
            "artifact_hashes": service.dml_inference.artifact_hashes,
            "result_status": "available",
            "warnings": warnings,
            "blocked_reasons": [],
            "output_summary": estimate,
        })
        return ConditionalEffectResponse(
            status="available",
            run_id=run_id,
            current_price=request.current_price,
            target_price=request.target_price,
            log_demand_effect=estimate["log_demand_effect"],
            effect_interval=[estimate["effect_interval_lower"], estimate["effect_interval_upper"]],
            log_price_change=estimate["log_price_change"],
            finite_shock_elasticity=estimate["finite_shock_elasticity"],
            model_version=service.dml_inference.sha256[:16] if service.dml_inference.sha256 else None,
            warnings=warnings,
        )

    @router.post("/support/check", response_model=SupportCheckResponse)
    def support_check(request: SupportCheckRequest, _identity: Identity | None = Depends(require_roles("analyst", "administrator"))) -> SupportCheckResponse:
        is_demo = service.registry.mode == "demo"
        candidates = [
            {
                "candidate_price": price,
                "supported": None,
                "reason": "Live training-only support data is unavailable in DEMO MODE." if is_demo else "Support evaluator is not implemented; support is not asserted.",
            }
            for price in request.candidate_prices
        ]
        warnings = [
            "DEMO MODE: support is not verified for these candidates." if is_demo else "Live support-evaluator execution is not implemented or independently verified; no candidate support is asserted.",
            "Minimum history is 12 observations with at least 2 unique prices.",
        ]
        run_id = service.runs.create({
            "endpoint": "support_check",
            "request": request.model_dump(mode="json"),
            "mode": service.registry.mode,
            "result_status": "blocked",
            "warnings": warnings,
            "blocked_reasons": ["training_support_panel unavailable or evaluator not implemented"],
            "output_summary": {"candidate_support": candidates},
        })
        return SupportCheckResponse(
            status="demo" if is_demo else "blocked",
            run_id=run_id,
            upc_supported=None,
            store_supported=None,
            joint_supported=None,
            candidate_support=candidates,
            missing_artifact="training_support_panel",
            warnings=warnings,
        )

    @router.post("/scenarios", response_model=ScenarioResponse)
    def scenario(request: ScenarioRequest, _identity: Identity | None = Depends(require_roles("analyst", "administrator"))) -> ScenarioResponse:
        warnings = [
            "This is an analytical scenario only.",
            "profit_recommendation_ready=false; no winning price is returned.",
        ]
        if request.unit_cost is None:
            warnings.append("Unit cost is missing or invalid; gross-profit analysis is blocked.")
            run_id = service.runs.create({"endpoint":"scenario","request":request.model_dump(mode="json"),"mode":service.registry.mode,"result_status":"blocked","warnings":warnings,"blocked_reasons":["unit_cost missing"],"output_summary":{"candidates":[]}})
            return ScenarioResponse(
                status="blocked",
                run_id=run_id,
                profit_recommendation_ready=False,
                recommended_price=None,
                candidates=[],
                warnings=warnings,
            )
        if not request.business_source or not request.effective_date:
            warnings.append("Business-input provenance and effective date are required.")
            candidate_rows = []
            for price in request.candidate_prices:
                gross_margin = (price - request.unit_cost) / price
                candidate_rows.append({
                    "candidate_price": price,
                    "gross_margin_rate": gross_margin,
                    "status": "INPUT_BLOCKED",
                    "reasons": ["Missing business-input source or effective date."],
                    "support_status": "NOT_ASSESSED",
                    "model_inference_status": "NOT_AVAILABLE",
                    "inventory_status": "NOT_ASSESSED",
                })
            run_id = service.runs.create({"endpoint":"scenario","request":request.model_dump(mode="json"),"mode":service.registry.mode,"result_status":"blocked","warnings":warnings,"blocked_reasons":["missing business provenance"],"output_summary":{"candidates":candidate_rows}})
            return ScenarioResponse(
                status="blocked",
                run_id=run_id,
                profit_recommendation_ready=False,
                recommended_price=None,
                candidates=candidate_rows,
                warnings=warnings,
            )
        if request.min_price is not None and request.max_price is not None and request.min_price > request.max_price:
            warnings.append("Approved minimum price exceeds approved maximum price.")
            run_id = service.runs.create({"endpoint":"scenario","request":request.model_dump(mode="json"),"mode":service.registry.mode,"result_status":"blocked","warnings":warnings,"blocked_reasons":["min_price exceeds max_price"],"output_summary":{"candidates":[]}})
            return ScenarioResponse(
                status="blocked",
                run_id=run_id,
                profit_recommendation_ready=False,
                recommended_price=None,
                candidates=[],
                warnings=warnings,
            )
        candidates = []
        for price in request.candidate_prices:
            gross_margin = (price - request.unit_cost) / price
            reasons = []
            if request.min_price is not None and price < request.min_price:
                reasons.append("below approved minimum price")
            if request.max_price is not None and price > request.max_price:
                reasons.append("above approved maximum price")
            if request.min_gross_margin_rate is not None and gross_margin < request.min_gross_margin_rate:
                reasons.append("below minimum gross-margin rate")
            status = "CONSTRAINTS_PASS" if not reasons else "INPUT_BLOCKED"
            candidates.append({
                "candidate_price": price,
                "gross_margin_rate": gross_margin,
                "status": status,
                "reasons": reasons,
                "support_status": "NOT_ASSESSED",
                "model_inference_status": "MODEL_UNAVAILABLE",
                "inventory_status": "ASSIGNED" if request.inventory_units is not None else "NOT_PROVIDED",
            })
        warnings.append("Research-only: candidate constraints were assessed without demand inference; no price recommendation is produced.")
        run_id = service.runs.create({"endpoint":"scenario","request":request.model_dump(mode="json"),"mode":service.registry.mode,"result_status":"constraints_assessed","warnings":warnings,"blocked_reasons":[],"output_summary":{"candidates":candidates,"recommended_price":None}})
        return ScenarioResponse(
            status="available",
            run_id=run_id,
            profit_recommendation_ready=False,
            recommended_price=None,
            candidates=candidates,
            warnings=warnings,
        )

    @router.get("/runs/{run_id}")
    def get_run(run_id: str, _identity: Identity | None = Depends(require_roles("read_only_viewer", "analyst", "administrator"))) -> dict:
        record = service.runs.get(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Analytical run not found.")
        return record

    return router

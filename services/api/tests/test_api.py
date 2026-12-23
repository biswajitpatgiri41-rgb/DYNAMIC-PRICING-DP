import sys
import unittest
import tempfile
import json
import hashlib
from pathlib import Path
from types import SimpleNamespace

API_ROOT = Path(__file__).resolve().parents[1]
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.main import app
from app.core.config import Settings
from app.services.research_service import JsonLinesRunStore, Phase7Service
from app.services.artifact_registry import ArtifactRegistry
from app.api.routes import create_router
from app.database import Base, PostgresRunStore
from app.schemas.common import ModelStatus
from app.storage import LocalReadOnlyArtifactStorage


class ApiTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_health_is_demo_and_recommendation_disabled(self):
        response = self.client.get("/api/v1/health")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["mode"], "demo")
        self.assertEqual(payload["status"], "healthy")
        self.assertFalse(payload["profit_recommendation_ready"])

    def test_models_are_missing_without_artifact_root(self):
        response = self.client.get("/api/v1/models")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["mode"], "demo")
        self.assertFalse(payload["profit_recommendation_ready"])
        self.assertTrue(payload["models"])
        self.assertTrue(all(record["status"] == "missing" for record in payload["models"]))

    def test_model_registry_separates_runtime_compatibility_from_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = {
                "lightgbm_demand.joblib": root / "artifacts/demand_model/lightgbm_demand.joblib",
                "linear_dml.joblib": root / "artifacts/causal_model/linear_dml.joblib",
                "dml_effect_modifier_encoder.joblib": root / "artifacts/causal_model/dml_effect_modifier_encoder.joblib",
            }
            for path in artifacts.values():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"runtime-loader-verified-fixture")
            service = Phase7Service.__new__(Phase7Service)
            service.registry = ArtifactRegistry(root, demo_mode=False)
            service.demand_inference = SimpleNamespace(ready=True, trusted_hash_verified=False)
            service.dml_inference = SimpleNamespace(ready=True, trusted_hash_verified=False)
            payload = service.models()
            demand = next(row for row in payload["models"] if row["name"] == "lightgbm_demand.joblib")
            dml = next(row for row in payload["models"] if row["name"] == "linear_dml.joblib")
            encoder = next(row for row in payload["models"] if row["name"] == "dml_effect_modifier_encoder.joblib")
            self.assertEqual(demand["status"], "unverified")
            self.assertEqual(demand["compatible"], "COMPATIBLE")
            self.assertEqual(demand["inference_ready"], "READY")
            self.assertEqual(dml["pair_verified"], "PAIR_VERIFIED")
            self.assertEqual(encoder["inference_ready"], "READY")
            self.assertEqual(demand["hash_verified"], "UNVERIFIED")

    def test_research_summary_uses_sourced_phase66_values(self):
        response = self.client.get("/api/v1/research/summary")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertFalse(payload["verified"])
        self.assertFalse(payload["profit_recommendation_ready"])
        self.assertEqual(payload["causal_validity"], "NOT_ESTABLISHED")
        self.assertEqual(len(payload["aggregate_results"]), 4)
        self.assertTrue(all(row["live_model_output"] is False for row in payload["aggregate_results"]))
        self.assertEqual(payload["provenance"]["external_json_hash_status"], "NOT_VERIFIED")
        self.assertTrue(all(
            row["provenance_status"] == "NOT_INDEPENDENTLY_VERIFIED"
            for row in payload["aggregate_results"]
        ))

    def test_lineage_presence_alone_does_not_establish_research_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            lineage_path = Path(directory) / "reports" / "causal_validation" / "audited_v2" / "causal_training_lineage.json"
            lineage_path.parent.mkdir(parents=True)
            lineage_path.write_text(json.dumps({
                "aggregate_ate_inference": {
                    "validation": {
                        "1pct": {
                            "ate_effect": -0.01,
                            "ate_elasticity": -1.0,
                            "inference_available": "AVAILABLE",
                            "evaluation_observations": 10,
                        }
                    }
                }
            }), encoding="utf-8")
            service = Phase7Service(Settings(artifact_root=Path(directory), demo_mode=False))
            summary = service.research_summary()
            self.assertFalse(summary["verified"])
            self.assertEqual(summary["provenance"]["source"], "audited_v2_lineage_integrity_not_independently_verified")

    def test_untrusted_present_artifact_is_schema_compatible_and_not_available(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "artifacts" / "demand_model" / "lightgbm_demand.joblib"
            artifact.parent.mkdir(parents=True)
            artifact.write_bytes(b"placeholder-not-a-model")
            records, _ = ArtifactRegistry(Path(directory), demo_mode=False).inspect()
            demand_record = next(record for record in records if record["name"] == "lightgbm_demand.joblib")
            self.assertEqual(demand_record["status"], "unverified")
            self.assertEqual(demand_record["inference_ready"], "BLOCKED")
            self.assertEqual(demand_record["readable"], "UNVERIFIED")
            self.assertEqual(demand_record["compatibility"], "unverified")
            ModelStatus(**demand_record)

    def test_trusted_hash_does_not_claim_deserialization_or_inference_readiness(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "artifacts" / "demand_model" / "lightgbm_demand.joblib"
            artifact.parent.mkdir(parents=True)
            artifact.write_bytes(b"trusted-reference-bytes")
            trusted_hash = hashlib.sha256(artifact.read_bytes()).hexdigest()
            records, _ = ArtifactRegistry(
                Path(directory),
                demo_mode=False,
                trusted_sha256={"lightgbm_demand.joblib": trusted_hash},
            ).inspect()
            demand_record = next(record for record in records if record["name"] == "lightgbm_demand.joblib")
            self.assertEqual(demand_record["hash_verified"], "HASH_VERIFIED")
            self.assertEqual(demand_record["status"], "unverified")
            self.assertEqual(demand_record["readable"], "UNVERIFIED")
            self.assertEqual(demand_record["compatible"], "UNVERIFIED")
            self.assertEqual(demand_record["inference_ready"], "BLOCKED")

    def test_production_startup_fails_closed_without_oidc_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                environment="production",
                database_url="postgresql+psycopg://not-used:not-used@127.0.0.1:1/not-used",
                artifact_root=Path(directory),
                demo_mode=False,
            )
            with self.assertRaisesRegex(RuntimeError, "complete OIDC"):
                Phase7Service(settings)

    def test_production_startup_rejects_demo_mode(self):
        settings = Settings(
            environment="production",
            database_url="postgresql+psycopg://not-used:not-used@127.0.0.1:1/not-used",
            artifact_root=Path("."),
            demo_mode=True,
        )
        with self.assertRaisesRegex(RuntimeError, "DP_DEMO_MODE=true"):
            Phase7Service(settings)

    def test_effect_endpoint_returns_demo_source_record(self):
        response = self.client.post("/api/v1/research/effect", json={
            "upc": "123",
            "store_num": "45",
            "partition": "validation",
            "contrast": "1pct",
            "current_price": 2.0,
            "category": "Cereal",
            "segment": "A",
        })
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "demo")
        self.assertEqual(payload["ate_elasticity"], -1.5676463653697217)
        self.assertEqual(payload["inference_available"], "AVAILABLE")

    def test_forecast_endpoint_is_demo_blocked(self):
        response = self.client.post("/api/v1/forecast", json={
            "upc": "123",
            "store_num": "45",
            "current_price": 2.0,
            "observed_week": "2026-01-10",
            "base_price": 2.25,
            "lag_unit_sales": 100,
            "lag_shelf_price": 1.95,
            "feature": 0,
            "display": 0,
            "tpr_only": 0,
            "category": "CEREAL",
            "segment": "VALUE",
        })
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "demo")
        self.assertIsNone(payload["predicted_units"])
        self.assertTrue(payload["run_id"])

    def test_forecast_requires_complete_frozen_feature_contract(self):
        response = self.client.post("/api/v1/forecast", json={
            "upc": "123", "store_num": "45", "current_price": 2.0,
            "observed_week": "2026-01-10", "base_price": 2.25,
            "lag_unit_sales": 100, "feature": 0, "display": 0,
            "tpr_only": 0, "category": "CEREAL", "segment": "VALUE",
        })
        self.assertEqual(response.status_code, 422)

    def test_forecast_rejects_non_binary_promotion_flags(self):
        response = self.client.post("/api/v1/forecast", json={
            "upc": "123", "store_num": "45", "current_price": 2.0,
            "observed_week": "2026-01-10", "base_price": 2.25,
            "lag_unit_sales": 100, "lag_shelf_price": 1.95,
            "feature": 0.5, "display": 0, "tpr_only": 0,
            "category": "CEREAL", "segment": "VALUE",
        })
        self.assertEqual(response.status_code, 422)

    def test_forecast_route_returns_validated_loaded_model_prediction(self):
        with tempfile.TemporaryDirectory() as directory:
            service = SimpleNamespace(
                registry=SimpleNamespace(mode="real"),
                demand_inference=SimpleNamespace(
                    ready=True,
                    trusted_hash_verified=True,
                    reason="ready",
                    predict=lambda request: 17.5,
                    sha256="a" * 64,
                    artifact_hashes={"lightgbm_demand.joblib": "a" * 64},
                ),
                runs=JsonLinesRunStore(Path(directory)),
            )
            test_app = FastAPI()
            test_app.include_router(create_router(service))
            client = TestClient(test_app)
            response = client.post("/api/v1/forecast", json={
                "upc": "123", "store_num": "45", "current_price": 2.5,
                "observed_week": "2026-01-10", "base_price": 2.75,
                "lag_unit_sales": 80, "lag_shelf_price": 2.4,
                "feature": 1, "display": 0, "tpr_only": 0,
                "category": "CEREAL", "segment": "VALUE",
            })
            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertEqual(payload["status"], "available")
            self.assertEqual(payload["predicted_units"], 17.5)
            self.assertEqual(payload["provenance"]["feature_count"], 14)

    def test_conditional_dml_route_returns_effect_without_recommendation(self):
        with tempfile.TemporaryDirectory() as directory:
            service = SimpleNamespace(
                registry=SimpleNamespace(mode="real"),
                dml_inference=SimpleNamespace(
                    ready=True,
                    reason="ready",
                    estimate=lambda **kwargs: {
                        "log_demand_effect": -0.08,
                        "effect_interval_lower": -0.1,
                        "effect_interval_upper": -0.06,
                        "log_price_change": 0.05,
                        "finite_shock_elasticity": -1.6,
                    },
                    sha256="b" * 64,
                    artifact_hashes={"linear_dml.joblib": "b" * 64},
                ),
                runs=JsonLinesRunStore(Path(directory)),
            )
            test_app = FastAPI()
            test_app.include_router(create_router(service))
            response = TestClient(test_app).post("/api/v1/research/effect/conditional", json={
                "current_price": 2.0,
                "target_price": 2.1,
                "category": "BAG SNACKS",
                "segment": "VALUE",
            })
            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertEqual(payload["status"], "available")
            self.assertEqual(payload["log_demand_effect"], -0.08)
            self.assertEqual(payload["effect_interval"], [-0.1, -0.06])
            self.assertIsNone(payload.get("recommended_price"))
            self.assertTrue(any("NOT_ESTABLISHED" in item for item in payload["warnings"]))

    def test_conditional_dml_route_fails_closed_when_model_is_not_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            service = SimpleNamespace(
                registry=SimpleNamespace(mode="real"),
                dml_inference=SimpleNamespace(ready=False, reason="trusted model hash unavailable"),
                runs=JsonLinesRunStore(Path(directory)),
            )
            test_app = FastAPI()
            test_app.include_router(create_router(service))
            response = TestClient(test_app).post("/api/v1/research/effect/conditional", json={
                "current_price": 2.0,
                "target_price": 2.1,
                "category": "BAG SNACKS",
                "segment": "VALUE",
            })
            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertEqual(payload["status"], "blocked")
            self.assertIsNone(payload["log_demand_effect"])

    def test_support_endpoint_is_demo_and_candidates_not_scored(self):
        response = self.client.post("/api/v1/support/check", json={
            "upc": "123",
            "store_num": "45",
            "current_price": 2.0,
            "candidate_prices": [1.9, 2.1],
        })
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "demo")
        self.assertEqual(len(payload["candidate_support"]), 2)
        self.assertTrue(all(row["supported"] is None for row in payload["candidate_support"]))

    def test_scenario_missing_unit_cost_is_blocked(self):
        response = self.client.post("/api/v1/scenarios", json={
            "upc": "123",
            "store_num": "45",
            "current_price": 2.0,
            "candidate_prices": [1.9, 2.1],
        })
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "blocked")
        self.assertIsNone(payload["recommended_price"])
        self.assertFalse(payload["profit_recommendation_ready"])

    def test_scenario_never_returns_recommendation(self):
        response = self.client.post("/api/v1/scenarios", json={
            "upc": "123",
            "store_num": "45",
            "current_price": 2.0,
            "unit_cost": 0.75,
            "candidate_prices": [1.9, 2.1],
        })
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertIsNone(payload["recommended_price"])
        self.assertFalse(payload["profit_recommendation_ready"])

    def test_valid_scenario_returns_constraints_without_recommendation(self):
        response = self.client.post("/api/v1/scenarios", json={
            "upc": "123",
            "store_num": "45",
            "current_price": 2.5,
            "unit_cost": 1.25,
            "candidate_prices": [2.49, 2.99],
            "min_price": 2.0,
            "max_price": 3.0,
            "min_gross_margin_rate": 0.2,
            "inventory_units": 500,
            "business_source": "test",
            "effective_date": "2026-12-21",
        })
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "available")
        self.assertIsNone(payload["recommended_price"])
        self.assertTrue(all(row["status"] == "CONSTRAINTS_PASS" for row in payload["candidates"]))

    def test_support_missing_artifact_is_explicit(self):
        response = self.client.post("/api/v1/support/check", json={
            "upc": "123",
            "store_num": "45",
            "current_price": 2.5,
            "candidate_prices": [2.49, 2.99],
        })
        payload = response.json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["missing_artifact"], "training_support_panel")
        self.assertTrue(all(row["supported"] is None for row in payload["candidate_support"]))

    def test_json_lines_run_store_persists_across_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            first = JsonLinesRunStore(Path(directory))
            run_id = first.create({"endpoint": "test", "mode": "demo"})
            second = JsonLinesRunStore(Path(directory))
            record = second.get(run_id)
            self.assertIsNotNone(record)
            self.assertEqual(record["run_id"], run_id)

    def test_invalid_request_is_rejected(self):
        response = self.client.post("/api/v1/support/check", json={
            "upc": " ",
            "store_num": "45",
            "current_price": 2.0,
            "candidate_prices": [2.1],
        })
        self.assertEqual(response.status_code, 422)

    def test_run_retrieval(self):
        forecast = self.client.post("/api/v1/forecast", json={
            "upc": "123",
            "store_num": "45",
            "current_price": 2.0,
            "observed_week": "2026-01-10",
            "base_price": 2.25,
            "lag_unit_sales": 100,
            "lag_shelf_price": 1.95,
            "feature": 0,
            "display": 0,
            "tpr_only": 0,
            "category": "CEREAL",
            "segment": "VALUE",
        }).json()
        run_id = forecast["run_id"]
        response = self.client.get(f"/api/v1/runs/{run_id}")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["run_id"], run_id)

    def test_ready_endpoint_reports_separate_readiness(self):
        response = self.client.get("/api/v1/ready")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["artifacts"], "missing")
        self.assertEqual(payload["model_inference"], "blocked")
        self.assertFalse(payload["profit_recommendation_ready"])

    def test_production_readiness_fails_when_artifacts_are_present_but_unverified(self):
        service = SimpleNamespace(
            settings=SimpleNamespace(environment="production"),
            demand_inference=SimpleNamespace(ready=False, trusted_hash_verified=False, reason="unverified"),
            dml_inference=SimpleNamespace(ready=False, trusted_hash_verified=False, reason="unverified"),
            registry=SimpleNamespace(
                mode="real",
                inspect=lambda: ([{
                    "name": "lightgbm_demand.joblib",
                    "status": "unverified",
                    "present": "PRESENT",
                    "inference_ready": "BLOCKED",
                }], []),
            ),
            runs=SimpleNamespace(persistence_health=lambda: {
                "database": "connected",
                "migration": "current",
                "audit": "postgresql",
            }),
            storage=SimpleNamespace(health=lambda: {"status": "AVAILABLE"}),
        )
        test_app = FastAPI()
        test_app.include_router(create_router(service))
        response = TestClient(test_app).get("/api/v1/ready")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["status"], "not_ready")
        self.assertEqual(response.json()["artifact_integrity"], "not_verified")

    def test_auth_config_does_not_expose_secrets(self):
        response = self.client.get("/api/v1/auth/config")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertFalse(payload["authentication_required"])
        self.assertIsNone(payload["provider"])

    def test_sqlalchemy_run_store_persists_across_store_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            url = f"sqlite:///{Path(directory) / 'runs.sqlite'}"
            first = PostgresRunStore(url)
            Base.metadata.create_all(first.engine)
            run_id = first.create({"endpoint": "test", "mode": "demo", "request": {"x": 1}})
            second = PostgresRunStore(url)
            record = second.get(run_id)
            self.assertIsNotNone(record)
            self.assertEqual(record["endpoint"], "test")
            first.dispose()
            second.dispose()

    def test_local_artifact_storage_missing_root_is_blocked(self):
        storage = LocalReadOnlyArtifactStorage(None)
        self.assertEqual(storage.health()["status"], "BLOCKED")

    def test_local_artifact_storage_path_cannot_escape_root(self):
        with tempfile.TemporaryDirectory() as directory:
            storage = LocalReadOnlyArtifactStorage(Path(directory))
            with self.assertRaises(ValueError):
                storage.resolve("../outside.joblib")

    def test_support_route_is_blocked_when_registry_is_configured_but_evaluator_is_absent(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                environment="local",
                artifact_root=Path(directory),
                audit_dir=Path(directory) / "audit",
                demo_mode=False,
            )
            service = Phase7Service(settings)
            test_app = FastAPI()
            test_app.include_router(create_router(service))
            client = TestClient(test_app)
            response = client.post("/api/v1/support/check", json={
                "upc": "123",
                "store_num": "45",
                "current_price": 2.0,
                "candidate_prices": [1.9, 2.1],
            })
            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertEqual(payload["status"], "blocked")
            self.assertTrue(all(row["supported"] is None for row in payload["candidate_support"]))
            self.assertTrue(all("not implemented" in row["reason"].lower() for row in payload["candidate_support"]))


if __name__ == "__main__":
    unittest.main()

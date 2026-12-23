from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from sqlalchemy import JSON, Column, DateTime, Index, String, create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from alembic.config import Config
from alembic.script import ScriptDirectory
from alembic.runtime.migration import MigrationContext
from pathlib import Path


class Base(DeclarativeBase):
    pass


class UserRecord(Base):
    __tablename__ = "dp_users"
    id = Column(String(36), primary_key=True)
    identity_subject = Column(String(255), unique=True, nullable=False)
    email = Column(String(320), nullable=True)
    display_name = Column(String(255), nullable=True)
    role = Column(String(32), nullable=False)
    account_status = Column(String(32), nullable=False, default="active")
    created_at = Column(DateTime(timezone=True), nullable=False)
    updated_at = Column(DateTime(timezone=True), nullable=False)


class AnalyticalRunRecord(Base):
    __tablename__ = "dp_analytical_runs"
    run_id = Column(String(36), primary_key=True)
    user_id = Column(String(36), nullable=True)
    endpoint = Column(String(64), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False)
    request_summary = Column(JSON, nullable=False)
    application_mode = Column(String(16), nullable=False)
    model_version = Column(String(255), nullable=True)
    artifact_hashes = Column(JSON, nullable=False, default=dict)
    data_provenance = Column(JSON, nullable=False, default=dict)
    result_status = Column(String(64), nullable=False)
    warnings = Column(JSON, nullable=False, default=list)
    blocked_reasons = Column(JSON, nullable=False, default=list)
    output_summary = Column(JSON, nullable=False, default=dict)


class ScenarioRecord(Base):
    __tablename__ = "dp_scenario_records"
    scenario_id = Column(String(36), primary_key=True)
    run_id = Column(String(36), nullable=False)
    user_id = Column(String(36), nullable=True)
    upc = Column(String(255), nullable=False)
    store_num = Column(String(255), nullable=False)
    business_metadata = Column(JSON, nullable=False)
    candidate_grid = Column(JSON, nullable=False)
    constraint_results = Column(JSON, nullable=False)
    support_status = Column(String(64), nullable=False)
    model_inference_status = Column(String(64), nullable=False)
    currency = Column(String(16), nullable=False)
    effective_date = Column(String(32), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False)


class AuditEventRecord(Base):
    __tablename__ = "dp_audit_events"
    event_id = Column(String(36), primary_key=True)
    actor = Column(String(255), nullable=False)
    event_type = Column(String(64), nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False)
    request_id = Column(String(64), nullable=True)
    resource = Column(String(255), nullable=True)
    status = Column(String(32), nullable=False)
    safe_metadata = Column(JSON, nullable=False)


Index("ix_dp_runs_user_endpoint", AnalyticalRunRecord.user_id, AnalyticalRunRecord.endpoint)
Index("ix_dp_runs_created", AnalyticalRunRecord.created_at)
Index("ix_dp_scenarios_run", ScenarioRecord.run_id)
Index("ix_dp_audit_timestamp", AuditEventRecord.timestamp)


class PostgresRunStore:
    def __init__(self, database_url: str) -> None:
        self.engine = create_engine(database_url, pool_pre_ping=True, pool_size=5, max_overflow=10)
        self.session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)

    def persistence_health(self) -> dict[str, str]:
        try:
            with self.engine.connect() as connection:
                connection.exec_driver_sql("SELECT 1")
                migration_status = self.migration_status(connection)
        except Exception as exc:
            return {"database": "unavailable", "migration": "unknown", "audit": "unavailable", "error": type(exc).__name__}
        return {"database": "connected", "migration": migration_status, "audit": "postgresql"}

    def migration_status(self, connection=None) -> str:
        close_connection = connection is None
        connection = connection or self.engine.connect()
        try:
            context = MigrationContext.configure(connection)
            current_heads = set(context.get_current_heads())
            project_root = Path(__file__).resolve().parents[3]
            alembic_cfg = Config(str(project_root / "alembic.ini"))
            alembic_cfg.set_main_option("script_location", str(project_root / "services" / "api" / "alembic"))
            script = ScriptDirectory.from_config(alembic_cfg)
            expected_heads = set(script.get_heads())
            if current_heads == expected_heads:
                return "current"
            if not current_heads:
                return "missing"
            return "behind"
        finally:
            if close_connection:
                connection.close()

    def verify_migrations(self) -> None:
        status = self.persistence_health()["migration"]
        if status != "current":
            raise RuntimeError(f"Database schema is not migrated: {status}. Run 'alembic upgrade head'.")

    def dispose(self) -> None:
        self.engine.dispose()

    def create(self, payload: dict[str, Any]) -> str:
        run_id = str(uuid4())
        now = datetime.now(timezone.utc)
        record = AnalyticalRunRecord(
            run_id=run_id,
            user_id=payload.get("user_id"),
            endpoint=payload["endpoint"],
            created_at=now,
            request_summary=payload.get("request", {}),
            application_mode=payload.get("mode", "demo"),
            model_version=payload.get("model_version"),
            artifact_hashes=payload.get("artifact_hashes", {}),
            data_provenance=payload.get("data_provenance", {}),
            result_status=payload.get("result_status", "recorded"),
            warnings=payload.get("warnings", []),
            blocked_reasons=payload.get("blocked_reasons", []),
            output_summary=payload.get("output_summary", {}),
        )
        with self.session_factory.begin() as session:
            session.add(record)
        return run_id

    def get(self, run_id: str) -> dict[str, Any] | None:
        if not run_id or "/" in run_id or "\\" in run_id:
            return None
        with self.session_factory() as session:
            record = session.get(AnalyticalRunRecord, run_id)
            if record is None:
                return None
            return {
                "run_id": record.run_id,
                "created_at": record.created_at.isoformat(),
                "endpoint": record.endpoint,
                "request": record.request_summary,
                "mode": record.application_mode,
                "model_version": record.model_version,
                "artifact_hashes": record.artifact_hashes,
                "data_provenance": record.data_provenance,
                "result_status": record.result_status,
                "warnings": record.warnings,
                "blocked_reasons": record.blocked_reasons,
                "output_summary": record.output_summary,
            }

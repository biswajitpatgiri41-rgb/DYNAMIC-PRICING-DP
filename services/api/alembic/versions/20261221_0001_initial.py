"""Create initial analytical persistence tables."""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20261221_0001"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "dp_users",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("identity_subject", sa.String(length=255), nullable=False),
        sa.Column("email", sa.String(length=320)),
        sa.Column("display_name", sa.String(length=255)),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("account_status", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("identity_subject"),
    )
    op.create_table(
        "dp_analytical_runs",
        sa.Column("run_id", sa.String(length=36), primary_key=True),
        sa.Column("user_id", sa.String(length=36)),
        sa.Column("endpoint", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("request_summary", sa.JSON(), nullable=False),
        sa.Column("application_mode", sa.String(length=16), nullable=False),
        sa.Column("model_version", sa.String(length=255)),
        sa.Column("artifact_hashes", sa.JSON(), nullable=False),
        sa.Column("data_provenance", sa.JSON(), nullable=False),
        sa.Column("result_status", sa.String(length=64), nullable=False),
        sa.Column("warnings", sa.JSON(), nullable=False),
        sa.Column("blocked_reasons", sa.JSON(), nullable=False),
        sa.Column("output_summary", sa.JSON(), nullable=False),
    )
    op.create_index("ix_dp_runs_user_endpoint", "dp_analytical_runs", ["user_id", "endpoint"])
    op.create_index("ix_dp_runs_created", "dp_analytical_runs", ["created_at"])
    op.create_table(
        "dp_scenario_records",
        sa.Column("scenario_id", sa.String(length=36), primary_key=True),
        sa.Column("run_id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36)),
        sa.Column("upc", sa.String(length=255), nullable=False),
        sa.Column("store_num", sa.String(length=255), nullable=False),
        sa.Column("business_metadata", sa.JSON(), nullable=False),
        sa.Column("candidate_grid", sa.JSON(), nullable=False),
        sa.Column("constraint_results", sa.JSON(), nullable=False),
        sa.Column("support_status", sa.String(length=64), nullable=False),
        sa.Column("model_inference_status", sa.String(length=64), nullable=False),
        sa.Column("currency", sa.String(length=16), nullable=False),
        sa.Column("effective_date", sa.String(length=32)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_dp_scenarios_run", "dp_scenario_records", ["run_id"])
    op.create_table(
        "dp_audit_events",
        sa.Column("event_id", sa.String(length=36), primary_key=True),
        sa.Column("actor", sa.String(length=255), nullable=False),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("request_id", sa.String(length=64)),
        sa.Column("resource", sa.String(length=255)),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("safe_metadata", sa.JSON(), nullable=False),
    )
    op.create_index("ix_dp_audit_timestamp", "dp_audit_events", ["timestamp"])


def downgrade() -> None:
    op.drop_index("ix_dp_audit_timestamp", table_name="dp_audit_events")
    op.drop_table("dp_audit_events")
    op.drop_index("ix_dp_scenarios_run", table_name="dp_scenario_records")
    op.drop_table("dp_scenario_records")
    op.drop_index("ix_dp_runs_created", table_name="dp_analytical_runs")
    op.drop_index("ix_dp_runs_user_endpoint", table_name="dp_analytical_runs")
    op.drop_table("dp_analytical_runs")
    op.drop_table("dp_users")

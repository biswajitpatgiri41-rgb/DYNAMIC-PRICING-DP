from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Dynamic Pricing Research Dashboard"
    api_v1_prefix: str = "/api/v1"
    artifact_root: Path | None = None
    audit_dir: Path = Path(__file__).resolve().parents[4] / "reports" / "application_runs"
    cors_origins: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
    demo_mode: bool = True
    environment: str = "local"
    database_url: str | None = None
    api_key: str | None = None
    trusted_model_sha256: dict[str, str] = Field(default_factory=dict)
    oidc_issuer: str | None = None
    oidc_audience: str | None = None
    oidc_jwks_url: str | None = None
    oidc_allowed_algorithms: list[str] = ["RS256"]
    oidc_role_claim: str = "roles"
    oidc_client_id: str | None = None
    oidc_authorize_url: str | None = None
    oidc_token_url: str | None = None
    oidc_logout_url: str | None = None
    oidc_redirect_uri: str | None = None
    operating_mode: str = "research_only"

    model_config = SettingsConfigDict(env_prefix="DP_", env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()

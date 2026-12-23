from __future__ import annotations

from functools import lru_cache
from typing import Iterable

from fastapi import Depends, HTTPException, Request, status
from jwt import PyJWKClient, decode

from app.core.config import get_settings


VALID_ROLES = {"administrator", "analyst", "read_only_viewer"}
SAFE_OIDC_ALGORITHMS = {"RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384"}


@lru_cache(maxsize=8)
def _jwk_client(jwks_url: str) -> PyJWKClient:
    return PyJWKClient(jwks_url, timeout=5)


class Identity:
    def __init__(self, subject: str, role: str, claims: dict) -> None:
        self.subject = subject
        self.role = role
        self.claims = claims


async def get_identity(request: Request) -> Identity | None:
    settings = get_settings()
    if settings.environment != "production":
        return None

    if not settings.oidc_issuer or not settings.oidc_audience or not settings.oidc_jwks_url:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is not configured. Configure DP_OIDC_ISSUER, DP_OIDC_AUDIENCE and DP_OIDC_JWKS_URL.",
        )

    authorization = request.headers.get("authorization")
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required.")

    token = authorization.split(" ", 1)[1].strip()
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required.")

    allowed_algorithms = [
        algorithm
        for algorithm in settings.oidc_allowed_algorithms
        if algorithm in SAFE_OIDC_ALGORITHMS
    ]
    if not allowed_algorithms or len(allowed_algorithms) != len(settings.oidc_allowed_algorithms):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="OIDC signing algorithm configuration is unsupported.",
        )

    try:
        jwk_client = _jwk_client(settings.oidc_jwks_url)
        signing_key = jwk_client.get_signing_key_from_jwt(token)
        claims = decode(
            token,
            signing_key.key,
            algorithms=allowed_algorithms,
            audience=settings.oidc_audience,
            issuer=settings.oidc_issuer,
        )
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired access token.") from exc

    subject = claims.get("sub")
    if not subject:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Access token has no subject.")

    role_value = claims.get(settings.oidc_role_claim, "read_only_viewer")
    if isinstance(role_value, list):
        roles = {str(item).lower().replace("-", "_").replace(" ", "_") for item in role_value}
        role = "administrator" if "administrator" in roles else "analyst" if "analyst" in roles else "read_only_viewer"
    else:
        role = str(role_value).lower().replace("-", "_").replace(" ", "_")
    if role not in VALID_ROLES:
        role = "read_only_viewer"
    return Identity(subject=str(subject), role=role, claims=claims)


def require_roles(*allowed: Iterable[str]):
    allowed_roles = set(next(iter(allowed))) if len(allowed) == 1 and isinstance(allowed[0], (list, tuple, set)) else set(allowed)

    def dependency(identity: Identity | None = Depends(get_identity)) -> Identity | None:
        settings = get_settings()
        if settings.environment != "production":
            return identity
        if identity is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required.")
        if identity.role not in allowed_roles:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient role.")
        return identity

    return dependency

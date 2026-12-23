# Phase 8.1 Production Readiness

## Status

The application is not fully production-ready. All locally executable software foundations pass, but external ML artifacts, PostgreSQL credentials/service, identity-provider configuration and HTTPS ingress remain required.

## Implemented

- Canonical React App Router dashboard.
- PostgreSQL SQLAlchemy entities and append-only run-store implementation.
- Alembic migration and downgrade.
- OIDC/JWT verification boundary and backend role dependencies.
- Strict production artifact acquisition/check script.
- Docker Compose PostgreSQL/API/frontend foundation.
- Non-root container users.
- Request IDs and security headers.
- JSON Lines local fallback.

## Blocked

- Real LightGBM inference.
- Real experimental LinearDML inference.
- Live support diagnostics.
- Real PostgreSQL runtime and restore testing.
- Real identity-provider sign-in and role tests.
- HTTPS ingress.
- Private model/data storage.

## Governance

Causal validity remains `NOT_ESTABLISHED`, business readiness remains `NOT_READY`, and `profit_recommendation_ready` remains `false`.

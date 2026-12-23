# Phase 8 Production Readiness Matrix

| Gate | Status | Evidence / blocker |
|---|---|---|
| Canonical Next.js React frontend | PASS | `app/page.tsx` mounts `DashboardShell`; iframe removed |
| Existing Python research suite | PASS | 103 tests passed |
| FastAPI suite | PASS | 13 tests passed |
| Frontend lint | PASS | ESLint passed |
| Frontend build | PASS | Next production build passed |
| Real LightGBM artifact | BLOCKED | No local `.joblib` demand model found |
| Real DML artifacts | BLOCKED | No local `.joblib` DML or encoder files found |
| Training support panel | BLOCKED | No registered support artifact found |
| PostgreSQL runtime | BLOCKED | No configured production database |
| Database migrations | BLOCKED | Alembic implementation and migration credentials are required |
| Authentication | BLOCKED | No existing identity provider; password/session architecture is not configured |
| Authorization | BLOCKED | Role enforcement requires an identity provider and database |
| HTTPS ingress | BLOCKED | No production ingress configuration |
| Production containers | PASS | Dockerfiles and Compose configuration created |
| Audit persistence fallback | PASS | Append-only JSON Lines with restart retrieval |
| Causal governance | PASS | `NOT_ESTABLISHED`; recommendation disabled |

# Phase 8.4 Release Report

Overall status: **BLOCKED**.

## Work completed

- Fresh Phase 8.4 project audit.
- Confirmed no Git metadata in the project directory.
- Confirmed Docker/Docker Compose/PostgreSQL clients unavailable.
- Confirmed no API/frontend services running during audit.
- Classified `artifacts/evaluation/baseline_loglog_model.joblib` as a historical/reproducibility artifact, not a runtime dependency of the API, registry or React application.
- Documented the stalled 3 GB transfer and missing local object.
- Located independent manifest provenance discrepancy:
  - Project documentation hash differs from the downloaded final JSON manifest actual hash.
  - JSON independent provenance remains NOT_VERIFIED/BLOCKED.
- Added local read-only artifact storage abstraction and path-escape tests.
- Added Docker Compose development artifact-mount override.
- Added private artifact environment placeholder.
- Corrected API Dockerfile demo default and artifact override documentation.
- Added safer artifact registry semantics: no trusted checksum means inference cannot become ready.
- Ran all available research, API, frontend, compile and project validation checks.
- Ran npm audit and pip check.

## Test results

- Research tests: 103/103 PASS.
- API tests: 18/18 PASS in the original Phase 8.4 run; fresh follow-up verification: **23/23 PASS**.
- Frontend lint: PASS.
- Frontend production build: PASS.
- Notebook/project validation: PASS.
- Python compileall: PASS.
- Disposable Alembic upgrade/downgrade/re-upgrade: PASS.
- npm audit: 0 production vulnerabilities.
- pip check: no broken requirements.

## Files created or changed

- `reports/production/phase_8_4_initial_audit.json`
- `reports/production/phase_8_4_artifact_integrity.json`
- `docs/PHASE_8_4_ARTIFACT_INTEGRITY.md`
- `docker-compose.dev.yml`
- `services/api/app/storage.py`
- Artifact registry and research service storage integration changes.
- `docs/DISASTER_RECOVERY.md`
- `.env.example` private artifact/operating mode additions.
- API Dockerfile demo default corrected.
- Phase 8.4 readiness/report documents.

## Remaining blockers

1. Docker and Docker Compose unavailable.
2. PostgreSQL client/server unavailable and database URL/OIDC variables not configured.
3. 3 GB baseline log-log model missing and transfer stalled.
4. Original demand/DML/encoder trusted reference hashes unavailable.
5. Independent JSON manifest provenance unresolved.
6. OIDC issuer/audience/JWKS and HTTPS not configured.
7. Backup/restore not executed.

## Manual actions

- Install Docker Desktop/Engine if container validation is authorized.
- Configure PostgreSQL and run Alembic in target environment.
- Configure dedicated OIDC provider metadata.
- Configure HTTPS ingress.
- Resolve the baseline model transfer or authorize exclusion.
- Establish trusted original artifact reference hashes.
- Resolve JSON manifest hash provenance.

## Governance

`causal_validity=NOT_ESTABLISHED`

`business_readiness=NOT_READY`

`profit_recommendation_ready=false`

Automated price recommendations and retailer write-back remain disabled.

## Follow-up verification and deployment preparation — 2026-12-22

### Fresh verification

- API tests: **23/23 PASS**.
- Research tests: **103/103 PASS**.
- Python compileall: **PASS**.
- `scripts/validate_project.py`: **PASS** (DP01–DP05 notebooks validated).
- Frontend ESLint: **PASS**.
- Next.js production build: **PASS**.
- Base Compose, development override, and edge-overlay YAML parsing: **PASS (static YAML parsing only)**.
- Disposable SQLite Alembic upgrade → downgrade → re-upgrade: **PASS**. This is not PostgreSQL validation.
- `pip check`: **PASS**, with pre-existing invalid-distribution warnings from the local Python site-packages directory.

### Newly implemented deployment improvements

- Added `docker-compose.edge.yml` and `infra/caddy/Caddyfile` for optional Caddy HTTPS ingress. The edge overlay keeps API and PostgreSQL ports private and publishes the web entry point through ports 80/443.
- Added `DP_DOMAIN` and `ACME_EMAIL` placeholders to `.env.example`.
- Corrected `DP_TRUSTED_MODEL_SHA256` in `docker-compose.yml` to consume the supplied `.env` value rather than hard-code an empty object.
- Updated `docs/DEPLOYMENT.md` with the Caddy deployment route and DNS/firewall prerequisites.
- Updated `docs/DISASTER_RECOVERY.md` to use Python binary streams for PostgreSQL custom-format dumps, avoiding PowerShell native-output transcoding and refusing backup overwrite.

### Follow-up artifact read-back

- The configured local private artifact root exists and is readable; **91 files** were found.
- All five runtime-registered model/encoder files checked in the root were present.
- The 3 GB `baseline_loglog_model.joblib` remains missing and is not referenced by the current API runtime.
- The CSV final manifest SHA-256 was recomputed and still matches the recorded expected digest.
- The JSON final manifest SHA-256 was recomputed as `ba3e1d2c2088fe05650e298c91b7cc1381a56489eba89b5a40db012c5aaf6573`, matching the report's recorded actual digest. The separate documented reference remains different/incomplete, so independent JSON provenance is still **NOT_VERIFIED**.
- The shared project context still records hosted Colab Phase 6.6 execution and independent 25/25 Drive read-back as outstanding. Local file presence must not be described as proof of that hosted read-back.

### Remaining mandatory deployment gates

1. Docker Engine/Compose are unavailable on this Windows workspace; image builds and container startup have not been tested.
2. No production `.env` exists. PostgreSQL, OIDC issuer/audience/JWKS/client settings, public domain and ACME email remain unconfigured.
3. No real PostgreSQL server has been tested; only disposable SQLite migrations passed.
4. The Caddy overlay has only been YAML-parsed; Caddy configuration, public DNS, certificate issuance and external HTTPS smoke tests are not verified.
5. OIDC sign-in and live role enforcement have not been tested against a real identity provider. Browser access-token storage remains in tab-scoped `sessionStorage`; this is an acknowledged XSS exposure, not enterprise BFF hardening.
6. Database backup and restore have not been executed against a disposable PostgreSQL environment.
7. Original demand/DML/encoder trusted reference hashes and independent JSON-manifest provenance remain unresolved.
8. Git is not initialized in the project directory.

**Updated release decision: BLOCKED.** The source and deployment bundle are better prepared, but no claim of production deployment readiness is justified until the mandatory real-environment gates above pass.

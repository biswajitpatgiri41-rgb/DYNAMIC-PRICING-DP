# Phase 8.3 Release Report

Timestamp: 2026-12-22

## Repository

- Git metadata: unavailable; the project directory is not a Git repository.
- Branch and working-tree status: NOT_VERIFIED.

## Google Drive and rclone

- rclone: 1.75.2.
- `gdrive:`: configured and authenticated; project root listing succeeded.
- Project root: `gdrive:Dynamic_Pricing_DP/`.
- Required folders: `datasets/processed/`, `artifacts/demand_model/`, `artifacts/causal_model/`, `artifacts/evaluation/`, `metadata/`, `reports/causal_validation/`, and `reports/causal_validation/audited_v2/` were accessible.
- 92 source objects were found in the synchronized required scope.
- 91 destination files were present.
- Missing: `artifacts/evaluation/baseline_loglog_model.joblib`.
- Unexpected destination files: 0.
- The 3,003,954,212-byte baseline model copy stalled at 0 bytes after repeated retries and was stopped. The source object was readable through the remote listing. No checksum claim is made for the missing destination.

## Private destination

- Private destination: `%LOCALAPPDATA%\DynamicPricingDP\private\Dynamic_Pricing_DP`.
- Private size observed: 2.167 GB for 92 destination files before the final missing baseline object was detected.

## Cryptographic verification

- Final CSV manifest: actual SHA256 `c910c087eacc2fe6d80940505f8535a0260f6e9c64616cf3a97e662905f19000`, matching the independently recorded handoff value.
- Final JSON manifest: actual SHA256 `ba3e1d2c2088fe05650e298c91b7cc1381a56489eba89b5a40db012c5aaf6573`.
- Project documentation records `ba3e1d2c2088fe05650e298c91b9e0b4b8d5b40db012c5aaf6573`, which differs from the actual manifest hash. Independent provenance for the JSON manifest is therefore NOT_VERIFIED/blocked.
- Both manifests contain 25 entries.
- Cross-manifest inventory reconciles.
- 23 payload hashes/sizes and 2 internal manifests reconcile with no reported hash or size failures against the manifests. The payload hashes are independently confirmed through the trusted CSV manifest; independent provenance for the JSON manifest remains blocked.
- Experimental DML and encoder hashes match final-manifest payload entries.
- Experimental LinearDML deserializes as `LinearDML`.
- Experimental encoder deserializes with the compatible `scikit-learn==1.6.1` environment.
- Original demand, original DML and original encoder lack trusted reference hashes and remain integrity UNVERIFIED.

## Data and support

- Clean panel: 524931 rows and 21 expected columns.
- Validation effects: 80507 rows.
- Holdout effects: 79556 rows.
- Audited-v2 support columns exist in both effect Parquet files.
- `local_upc_store_support.csv` uses aggregate group-support schema, not the per-row support-column schema; its availability is recorded, not silently substituted.

## Tests

- Research tests: 103/103 PASS.
- API tests: 16/16 PASS.
- Frontend lint: PASS.
- Frontend production build: PASS.
- Project notebook validation: PASS.
- Python compile: PASS.
- Alembic disposable upgrade/downgrade/re-upgrade: PASS.

## Infrastructure

- Docker/Docker Engine: unavailable.
- PostgreSQL/psql/pg_isready: unavailable.
- Database URL: not configured.
- OIDC issuer/audience/JWKS: not configured.
- HTTPS: no deployment ingress configured.
- Backup/restore: NOT_VERIFIED.

## Governance

- `causal_validity=NOT_ESTABLISHED`
- `business_readiness=NOT_READY`
- `profit_recommendation_ready=false`
- Automated pricing and write-back remain disabled.

## Remaining manual actions

1. Resolve the stalled 3.0 GB baseline model download (network/Drive/rclone diagnosis or an alternate authorized transfer).
2. Establish trusted reference hashes for original LightGBM and original DML artifacts.
3. Resolve independently recorded JSON manifest provenance; the project documentation value differs from the downloaded manifest.
4. Configure PostgreSQL and Alembic execution in the target environment.
5. Configure dedicated OIDC issuer, audience and JWKS metadata.
6. Install Docker and verify Compose.
7. Configure HTTPS, backup/restore and private storage access.

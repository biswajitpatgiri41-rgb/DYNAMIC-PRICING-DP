# Phase 8.1 Blocker Audit

## Reverified blockers

| Blocker | Evidence |
|---|---|
| Google Drive artifacts unavailable locally | No registered `.joblib`, Parquet or support files were found in configured roots; no standard Google Drive Desktop mount was detected. |
| PostgreSQL | Docker Compose defines PostgreSQL, but no `DP_DATABASE_URL` or running database was configured for this session. |
| Alembic | Initial migration and downgrade migration are implemented; execution against a real PostgreSQL instance is pending credentials/service availability. |
| Authentication | OIDC/JWT integration boundary is implemented; no issuer, audience or JWKS URL is configured. |
| Authorization | Backend role dependencies exist for administrator, analyst and read-only viewer; production role credentials and tests with real tokens remain blocked. |
| HTTPS | No production ingress/domain or TLS certificate is configured. |
| ML inference | All registered models and support artifacts are missing or unconfigured. |

## Acquisition required

The user must synchronize or provide a private artifact root containing:

- `lightgbm_demand.joblib`
- `linear_dml.joblib`
- `dml_effect_modifier_encoder.joblib`
- `experimental_linear_dml.joblib`
- `experimental_modifier_encoder.joblib`
- `causal_training_lineage.json`
- `validation_effects.parquet`
- `holdout_effects.parquet`
- `local_upc_store_support.csv`
- `group_support.csv`
- `treatment_support.json`

Set `DP_ARTIFACT_ROOT`, `DP_DATA_ROOT`, `DP_SUPPORT_ROOT` and `DP_MANIFEST_ROOT` to private local directories or approved private object-storage mounts. Never place private artifacts under `apps/web/public`.

## External configuration required

- PostgreSQL connection URL.
- OIDC issuer.
- OIDC audience.
- OIDC JWKS URL.
- OIDC role claim.
- TLS ingress/domain.
- Private artifact or object-storage credentials.

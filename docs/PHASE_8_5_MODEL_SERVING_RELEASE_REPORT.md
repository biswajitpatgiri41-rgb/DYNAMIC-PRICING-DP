# Phase 8.5 — Model Serving Integration Release Report

**Release decision: BLOCKED — not production-ready.**

This phase implemented and tested model inference integration and the Next.js backend-for-frontend (BFF) security boundary. It did not deploy the application to public infrastructure, retrain any model, or alter the frozen DP01–DP06 research artifacts.

## Work completed

### Frozen model loading and inference

- Added a read-only LightGBM serving service. It loads the saved pipeline, feature-column metadata and preprocessing configuration; verifies the exact 14-feature input order; inspects the fitted category vocabulary; rejects unseen UPC/store/category/segment values; and applies the documented `expm1` plus zero-clipping inverse.
- Added a read-only original LinearDML serving service with its paired fitted effect-modifier encoder. It checks artifact pairing, modifier column order and fitted categories, then executes an identity-effect and confidence-interval probe during loading.
- Added independent SHA-256 requirements for production serving. A local digest is recorded for audit, but it is not treated as a trusted reference. Production inference remains blocked until independently sourced hashes are supplied for the model, paired encoder and required metadata artifacts.
- Kept the audited-v2 experimental DML pair separate. It was inspected and passed read-only deserialization/identity probes but was not promoted into the serving path.

### API and frontend

- Implemented `POST /api/v1/forecast` using the frozen LightGBM model and its exact input contract. The request requires current/base price, promotion flags, both previous-period lag values, product/store identifiers, category and segment. Calendar fields are derived from the observed date.
- Implemented `POST /api/v1/research/effect/conditional` using the original LinearDML model. It returns a conditional log-demand effect, interval and finite-shock contrast ratio. It rejects unseen modifiers and invalid inference outputs.
- Both endpoints record analytical run provenance. Their responses explicitly avoid causal, profit-uplift or recommendation claims.
- Updated the dashboard to show model readiness and invoke both live inference endpoints.
- Replaced the browser-side OIDC bearer-token `sessionStorage` flow with a Next.js BFF. PKCE state/verifier and the session token are held in HttpOnly cookies; the server-side API proxy forwards the bearer token and applies same-origin checks to writes. Legacy SPA token keys are removed during application startup.
- Updated the deployment guide for the BFF callback path: `/api/auth/callback`.

## Evidence and verification

### Real frozen-model checks

- LightGBM pipeline loaded successfully with the model-serving dependency set recorded by the training run.
- The original LinearDML model and paired encoder loaded successfully. The identity contrast returned zero effect and a finite ordered identity interval without inference-invalid warnings.
- The experimental audited-v2 DML/encoder pair also passed read-only load and identity checks; it remains experimental.
- Reconstructed the gap-aware demand features and reproduced the saved chronological test results over 73,266 observations without fitting/retraining: MAE `5.883048790618641`, RMSE `12.98037442936301`, WAPE `0.3113377153987255`.
- Ran local end-to-end requests through the Next.js BFF to the real private model root. The forecast returned `11.304132115919618` units for the inspected panel row. The DML endpoint returned a finite conditional effect and interval. These are test inputs/results, not business recommendations.

### BFF checks

- Public health request proxied to FastAPI successfully.
- In local non-production mode, unauthenticated dashboard reads are allowed only after the backend explicitly reports `authentication_required=false`; the local models and research-summary reads returned HTTP 200.
- The production branch requires an HttpOnly session cookie whenever the backend reports `authentication_required=true`. This branch is implemented, but a real production OIDC backend was not available for end-to-end verification.
- Same-origin logout returned HTTP 200 and expired the session/PKCE cookies.
- Cross-origin logout was rejected with HTTP 403.
- Login correctly reported that OIDC was not configured in the local environment. A real identity-provider login and role-enforcement flow has not been tested.

### Software checks

- Research tests: **116/116 PASS**.
- API tests: **31/31 PASS**.
- Frontend ESLint: **PASS**.
- Next.js optimized production build: **PASS**; dynamic BFF routes were included in the build.
- Python `compileall`: **PASS**.
- `scripts/validate_project.py`: **PASS** for DP01–DP05 notebooks.
- `pip check`: **PASS**, no broken requirements.

## What remains blocked

1. **Independent artifact provenance:** reference hashes for the live LightGBM model, original LinearDML model, paired encoder and required feature/preprocessing metadata are unavailable. The service computes actual local hashes, but production must not trust those self-computed values as independent references.
2. **OIDC:** no issuer, audience, JWKS, client registration or production callback has been configured. The BFF route handlers have local HTTP tests, but the real provider flow and role mapping remain unverified.
3. **Database:** no production PostgreSQL instance or production database URL is configured. Migrations, reconnect behavior and backup/restore have not been exercised against real PostgreSQL.
4. **Deployment infrastructure:** Docker is unavailable in the current Windows environment. No container image build/startup has been tested. No public domain, DNS records, TLS issuance or external HTTPS smoke test has been performed.
5. **Operations:** monitoring, alerting, operational ownership and disaster-recovery execution remain unconfigured/unverified.
6. **Research provenance:** the independent Phase 6.6 JSON manifest provenance discrepancy remains unresolved. The hosted Colab 25/25 independent Drive read-back remains outstanding.
7. **Git:** the project directory has no initialized Git repository or commit history.
8. **Business readiness:** a live training-support evaluator and product/store price-support check are not implemented. The source dataset does not provide authorized unit costs or inventory inputs.

## Governance boundary

The following are unchanged:

- `causal_validity = NOT_ESTABLISHED`
- `business_readiness = NOT_READY`
- `profit_recommendation_ready = false`
- Automated price recommendations remain disabled.
- Retailer write-back remains disabled.

The dashboard and API now have real, guarded inference integration. That is a software milestone, not evidence that a pricing intervention is causal, locally supported, commercially feasible or safe to automate. Do not mark the project `READY_FOR_DEPLOYMENT` until the real infrastructure, independent provenance, OIDC, database, HTTPS, backup/restore and operational checks above pass.
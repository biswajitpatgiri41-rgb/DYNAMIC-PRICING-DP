# Deployment Runbook

## Scope and operating boundary

This deployment runs the **research dashboard and analytical inference API**, not an automated pricing system. The frozen LightGBM demand model and original LinearDML model now have guarded inference endpoints. The support evaluator is not implemented. Scenario evaluation checks supplied constraints only and never returns a winning price. Keep all of the following unchanged:

- `causal_validity = NOT_ESTABLISHED`
- `business_readiness = NOT_READY`
- `profit_recommendation_ready = false`
- Automated recommendations and retailer write-back remain disabled.

The 3 GB `baseline_loglog_model.joblib` is a historical evaluation artifact and is intentionally excluded from the API image. It is not deleted from the research source.

## Required external services and inputs

Before a production Compose deployment, obtain:

1. Docker Engine/Desktop with Docker Compose v2.
2. A durable host directory containing the private synchronized artifact tree, mounted read-only. The tree must preserve the registered relative paths such as `artifacts/demand_model/` and `reports/causal_validation/audited_v2/`.
3. A real OIDC provider configuration: issuer, API audience, JWKS URL, public client ID, authorization URL, token URL, and the exact HTTPS callback URI.
4. A public DNS name whose A/AAAA records point to the deployment host, plus inbound TCP ports 80 and 443 and UDP port 443 allowed by the host/network firewall. The optional `docker-compose.edge.yml` overlay provides Caddy TLS termination; an existing trusted reverse proxy may be used instead.
5. A long URL-safe PostgreSQL password. Use letters, digits, hyphens and underscores because Compose builds the database URL from this value.
6. Independently sourced trusted model hashes, where they exist. Never promote hashes calculated from the same untrusted files into trusted references. Leave unknown hashes absent.

## Configure environment

Copy `.env.example` to `.env` in the project root. Replace every placeholder. Do not commit `.env` or paste its contents into tickets, chat, logs, or screenshots.

Set `DP_PRIVATE_ARTIFACT_ROOT` to the absolute host path of the private synchronized `Dynamic_Pricing_DP` root. Do not put artifacts under `apps/web/public`, and do not mount the root writable.

Set `DP_DOMAIN` to the public DNS name only (no scheme or path) and `ACME_EMAIL` to an address monitored by the operator. These are used only by the optional Caddy edge overlay. Keep the `.env` file private.

Set the OIDC values from the provider's actual application/API registration. `DP_OIDC_REDIRECT_URI` must exactly match the registered callback, for example `https://your-domain.example/api/auth/callback`. The Next.js backend-for-frontend starts authorization-code + PKCE, stores state and verifier in short-lived HttpOnly cookies, exchanges the code server-side, and stores the access token in an HttpOnly, Secure, SameSite=Lax cookie. Browser JavaScript never reads the bearer token. Configure the OIDC client as a public client using PKCE; do not add a client secret to frontend variables. `DP_OIDC_ALLOWED_ALGORITHMS` defaults to `RS256`; configure only supported asymmetric algorithms actually used by the provider.

`DP_CORS_ORIGINS=[]` is the preferred setting with the bundled same-origin `/api/*` proxy. Do not add broad wildcard origins.

`DP_TRUSTED_MODEL_SHA256` must be present in `.env` as a JSON object. Production serving requires independently trusted digests for all five files used by the live loaders: `lightgbm_demand.joblib`, `feature_column_metadata.joblib`, `preprocessing_configuration.joblib`, `linear_dml.joblib`, and `dml_effect_modifier_encoder.joblib`. `{}` is valid for local configuration but intentionally leaves production model serving blocked. Populate the map only with independently sourced trusted reference hashes. Do not calculate local hashes and promote them to trusted references. The experimental audited-v2 DML pair is not part of the live serving selection.

`DP_OIDC_ALLOWED_ALGORITHMS` must be a JSON array of the asymmetric signing algorithms actually configured by the provider. The default is `["RS256"]`; the API rejects unsupported or symmetric algorithms.

## Validate and start

Run from the project root:

For the bundled Caddy TLS edge, run:

```powershell
docker compose -f docker-compose.yml -f docker-compose.edge.yml config --quiet
docker compose -f docker-compose.yml -f docker-compose.edge.yml build
docker compose -f docker-compose.yml -f docker-compose.edge.yml up -d
docker compose -f docker-compose.yml -f docker-compose.edge.yml ps
docker compose -f docker-compose.yml -f docker-compose.edge.yml logs --tail=100 database migrations api web caddy
```

Do not share the expanded output of `docker compose config`; it may contain interpolated secrets. The API is intentionally not published on a host port. The web service is bound only to `127.0.0.1:3000` for optional local diagnostics and is also reachable by Caddy over the private Compose network. PostgreSQL is internal to the Compose network and has no published port. The edge overlay publishes only ports 80/443 (TCP) and 443/UDP.

If a separately managed trusted reverse proxy is used, run the base `docker-compose.yml` without the edge overlay and configure that proxy to forward HTTPS traffic to `http://127.0.0.1:3000`.

The frontend's Next.js API route proxies `/api/v1/*` server-side to the private FastAPI backend. Browser requests remain same-origin; the proxy adds the HttpOnly session's bearer token to authenticated backend requests and checks the browser `Origin` on POST requests. Set `API_INTERNAL_BASE_URL` to a backend URL reachable from the Next.js server at runtime; do not set it to an internal Docker hostname unless the frontend server shares that network. Do not set `NEXT_PUBLIC_API_BASE_URL` to a direct public backend URL.

## HTTPS ingress

The optional `docker-compose.edge.yml` overlay runs the official Caddy image using `infra/caddy/Caddyfile`. Caddy obtains and renews public certificates automatically for `DP_DOMAIN` and redirects HTTP to HTTPS. Before starting it, point the domain's A/AAAA records to the host and allow inbound TCP 80/443 and UDP 443. Caddy's `/data` volume is persistent and must not be treated as disposable: it stores certificate and private-key state. See the [Caddy automatic HTTPS documentation](https://caddyserver.com/docs/automatic-https) and [official image storage notes](https://hub.docker.com/_/caddy?tab=description).

Alternatively, use a separately managed reverse proxy to terminate TLS and forward HTTPS traffic to `http://127.0.0.1:3000`. Keep the API and PostgreSQL private; do not publish their ports directly to the internet. Verify the deployed certificate, redirect behaviour, forwarded host/protocol, and security headers from an external client before sign-off.

## Health and readiness

- `GET /api/v1/health` is a liveness response. A successful response does not prove that the database, migrations, artifact integrity, or inference are ready.
- `GET /api/v1/ready` is the infrastructure and model readiness response. In production it returns HTTP 503 unless PostgreSQL is connected, migrations are current, the audit store is available, the private artifact mount is accessible, and both serving models pass compatibility and independently trusted hash gates.
- `POST /api/v1/forecast` runs the saved LightGBM pipeline with its exact 14-column feature order. The caller must provide observed-week same-week price/promotion values and both consecutive-week lags. Calendar features are derived from the supplied date. The target is log1p demand and the result is inverted with expm1 and zero clipping; there is no smearing correction. This is a historical conditional prediction, not an unconditional forecast or causal price effect.
- `POST /api/v1/research/effect/conditional` runs the saved original LinearDML model with its paired fitted modifier encoder. It rejects unseen modifier values and invalid inference output. It returns a conditional log-demand contrast, interval and finite-shock contrast ratio only. It does not establish causal validity or test local product/store price overlap.
- The audited-v2 experimental DML artifacts remain separate research candidates and are not silently promoted to the live API model.
- The readiness payload reports trusted artifact integrity separately. A local runtime load and smoke test do not replace independent trusted hashes; production inference remains blocked until independent hashes for the served model, encoder and metadata files are supplied.
- A deployed UI is not evidence of causal validity, business readiness, or permission to recommend prices.

## Authentication boundary

The browser no longer stores or reads the OIDC access token. Authorization-code + PKCE is initiated and completed by the Next.js backend-for-frontend. The access token is held in an HttpOnly, Secure (production), SameSite=Lax cookie and is forwarded only by the same-origin `/api/v1/*` server proxy. POST proxy requests require a matching Origin header. This reduces token exfiltration through browser JavaScript; it does not make the application immune to XSS, because script running in an authenticated page could still attempt same-origin actions. Retain CSP and input/output hardening, and obtain an independent security review before sensitive deployment.

## Backups and recovery

Follow [`DISASTER_RECOVERY.md`](DISASTER_RECOVERY.md). Database backup and restore must be exercised against a disposable database before production sign-off. Protect backups with encryption and access controls. Back up private artifacts using storage versioning or encrypted backup storage, then rerun the independent artifact verifier after restoration.

## Current deployment gate

Do not mark the project `READY_FOR_DEPLOYMENT` until a real environment has demonstrated all of the following: successful Compose build and startup (or a separately verified native hosting deployment), PostgreSQL migration and reconnect checks, working OIDC sign-in and role enforcement using the BFF callback, HTTPS ingress, tested backup/restore, operational monitoring, and independently trusted SHA-256 references for the serving artifacts. Keep causal validity `NOT_ESTABLISHED`, business readiness `NOT_READY`, and automated pricing / retailer write-back disabled.
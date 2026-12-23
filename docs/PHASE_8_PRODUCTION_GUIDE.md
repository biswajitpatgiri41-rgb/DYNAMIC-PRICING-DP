# Phase 8 Production Deployment Guide

## Current status

The application is a production-engineering work in progress. The local ML artifact inventory contains research manifests and notebooks but no registered `.joblib` demand or DML model binaries. The application remains in DEMO/DEGRADED mode until trusted artifacts are configured.

## Local startup

```powershell
Set-Location C:\Users\LOQ\Downloads\Python_programs\DYNAMIC_PRICING_DP
python -m pip install -r requirements.txt
Set-Location apps\web
npm ci
npm run dev
```

In another terminal:

```powershell
Set-Location C:\Users\LOQ\Downloads\Python_programs\DYNAMIC_PRICING_DP
$env:PYTHONPATH="$PWD\services\api"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Artifact configuration

Set `DP_ARTIFACT_ROOT` to a private directory containing the registered relative artifact locations. Set `DP_DEMO_MODE=false` only after the registry, model pairing, checksum and feature metadata checks pass. Never expose the artifact root through the frontend.

## Database

Set `DP_DATABASE_URL` to a PostgreSQL URL. The current JSON Lines audit store remains append-only and restart-persistent but is a local fallback; production audit storage requires PostgreSQL and migrations.

## Containers

```powershell
$env:POSTGRES_PASSWORD="<strong-random-password>"
docker compose up --build
```

## Validation

```powershell
python -m unittest discover -s tests -p "test_*.py"
python -m unittest discover -s services/api/tests -p "test_*.py"
Set-Location apps\web
npm run lint
npm run build
```

## Governance

`profit_recommendation_ready` must remain false. No model integration may enable price recommendations or retailer write-back. Causal validity remains `NOT_ESTABLISHED` and business readiness remains `NOT_READY`.

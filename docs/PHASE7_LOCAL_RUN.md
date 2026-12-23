# Phase 7 Local Run

## Backend

From the project root in Windows PowerShell:

```powershell
$env:PYTHONPATH="$PWD\services\api"
$env:DP_DEMO_MODE="true"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs`.

To configure a real artifact root:

```powershell
$env:DP_ARTIFACT_ROOT="C:\path\to\verified\artifact\root"
$env:DP_DEMO_MODE="false"
```

Missing or unverified artifacts remain unavailable; the API does not substitute
one model/encoder pair for another.

## Frontend

```powershell
cd apps\web
npm install
npm run dev
```

Open `http://localhost:3000`.

Set `NEXT_PUBLIC_API_BASE_URL` in `apps/web/.env.local` if the backend is not
running at `http://127.0.0.1:8000`.

## Validation

```powershell
python -m unittest discover -s tests -v
python -m unittest services.api.tests.test_api -v
python -m compileall -q ml services scripts tests
python scripts\validate_project.py
cd apps\web
npm run lint
npm run build
```

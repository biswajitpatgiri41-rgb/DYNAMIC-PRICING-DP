# Dynamic Pricing Research Console — Frontend

This is the Next.js dashboard for the Dynamic Pricing BTP project. The frontend
uses a same-origin backend-for-frontend (BFF) API proxy; it does not send OIDC
access tokens from browser JavaScript to the API.

## Local development

From this directory:

```powershell
pnpm install --frozen-lockfile
pnpm dev
```

The API should be running separately on `http://127.0.0.1:8000`. Set
`API_INTERNAL_BASE_URL` in the server environment when the API uses a different
address. Do not use a `NEXT_PUBLIC_` variable for this server-side URL.

## Build and checks

```powershell
pnpm lint
pnpm build
```

## Hosted deployment

The Vercel project should use this directory as its Root Directory and set
`API_INTERNAL_BASE_URL` to the deployed Render API URL in Production, Preview
and Development. The current free Render service is a DEMO-mode API: it does
not load the private trained models or provide production authentication.

For real model serving, deploy the private artifacts to a protected storage
location, supply independent trusted SHA-256 references, configure OIDC, and
complete the production readiness gates in the root `docs/DEPLOYMENT.md`.
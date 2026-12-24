import { NextRequest, NextResponse } from "next/server";

type RouteContext = { params: Promise<{ path: string[] }> };

const INTERNAL_API_BASE = (process.env.API_INTERNAL_BASE_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");
const PUBLIC_GET_PATHS = new Set(["health", "ready", "auth/config"]);
const ALLOWED_METHODS = new Set(["GET", "POST"]);
const RETRYABLE_UPSTREAM_STATUSES = new Set([502, 503, 504]);
const GET_ATTEMPT_TIMEOUT_MS = 70_000;
const GET_MAX_ATTEMPTS = 2;

// Render Free services can be asleep when the first visitor arrives. Retry
// safe GETs while the instance wakes; never replay POSTs or analytical writes.
async function fetchWithWarmupRetry(url: string, init: RequestInit = {}): Promise<Response> {
  const method = (init.method ?? "GET").toUpperCase();
  const attempts = method === "GET" ? GET_MAX_ATTEMPTS : 1;
  let lastError: unknown;

  for (let attempt = 1; attempt <= attempts; attempt += 1) {
    try {
      const response = await fetch(url, {
        ...init,
        cache: "no-store",
        ...(method === "GET" ? { signal: AbortSignal.timeout(GET_ATTEMPT_TIMEOUT_MS) } : {}),
      });

      if (
        method === "GET" &&
        RETRYABLE_UPSTREAM_STATUSES.has(response.status) &&
        attempt < attempts
      ) {
        await response.body?.cancel().catch(() => undefined);
        await new Promise((resolve) => setTimeout(resolve, 1_500));
        continue;
      }

      return response;
    } catch (error) {
      lastError = error;
      if (attempt >= attempts) break;
      await new Promise((resolve) => setTimeout(resolve, 1_500));
    }
  }

  throw lastError instanceof Error ? lastError : new Error("The API service did not respond.");
}

async function proxy(request: NextRequest, context: RouteContext): Promise<Response> {
  if (!ALLOWED_METHODS.has(request.method)) {
    return NextResponse.json({ detail: "Method not allowed." }, { status: 405 });
  }
  const { path } = await context.params;
  if (!Array.isArray(path) || path.length === 0 || path.some((part) => !/^[A-Za-z0-9._~-]+$/.test(part) || part === "." || part === "..")) {
    return NextResponse.json({ detail: "Invalid API path." }, { status: 404 });
  }
  const pathKey = path.join("/");
  const isPublicGet = request.method === "GET" && PUBLIC_GET_PATHS.has(pathKey);
  const sessionToken = request.cookies.get("dp_session")?.value;
  if (!isPublicGet && !sessionToken) {
    // Local/development API environments intentionally allow unauthenticated
    // use. Only honor that mode when the backend explicitly reports that auth
    // is not required; production returns true and remains cookie-gated.
    try {
      const configResponse = await fetchWithWarmupRetry(`${INTERNAL_API_BASE}/api/v1/auth/config`);
      if (!configResponse.ok) {
        if (RETRYABLE_UPSTREAM_STATUSES.has(configResponse.status)) {
          return NextResponse.json(
            { detail: "The research API is waking up or temporarily unavailable. Wait a few seconds, then retry." },
            { status: 503, headers: { "Cache-Control": "no-store", "Retry-After": "5" } },
          );
        }
        return NextResponse.json({ detail: "Authentication required." }, { status: 401 });
      }
      const authConfig = await configResponse.json() as { authentication_required?: boolean };
      if (authConfig.authentication_required !== false) {
        return NextResponse.json({ detail: "Authentication required." }, { status: 401 });
      }
    } catch {
      return NextResponse.json({ detail: "Authentication configuration is unavailable." }, { status: 503 });
    }
  }
  if (request.method === "POST") {
    const origin = request.headers.get("origin");
    if (!origin || origin !== request.nextUrl.origin) {
      return NextResponse.json({ detail: "Cross-origin API request rejected." }, { status: 403 });
    }
  }

  const target = `${INTERNAL_API_BASE}/api/v1/${path.map(encodeURIComponent).join("/")}${request.nextUrl.search}`;
  const headers = new Headers();
  const accept = request.headers.get("accept");
  const contentType = request.headers.get("content-type");
  if (accept) headers.set("accept", accept);
  if (contentType) headers.set("content-type", contentType);
  if (sessionToken) headers.set("authorization", `Bearer ${sessionToken}`);

  try {
    const upstream = await fetchWithWarmupRetry(target, {
      method: request.method,
      headers,
      body: request.method === "POST" ? await request.arrayBuffer() : undefined,
      redirect: "manual",
    });

    // Do not leak a cold-start gateway response as a generic API 502. The
    // browser GET client recognizes this 503 and retries while Render wakes.
    if (request.method === "GET" && RETRYABLE_UPSTREAM_STATUSES.has(upstream.status)) {
      await upstream.body?.cancel().catch(() => undefined);
      return NextResponse.json(
        { detail: "The research API is starting after inactivity. The connection will retry automatically." },
        {
          status: 503,
          headers: {
            "Cache-Control": "no-store",
            "Retry-After": "3",
          },
        },
      );
    }

    const responseHeaders = new Headers();
    for (const name of [
      "content-type", "cache-control", "x-request-id", "x-content-type-options",
      "x-frame-options", "referrer-policy", "permissions-policy",
      "content-security-policy", "strict-transport-security",
    ]) {
      const value = upstream.headers.get(name);
      if (value) responseHeaders.set(name, value);
    }
    responseHeaders.set("Cache-Control", "no-store");
    return new Response(upstream.body, { status: upstream.status, headers: responseHeaders });
  } catch {
    return NextResponse.json(
      { detail: "The research API is waking up or temporarily unavailable. Wait a few seconds, then retry." },
      {
        status: 503,
        headers: {
          "Cache-Control": "no-store",
          "Retry-After": "5",
        },
      },
    );
  }
}

export async function GET(request: NextRequest, context: RouteContext) {
  return proxy(request, context);
}

export async function POST(request: NextRequest, context: RouteContext) {
  return proxy(request, context);
}
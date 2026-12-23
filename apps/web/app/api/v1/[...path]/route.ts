import { NextRequest, NextResponse } from "next/server";

type RouteContext = { params: Promise<{ path: string[] }> };

const INTERNAL_API_BASE = (process.env.API_INTERNAL_BASE_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");
const PUBLIC_GET_PATHS = new Set(["health", "ready", "auth/config"]);
const ALLOWED_METHODS = new Set(["GET", "POST"]);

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
      const configResponse = await fetch(`${INTERNAL_API_BASE}/api/v1/auth/config`, { cache: "no-store" });
      if (!configResponse.ok) {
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
    const upstream = await fetch(target, {
      method: request.method,
      headers,
      body: request.method === "POST" ? await request.arrayBuffer() : undefined,
      cache: "no-store",
      redirect: "manual",
    });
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
    return NextResponse.json({ detail: "The private API service is unavailable." }, { status: 502 });
  }
}

export async function GET(request: NextRequest, context: RouteContext) {
  return proxy(request, context);
}

export async function POST(request: NextRequest, context: RouteContext) {
  return proxy(request, context);
}
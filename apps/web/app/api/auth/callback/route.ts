import { timingSafeEqual } from "node:crypto";
import { NextRequest, NextResponse } from "next/server";

type OidcConfig = {
  client_id: string | null;
  redirect_uri: string | null;
  token_url: string | null;
};

type TokenResponse = {
  access_token?: string;
  token_type?: string;
  expires_in?: number;
};

function equalState(left: string, right: string): boolean {
  const a = Buffer.from(left);
  const b = Buffer.from(right);
  return a.length === b.length && timingSafeEqual(a, b);
}

function clearPkceCookies(response: NextResponse) {
  const options = {
    httpOnly: true,
    secure: process.env.NODE_ENV === "production",
    sameSite: "lax" as const,
    path: "/api/auth/callback",
    maxAge: 0,
  };
  response.cookies.set("dp_oidc_state", "", options);
  response.cookies.set("dp_oidc_verifier", "", options);
}

export async function GET(request: NextRequest) {
  const code = request.nextUrl.searchParams.get("code");
  const returnedState = request.nextUrl.searchParams.get("state");
  const expectedState = request.cookies.get("dp_oidc_state")?.value;
  const verifier = request.cookies.get("dp_oidc_verifier")?.value;
  const failUrl = new URL("/?auth=failed", request.url);

  if (!code || !returnedState || !expectedState || !verifier || !equalState(returnedState, expectedState)) {
    return NextResponse.redirect(failUrl);
  }

  try {
    const apiBase = (process.env.API_INTERNAL_BASE_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");
    const configResponse = await fetch(`${apiBase}/api/v1/auth/config`, { cache: "no-store" });
    if (!configResponse.ok) return NextResponse.redirect(failUrl);
    const config = await configResponse.json() as OidcConfig;
    if (!config.client_id || !config.redirect_uri || !config.token_url) return NextResponse.redirect(failUrl);

    const tokenUrl = new URL(config.token_url);
    if (process.env.NODE_ENV === "production" && tokenUrl.protocol !== "https:") {
      return NextResponse.redirect(failUrl);
    }
    const form = new URLSearchParams({
      grant_type: "authorization_code",
      client_id: config.client_id,
      code,
      redirect_uri: config.redirect_uri,
      code_verifier: verifier,
    });
    const tokenResponse = await fetch(tokenUrl, {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded", Accept: "application/json" },
      body: form,
      cache: "no-store",
    });
    if (!tokenResponse.ok) return NextResponse.redirect(failUrl);
    const tokens = await tokenResponse.json() as TokenResponse;
    // Common browser cookie limits are around 4 KiB; leave room for attributes.
    if (typeof tokens.access_token !== "string" || tokens.access_token.length < 20 || tokens.access_token.length > 3500) {
      return NextResponse.redirect(failUrl);
    }

    const expiresIn = Number.isFinite(tokens.expires_in)
      ? Math.max(60, Math.min(Number(tokens.expires_in), 86400))
      : 3600;
    const response = NextResponse.redirect(new URL("/", request.url));
    response.cookies.set("dp_session", tokens.access_token, {
      httpOnly: true,
      secure: process.env.NODE_ENV === "production",
      sameSite: "lax",
      path: "/",
      maxAge: expiresIn,
    });
    clearPkceCookies(response);
    response.headers.set("Cache-Control", "no-store");
    response.headers.set("Referrer-Policy", "no-referrer");
    return response;
  } catch {
    return NextResponse.redirect(failUrl);
  }
}
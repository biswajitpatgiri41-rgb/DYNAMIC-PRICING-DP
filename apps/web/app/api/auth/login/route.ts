import { createHash, randomBytes } from "node:crypto";
import { NextRequest, NextResponse } from "next/server";

type OidcConfig = {
  authentication_required: boolean;
  authorize_url: string | null;
  client_id: string | null;
  redirect_uri: string | null;
};

const COOKIE_OPTIONS = {
  httpOnly: true,
  secure: process.env.NODE_ENV === "production",
  sameSite: "lax" as const,
  path: "/api/auth/callback",
  maxAge: 300,
};

export async function GET(request: NextRequest) {
  try {
    const apiBase = (process.env.API_INTERNAL_BASE_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");
    const configResponse = await fetch(`${apiBase}/api/v1/auth/config`, { cache: "no-store" });
    if (!configResponse.ok) return NextResponse.json({ detail: "Authentication configuration is unavailable." }, { status: 503 });
    const config = await configResponse.json() as OidcConfig;
    if (!config.authentication_required) return NextResponse.redirect(new URL("/", request.url));
    if (!config.authorize_url || !config.client_id || !config.redirect_uri) {
      return NextResponse.json({ detail: "OIDC authorization settings are incomplete." }, { status: 503 });
    }

    const callback = new URL(config.redirect_uri);
    if (callback.origin !== request.nextUrl.origin || callback.pathname !== "/api/auth/callback") {
      return NextResponse.json({ detail: "OIDC callback must match this app's /api/auth/callback URL." }, { status: 503 });
    }
    const authorizeUrl = new URL(config.authorize_url);
    if (process.env.NODE_ENV === "production" && authorizeUrl.protocol !== "https:") {
      return NextResponse.json({ detail: "Production OIDC authorization must use HTTPS." }, { status: 503 });
    }

    const state = randomBytes(32).toString("base64url");
    const verifier = randomBytes(32).toString("base64url");
    const challenge = createHash("sha256").update(verifier).digest("base64url");
    authorizeUrl.searchParams.set("response_type", "code");
    authorizeUrl.searchParams.set("client_id", config.client_id);
    authorizeUrl.searchParams.set("redirect_uri", config.redirect_uri);
    authorizeUrl.searchParams.set("scope", "openid profile email");
    authorizeUrl.searchParams.set("state", state);
    authorizeUrl.searchParams.set("code_challenge", challenge);
    authorizeUrl.searchParams.set("code_challenge_method", "S256");

    const response = NextResponse.redirect(authorizeUrl);
    response.cookies.set("dp_oidc_state", state, COOKIE_OPTIONS);
    response.cookies.set("dp_oidc_verifier", verifier, COOKIE_OPTIONS);
    response.headers.set("Cache-Control", "no-store");
    return response;
  } catch {
    return NextResponse.json({ detail: "Unable to start the OIDC sign-in flow." }, { status: 503 });
  }
}
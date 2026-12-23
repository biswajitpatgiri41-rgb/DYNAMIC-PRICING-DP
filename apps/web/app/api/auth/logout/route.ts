import { NextRequest, NextResponse } from "next/server";

export async function POST(request: NextRequest) {
  const origin = request.headers.get("origin");
  if (!origin || origin !== request.nextUrl.origin) {
    return NextResponse.json({ detail: "Cross-origin logout request rejected." }, { status: 403 });
  }
  const response = NextResponse.json({ signed_out: true });
  const secure = process.env.NODE_ENV === "production";
  response.cookies.set("dp_session", "", { httpOnly: true, secure, sameSite: "lax", path: "/", maxAge: 0 });
  response.cookies.set("dp_oidc_state", "", { httpOnly: true, secure, sameSite: "lax", path: "/api/auth/callback", maxAge: 0 });
  response.cookies.set("dp_oidc_verifier", "", { httpOnly: true, secure, sameSite: "lax", path: "/api/auth/callback", maxAge: 0 });
  response.headers.set("Cache-Control", "no-store");
  return response;
}
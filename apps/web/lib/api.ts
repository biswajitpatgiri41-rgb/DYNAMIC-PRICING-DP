// Browser requests stay same-origin. The Next.js BFF route owns the HttpOnly
// session cookie and forwards the bearer token to the private FastAPI service.
export const API_BASE = "";

export async function apiGet<T>(path: string): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    cache: "no-store",
    credentials: "same-origin",
  });
  if (!response.ok) {
    let detail = `API request failed (${response.status})`;
    try {
      const payload = await response.json() as { detail?: unknown };
      if (typeof payload.detail === "string") detail = payload.detail;
    } catch {
      // Keep the safe default error when the response is not JSON.
    }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

export async function apiPost<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    let detail = `API request failed (${response.status})`;
    try {
      const payload = await response.json();
      detail = payload.detail ? JSON.stringify(payload.detail) : detail;
    } catch {
      // Keep the safe default error.
    }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}
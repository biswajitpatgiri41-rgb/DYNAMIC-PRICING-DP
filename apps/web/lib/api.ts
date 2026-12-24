// Browser requests stay same-origin. The Next.js BFF route owns the HttpOnly
// session cookie and forwards the bearer token to the private FastAPI service.
export const API_BASE = "";

const TRANSIENT_GET_STATUSES = new Set([502, 503, 504]);
// Render's free instance can take several seconds to wake after inactivity.
// Keep safe GETs alive across that cold start; never retry POST/write requests.
const GET_RETRY_DELAYS_MS = [1_200, 2_400, 4_200, 6_500, 6_500];

function wait(milliseconds: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
}

async function fetchGetWithRetry(url: string): Promise<Response> {
  let lastNetworkError: unknown;

  for (let attempt = 0; attempt <= GET_RETRY_DELAYS_MS.length; attempt += 1) {
    let response: Response;
    try {
      response = await fetch(url, {
        cache: "no-store",
        credentials: "same-origin",
      });
    } catch (error) {
      lastNetworkError = error;
      if (attempt === GET_RETRY_DELAYS_MS.length) {
        throw new Error("The research API is still waking up or temporarily unreachable. Please retry the connection.");
      }
      await wait(GET_RETRY_DELAYS_MS[attempt]);
      continue;
    }

    if (!TRANSIENT_GET_STATUSES.has(response.status) || attempt === GET_RETRY_DELAYS_MS.length) {
      return response;
    }

    const retryAfter = Number(response.headers.get("retry-after"));
    const delay = Number.isFinite(retryAfter) && retryAfter > 0
      ? Math.min(retryAfter * 1_000, 7_000)
      : GET_RETRY_DELAYS_MS[attempt];
    await response.body?.cancel().catch(() => undefined);
    await wait(delay);
  }

  throw lastNetworkError instanceof Error
    ? lastNetworkError
    : new Error("The research API is temporarily unreachable.");
}

export async function apiGet<T>(path: string): Promise<T> {
  const response = await fetchGetWithRetry(`${API_BASE}${path}`);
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
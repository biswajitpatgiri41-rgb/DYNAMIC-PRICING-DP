"use client";

import { useState } from "react";
import { Badge, PageHeading, Panel } from "../ui";
import { apiPost } from "../../lib/api";

export function SupportPage() {
  const [upc, setUpc] = useState("");
  const [store, setStore] = useState("");
  const [currentPrice, setCurrentPrice] = useState("");
  const [candidatePrices, setCandidatePrices] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<Record<string, unknown> | null>(null);

  async function submit() {
    setError("");
    setResult(null);
    const candidates = candidatePrices.split(",").map((value) => Number(value.trim())).filter((value) => Number.isFinite(value) && value > 0);
    if (!upc.trim() || !store.trim() || !currentPrice || !candidates.length) {
      setError("UPC, store, current price and at least one candidate price are required.");
      return;
    }
    setLoading(true);
    try {
      const response = await apiPost<Record<string, unknown>>("/api/v1/support/check", {
        upc: upc.trim(),
        store_num: store.trim(),
        current_price: Number(currentPrice),
        candidate_prices: candidates,
      });
      setResult(response);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Support check failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div>
      <PageHeading
        eyebrow="Model risk console"
        title="Support diagnostics"
        description="UPC, store and joint-group observed-range checks. These remain support screens, not formal overlap proof."
        action={<Badge tone="warning">Data unavailable</Badge>}
      />

      <div className="dp-grid-3">
        {[
          {
            title: "Global counterfactual range",
            metric: "99.9998%",
            detail: "1% and 5% shocks",
            caption: "Within observed training range",
            count: "524,925 / 524,926 rows",
            progress: 99.9998,
          },
          {
            title: "Training → holdout support",
            metric: "91.3847%",
            detail: "Exploratory holdout",
            caption: "Observed-range support",
            count: "Training-only derivation",
            progress: 91.3847,
          },
          {
            title: "Training → validation support",
            metric: "90.4282%",
            detail: "Temporal validation",
            caption: "Observed-range support",
            count: "Training-only derivation",
            progress: 90.4282,
          },
        ].map((item) => (
          <Panel key={item.title} title={item.title} subtitle={item.detail} action={<Badge tone="amber">Screen</Badge>}>
            <div className="dp-support-metric">
              <div className="dp-support-metric-top">
                <strong className="dp-support-metric-value mono">{item.metric}</strong>
                <span className="dp-support-metric-caption">{item.caption}</span>
              </div>
              <div
                className="dp-support-track"
                role="img"
                aria-label={`${item.metric} ${item.caption.toLowerCase()}`}
              >
                <span style={{ width: `${item.progress}%` }} />
              </div>
              <div className="dp-support-metric-foot">{item.count}</div>
            </div>
          </Panel>
        ))}
      </div>

      <div className="dp-grid-12" style={{ marginTop: 16 }}>
        <Panel title="Live UPC / store support check" subtitle="The current panel requires training-only support data" className="dp-col-7" action={<Badge tone="warning">Data gated</Badge>}>
          <div className="dp-grid-4" style={{ gap: 12 }}>
            <label><span className="field-label">UPC</span><input className="input mono" value={upc} onChange={(event) => setUpc(event.target.value)} /></label>
            <label><span className="field-label">Store number</span><input className="input mono" value={store} onChange={(event) => setStore(event.target.value)} /></label>
            <label><span className="field-label">Current price</span><input className="input mono" type="number" min=".01" step=".01" value={currentPrice} onChange={(event) => setCurrentPrice(event.target.value)} /></label>
            <label><span className="field-label">Candidate prices (CSV)</span><input className="input mono" value={candidatePrices} onChange={(event) => setCandidatePrices(event.target.value)} placeholder="2.49,2.99" /></label>
          </div>
          <button type="button" className="dp-btn dp-btn-primary" style={{ width: "100%", marginTop: 14 }} disabled={loading} onClick={submit}>{loading ? "Checking..." : "Check support"}</button>
          {error && <p style={{ marginTop: 12, color: "var(--crimson)", fontSize: 12 }}>{error}</p>}
          {result && (
            <div style={{ marginTop: 12, border: "1px solid var(--border)", borderRadius: "var(--radius-sm)", padding: 12 }}>
              <div className="mono" style={{ color: "var(--accent)" }}>Run {String(result.run_id)}</div>
              <div style={{ marginTop: 6, color: "var(--crimson)", fontSize: 12 }}>Support status: {String(result.status).toUpperCase()}</div>
              {Array.isArray(result.warnings) && result.warnings.map((warning) => <div key={String(warning)} style={{ marginTop: 4, color: "var(--amber)", fontSize: 11 }}>{String(warning)}</div>)}
              {Array.isArray(result.candidate_support) && result.candidate_support.map((candidate) => (
                <div key={String((candidate as {candidate_price:number}).candidate_price)} style={{ marginTop: 5, fontSize: 11 }}>
                  {(candidate as {candidate_price:number}).candidate_price}: {(candidate as {supported:boolean|null}).supported == null ? "DATA UNAVAILABLE" : "NOT SUPPORTED"} — {String((candidate as {reason:string}).reason)}
                </div>
              ))}
            </div>
          )}
        </Panel>

        <Panel title="Support interpretation" subtitle="What the flags establish" className="dp-col-5">
          <div style={{ display: "grid", gap: 10 }}>
            {[
              ["Current price", "Must be inside UPC/store/joint training bounds"],
              ["Counterfactual price", "Both 1% and 5% candidates are checked separately"],
              ["Missing group", "Explicit unsupported status; never false-filled"],
              ["Sparse group", "Minimum 12 observations and 2 unique prices"],
            ].map(([title, detail]) => (
              <div key={title} style={{ borderLeft: "2px solid var(--border-strong)", paddingLeft: 12 }}>
                <div style={{ fontSize: 12, fontWeight: 650 }}>{title}</div>
                <div style={{ marginTop: 3, color: "var(--muted)", fontSize: 11.5 }}>{detail}</div>
              </div>
            ))}
          </div>
        </Panel>
      </div>
    </div>
  );
}
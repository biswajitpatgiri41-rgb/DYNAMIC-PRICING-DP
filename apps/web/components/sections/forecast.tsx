"use client";

import { useEffect, useState } from "react";
import { PageHeading, Panel, Badge } from "../ui";
import { apiPost } from "../../lib/api";

const CONTRACT = [
  ["PRICE", "Price", "float64", "Current observed shelf price > 0"],
  ["BASE_PRICE", "Price", "float64", "Observed base price > 0"],
  ["FEATURE", "Controls", "float 0–1", "Feature promotion indicator"],
  ["DISPLAY", "Controls", "float 0–1", "Display promotion indicator"],
  ["TPR_ONLY", "Controls", "float 0–1", "Temporary price reduction indicator"],
  ["UPC", "IDs", "string", "Product identifier used by the fitted encoder"],
  ["STORE_NUM", "IDs", "string", "Store identifier used by the fitted encoder"],
  ["CATEGORY", "Context", "string", "Product category used by fitted encoder"],
  ["SEG_VALUE_NAME", "Context", "string", "Store segment used by fitted encoder"],
  ["week_number", "Calendar", "int", "Derived from observed week ISO calendar"],
  ["month", "Calendar", "int", "Derived from observed week"],
  ["year", "Calendar", "int", "Derived from observed week"],
  ["lag_unit_sales", "Lag", "float64", "Previous consecutive-period unit sales"],
  ["lag_shelf_price", "Lag", "float64", "Previous consecutive-period shelf price > 0"],
];

export function ForecastPage() {
  const [modelReady, setModelReady] = useState<boolean | null>(null);
  const [modelTrusted, setModelTrusted] = useState(false);
  const [modelReason, setModelReason] = useState("Checking backend model status…");
  const [upc, setUpc] = useState("");
  const [store, setStore] = useState("");
  const [week, setWeek] = useState("");
  const [price, setPrice] = useState("");
  const [basePrice, setBasePrice] = useState("");
  const [lag, setLag] = useState("");
  const [lagPrice, setLagPrice] = useState("");
  const [category, setCategory] = useState("");
  const [segment, setSegment] = useState("");
  const [feature, setFeature] = useState("0");
  const [display, setDisplay] = useState("0");
  const [tpr, setTpr] = useState("0");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<Record<string, unknown> | null>(null);

  useEffect(() => {
    let active = true;
    fetch("/api/v1/ready", { cache: "no-store" })
      .then(async (response) => {
        const payload = await response.json();
        if (!active) return;
        const available = payload.model_inference === "available";
        const trusted = payload.artifact_integrity === "verified";
        setModelReady(available);
        setModelTrusted(trusted);
        setModelReason(
          available && trusted
            ? "Both serving models passed runtime and trusted-hash checks."
            : available
              ? "Models load locally; independent production artifact hashes are not verified."
              : [payload.demand_model_reason, payload.dml_model_reason].filter(Boolean).join(" ") || "Backend model serving is blocked."
        );
      })
      .catch(() => {
        if (active) {
          setModelReady(false);
          setModelReason("Backend readiness could not be checked. The API may be offline or unreachable.");
        }
      });
    return () => { active = false; };
  }, []);

  async function submit() {
    setError("");
    setResult(null);
    if (!upc.trim() || !store.trim() || !week || !price || !basePrice || !lag || !lagPrice || !category.trim() || !segment.trim()) {
      setError("Complete all model inputs, including base price, both gap-aware lags, category and store segment.");
      return;
    }
    setLoading(true);
    try {
      const response = await apiPost<Record<string, unknown>>("/api/v1/forecast", {
        upc: upc.trim(),
        store_num: store.trim(),
        observed_week: week,
        current_price: Number(price),
        base_price: Number(basePrice),
        lag_unit_sales: Number(lag),
        lag_shelf_price: Number(lagPrice),
        feature: Number(feature),
        display: Number(display),
        tpr_only: Number(tpr),
        category: category.trim(),
        segment: segment.trim(),
      });
      setResult(response);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Forecast request failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div>
      <PageHeading
        eyebrow="Predictive contract"
        title="Demand forecast"
        description="Frozen LightGBM demand model with the exact 14-feature training contract and documented inverse transform."
        action={<Badge tone={modelReady ? (modelTrusted ? "accent" : "warning") : "crimson"}>{modelReady ? (modelTrusted ? "Model verified" : "Local model loaded") : modelReady === null ? "Checking model" : "Model blocked"}</Badge>}
      />

      <Panel title="Live forecast request" subtitle="Requires the complete fitted feature contract, including both consecutive-week lags" action={<Badge tone={loading ? "accent" : modelReady ? (modelTrusted ? "accent" : "warning") : "crimson"}>{loading ? "Submitting" : modelReady ? (modelTrusted ? "Serving verified" : "Serving locally · trust pending") : "Serving blocked"}</Badge>}>
        <div className="dp-grid-4" style={{ gap: 12 }}>
          <label><span className="field-label">UPC</span><input className="input mono" value={upc} onChange={(event) => setUpc(event.target.value)} /></label>
          <label><span className="field-label">Store number</span><input className="input mono" value={store} onChange={(event) => setStore(event.target.value)} /></label>
          <label><span className="field-label">Observed week</span><input className="input mono" type="date" value={week} onChange={(event) => setWeek(event.target.value)} /></label>
          <label><span className="field-label">Current price</span><input className="input mono" type="number" min=".01" step=".01" value={price} onChange={(event) => setPrice(event.target.value)} /></label>
          <label><span className="field-label">Base price</span><input className="input mono" type="number" min=".01" step=".01" value={basePrice} onChange={(event) => setBasePrice(event.target.value)} /></label>
          <label><span className="field-label">Previous-week sales</span><input className="input mono" type="number" min="0" value={lag} onChange={(event) => setLag(event.target.value)} /></label>
          <label><span className="field-label">Previous-week shelf price</span><input className="input mono" type="number" min=".01" step=".01" value={lagPrice} onChange={(event) => setLagPrice(event.target.value)} /></label>
          <label><span className="field-label">Product category</span><input className="input" value={category} onChange={(event) => setCategory(event.target.value)} /></label>
          <label><span className="field-label">Store segment</span><input className="input" value={segment} onChange={(event) => setSegment(event.target.value)} /></label>
          <label><span className="field-label">Feature (0 or 1)</span><input className="input mono" type="number" min="0" max="1" step="1" value={feature} onChange={(event) => setFeature(event.target.value)} /></label>
          <label><span className="field-label">Display (0 or 1)</span><input className="input mono" type="number" min="0" max="1" step="1" value={display} onChange={(event) => setDisplay(event.target.value)} /></label>
          <label><span className="field-label">TPR only (0 or 1)</span><input className="input mono" type="number" min="0" max="1" step="1" value={tpr} onChange={(event) => setTpr(event.target.value)} /></label>
        </div>
        <p style={{ marginTop: 10, color: modelReady ? "var(--muted)" : "var(--amber)", fontSize: 11 }}>{modelReason}</p>
        <button type="button" className="dp-btn dp-btn-primary" style={{ width: "100%", marginTop: 14 }} disabled={loading} onClick={submit}>
          {loading ? "Submitting..." : "Submit forecast request"}
        </button>
        {error && <p style={{ marginTop: 12, color: "var(--crimson)", fontSize: 12 }}>{error}</p>}
        {result && (
          <div style={{ marginTop: 12, border: "1px solid var(--border)", borderRadius: "var(--radius-sm)", padding: 12 }}>
            <div className="mono" style={{ color: "var(--accent)" }}>Run {String(result.run_id)}</div>
            <div style={{ marginTop: 6, color: "var(--ink-2)", fontSize: 12 }}>{result.predicted_units == null ? "No prediction produced." : `Predicted units: ${String(result.predicted_units)}`}</div>
            {Array.isArray(result.warnings) && result.warnings.map((warning) => <div key={String(warning)} style={{ marginTop: 4, color: "var(--amber)", fontSize: 11 }}>{String(warning)}</div>)}
          </div>
        )}
      </Panel>

        <Panel title="Predictive contract signal pipeline" subtitle="Frozen pipeline; no training or automatic model updates occur in this app" action={<Badge tone={modelReady ? (modelTrusted ? "accent" : "warning") : "crimson"}>{modelReady ? (modelTrusted ? "READY · TRUSTED" : "LOADED · TRUST PENDING") : "INFERENCE BLOCKED"}</Badge>}>
        <div className="dp-grid-4">
          {[
            ["1", "Panel grain", "524,931 cleaned rows"],
            ["2", "14-field contract", "Strict gap-aware lags"],
            ["3", "LightGBM log1p(y)", "500 est · 31 leaves"],
            ["4", "expm1(ŷ) output", modelReady ? "Conditional prediction" : "Blocked until model is ready"],
          ].map(([number, title, detail]) => (
            <div key={number} className="dp-contract-node">
              <span className="mono" style={{ color: "var(--accent)" }}>{number}</span>
              <div>
                <div className="dp-card-title">{title}</div>
                <div className="mono dp-card-subtitle">{detail}</div>
              </div>
            </div>
          ))}
        </div>
      </Panel>

      <div className="dp-grid-12" style={{ marginTop: 16 }}>
        <Panel title="Retransformation diagnostic" subtitle="Jensen's inequality curve — illustrative only" className="dp-col-5">
          <svg viewBox="0 0 420 220" className="svg-chart" role="img" aria-label="Retransformation bias curve">
            {[0,25,50,75,100].map((q) => (
              <line key={q} x1="42" y1={14 + q * 1.76} x2="404" y2={14 + q * 1.76} stroke="var(--chart-grid)" />
            ))}
            <polygon points="42,174 92,160 142,146 192,130 242,112 292,92 342,68 392,44 392,174" fill="var(--amber-soft)" />
            <polyline className="draw-line" points="42,174 92,160 142,146 192,130 242,112 292,92 342,68 392,44" fill="none" stroke="var(--accent)" strokeWidth="2" />
            <polyline points="42,174 92,156 142,138 192,118 242,96 292,74 342,52 392,30" fill="none" stroke="var(--amber)" strokeWidth="1.5" strokeDasharray="4 3" />
            <text x="50" y="28" fill="var(--accent)" fontSize="10" fontFamily="var(--font-mono)">— naive expm1(μ)</text>
            <text x="50" y="42" fill="var(--amber)" fontSize="10" fontFamily="var(--font-mono)">-- retransformed mean</text>
          </svg>
        </Panel>

        <Panel title="14-field exact feature contract" subtitle="Strict schema and gap-aware lag policy" className="dp-col-7">
          <div className="dp-table-wrap">
            <table className="dp-table">
              <thead><tr><th>Field</th><th>Group</th><th>Type</th><th>Validation</th></tr></thead>
              <tbody>
                {CONTRACT.map((row) => (
                  <tr key={row[0]}>
                    <td className="mono" style={{ color: "var(--accent)", fontWeight: 650 }}>{row[0]}</td>
                    <td><span className="dp-pill dp-pill-accent">{row[1]}</span></td>
                    <td className="mono" style={{ color: "var(--muted)", fontSize: 11 }}>{row[2]}</td>
                    <td style={{ color: "var(--ink-2)", fontSize: 11.5 }}>{row[3]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      </div>
    </div>
  );
}

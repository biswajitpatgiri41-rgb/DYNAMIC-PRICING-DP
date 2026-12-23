"use client";

import { useState } from "react";
import { Badge, PageHeading, Panel } from "../ui";
import { apiPost } from "../../lib/api";

export function ScenarioPage() {
  const [preset, setPreset] = useState("blank");
  const [upc, setUpc] = useState("");
  const [store, setStore] = useState("");
  const [currentPrice, setCurrentPrice] = useState("");
  const [unitCost, setUnitCost] = useState("");
  const [minPrice, setMinPrice] = useState("");
  const [maxPrice, setMaxPrice] = useState("");
  const [margin, setMargin] = useState("");
  const [inventory, setInventory] = useState("");
  const [grid, setGrid] = useState("");
  const [source, setSource] = useState("");
  const [effectiveDate, setEffectiveDate] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<Record<string, unknown> | null>(null);
  const [shake, setShake] = useState(false);

  function applyPreset(next: string) {
    setPreset(next);
    if (next === "missing") { setUnitCost(""); setMinPrice(""); setMaxPrice(""); }
    if (next === "invalid") { setUnitCost("2.10"); setMinPrice("4.20"); setMaxPrice("2.80"); }
    if (next === "valid") { setUnitCost(""); setMinPrice(""); setMaxPrice(""); }
  }

  const cost = unitCost === "" ? NaN : parseFloat(unitCost);
  const validCost = !isNaN(cost) && cost >= 0;
  const min = parseFloat(minPrice);
  const max = parseFloat(maxPrice);
  const validBounds = validCost && min <= max;
  const candidates = grid.split(",").map((value) => parseFloat(value.trim())).filter((value) => !isNaN(value) && value > 0);

  async function validate() {
    setError("");
    setResult(null);
    if (!upc.trim() || !store.trim() || !currentPrice || unitCost === "" || !grid.trim() || !source.trim() || !effectiveDate) {
      setShake(true);
      window.setTimeout(() => setShake(false), 420);
      setError("UPC, store, current price, unit cost, candidate grid, business source and effective date are required.");
      return;
    }
    if (!validCost || !validBounds) {
      setShake(true);
      window.setTimeout(() => setShake(false), 420);
      setError("Unit cost or approved price bounds are invalid.");
      return;
    }
    setLoading(true);
    try {
      const candidateValues = grid.split(",").map((value) => Number(value.trim())).filter((value) => Number.isFinite(value) && value > 0);
      const response = await apiPost<Record<string, unknown>>("/api/v1/scenarios", {
        upc: upc.trim(),
        store_num: store.trim(),
        current_price: Number(currentPrice),
        unit_cost: Number(unitCost),
        candidate_prices: candidateValues,
        min_price: minPrice === "" ? null : Number(minPrice),
        max_price: maxPrice === "" ? null : Number(maxPrice),
        min_gross_margin_rate: margin === "" ? null : Number(margin) / 100,
        inventory_units: inventory === "" ? null : Number(inventory),
        currency: "USD",
        business_source: source.trim(),
        effective_date: effectiveDate,
      });
      setResult(response);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Scenario submission failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div>
      <PageHeading
        eyebrow="Controlled analysis"
        title="Scenario lab"
        description="Finite candidate-grid feasibility with external business inputs and explicit guardrails."
        action={<Badge tone="crimson">Recommendation disabled</Badge>}
      />

      <div className="dp-gov stagger-in" style={{ borderLeftColor: "var(--crimson)" }}>
        <strong className="mono" style={{ color: "var(--crimson)" }}>profit_recommendation_ready = false</strong>
        <div className="dp-seg">
          <span className="dp-seg-pill" />
          {[
            ["missing", "Missing cost"],
            ["invalid", "Invalid bounds"],
            ["valid", "Valid demo"],
          ].map(([key, label]) => (
            <button key={key} type="button" className={preset === key ? "active" : ""} onClick={() => applyPreset(key)}>{label}</button>
          ))}
        </div>
      </div>

      <div className="dp-grid-12" style={{ marginTop: 16 }}>
        <Panel title="External business inputs" subtitle="Authorized values remain outside research artifacts" className={`dp-col-5 ${shake ? "shake-blocked" : ""}`}>
          <div className="dp-grid-2" style={{ gap: 12 }}>
            <label><span className="field-label">UPC</span><input className="input mono" value={upc} onChange={(event) => setUpc(event.target.value)} /></label>
            <label><span className="field-label">Store number</span><input className="input mono" value={store} onChange={(event) => setStore(event.target.value)} /></label>
            <label><span className="field-label">Current price ($)</span><input className="input mono" type="number" step=".01" value={currentPrice} onChange={(event) => setCurrentPrice(event.target.value)} /></label>
            <label><span className="field-label">Business source</span><input className="input mono" value={source} onChange={(event) => setSource(event.target.value)} /></label>
            <label><span className="field-label">Effective date</span><input className="input mono" type="date" value={effectiveDate} onChange={(event) => setEffectiveDate(event.target.value)} /></label>
            <label><span className="field-label">Unit cost ($)</span><input className="input mono" type="number" step=".01" value={unitCost} onChange={(event) => setUnitCost(event.target.value)} /></label>
            <label><span className="field-label">Minimum margin (%)</span><input className="input mono" type="number" value={margin} onChange={(event) => setMargin(event.target.value)} /></label>
            <label><span className="field-label">Approved minimum ($)</span><input className="input mono" type="number" step=".01" value={minPrice} onChange={(event) => setMinPrice(event.target.value)} /></label>
            <label><span className="field-label">Approved maximum ($)</span><input className="input mono" type="number" step=".01" value={maxPrice} onChange={(event) => setMaxPrice(event.target.value)} /></label>
          </div>
          <label style={{ display: "block", marginTop: 12 }}><span className="field-label">Optional inventory</span><input className="input mono" type="number" value={inventory} onChange={(event) => setInventory(event.target.value)} /></label>
          <label style={{ display: "block", marginTop: 12 }}><span className="field-label">Candidate price grid</span><input className="input mono" value={grid} onChange={(event) => setGrid(event.target.value)} /></label>
          <button type="button" className="dp-btn dp-btn-primary" style={{ width: "100%", marginTop: 14 }} disabled={loading} onClick={validate}>{loading ? "Submitting..." : "Validate & append audit run"}</button>
          {error && <p style={{ marginTop: 12, color: "var(--crimson)", fontSize: 12 }}>{error}</p>}
          {result && (
            <div style={{ marginTop: 12, border: "1px solid var(--border)", borderRadius: "var(--radius-sm)", padding: 12 }}>
              <div className="mono" style={{ color: "var(--accent)" }}>Run {String(result.run_id)}</div>
              <div style={{ marginTop: 6, fontSize: 12, color: "var(--ink-2)" }}>Status: {String(result.status)} · No recommended price</div>
              {Array.isArray(result.candidates) && result.candidates.map((candidate) => (
                <div key={String((candidate as {candidate_price:number}).candidate_price)} style={{ marginTop: 5, fontSize: 11 }}>
                  ${(candidate as {candidate_price:number}).candidate_price.toFixed(2)} · {String((candidate as {status:string}).status)}
                </div>
              ))}
            </div>
          )}
        </Panel>

        <Panel title="Constraint feasibility strip" subtitle="Hypothetical candidate slots only" className="dp-col-7" action={<Badge tone="crimson">No winner</Badge>}>
          {candidates.length === 0 ? (
            <div className="dp-scenario-empty">
              <span className="dp-scenario-empty-kicker mono">CANDIDATE GRID · NOT PROVIDED</span>
              <strong>Waiting for approved price inputs</strong>
              <p>Enter a comma-separated candidate price grid on the left. Each price will appear here with its constraint status. No winner is selected automatically.</p>
              <div className="dp-scenario-empty-steps">
                <span>01 · Unit cost</span>
                <span>02 · Approved bounds</span>
                <span>03 · Candidate prices</span>
              </div>
            </div>
          ) : (
            <>
              <svg viewBox="0 0 580 104" className="svg-chart" role="img" aria-label="Scenario feasibility strip">
                <line x1="28" y1="44" x2="552" y2="44" stroke="var(--border-strong)" strokeWidth="1.5" />
                {validBounds && (
                  <rect x="150" y="22" width="310" height="44" rx="5" fill="var(--accent-soft)" stroke="var(--accent)" strokeOpacity=".5" />
                )}
                {candidates.map((price, index) => {
                  const x = 28 + (index / Math.max(1, candidates.length - 1)) * 524;
                  const inBounds = validBounds && price >= min && price <= max;
                  return (
                    <g key={price}>
                      <circle cx={x} cy="44" r="6" fill={inBounds ? "var(--emerald)" : "var(--crimson)"} stroke="var(--bg-surface-solid)" strokeWidth="2" />
                      <text x={x} y="96" textAnchor="middle" fill="var(--muted)" fontSize="9.5" fontFamily="var(--font-mono)">${price.toFixed(2)}</text>
                    </g>
                  );
                })}
              </svg>
              <div className="dp-grid-2" style={{ marginTop: 12 }}>
                {candidates.map((price) => {
              const marginRate = validCost ? ((price - cost) / price) * 100 : NaN;
              const feasible = validCost && validBounds && price >= min && price <= max && (!isNaN(marginRate) && marginRate >= parseFloat(margin));
              return (
                  <div key={price} style={{ border: "1px solid var(--border)", borderRadius: "var(--radius-sm)", padding: 10, display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <span className="mono" style={{ fontWeight: 700 }}>${price.toFixed(2)}</span>
                    <span className={`dp-pill ${feasible ? "dp-pill-positive" : "dp-pill-crimson"}`}>{feasible ? "slot passes" : "blocked"}</span>
                  </div>
                );
              })}
              </div>
            </>
          )}
        </Panel>
      </div>
    </div>
  );
}
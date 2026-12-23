"use client";

import { useMemo, useState } from "react";
import { Badge, PageHeading, Panel } from "../ui";
import type { ResearchSummary } from "../dashboard-shell";
import { apiPost } from "../../lib/api";

type ConditionalEffectResult = {
  status: "available" | "blocked";
  run_id: string;
  current_price: number;
  target_price: number;
  log_demand_effect: number | null;
  effect_interval: number[] | null;
  log_price_change: number | null;
  finite_shock_elasticity: number | null;
  model_version: string | null;
  warnings: string[];
};

const FITTED_CATEGORIES = ["BAG SNACKS", "COLD CEREAL", "FROZEN PIZZA", "ORAL HYGIENE PRODUCTS"];
const FITTED_SEGMENTS = ["MAINSTREAM", "UPSCALE", "VALUE", "__UNKNOWN__"];

export function ElasticityPage({ summary }: { summary: ResearchSummary | null }) {
  const [partition, setPartition] = useState("All");
  const [contrast, setContrast] = useState("All");
  const [shock, setShock] = useState<1 | 5>(5);
  const [currentPrice, setCurrentPrice] = useState("");
  const [targetPrice, setTargetPrice] = useState("");
  const [category, setCategory] = useState(FITTED_CATEGORIES[0]);
  const [segment, setSegment] = useState("VALUE");
  const [conditionalLoading, setConditionalLoading] = useState(false);
  const [conditionalError, setConditionalError] = useState("");
  const [conditionalResult, setConditionalResult] = useState<ConditionalEffectResult | null>(null);

  const all = useMemo(() => summary?.aggregate_results ?? [], [summary]);
  const rows = all.filter((row) =>
    (partition === "All" || row.partition === partition) &&
    (contrast === "All" || row.contrast === contrast)
  );

  const forest = useMemo(() => rows.length ? rows : all, [rows, all]);
  const logChange = Math.log1p(shock / 100);
  const validation = all.find((row) => row.partition === "validation" && row.contrast === `${shock}pct`) ?? all[0];
  const effect = validation ? validation.ate_effect : -0.0155986;
  const finiteResponse = logChange ? 100 * (Math.exp(effect) - 1) : 0;

  async function estimateConditionalEffect() {
    setConditionalError("");
    setConditionalResult(null);
    if (!currentPrice || !targetPrice || Number(currentPrice) <= 0 || Number(targetPrice) <= 0) {
      setConditionalError("Enter finite positive current and target prices.");
      return;
    }
    setConditionalLoading(true);
    try {
      const result = await apiPost<ConditionalEffectResult>("/api/v1/research/effect/conditional", {
        current_price: Number(currentPrice),
        target_price: Number(targetPrice),
        category,
        segment,
      });
      setConditionalResult(result);
    } catch (caught) {
      setConditionalError(caught instanceof Error ? caught.message : "Conditional DML inference failed.");
    } finally {
      setConditionalLoading(false);
    }
  }

  return (
    <div>
      <PageHeading
        eyebrow="Causal research"
        title="Elasticity research"
        description="Aggregate ATE forest, finite demand response and specification robustness."
        action={<Badge tone="warning">Causality not established</Badge>}
      />

      <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 12 }} className="stagger-in">
        <div className="dp-seg" aria-label="Partition filter">
          <span className="dp-seg-pill" />
          {["All", "validation", "holdout"].map((item) => (
            <button key={item} type="button" className={partition === item ? "active" : ""} onClick={() => setPartition(item)}>
              {item === "All" ? "All partitions" : item}
            </button>
          ))}
        </div>
        <div className="dp-seg" aria-label="Contrast filter">
          <span className="dp-seg-pill" />
          {["All", "1pct", "5pct"].map((item) => (
            <button key={item} type="button" className={contrast === item ? "active" : ""} onClick={() => setContrast(item)}>
              {item === "All" ? "All contrasts" : item}
            </button>
          ))}
        </div>
      </div>

      <div className="dp-grid-12" style={{ marginTop: 16 }}>
        <Panel title="Aggregate ATE elasticity forest" subtitle="95% confidence intervals" className="dp-col-7 dp-forest-panel" action={<Badge tone="accent">ATE</Badge>}>
          <svg viewBox="0 0 860 300" className="svg-chart" role="img" aria-label="Elasticity forest plot">
            {[-1.75,-1.65,-1.55,-1.45,-1.35].map((tick) => {
              const x = 170 + ((tick + 1.75) / 0.40) * 610;
              return <g key={tick}><line x1={x} y1="20" x2={x} y2="248" stroke="var(--chart-grid)" /><text x={x} y="274" textAnchor="middle" fill="var(--muted)" fontSize="9.5" fontFamily="var(--font-mono)">{tick.toFixed(2)}</text></g>;
            })}
            <line x1={170 + ((-1.567646 + 1.75)/0.40)*610} y1="14" x2={170 + ((-1.567646 + 1.75)/0.40)*610} y2="248" stroke="var(--accent)" strokeWidth="1" strokeDasharray="4 3" opacity=".7" />
            {forest.map((row, index) => {
              const y = 42 + index * 57;
              const mx = (value: number) => 170 + ((value + 1.75) / 0.40) * 610;
              const lo = row.ate_elasticity_interval?.[0] ?? row.ate_elasticity;
              const hi = row.ate_elasticity_interval?.[1] ?? row.ate_elasticity;
              const point = mx(row.ate_elasticity);
              const left = mx(lo);
              const right = mx(hi);
              return (
                <g key={`${row.partition}-${row.contrast}`}>
                  <text x="8" y={y + 4} fill="var(--ink)" fontSize="11" fontWeight="650">{row.partition} · {row.contrast}</text>
                  <line x1={left} y1={y} x2={right} y2={y} stroke={row.partition === "validation" ? "var(--accent)" : "var(--cobalt)"} strokeWidth="2.2" />
                  <line x1={left} y1={y-5} x2={left} y2={y+5} stroke={row.partition === "validation" ? "var(--accent)" : "var(--cobalt)"} strokeWidth="1.8" />
                  <line x1={right} y1={y-5} x2={right} y2={y+5} stroke={row.partition === "validation" ? "var(--accent)" : "var(--cobalt)"} strokeWidth="1.8" />
                  <circle cx={point} cy={y} r="5" fill="var(--bg-surface-solid)" stroke={row.partition === "validation" ? "var(--accent)" : "var(--cobalt)"} strokeWidth="2.2" />
                  <text x="790" y={y + 4} textAnchor="end" fill="var(--ink-2)" fontSize="10" fontFamily="var(--font-mono)">{row.ate_elasticity.toFixed(6)}</text>
                </g>
              );
            })}
          </svg>
        </Panel>

        <Panel title="Response conversion" subtitle="Linear elasticity → finite nonlinear response" className="dp-col-5">
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            {[
              ["Shock", `${shock >= 0 ? "+" : ""}${shock}%`],
              ["log(1+p)", logChange.toFixed(5)],
              ["ATE elasticity", validation?.ate_elasticity.toFixed(6) ?? "—"],
              ["Finite Δ demand", `${finiteResponse.toFixed(3)}%`],
            ].map(([label, value]) => (
              <div key={label} style={{ border: "1px solid var(--border)", borderRadius: "var(--radius-sm)", padding: 10, background: "var(--bg-canvas)" }}>
                <div style={{ fontSize: 9.5, color: "var(--muted)", textTransform: "uppercase", letterSpacing: ".06em" }}>{label}</div>
                <div className="mono" style={{ marginTop: 4, fontSize: 13, fontWeight: 700, color: "var(--accent)" }}>{value}</div>
              </div>
            ))}
          </div>
          <div style={{ marginTop: 14 }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5, color: "var(--ink-2)" }}>
              <span>Reported contrast</span><span className="mono" style={{ color: "var(--accent)", fontWeight: 700 }}>+{shock}%</span>
            </div>
            <div className="dp-seg" style={{ marginTop: 12 }} aria-label="Reported contrast selection">
              <button type="button" className={shock === 1 ? "active" : ""} onClick={() => setShock(1)}>+1%</button>
              <button type="button" className={shock === 5 ? "active" : ""} onClick={() => setShock(5)}>+5%</button>
            </div>
            <p style={{ marginTop: 10, color: "var(--muted)", fontSize: 11 }}>Only the reported +1% and +5% research contrasts are selectable. Arbitrary shock extrapolation is disabled; this selection is not a causal-readiness claim.</p>
          </div>
        </Panel>
      </div>

      <div style={{ marginTop: 16 }}>
        <Panel title="Live conditional DML contrast" subtitle="Uses the frozen LinearDML model and its paired fitted encoder. This is an observational estimate, not a causal recommendation." action={<Badge tone="warning">Causality not established</Badge>}>
          <div className="dp-grid-4" style={{ gap: 12 }}>
            <label><span className="field-label">Current price</span><input className="input mono" type="number" min=".01" step=".01" value={currentPrice} onChange={(event) => setCurrentPrice(event.target.value)} /></label>
            <label><span className="field-label">Target price</span><input className="input mono" type="number" min=".01" step=".01" value={targetPrice} onChange={(event) => setTargetPrice(event.target.value)} /></label>
            <label><span className="field-label">Product category</span><select className="input" value={category} onChange={(event) => setCategory(event.target.value)}>{FITTED_CATEGORIES.map((item) => <option key={item} value={item}>{item}</option>)}</select></label>
            <label><span className="field-label">Store segment</span><select className="input" value={segment} onChange={(event) => setSegment(event.target.value)}>{FITTED_SEGMENTS.map((item) => <option key={item} value={item}>{item === "__UNKNOWN__" ? "Unknown fitted bucket" : item}</option>)}</select></label>
          </div>
          <button type="button" className="dp-btn dp-btn-primary" style={{ width: "100%", marginTop: 14 }} disabled={conditionalLoading} onClick={estimateConditionalEffect}>
            {conditionalLoading ? "Estimating…" : "Estimate conditional DML contrast"}
          </button>
          {conditionalError && <p style={{ marginTop: 10, color: "var(--crimson)", fontSize: 12 }}>{conditionalError}</p>}
          {conditionalResult && (
            <div style={{ marginTop: 12, border: "1px solid var(--border)", borderRadius: "var(--radius-sm)", padding: 12 }}>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12, flexWrap: "wrap" }}>
                <Badge tone={conditionalResult.status === "available" ? "accent" : "warning"}>{conditionalResult.status === "available" ? "ESTIMATE AVAILABLE" : "ESTIMATE BLOCKED"}</Badge>
                <span className="mono" style={{ color: "var(--muted)", fontSize: 10 }}>Run {conditionalResult.run_id}</span>
              </div>
              {conditionalResult.status === "available" && (
                <div className="dp-grid-4" style={{ marginTop: 12, gap: 12 }}>
                  <div><div className="field-label">Log-demand effect</div><div className="mono" style={{ color: "var(--accent)" }}>{conditionalResult.log_demand_effect?.toFixed(6)}</div></div>
                  <div><div className="field-label">95% effect interval</div><div className="mono">{conditionalResult.effect_interval ? `[${conditionalResult.effect_interval[0].toFixed(6)}, ${conditionalResult.effect_interval[1].toFixed(6)}]` : "Unavailable"}</div></div>
                  <div><div className="field-label">Log-price change</div><div className="mono">{conditionalResult.log_price_change?.toFixed(6)}</div></div>
                  <div><div className="field-label">Finite-shock contrast ratio</div><div className="mono">{conditionalResult.finite_shock_elasticity == null ? "Identity contrast" : conditionalResult.finite_shock_elasticity.toFixed(6)}</div></div>
                </div>
              )}
              {conditionalResult.warnings.map((warning) => <p key={warning} style={{ marginTop: 7, color: "var(--amber)", fontSize: 11 }}>{warning}</p>)}
            </div>
          )}
        </Panel>
      </div>

      <div style={{ marginTop: 16 }}>
        <Panel title="Reported estimate register" subtitle="Full-precision Phase 6.6 ATE values; artifact provenance has not been independently verified" className="stagger-in">
        <div className="dp-table-wrap">
          <table className="dp-table">
            <thead><tr><th>Partition</th><th>Contrast</th><th>Mean elasticity</th><th>95% CI</th><th>n</th><th>Inference record</th><th>Provenance</th></tr></thead>
            <tbody>
              {forest.map((row) => (
                <tr key={`${row.partition}-${row.contrast}`}>
                  <td style={{ fontWeight: 650, textTransform: "capitalize" }}>{row.partition}</td>
                  <td className="mono">{row.contrast}</td>
                  <td className="mono" style={{ color: "var(--accent)", fontWeight: 650 }}>{row.ate_elasticity.toFixed(6)}</td>
                  <td className="mono" style={{ color: "var(--ink-2)" }}>{row.ate_elasticity_interval ? `[${row.ate_elasticity_interval[0].toFixed(6)}, ${row.ate_elasticity_interval[1].toFixed(6)}]` : "Unavailable"}</td>
                  <td className="mono">{row.evaluation_observations.toLocaleString()}</td>
                  <td><Badge tone={row.inference_available === "AVAILABLE" ? "neutral" : "crimson"}>{row.inference_available === "AVAILABLE" ? "REPORTED AVAILABLE" : "NOT AVAILABLE"}</Badge></td>
                  <td><Badge tone="warning">{row.provenance_status ?? "NOT VERIFIED"}</Badge></td>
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
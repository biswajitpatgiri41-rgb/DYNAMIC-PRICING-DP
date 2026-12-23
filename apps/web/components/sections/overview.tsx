"use client";

import { Badge, Metric, PageHeading, Panel } from "../ui";
import type { Health, Models, ResearchSummary } from "../dashboard-shell";

export function OverviewPage({ summary, health, models }: { summary: ResearchSummary | null; health: Health | null; models: Models | null }) {
  const population = summary?.population ?? {};
  const ate = summary?.aggregate_results ?? [];

  return (
    <div>
      <PageHeading
        eyebrow="Executive telemetry"
        title="Executive overview"
        description="Reported Phase 6.6 research results, artifact provenance and the current decision boundaries."
        action={<Badge tone="warning">Provenance incomplete</Badge>}
      />

      <div className="dp-gov stagger-in" style={{ marginBottom: 16 }}>
        <div>
          <strong>{health ? `Backend ${health.status} · ${health.mode === "demo" ? "DEMO" : "REGISTRY CONFIGURED"} mode` : "Backend status unavailable"}</strong>
          <span> · Models: {models ? models.models.filter((model) => model.status === "available").length : 0} available / {models?.models.length ?? 0} registered</span>
        </div>
        <Badge tone={health?.status === "healthy" ? "positive" : "danger"}>
          {health?.status ?? "unavailable"}
        </Badge>
      </div>

      <div className="dp-gov stagger-in">
        <div>
          <strong>Phase 6.6 results retained · artifact provenance not fully verified</strong>
          <span> Operating in <span className="mono" style={{ color: "var(--amber)", fontWeight: 700 }}>READ-ONLY</span> mode.</span>
          <span className="mono" style={{ color: "var(--crimson)", fontWeight: 700 }}> profit_recommendation_ready = false</span>
        </div>
        <Badge tone="crimson">no live pricing</Badge>
      </div>

      <div className="dp-grid-4 stagger-in" style={{ marginTop: 16 }}>
        {[
          ["DML population", (population.dml_rows ?? 524926).toLocaleString(), "Positive-sales rows", "accent"],
          ["Training", (population.training_rows ?? 364863).toLocaleString(), "Periods 0–108", "accent"],
          ["Validation", (population.validation_rows ?? 80507).toLocaleString(), "Periods 109–131", "neutral"],
          ["Exploratory holdout", (population.holdout_rows ?? 79556).toLocaleString(), "Periods 132–155", "neutral"],
        ].map(([label, value, detail, tone]) => (
          <Panel key={label as string} title="" subtitle="">
            <Metric label={label as string} value={value as string} detail={detail as string} tone={tone as "neutral" | "accent"} />
          </Panel>
        ))}
      </div>

      <div className="dp-grid-3" style={{ marginTop: 16 }}>
        {[
          ["Optimizer software", "PASS", "positive", "Source checks and isolated behavior probes pass."],
          ["Causal validity", "NOT ESTABLISHED", "warning", "Exchangeability, overlap and identification remain assumptions."],
          ["Business readiness", "NOT READY", "danger", "Unit cost, inventory and approvals are not verified."],
        ].map(([label, value, tone, detail]) => (
          <Panel key={label} title={label} subtitle={detail} action={<Badge tone={tone as "positive" | "warning" | "danger"}>{value}</Badge>}>
            <div style={{ height: 8, borderRadius: 99, background: "var(--border)", overflow: "hidden" }}>
              <div className="grow-x" style={{ height: "100%", width: tone === "positive" ? "100%" : tone === "warning" ? "44%" : "18%", background: tone === "positive" ? "var(--emerald)" : tone === "warning" ? "var(--amber)" : "var(--crimson)" }} />
            </div>
          </Panel>
        ))}
      </div>

      <div className="dp-grid-12" style={{ marginTop: 16 }}>
        <Panel title="Aggregate ATE elasticity" subtitle="Sourced 95% confidence intervals" className="dp-col-7">
          <div className="dp-table-wrap">
            <table className="dp-table">
              <thead><tr><th>Partition</th><th>Contrast</th><th>Mean elasticity</th><th>95% interval</th><th>n</th></tr></thead>
              <tbody>
                {ate.map((row) => (
                  <tr key={`${row.partition}-${row.contrast}`}>
                    <td style={{ fontWeight: 650, textTransform: "capitalize" }}>{row.partition}</td>
                    <td className="mono">{row.contrast}</td>
                    <td className="mono" style={{ color: "var(--accent)", fontWeight: 700 }}>{row.ate_elasticity.toFixed(6)}</td>
                    <td className="mono" style={{ color: "var(--ink-2)" }}>{row.ate_elasticity_interval ? `[${row.ate_elasticity_interval[0].toFixed(6)}, ${row.ate_elasticity_interval[1].toFixed(6)}]` : "Unavailable"}</td>
                    <td className="mono" style={{ color: "var(--muted)" }}>{row.evaluation_observations.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>

        <Panel title="Chronological partition" subtitle="156 positive-sales periods" className="dp-col-5">
          <svg viewBox="0 0 520 120" className="svg-chart" role="img" aria-label="Chronological partition timeline">
            <line x1="20" y1="24" x2="500" y2="24" stroke="var(--border-strong)" strokeWidth="1.5" />
            <rect className="grow-x" x="20" y="36" width="344" height="42" rx="5" fill="var(--accent)" fillOpacity=".72" />
            <text x="192" y="61" textAnchor="middle" fill="#030712" fontSize="11" fontFamily="var(--font-mono)" fontWeight="700">TRAIN 0–108</text>
            <rect className="grow-x" x="366" y="36" width="71" height="42" rx="5" fill="var(--cobalt)" fillOpacity=".82" />
            <text x="402" y="61" textAnchor="middle" fill="#030712" fontSize="10" fontFamily="var(--font-mono)" fontWeight="700">VAL</text>
            <rect className="grow-x" x="439" y="36" width="61" height="42" rx="5" fill="var(--amber)" fillOpacity=".84" />
            <text x="469" y="61" textAnchor="middle" fill="#030712" fontSize="9" fontFamily="var(--font-mono)" fontWeight="700">HOLD</text>
            {[0,109,132,155].map((t) => (
              <g key={t}>
                <line x1={20 + (t / 155) * 480} y1="82" x2={20 + (t / 155) * 480} y2="90" stroke="var(--border-strong)" />
                <text x={20 + (t / 155) * 480} y="106" textAnchor="middle" fill="var(--muted)" fontSize="9.5" fontFamily="var(--font-mono)">t={t}</text>
              </g>
            ))}
          </svg>
        </Panel>
      </div>

      <div style={{ marginTop: 16 }}>
        <Panel title="Research limitations" subtitle="Application governance boundary" className="stagger-in">
          <p style={{ fontSize: 12.5, color: "var(--ink-2)", lineHeight: 1.7 }}>
            Observational DML does not prove causal validity. The holdout is exploratory, not a second untouched confirmatory test. No real demand model or external business inputs are mounted locally.
          </p>
        </Panel>
      </div>
    </div>
  );
}

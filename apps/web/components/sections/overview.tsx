"use client";

import { Badge, Metric, PageHeading, Panel } from "../ui";
import type { Health, Models, ResearchSummary } from "../dashboard-shell";

const DEMAND_BACKTEST = {
  observations: 73_266,
  mae: { model: 5.883048790618641, baseline: 7.916974 },
  rmse: { model: 12.980374429363012, baseline: 21.152011 },
  actualMean: 18.89603636065842,
  predictedMean: 17.169035898085024,
  meanBias: -1.7270004625733972,
};

function DemandBenchmarkChart() {
  const plotLeft = 142;
  const plotWidth = 350;
  const maxValue = 25;
  const x = (value: number) => plotLeft + (value / maxValue) * plotWidth;
  const ticks = [0, 5, 10, 15, 20, 25];
  const groups = [
    { label: "MAE", y: 58, values: DEMAND_BACKTEST.mae },
    { label: "RMSE", y: 132, values: DEMAND_BACKTEST.rmse },
  ];

  return (
    <div>
      <svg viewBox="0 0 540 208" className="svg-chart" role="img" aria-label="LightGBM test error compared with the previous-week baseline. Lower is better for both MAE and RMSE.">
        {ticks.map((tick) => (
          <g key={tick}>
            <line x1={x(tick)} y1="28" x2={x(tick)} y2="174" stroke="var(--chart-grid)" strokeWidth="1" />
            <text x={x(tick)} y="193" textAnchor="middle" fill="var(--muted)" fontSize="10" fontFamily="var(--font-mono)">{tick}</text>
          </g>
        ))}
        {groups.map((group) => (
          <g key={group.label}>
            <text x="12" y={group.y + 17} fill="var(--ink)" fontSize="12" fontWeight="750">{group.label}</text>
            <text x="76" y={group.y + 3} fill="var(--muted)" fontSize="9" fontFamily="var(--font-mono)">MODEL</text>
            <text x="76" y={group.y + 27} fill="var(--muted)" fontSize="9" fontFamily="var(--font-mono)">BASELINE</text>
            <rect x={plotLeft} y={group.y - 8} width={x(group.values.model) - plotLeft} height="14" rx="3" fill="var(--accent)" />
            <rect x={plotLeft} y={group.y + 16} width={x(group.values.baseline) - plotLeft} height="14" rx="3" fill="var(--ink-2)" opacity=".52" />
            <text x={x(group.values.model) + 7} y={group.y + 3} fill="var(--ink)" fontSize="10" fontWeight="700" fontFamily="var(--font-mono)">{group.values.model.toFixed(2)}</text>
            <text x={x(group.values.baseline) + 7} y={group.y + 27} fill="var(--ink-2)" fontSize="10" fontWeight="650" fontFamily="var(--font-mono)">{group.values.baseline.toFixed(2)}</text>
          </g>
        ))}
        <text x="317" y="14" textAnchor="middle" fill="var(--muted)" fontSize="9" fontFamily="var(--font-mono)">ERROR · UNITS</text>
      </svg>
      <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "space-between", gap: 8, marginTop: 4 }}>
        <span style={{ color: "var(--muted)", fontSize: 10 }}>Same held-out sample · {DEMAND_BACKTEST.observations.toLocaleString()} rows</span>
        <span className="mono" style={{ color: "var(--emerald)", fontSize: 10, fontWeight: 750 }}>MAE −{((1 - DEMAND_BACKTEST.mae.model / DEMAND_BACKTEST.mae.baseline) * 100).toFixed(1)}% · RMSE −{((1 - DEMAND_BACKTEST.rmse.model / DEMAND_BACKTEST.rmse.baseline) * 100).toFixed(1)}%</span>
      </div>
    </div>
  );
}

function DemandCalibrationChart() {
  const plotLeft = 132;
  const plotWidth = 300;
  const maxValue = 22;
  const x = (value: number) => plotLeft + (value / maxValue) * plotWidth;
  const values = [
    { label: "ACTUAL MEAN", value: DEMAND_BACKTEST.actualMean, color: "var(--ink-2)" },
    { label: "PREDICTED MEAN", value: DEMAND_BACKTEST.predictedMean, color: "var(--accent)" },
  ];

  return (
    <div>
      <svg viewBox="0 0 470 176" className="svg-chart" role="img" aria-label="Actual mean demand is higher than the model predicted mean demand on the held-out test set.">
        {[0, 5, 10, 15, 20].map((tick) => (
          <g key={tick}>
            <line x1={x(tick)} y1="22" x2={x(tick)} y2="132" stroke="var(--chart-grid)" />
            <text x={x(tick)} y="151" textAnchor="middle" fill="var(--muted)" fontSize="9" fontFamily="var(--font-mono)">{tick}</text>
          </g>
        ))}
        {values.map((item, index) => {
          const y = 45 + index * 50;
          return (
            <g key={item.label}>
              <text x="8" y={y + 4} fill="var(--ink-2)" fontSize="9" fontWeight="750" fontFamily="var(--font-mono)">{item.label}</text>
              <rect x={plotLeft} y={y - 10} width={x(item.value) - plotLeft} height="18" rx="3" fill={item.color} opacity={index === 0 ? ".56" : "1"} />
              <text x={x(item.value) + 7} y={y + 4} fill="var(--ink)" fontSize="10" fontWeight="750" fontFamily="var(--font-mono)">{item.value.toFixed(2)}</text>
            </g>
          );
        })}
        <text x="282" y="169" textAnchor="middle" fill="var(--muted)" fontSize="9" fontFamily="var(--font-mono)">MEAN UNITS · TEST SET</text>
      </svg>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap", marginTop: 3 }}>
        <span style={{ color: "var(--muted)", fontSize: 10 }}>DP_04 saved replay · {DEMAND_BACKTEST.observations.toLocaleString()} observations</span>
        <span className="mono" style={{ color: "var(--amber)", fontSize: 10, fontWeight: 750 }}>BIAS {DEMAND_BACKTEST.meanBias.toFixed(2)} units</span>
      </div>
      <p style={{ margin: "9px 0 0", color: "var(--ink-2)", fontSize: 10.5, lineHeight: 1.55 }}>
        Negative prediction bias means the model underpredicts average demand in this test sample. This is a diagnostic, not a correction or a new model fit.
      </p>
    </div>
  );
}

function ElasticityForestPlot({ rows }: { rows: ResearchSummary["aggregate_results"] }) {
  const validRows = rows.filter((row) => Number.isFinite(row.ate_elasticity));
  if (validRows.length === 0) {
    return <p style={{ color: "var(--muted)", fontSize: 11 }}>No aggregate elasticity estimates are available from the research API.</p>;
  }

  const intervalValues = validRows.flatMap((row) => {
    const interval = row.ate_elasticity_interval;
    return interval && interval.length >= 2 && interval.every(Number.isFinite)
      ? [interval[0], interval[1], row.ate_elasticity]
      : [row.ate_elasticity];
  });
  const rawMin = Math.min(0, ...intervalValues);
  const rawMax = Math.max(0, ...intervalValues);
  const padding = Math.max((rawMax - rawMin) * 0.12, 0.08);
  const minValue = rawMin - padding;
  const maxValue = rawMax + padding;
  const plotLeft = 250;
  const plotWidth = 330;
  const top = 28;
  const rowHeight = 36;
  const height = top + validRows.length * rowHeight + 34;
  const x = (value: number) => plotLeft + ((value - minValue) / (maxValue - minValue)) * plotWidth;
  const ticks = Array.from({ length: 5 }, (_, index) => minValue + ((maxValue - minValue) * index) / 4);

  return (
    <svg viewBox={`0 0 600 ${height}`} className="svg-chart" role="img" aria-label="Forest plot of aggregate average treatment effect elasticity estimates with reported 95 percent confidence intervals.">
      {ticks.map((tick, index) => (
        <g key={index}>
          <line x1={x(tick)} y1="18" x2={x(tick)} y2={height - 28} stroke={Math.abs(tick) < 1e-8 ? "var(--border-strong)" : "var(--chart-grid)"} strokeWidth={Math.abs(tick) < 1e-8 ? 1.6 : 1} strokeDasharray={Math.abs(tick) < 1e-8 ? "4 3" : undefined} />
          <text x={x(tick)} y={height - 8} textAnchor="middle" fill="var(--muted)" fontSize="9" fontFamily="var(--font-mono)">{tick.toFixed(2)}</text>
        </g>
      ))}
      {validRows.map((row, index) => {
        const y = top + index * rowHeight + 7;
        const interval = row.ate_elasticity_interval;
        const hasInterval = Boolean(interval && interval.length >= 2 && interval.every(Number.isFinite));
        const low = hasInterval ? Math.min(interval![0], interval![1]) : row.ate_elasticity;
        const high = hasInterval ? Math.max(interval![0], interval![1]) : row.ate_elasticity;
        const label = `${row.partition} · ${row.contrast}`;
        return (
          <g key={`${row.partition}-${row.contrast}`}>
            <text x="8" y={y + 4} fill="var(--ink-2)" fontSize="10" fontWeight="650">{label.length > 36 ? `${label.slice(0, 33)}…` : label}</text>
            {hasInterval && <line x1={x(low)} y1={y} x2={x(high)} y2={y} stroke="var(--accent)" strokeWidth="2.4" strokeLinecap="round" />}
            {hasInterval && <line x1={x(low)} y1={y - 5} x2={x(low)} y2={y + 5} stroke="var(--accent)" strokeWidth="1.4" />}
            {hasInterval && <line x1={x(high)} y1={y - 5} x2={x(high)} y2={y + 5} stroke="var(--accent)" strokeWidth="1.4" />}
            <circle cx={x(row.ate_elasticity)} cy={y} r="4.5" fill="var(--accent)" stroke="var(--bg-surface)" strokeWidth="1.5" />
            <text x="594" y={y + 3.5} textAnchor="end" fill="var(--ink)" fontSize="9" fontWeight="700" fontFamily="var(--font-mono)">{row.ate_elasticity.toFixed(3)}</text>
          </g>
        );
      })}
    </svg>
  );
}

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

      <div className="dp-grid-12" style={{ marginTop: 16 }}>
        <Panel title="Demand model benchmark" subtitle="Held-out test comparison · lower error is better" className="dp-col-7" action={<Badge tone="positive">LightGBM outperforms baseline</Badge>}>
          <DemandBenchmarkChart />
        </Panel>
        <Panel title="Mean-demand calibration" subtitle="Observed versus predicted mean in the saved test replay" className="dp-col-5" action={<Badge tone="warning">Underprediction signal</Badge>}>
          <DemandCalibrationChart />
        </Panel>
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
          <div style={{ marginBottom: 12 }}>
            <ElasticityForestPlot rows={ate} />
          </div>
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
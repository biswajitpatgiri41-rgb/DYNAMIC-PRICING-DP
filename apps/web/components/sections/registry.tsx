"use client";

import { useState } from "react";
import { Badge, PageHeading, Panel } from "../ui";
import type { Models } from "../dashboard-shell";

export function RegistryPage({ models }: { models: Models | null }) {
  const [filter, setFilter] = useState("All");
  const [selected, setSelected] = useState("dml_orig");
  const [copied, setCopied] = useState("");
  const hashRecords = [
    ["Phase 6.6 External Verification CSV", "c910c087eacc2fe6d80940505f8535a0260f6e9c64616cf3a97e662905f19000", "MATCH_REPORTED"],
    ["Phase 6.6 External Verification JSON", "Independent provenance unresolved; digest withheld", "NOT_VERIFIED"],
  ];

  const groups: Record<string, string[]> = {
    lgbm_demand: ["lightgbm_demand.joblib", "Standalone"],
    original: ["linear_dml.joblib", "dml_effect_modifier_encoder.joblib"],
    experimental: ["experimental_linear_dml.joblib", "experimental_modifier_encoder.joblib"],
  };
  const artifactRecords = models?.models ?? [];
  const selectedName = artifactRecords.find((record) => record.name === selected)?.name
    ?? artifactRecords.find((record) =>
      (selected === "dml_orig" && record.role === "original_dml") ||
      (selected === "enc_orig" && record.role === "original_modifier_encoder") ||
      (selected === "dml_exp" && record.role === "experimental_dml") ||
      (selected === "enc_exp" && record.role === "experimental_modifier_encoder") ||
      (selected === "lightgbm_demand.joblib" && record.role === "demand_forecasting")
    )?.name
    ?? artifactRecords[0]?.name;
  const selectedRecord = artifactRecords.find((record) => record.name === selectedName);
  const groupMatch = (record: (typeof artifactRecords)[number]) => {
    if (filter === "All") return true;
    if (filter === "Demand") return record.role === "demand_forecasting";
    if (filter === "Original DML") return record.role.includes("original") || record.role === "original_modifier_encoder";
    if (filter === "Experimental DML") return record.role.includes("experimental");
    return true;
  };
  const filteredRecords = artifactRecords.filter(groupMatch);

  return (
    <div>
      <PageHeading
        eyebrow="Provenance"
        title="Model registry & audit"
        description="Runtime compatibility and independent artifact provenance are reported separately."
        action={<Badge tone={models?.mode === "real" ? "warning" : "neutral"}>{models?.mode === "real" ? "REGISTRY CONFIGURED" : "DEMO MODE"}</Badge>}
      />

      <Panel title="Phase 6.6 provenance status" subtitle="Current release evidence; historical recovery counts are not treated as current verification" action={<Badge tone="warning">INCOMPLETE</Badge>}>
        <div className="dp-grid-3">
          {[
            ["CSV", "Hash match reported", "Previous release report recorded a matching digest"],
            ["JSON", "NOT VERIFIED", "Documented and calculated digests differ"],
            ["DRIVE", "NOT VERIFIED", "Hosted Colab read-back evidence is not confirmed"],
          ].map(([label, title, detail]) => (
            <button key={label} type="button" className="dp-step">
              <span className="mono dp-step-label">{label}</span>
              <strong>{title}</strong>
              <span>{detail}</span>
            </button>
          ))}
        </div>
      </Panel>

      <div className="dp-grid-12" style={{ marginTop: 16 }}>
        <Panel title="Artifact isolation topology" subtitle="Original and experimental pairs never cross" className="dp-col-7">
          <svg viewBox="0 0 860 175" className="svg-chart" role="img" aria-label="Artifact topology">
            <rect x="8" y="10" width="270" height="154" rx="10" fill="var(--bg-canvas)" stroke="var(--accent)" strokeOpacity=".5" />
            <text x="22" y="30" fill="var(--accent)" fontSize="10" fontWeight="700" fontFamily="var(--font-mono)">ORIGINAL DML PAIR</text>
            {groups.original.map((name, index) => (
              <g key={name} onClick={() => setSelected(name)}>
                <rect x="22" y={42 + index * 70} width="242" height="36" rx="6" fill="var(--bg-elevated)" stroke={selected === name ? "var(--accent)" : "var(--border-strong)"} />
                <text x="34" y={64 + index * 70} fill="var(--ink)" fontSize="10" fontFamily="var(--font-mono)">{name}</text>
              </g>
            ))}
            <line x1="308" y1="6" x2="308" y2="168" stroke="var(--crimson)" strokeWidth="2" strokeDasharray="5 4" />
            <rect x="280" y="74" width="56" height="26" rx="5" fill="var(--crimson-soft)" stroke="var(--crimson)" />
            <text x="308" y="90" textAnchor="middle" fill="var(--crimson)" fontSize="8.5" fontWeight="700" fontFamily="var(--font-mono)">BLOCK</text>
            <rect x="338" y="10" width="286" height="154" rx="10" fill="var(--bg-canvas)" stroke="var(--cobalt)" strokeOpacity=".5" />
            <text x="352" y="30" fill="var(--cobalt)" fontSize="10" fontWeight="700" fontFamily="var(--font-mono)">EXPERIMENTAL AUDITED-V2 PAIR</text>
            {groups.experimental.map((name, index) => (
              <g key={name} onClick={() => setSelected(name)}>
                <rect x="352" y={42 + index * 70} width="258" height="36" rx="6" fill="var(--bg-elevated)" stroke={selected === name ? "var(--cobalt)" : "var(--border-strong)"} />
                <text x="364" y={64 + index * 70} fill="var(--ink)" fontSize="10" fontFamily="var(--font-mono)">{name}</text>
              </g>
            ))}
            <rect x="646" y="38" width="206" height="98" rx="10" fill="var(--bg-canvas)" stroke="var(--border-strong)" />
            <text x="660" y="60" fill="var(--muted)" fontSize="10" fontWeight="700" fontFamily="var(--font-mono)">STANDALONE DEMAND</text>
            <g onClick={() => setSelected("lightgbm_demand.joblib")}>
              <rect x="660" y="76" width="178" height="38" rx="6" fill="var(--bg-elevated)" stroke={selected === "lightgbm_demand.joblib" ? "var(--accent)" : "var(--border-strong)"} />
              <text x="672" y="99" fill="var(--ink)" fontSize="10.5" fontFamily="var(--font-mono)">lightgbm_demand.joblib</text>
            </g>
          </svg>
        </Panel>

        <Panel title="Selected artifact" subtitle="Registry inspection" className="dp-col-5">
          <div className="mono" style={{ color: "var(--accent)", fontWeight: 700, wordBreak: "break-word" }}>{selectedRecord?.name ?? selected}</div>
          <div style={{ marginTop: 14, display: "grid", gap: 8 }}>
            {[
              ["Status", selectedRecord?.status ?? "missing"],
              ["Role", selectedRecord?.role ?? "unavailable"],
              ["Local SHA256", selectedRecord?.sha256 ?? "Not available"],
              ["Size", selectedRecord?.size_bytes == null ? "Not available" : `${selectedRecord.size_bytes.toLocaleString()} bytes`],
              ["Pairing", selectedRecord?.paired_artifact ?? "Standalone"],
              ["Pair verification", selectedRecord?.pair_verification ?? "blocked"],
              ["Compatibility", selectedRecord?.compatibility ?? "unverified"],
              ["Inference readiness", selectedRecord?.inference_ready ?? "BLOCKED"],
              ["Hash verification", selectedRecord?.hash_verified ?? "UNVERIFIED"],
            ].map(([label, value]) => (
              <div key={label} style={{ display: "flex", justifyContent: "space-between", gap: 12, borderBottom: "1px solid var(--border)", paddingBottom: 8 }}>
                <span style={{ color: "var(--muted)", fontSize: 11 }}>{label}</span>
                <span className="mono" style={{ fontSize: 10.5, textAlign: "right" }}>{value}</span>
              </div>
            ))}
          </div>
        </Panel>
      </div>

      <div style={{ marginTop: 16 }}>
      <Panel title="Registered artifacts" subtitle="Locally unavailable artifacts remain explicitly missing" className="stagger-in">
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 10, gap: 12 }}>
          <div className="dp-seg">
            <span className="dp-seg-pill" />
            {["All", "Demand", "Original DML", "Experimental DML"].map((item) => (
              <button key={item} type="button" className={filter === item ? "active" : ""} onClick={() => setFilter(item)}>{item}</button>
            ))}
          </div>
        </div>
        <div className="dp-table-wrap">
          <table className="dp-table">
            <thead><tr><th>Artifact</th><th>Role</th><th>Pair</th><th>Status</th><th>SHA256</th></tr></thead>
            <tbody>
              {filteredRecords.map((record) => (
                <tr key={record.name} onClick={() => setSelected(record.name)} style={{ cursor: "pointer" }}>
                  <td className="mono" style={{ color: "var(--accent)", fontWeight: 650 }}>{record.name}</td>
                  <td>{record.role}</td>
                  <td className="mono" style={{ color: "var(--muted)" }}>{record.paired_artifact ?? "—"}</td>
                  <td><Badge tone={record.inference_ready === "READY" ? (record.hash_verified === "HASH_VERIFIED" ? "accent" : "warning") : "crimson"}>{record.inference_ready === "READY" ? (record.hash_verified === "HASH_VERIFIED" ? "ready · trusted" : "ready · trust pending") : record.status}</Badge></td>
                  <td className="mono" style={{ color: "var(--muted)" }}>{record.sha256 ? `${record.sha256.slice(0,16)}…` : "Not available"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
      </div>

      <div style={{ marginTop: 16 }}>
      <Panel title="Manifest hash provenance" subtitle="CSV match is reported; JSON provenance remains unresolved" className="stagger-in">
        <div className="dp-table-wrap">
          <table className="dp-table">
            <thead><tr><th>Artifact / manifest</th><th>Class</th><th>SHA-256 digest</th><th>Action</th></tr></thead>
            <tbody>
              {hashRecords.map(([label, hash, tag]) => (
                <tr key={hash}>
                  <td>{label}</td>
                <td><Badge tone={tag === "MATCH_REPORTED" ? "warning" : "danger"}>{tag}</Badge></td>
                  <td className="mono" style={{ fontSize: 10.5, color: "var(--ink-2)" }}>{hash}</td>
                  <td>{tag === "MATCH_REPORTED" ? <button type="button" className="dp-btn" onClick={async () => { try { await navigator.clipboard.writeText(hash); setCopied(hash); } catch { setCopied(""); } }}>{copied === hash ? "Copied" : "Copy"}</button> : <span className="mono" style={{ color: "var(--muted)" }}>Unavailable</span>}</td>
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

"use client";

import { useEffect, useRef, useState } from "react";
import {
  Archive,
  ChevronLeft,
  ChevronRight,
  FlaskConical,
  Gauge,
  LayoutDashboard,
  Menu,
  Moon,
  RotateCcw,
  RefreshCw,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  X,
  Sun,
} from "lucide-react";
import { apiGet } from "../lib/api";
import { OverviewPage } from "./sections/overview";
import { ForecastPage } from "./sections/forecast";
import { ElasticityPage } from "./sections/elasticity";
import { SupportPage } from "./sections/support";
import { ScenarioPage } from "./sections/scenario";
import { RegistryPage } from "./sections/registry";

export type SectionId = "overview" | "forecast" | "elasticity" | "support" | "scenario" | "registry";
type Theme = "dark" | "light" | "system";
type MotionMode = "full" | "subtle" | "reduced";

export type Health = { status: "healthy" | "degraded"; mode: "demo" | "real"; profit_recommendation_ready: boolean; message: string };
export type ResearchSummary = {
  verified: boolean;
  profit_recommendation_ready: boolean;
  causal_validity: "NOT_ESTABLISHED";
  business_readiness: "NOT_READY";
  optimizer_software: "PASS";
  population: Record<string, number>;
  aggregate_results: Array<{
    partition: string;
    contrast: string;
    ate_effect: number;
    ate_elasticity: number;
    ate_effect_interval: number[] | null;
    ate_elasticity_interval: number[] | null;
    inference_available: "AVAILABLE" | "NOT_AVAILABLE";
    evaluation_observations: number;
    provenance_status?: "NOT_INDEPENDENTLY_VERIFIED" | "VERIFIED";
  }>;
  provenance: Record<string, string>;
  limitations: string[];
};
export type Models = {
  mode: "demo" | "real";
  profit_recommendation_ready: boolean;
  models: Array<{
    name: string;
    role: string;
    status: "available" | "missing" | "unverified";
    sha256: string | null;
    size_bytes: number | null;
    paired_artifact: string | null;
    path: string | null;
    pair_verification: string;
    compatibility: string;
    expected_sha256: string | null;
    manifest_integrity: string;
    present: string;
    readable: string;
    hash_verified: string;
    pair_verified: string;
    compatible: string;
    inference_ready: string;
    warnings: string[];
  }>;
  warnings: string[];
};

const navigation = [
  { id: "overview", label: "Overview", title: "Executive Telemetry & Lineage", icon: LayoutDashboard },
  { id: "forecast", label: "Demand Forecast", title: "Predictive Contract & Bias Curve", icon: Gauge },
  { id: "elasticity", label: "Elasticity Research", title: "ATE Forest, Finite Response & Robustness", icon: FlaskConical },
  { id: "support", label: "Support Diagnostics", title: "Screening Gauges & Rule Simulator", icon: ShieldCheck },
  { id: "scenario", label: "Scenario Lab", title: "Constraint Feasibility & Audit Trail", icon: SlidersHorizontal },
  { id: "registry", label: "Model Registry", title: "Artifact Topology & SHA-256 Vault", icon: Archive },
] as const;

export function DashboardShell() {
  const [active, setActive] = useState<SectionId>("overview");
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [summary, setSummary] = useState<ResearchSummary | null>(null);
  const [models, setModels] = useState<Models | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [authConfig, setAuthConfig] = useState<{authentication_required:boolean; provider:string|null; issuer_configured:boolean; authorize_url?:string; client_id?:string; redirect_uri?:string}|null>(null);
  const [identity, setIdentity] = useState<{authenticated:boolean; role:string|null}|null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [theme, setTheme] = useState<Theme>("dark");
  const [themeOpen, setThemeOpen] = useState(false);
  const [motion, setMotion] = useState<MotionMode>("full");
  const [commandOpen, setCommandOpen] = useState(false);
  const [commandQuery, setCommandQuery] = useState("");
  const [commandIndex, setCommandIndex] = useState(0);
  const [toast, setToast] = useState("");
  const navRef = useRef<HTMLElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    // Remove bearer tokens left by the previous SPA-auth implementation.
    // The current BFF session is HttpOnly and is never copied into JS storage.
    sessionStorage.removeItem("dp_access_token");
    sessionStorage.removeItem("dp_oidc_state");
    sessionStorage.removeItem("dp_oidc_verifier");
    refreshApplicationState();
  }, []);

  async function refreshApplicationState() {
    setLoading(true);
    setError("");
    try {
      const [h, auth] = await Promise.all([
        apiGet<Health>("/api/v1/health"),
        apiGet<{authentication_required:boolean; provider:string|null; issuer_configured:boolean}>("/api/v1/auth/config"),
      ]);
      setHealth(h);
      setAuthConfig(auth);

      if (auth.authentication_required) {
        try {
          const me = await apiGet<{authenticated:boolean; role:string|null}>("/api/v1/auth/me");
          if (!me.authenticated) throw new Error("Authentication required");
          setIdentity(me);
        } catch {
          setIdentity({ authenticated: false, role: null });
          setSummary(null);
          setModels(null);
          return;
        }
      } else {
        setIdentity({ authenticated: false, role: null });
      }

      const [s, m] = await Promise.all([
        apiGet<ResearchSummary>("/api/v1/research/summary"),
        apiGet<Models>("/api/v1/models"),
      ]);
      setSummary(s);
      setModels(m);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Unable to reach API");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    const savedTheme = localStorage.getItem("dp_theme") as Theme | null;
    const nextTheme = savedTheme ?? "dark";
    applyTheme(nextTheme);

  }, []);

  useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setCommandOpen(true);
        setCommandQuery("");
        setCommandIndex(0);
      }
      if (event.key === "Escape") setCommandOpen(false);
      if (commandOpen) {
        if (event.key === "ArrowDown") {
          event.preventDefault();
          setCommandIndex((value) => Math.min(commandMatches.length - 1, value + 1));
        }
        if (event.key === "ArrowUp") setCommandIndex((value) => Math.max(0, value - 1));
        if (event.key === "Enter") {
          event.preventDefault();
          runCommand(commandIndex);
        }
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  });

  useEffect(() => {
    if (motion === "reduced") return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    let frame = 0;
    const nodes = Array.from({ length: 42 }, () => ({
      x: Math.random() * window.innerWidth,
      y: Math.random() * window.innerHeight,
      vx: (Math.random() - 0.5) * 0.24,
      vy: (Math.random() - 0.5) * 0.24,
      r: 1.2 + Math.random(),
    }));
    const draw = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.width !== window.innerWidth * dpr || canvas.height !== window.innerHeight * dpr) {
        canvas.width = window.innerWidth * dpr;
        canvas.height = window.innerHeight * dpr;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }
      ctx.clearRect(0, 0, window.innerWidth, window.innerHeight);
      const dark = document.documentElement.dataset.theme !== "light";
      ctx.fillStyle = dark ? "rgba(56,189,248,.08)" : "rgba(2,132,199,.09)";
      for (let x = 32; x < window.innerWidth; x += 64) {
        for (let y = 32; y < window.innerHeight; y += 64) ctx.fillRect(x, y, 1.5, 1.5);
      }
      for (let i = 0; i < nodes.length; i++) {
        const n = nodes[i];
        if (motion === "full") {
          n.x += n.vx; n.y += n.vy;
          if (n.x < 0 || n.x > window.innerWidth) n.vx *= -1;
          if (n.y < 0 || n.y > window.innerHeight) n.vy *= -1;
        }
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
        ctx.fillStyle = dark ? "rgba(56,189,248,.38)" : "rgba(3,105,161,.28)";
        ctx.fill();
      }
      frame = requestAnimationFrame(draw);
    };
    draw();
    return () => cancelAnimationFrame(frame);
  }, [motion, theme]);

  const activeLabel = navigation.find((item) => item.id === active)?.title ?? "Executive Telemetry";

  const commands = [
    ...navigation.map((item) => ({ group: "View", label: item.label, run: () => selectSection(item.id) })),
    { group: "Theme", label: "Switch to Dark Theme", run: () => applyTheme("dark") },
    { group: "Theme", label: "Switch to Light Theme", run: () => applyTheme("light") },
    { group: "Theme", label: "Use System Theme", run: () => applyTheme("system") },
    { group: "Motion", label: "Cycle FX Mode", run: () => cycleMotion() },
  ];

  const commandMatches = commands.filter((item) => `${item.group} ${item.label}`.toLowerCase().includes(commandQuery.toLowerCase()));

  function applyTheme(next: Theme) {
    setTheme(next);
    localStorage.setItem("dp_theme", next);
    let resolved = next;
    if (next === "system") {
      localStorage.removeItem("dp_theme");
      resolved = window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    }
    const root = document.documentElement;
    if (document.startViewTransition) {
      document.startViewTransition(() => { root.dataset.theme = resolved; });
    } else {
      root.dataset.theme = resolved;
    }
  }

  function cycleMotion() {
    const order: MotionMode[] = ["full", "subtle", "reduced"];
    const next = order[(order.indexOf(motion) + 1) % order.length];
    setMotion(next);
    localStorage.setItem("dp_motion", next);
    setToast(`Motion mode: ${next.toUpperCase()}`);
  }

  function selectSection(id: SectionId) {
    setActive(id);
    setMobileOpen(false);
  }

  function runCommand(index: number) {
    const item = commandMatches[index];
    if (!item) return;
    setCommandOpen(false);
    item.run();
  }

  function beginSignIn() {
    if (!authConfig?.provider) {
      setToast("OIDC provider is not configured.");
      return;
    }
    // OIDC state, PKCE verifier, token exchange and session cookie are handled
    // server-side by the Next.js BFF. No access token is exposed to browser JS.
    // eslint-disable-next-line @next/next/no-location-assign-relative-destination
    window.location.assign("/api/auth/login");
  }

  async function signOut() {
    try {
      await fetch("/api/auth/logout", { method: "POST", credentials: "same-origin" });
    } catch {
      // The server cookie expires independently; keep the local UI signed out.
    }
    setIdentity({ authenticated: false, role: null });
    setToast("Signed out.");
  }

  async function exportJson() {
    try {
      const payload = await apiGet<ResearchSummary>("/api/v1/research/summary");
      const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "dynamic_pricing_research_summary.json";
      link.click();
      URL.revokeObjectURL(url);
      setToast("Research summary exported");
    } catch (caught) {
      setToast(caught instanceof Error ? caught.message : "JSON export blocked");
    }
  }

  async function exportCsv() {
    try {
      const payload = await apiGet<ResearchSummary>("/api/v1/research/summary");
      const rows = payload.aggregate_results;
      const csv = ["partition,contrast,effect,elasticity,interval_low,interval_high,n",
        ...rows.map((row) => [row.partition,row.contrast,row.ate_effect,row.ate_elasticity,row.ate_elasticity_interval?.[0] ?? "",row.ate_elasticity_interval?.[1] ?? "",row.evaluation_observations].join(","))].join("\n");
      const blob = new Blob([csv], { type: "text/csv" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "dynamic_pricing_ate_register.csv";
      link.click();
      URL.revokeObjectURL(url);
      setToast("ATE CSV exported");
    } catch (caught) {
      setToast(caught instanceof Error ? caught.message : "CSV export blocked");
    }
  }

  useEffect(() => {
    if (!toast) return;
    const timer = window.setTimeout(() => setToast(""), 2600);
    return () => window.clearTimeout(timer);
  }, [toast]);

  const sidebar = (
    <aside className={`dp-sidebar ${collapsed ? "collapsed" : ""} ${mobileOpen ? "mobile-open" : ""}`}>
      <div className="dp-brand">
        <div className="dp-brand-left">
          <div className="dp-brand-mark" aria-hidden="true">
            <svg viewBox="0 0 36 36" fill="none">
              <circle cx="18" cy="18" r="16" stroke="var(--accent)" strokeWidth=".9" strokeDasharray="3 4" opacity=".65" style={{ transformOrigin: "center", animation: motion === "full" ? "orbit 16s linear infinite" : "none" }} />
              <polygon points="18,4 30,11 30,25 18,32 6,25 6,11" fill="var(--accent-soft)" stroke="var(--accent)" strokeWidth="1.5" />
              <path d="M12 22l4-4 3 3 5-6" stroke="var(--accent)" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </div>
          {mobileOpen && (
            <button
              type="button"
              aria-label="Close mobile navigation"
              className="dp-mobile-close"
              onClick={() => setMobileOpen(false)}
            >
              <X size={15} />
            </button>
          )}
          <div className="dp-brand-copy">
            <div className="dp-brand-title">Dynamic Pricing — DP</div>
            <div className="dp-brand-sub mono">Phase 7 Console</div>
          </div>
        </div>
      </div>
      <nav ref={navRef} className="dp-nav" aria-label="Primary navigation">
        <div className="dp-nav-indicator" id="dp-nav-indicator" />
        <div className="dp-nav-label">Telemetry modules</div>
        {navigation.map((item) => {
          const Icon = item.icon;
          return (
            <button
              key={item.id}
              type="button"
              data-nav={item.id}
              className={`dp-nav-btn ${active === item.id ? "active" : ""}`}
              onClick={() => selectSection(item.id)}
              title={collapsed ? item.label : undefined}
            >
              <Icon size={16} strokeWidth={1.8} />
              <span className="dp-nav-text">{item.label}</span>
            </button>
          );
        })}
      </nav>
      <div className="dp-sidebar-footer">
        <div className="dp-beacon">
          <span className="dp-beacon-dot" />
          <div className="dp-beacon-copy">
            <div className="mono dp-beacon-title">PROVENANCE INCOMPLETE</div>
            <div className="mono dp-beacon-sub">External read-back not verified</div>
          </div>
        </div>
        <button
          type="button"
          className="dp-collapse-btn"
          onClick={() => setCollapsed((value) => !value)}
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
        >
          {collapsed ? <ChevronRight size={15} /> : <ChevronLeft size={15} />}
          {!collapsed && <span>Collapse</span>}
        </button>
      </div>
    </aside>
  );

  useEffect(() => {
    const nav = navRef.current;
    if (!nav) return;
    const button = nav.querySelector<HTMLButtonElement>(`[data-nav="${active}"]`);
    const indicator = nav.querySelector<HTMLDivElement>("#dp-nav-indicator");
    if (button && indicator) {
      indicator.style.height = `${button.offsetHeight}px`;
      indicator.style.transform = `translateY(${button.offsetTop}px)`;
    }
  }, [active, collapsed, mobileOpen]);

  return (
    <div className="dp-app">
      <canvas ref={canvasRef} id="telemetryCanvas" aria-hidden="true" />
      <div className="dp-init-beam active" />
      <div className="dp-init-chip mono"><span className="dp-dot" />ARTIFACT PROVENANCE INCOMPLETE</div>
      {mobileOpen && <button type="button" aria-label="Close navigation" className="dp-mobile-backdrop" onClick={() => setMobileOpen(false)} />}
      {sidebar}
      <div className={`dp-main ${collapsed ? "expanded" : ""}`}>
        <header className="dp-header">
          <div className="dp-header-left">
            <button type="button" className="dp-mobile-menu" onClick={() => setMobileOpen(true)} aria-label="Open menu"><Menu size={16} /></button>
            <div className="dp-breadcrumb"><span className="mono hide-sm">DP//P7</span><span className="hide-sm">/</span><span className="dp-breadcrumb-current">{activeLabel}</span></div>
          </div>
          <div className="dp-header-right">
            <span className="dp-pill dp-pill-amber mono hide-sm"><span className="dp-dot dp-dot-amber" />RESEARCH · READ-ONLY</span>
            <span className="dp-pill dp-pill-crimson mono hide-sm">profit_recommendation_ready = false</span>
            {authConfig?.authentication_required && (
              <span className="dp-pill dp-pill-crimson mono hide-sm" title="OIDC provider and account session are required">
                {identity?.authenticated ? identity.role : "Sign-in required"}
              </span>
            )}
            <button type="button" className="dp-icon-btn" onClick={() => setCommandOpen(true)} title="Command palette (Ctrl+K)"><Search size={14} /></button>
            <button type="button" className="dp-icon-btn hide-sm" onClick={() => { void refreshApplicationState(); setToast("Application state refreshed"); }} title="Refresh backend state"><RefreshCw size={14} /></button>
            <button type="button" className="dp-icon-btn hide-sm" onClick={exportJson} title="Export research summary"><RotateCcw size={14} /></button>
            <button type="button" className="dp-icon-btn hide-sm" onClick={exportCsv} title="Export ATE CSV">CSV</button>
            <button type="button" className="dp-icon-btn" onClick={() => cycleMotion()} title="Motion mode">{motion === "full" ? "FX" : motion === "subtle" ? "ST" : "RX"}</button>
            <div className="dp-theme-wrap">
              <button type="button" className="dp-icon-btn" onClick={() => setThemeOpen((value) => !value)} aria-label="Theme selector">
                {theme === "dark" ? <Moon size={14} /> : theme === "light" ? <Sun size={14} /> : <Menu size={14} />}
              </button>
              {themeOpen && (
                <div className="dp-theme-menu">
                  {(["dark", "light", "system"] as Theme[]).map((item) => (
                    <button key={item} type="button" onClick={() => { applyTheme(item); setThemeOpen(false); }}>
                      {item === "dark" ? <Moon size={13} /> : item === "light" ? <Sun size={13} /> : <Menu size={13} />}
                      <span className="capitalize">{item}</span>
                    </button>
                  ))}
                </div>
              )}
            </div>
            {authConfig?.authentication_required ? (
              identity?.authenticated ? (
                <button type="button" className="dp-profile" onClick={signOut} title="Sign out">{identity.role === "administrator" ? "AD" : identity.role === "analyst" ? "AN" : "RV"}</button>
              ) : (
                <button type="button" className="dp-icon-btn" onClick={() => { void beginSignIn(); }} title="Sign in">Sign in</button>
              )
            ) : (
              <div className="dp-profile" title="Local development identity">RM</div>
            )}
          </div>
        </header>
        <main className="dp-content">
          {loading ? (
            <div className="dp-skeleton-grid"><div /><div /><div /></div>
          ) : error ? (
            <div className="dp-card dp-card-body" role="alert">
              <strong>API connection temporarily unavailable</strong>
              <p>{error}</p>
              <button type="button" className="dp-btn" onClick={() => { void refreshApplicationState(); }}>
                Retry connection
              </button>
            </div>
          ) : authConfig?.authentication_required && !identity?.authenticated ? (
            <div className="dp-card dp-card-body">
              <strong>Sign-in required</strong>
              <p>Authenticate with the configured organization identity provider to access research records and model metadata.</p>
              {!authConfig.provider || !authConfig.issuer_configured ? <p>OIDC client configuration is incomplete. Contact the deployment administrator.</p> : null}
            </div>
          ) : (
            <>
              {active === "overview" && <OverviewPage summary={summary} health={health} models={models} />}
              {active === "forecast" && <ForecastPage />}
              {active === "elasticity" && <ElasticityPage summary={summary} />}
              {active === "support" && <SupportPage />}
              {active === "scenario" && <ScenarioPage />}
              {active === "registry" && <RegistryPage models={models} />}
            </>
          )}
        </main>
      </div>

      {commandOpen && (
        <div className="dp-modal-backdrop open" onMouseDown={(event) => { if (event.target === event.currentTarget) setCommandOpen(false); }}>
          <div className="dp-modal">
            <div className="dp-cmd-input-wrap">
              <Search size={14} />
              <input
                autoFocus
                className="dp-cmd-input"
                value={commandQuery}
                onChange={(event) => { setCommandQuery(event.target.value); setCommandIndex(0); }}
                placeholder="Jump to view, export, or telemetry action..."
              />
              <span className="mono">ESC</span>
            </div>
            <div className="dp-cmd-list">
              {commandMatches.map((item, index) => (
                <button key={`${item.group}-${item.label}`} type="button" className={`dp-cmd-item ${index === commandIndex ? "selected" : ""}`} onClick={() => runCommand(index)}>
                  <span>{item.label}</span><span className="mono">{item.group}</span>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}
      {toast && <div className="dp-toast-stack"><div className="dp-toast"><span className="dp-dot" />{toast}<span className="dp-toast-bar" /></div></div>}
    </div>
  );
}
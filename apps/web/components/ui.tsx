"use client";

import { ReactNode } from "react";

export function Badge({
  children,
  tone = "neutral",
}: {
  children: ReactNode;
  tone?: "neutral" | "positive" | "warning" | "danger" | "accent" | "amber" | "crimson";
}) {
  const classes = {
    neutral: "dp-pill-neutral",
    positive: "dp-pill-positive",
    warning: "dp-pill-amber",
    danger: "dp-pill-crimson",
    accent: "dp-pill-accent",
    amber: "dp-pill-amber",
    crimson: "dp-pill-crimson",
  };
  return <span className={`dp-pill ${classes[tone]}`}>{children}</span>;
}

export function Panel({
  title,
  subtitle,
  action,
  children,
  className = "",
}: {
  title: string;
  subtitle?: string;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`dp-card stagger-in ${className}`}>
      <span className="dp-reticle dp-reticle-tl" />
      <span className="dp-reticle dp-reticle-tr" />
      <span className="dp-reticle dp-reticle-bl" />
      <span className="dp-reticle dp-reticle-br" />
      {(title || subtitle || action) && (
        <header className="dp-card-header">
          <div>
            {title && <h2 className="dp-card-title">{title}</h2>}
            {subtitle && <p className="dp-card-subtitle">{subtitle}</p>}
          </div>
          {action}
        </header>
      )}
      <div className="dp-card-body">{children}</div>
    </section>
  );
}

export function Metric({
  label,
  value,
  detail,
  tone = "neutral",
}: {
  label: string;
  value: string;
  detail: string;
  tone?: "neutral" | "accent" | "positive" | "danger";
}) {
  const color =
    tone === "accent"
      ? "var(--accent)"
      : tone === "positive"
        ? "var(--emerald)"
        : tone === "danger"
          ? "var(--crimson)"
          : "var(--ink)";
  return (
    <div className="dp-metric">
      <div className="dp-metric-label">{label}</div>
      <div className="dp-metric-value mono" style={{ color }}>{value}</div>
      <div className="dp-metric-detail">{detail}</div>
    </div>
  );
}

export function PageHeading({
  eyebrow,
  title,
  description,
  action,
}: {
  eyebrow: string;
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="dp-page-heading stagger-in">
      <div>
        <div className="dp-eyebrow">{eyebrow}</div>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      {action}
    </div>
  );
}
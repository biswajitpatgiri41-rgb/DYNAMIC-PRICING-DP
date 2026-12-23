"use client";

import { useEffect, useState } from "react";
import { Monitor, Moon, Sun } from "lucide-react";

type Theme = "light" | "dark" | "system";

export function ThemeToggle() {
  const [theme, setTheme] = useState<Theme>("system");
  const [open, setOpen] = useState(false);

  useEffect(() => {
    const saved = localStorage.getItem("dp-theme") as Theme | null;
    if (saved) {
      document.documentElement.dataset.theme = saved;
      return;
    }
    if (theme === "system") {
      localStorage.removeItem("dp-theme");
      const system = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
      document.documentElement.dataset.theme = system;
      return;
    }
    localStorage.setItem("dp-theme", theme);
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  function apply(next: Theme) {
    setTheme(next);
    setOpen(false);
  }

  const Icon = theme === "dark" ? Moon : theme === "light" ? Sun : Monitor;

  return (
    <div className="relative">
      <button
        type="button"
        aria-label="Theme options"
        aria-expanded={open}
        onClick={() => setOpen((value) => !value)}
        className="grid h-9 w-9 place-items-center rounded-md border border-[var(--line)] bg-[var(--surface)] text-[var(--ink-2)] transition hover:border-[var(--line-strong)] hover:text-[var(--ink)]"
      >
        <Icon size={16} />
      </button>
      {open && (
        <div className="absolute right-0 top-11 z-50 w-40 rounded-lg border border-[var(--line)] bg-[var(--surface)] p-1 shadow-[var(--shadow)]">
          {(["light", "dark", "system"] as Theme[]).map((option) => (
            <button
              key={option}
              type="button"
              onClick={() => apply(option)}
              className={`flex w-full items-center gap-2 rounded-md px-3 py-2 text-left text-xs capitalize transition ${
                theme === option ? "bg-[var(--surface-3)] text-[var(--ink)]" : "text-[var(--ink-2)] hover:bg-[var(--surface-2)]"
              }`}
            >
              {option === "light" ? <Sun size={14} /> : option === "dark" ? <Moon size={14} /> : <Monitor size={14} />}
              {option}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

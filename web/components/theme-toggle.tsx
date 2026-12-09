"use client";

import { useEffect, useState } from "react";
import { THEME_KEY, syncThemeColor } from "@/lib/theme";

type Resolved = "light" | "dark";

const DARK_QUERY = "(prefers-color-scheme: dark)";

// The effective theme: a saved choice (data-theme on <html>), else the OS preference.
function currentTheme(): Resolved {
  const saved = document.documentElement.dataset.theme;
  if (saved === "light" || saved === "dark") return saved;
  return window.matchMedia(DARK_QUERY).matches ? "dark" : "light";
}

function applyTheme(theme: Resolved) {
  document.documentElement.dataset.theme = theme;
  syncThemeColor(theme);
  try {
    localStorage.setItem(THEME_KEY, theme);
  } catch {
    // Storage blocked (private mode, etc.): the choice lasts for this page view.
  }
}

export function ThemeToggle() {
  // null until mounted: the server cannot know the theme. The icon itself is
  // switched by CSS from data-theme / the OS preference, so it never flashes.
  const [theme, setTheme] = useState<Resolved | null>(null);

  useEffect(() => {
    setTheme(currentTheme());
    const saved = document.documentElement.dataset.theme;
    if (saved === "light" || saved === "dark") syncThemeColor(saved);
    const media = window.matchMedia(DARK_QUERY);
    const onChange = () => setTheme(currentTheme());
    media.addEventListener("change", onChange);
    return () => media.removeEventListener("change", onChange);
  }, []);

  const isDark = theme === "dark";
  const label = theme === null ? "Toggle dark theme" : isDark ? "Switch to light theme" : "Switch to dark theme";

  return (
    <button
      type="button"
      className="theme-toggle"
      aria-label={label}
      title={label}
      onClick={() => {
        const next: Resolved = currentTheme() === "dark" ? "light" : "dark";
        applyTheme(next);
        setTheme(next);
      }}
    >
      <svg
        className="icon-moon"
        viewBox="0 0 24 24"
        width="16"
        height="16"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden
      >
        <path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z" />
      </svg>
      <svg
        className="icon-sun"
        viewBox="0 0 24 24"
        width="16"
        height="16"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden
      >
        <circle cx="12" cy="12" r="4" />
        <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
      </svg>
    </button>
  );
}

from dataclasses import dataclass
import html
import re
from typing import Any

import pandas as pd

from analytics_agent import AnalyticsInsights


# Minimal 18px line SVG icons (no external icon libraries or emojis).
_SVG_ICONS: dict[str, str] = {
    "brand": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
        'stroke-linejoin="round"><path d="M3 3v18h18"/>'
        '<path d="M7 16v-5"/><path d="M12 16V8"/><path d="M17 16v-9"/></svg>'
    ),
    "orders": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        'stroke-linejoin="round"><path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z"/>'
        '<path d="m3.3 7 8.7 5 8.7-5"/><path d="M12 22V12"/></svg>'
    ),
    "revenue": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        'stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/>'
        '<path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>'
        '<path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/></svg>'
    ),
    "star": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        'stroke-linejoin="round"><polygon points="12 2 15.09 8.26 22 9.27 '
        '17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>'
    ),
    "trophy": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        'stroke-linejoin="round"><path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6"/>'
        '<path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18"/>'
        '<path d="M4 22h16"/><path d="M10 14.66V17c0 .55-.47.98-.97 1.21C7.85 18.75 7 20.24 7 22"/>'
        '<path d="M14 14.66V17c0 .55.47.98.97 1.21C16.15 18.75 17 20.24 17 22"/>'
        '<path d="M18 2H6v7a6 6 0 0 0 12 0V2Z"/></svg>'
    ),
    "trend": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        'stroke-linejoin="round"><polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/>'
        '<polyline points="16 7 22 7 22 13"/></svg>'
    ),
    "layers": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        'stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/>'
        '<polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>'
    ),
    "compass": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        'stroke-linejoin="round"><circle cx="12" cy="12" r="10"/>'
        '<polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/></svg>'
    ),
    "check": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        'stroke-linejoin="round"><circle cx="12" cy="12" r="10"/>'
        '<path d="m9 12 2 2 4-4"/></svg>'
    ),
    "shield": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        'stroke-linejoin="round"><circle cx="12" cy="12" r="10"/>'
        '<line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
    ),
}

_METRIC_TOKEN_RE = re.compile(
    r"(?:R\$\s*)?"
    r"-?\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:\s*(?:million|billion|thousand|[KMB]))?"
    r"(?:\s*(?:%|days|/\s*5|orders|items))?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class InsightCard:
    """Structured presentation model for one Business Insight card."""

    category: str
    icon_key: str
    metric: str | None
    headline: str
    explanation: str
    why_it_matters: str
    status: str | None = None
    tone: str = "accent"  # "accent" | "teal" | "muted"


def get_svg_icon(icon_key: str) -> str:
    return _SVG_ICONS.get(icon_key, _SVG_ICONS["layers"])


def get_dashboard_css() -> str:
    """Return organized CSS for the QuerySense dark executive theme."""
    return """
<style>
:root {
    --qs-bg: #0B0F14;
    --qs-surface: #111923;
    --qs-surface-2: #151F2B;
    --qs-border: rgba(148, 163, 184, 0.14);
    --qs-border-hover: rgba(85, 183, 245, 0.38);
    --qs-accent: #55B7F5;
    --qs-teal: #2DD4BF;
    --qs-text: #F1F5F9;
    --qs-muted: #94A3B8;
    --qs-radius: 10px;
}

html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: var(--qs-bg) !important;
    color: var(--qs-text);
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    overflow-x: hidden;
}

/* Remove unfinished default Streamlit chrome & unused sidebar */
[data-testid="stDecoration"],
[data-testid="stToolbar"],
[data-testid="stSidebarCollapsedControl"],
section[data-testid="stSidebar"],
header[data-testid="stHeader"] {
    display: none !important;
}

/* Full-width responsive content grid (~94% desktop width, balanced margins) */
.block-container,
[data-testid="stMainBlockContainer"] {
    width: 100% !important;
    max-width: 1680px !important;
    margin: 0 auto !important;
    padding: 1.25rem clamp(1rem, 3vw, 2.75rem) 3rem clamp(1rem, 3vw, 2.75rem) !important;
    box-sizing: border-box !important;
}

/* Brand Header */
.qs-header {
    width: 100%;
    box-sizing: border-box;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1rem 1.5rem;
    padding: 0.95rem 1.35rem;
    background: var(--qs-surface);
    border: 1px solid var(--qs-border);
    border-bottom: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: var(--qs-radius);
    margin-bottom: 1.35rem;
}

.qs-brand-wrap {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    min-width: 0;
}

.qs-brand-mark {
    width: 38px;
    height: 38px;
    border-radius: 8px;
    background: rgba(85, 183, 245, 0.12);
    border: 1px solid rgba(85, 183, 245, 0.28);
    color: var(--qs-accent);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.qs-brand-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--qs-text);
    letter-spacing: -0.02em;
    line-height: 1.15;
}

.qs-brand-subtitle {
    font-size: 0.82rem;
    color: var(--qs-muted);
    margin-top: 2px;
}

.qs-header-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: flex-end;
    gap: 0.55rem;
}

.qs-meta-pill {
    font-size: 0.78rem;
    color: var(--qs-muted);
    background: var(--qs-surface-2);
    border: 1px solid var(--qs-border);
    border-radius: 6px;
    padding: 0.34rem 0.7rem;
    white-space: nowrap;
}

.qs-nav-links {
    display: flex;
    align-items: center;
    gap: 0.3rem;
    margin-left: 0.25rem;
}

.qs-nav-link {
    font-size: 0.81rem;
    font-weight: 500;
    color: var(--qs-muted) !important;
    text-decoration: none !important;
    padding: 0.36rem 0.72rem;
    border-radius: 6px;
    border: 1px solid transparent;
    white-space: nowrap;
    transition: color 0.15s ease, background-color 0.15s ease, border-color 0.15s ease;
}

.qs-nav-link:hover {
    color: var(--qs-text) !important;
    background: var(--qs-surface-2);
    border-color: var(--qs-border);
}

/* Section Headers */
.qs-section-head {
    margin: 1.65rem 0 0.85rem 0;
}

.qs-section-title {
    font-size: 1.08rem;
    font-weight: 600;
    color: var(--qs-text);
    letter-spacing: -0.01em;
    line-height: 1.25;
}

.qs-section-sub {
    font-size: 0.84rem;
    color: var(--qs-muted);
    margin-top: 0.2rem;
    line-height: 1.45;
}

/* KPI Cards */
.qs-kpi-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1rem;
    margin-bottom: 1.35rem;
}

.qs-kpi-card {
    background: var(--qs-surface);
    border: 1px solid var(--qs-border);
    border-radius: var(--qs-radius);
    padding: 1.1rem 1.25rem;
    transition: border-color 0.18s ease, transform 0.18s ease, background-color 0.18s ease;
}

.qs-kpi-card:hover {
    border-color: var(--qs-border-hover);
    background: var(--qs-surface-2);
    transform: translateY(-2px);
}

.qs-kpi-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
    margin-bottom: 0.65rem;
}

.qs-kpi-label-wrap {
    display: flex;
    align-items: center;
    gap: 0.55rem;
}

.qs-icon-box {
    width: 30px;
    height: 30px;
    border-radius: 7px;
    background: rgba(85, 183, 245, 0.10);
    border: 1px solid rgba(85, 183, 245, 0.22);
    color: var(--qs-accent);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.qs-icon-box-teal {
    background: rgba(45, 212, 191, 0.10);
    border-color: rgba(45, 212, 191, 0.24);
    color: var(--qs-teal);
}

.qs-kpi-label {
    font-size: 0.82rem;
    font-weight: 500;
    color: var(--qs-muted);
}

.qs-kpi-value {
    font-size: 1.8rem;
    font-weight: 700;
    color: var(--qs-text);
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
    line-height: 1.15;
}

.qs-kpi-context {
    font-size: 0.78rem;
    color: var(--qs-muted);
    margin-top: 0.45rem;
}

.qs-kpi-context-teal {
    color: var(--qs-teal);
}

/* Unified Dark Surface for st.container(border=True) & Expanders */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--qs-surface) !important;
    border: 1px solid var(--qs-border) !important;
    border-radius: var(--qs-radius) !important;
    padding: 0.95rem 1.15rem 0.65rem 1.15rem !important;
}

.qs-panel-title {
    font-size: 0.95rem;
    font-weight: 600;
    color: var(--qs-text);
    line-height: 1.25;
}

.qs-panel-sub {
    font-size: 0.79rem;
    color: var(--qs-muted);
    margin-top: 0.15rem;
    margin-bottom: 0.35rem;
}

.qs-subblock-title {
    font-size: 0.9rem;
    font-weight: 600;
    color: var(--qs-text);
    margin: 0.85rem 0 0.45rem 0;
}

/* Ask QuerySense Controls */
.qs-suggestions-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--qs-muted);
    margin-bottom: 0.45rem;
}

div[data-testid="stButton"] > button,
div[data-testid="stPopover"] > button {
    background: var(--qs-surface-2) !important;
    color: var(--qs-text) !important;
    border: 1px solid var(--qs-border) !important;
    border-radius: 8px !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    text-align: left !important;
    white-space: normal !important;
    height: auto !important;
    min-height: 40px !important;
    padding: 0.5rem 0.85rem !important;
    transition: border-color 0.15s ease, background-color 0.15s ease !important;
}

div[data-testid="stButton"] > button:hover,
div[data-testid="stPopover"] > button:hover {
    border-color: var(--qs-border-hover) !important;
    background: #1A2635 !important;
    color: var(--qs-text) !important;
}

.qs-filter-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--qs-muted);
    margin-bottom: 0.35rem;
}

.qs-pending-badge {
    display: inline-block;
    font-size: 0.76rem;
    color: var(--qs-accent);
    background: rgba(85, 183, 245, 0.10);
    border: 1px solid rgba(85, 183, 245, 0.28);
    border-radius: 6px;
    padding: 0.28rem 0.65rem;
    margin-top: 0.35rem;
}

div[data-testid="stMultiSelect"] [data-baseweb="select"] > div {
    background: var(--qs-surface-2) !important;
    border-color: var(--qs-border) !important;
    max-height: 110px;
    overflow-y: auto;
}

/* Month Range Slider Visual Labels */
div[data-testid="stSlider"] [data-testid="stSliderThumbValue"],
div[data-testid="stSlider"] [data-testid="stSliderTickBar"],
div[data-testid="stSlider"] [data-testid="stSliderTickBarMin"],
div[data-testid="stSlider"] [data-testid="stSliderTickBarMax"] {
    display: none !important;
}

div[data-testid="stSlider"] {
    padding-top: 0.15rem !important;
    padding-bottom: 0.15rem !important;
}

.qs-month-header {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.75rem;
    margin-bottom: 0.2rem;
}

.qs-month-chip {
    display: flex;
    flex-direction: column;
    gap: 1px;
}

.qs-month-chip-right {
    text-align: right;
}

.qs-month-kicker {
    font-size: 0.66rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--qs-muted);
}

.qs-month-val {
    font-size: 0.86rem;
    font-weight: 600;
    color: var(--qs-text);
    font-variant-numeric: tabular-nums;
}

.qs-month-bounds {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 0.72rem;
    color: var(--qs-muted);
    margin-top: -0.25rem;
}

div[data-testid="stButton"] > button[data-testid="stBaseButton-primary"],
div[data-testid="stFormSubmitButton"] > button {
    background: var(--qs-accent) !important;
    color: #0B0F14 !important;
    border: 1px solid var(--qs-accent) !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    text-align: center !important;
    min-height: 40px !important;
    transition: opacity 0.15s ease !important;
}

div[data-testid="stButton"] > button[data-testid="stBaseButton-primary"]:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    opacity: 0.90 !important;
    background: var(--qs-accent) !important;
    color: #0B0F14 !important;
}

div[data-testid="stTextInput"] input {
    background: var(--qs-surface-2) !important;
    color: var(--qs-text) !important;
    border: 1px solid var(--qs-border) !important;
    border-radius: 8px !important;
    min-height: 42px !important;
    font-size: 0.9rem !important;
}

div[data-testid="stTextInput"] input:focus {
    border-color: var(--qs-accent) !important;
    box-shadow: 0 0 0 1px var(--qs-accent) !important;
}

div[data-testid="stExpander"] {
    background: var(--qs-surface) !important;
    border: 1px solid var(--qs-border) !important;
    border-radius: var(--qs-radius) !important;
}

/* Signature Business Insight Cards */
.qs-insights-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1rem;
    margin-top: 0.6rem;
    margin-bottom: 0.85rem;
}

.qs-insight-card {
    background: var(--qs-surface);
    border: 1px solid var(--qs-border);
    border-radius: var(--qs-radius);
    padding: 1.15rem 1.2rem;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 0.85rem;
    min-height: 215px;
    transition: border-color 0.18s ease, transform 0.18s ease, background-color 0.18s ease;
}

.qs-insight-card:hover {
    border-color: var(--qs-border-hover);
    background: var(--qs-surface-2);
    transform: translateY(-2px);
}

.qs-insight-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
}

.qs-insight-cat-wrap {
    display: flex;
    align-items: center;
    gap: 0.55rem;
}

.qs-insight-category {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--qs-accent);
}

.qs-insight-badge {
    font-size: 0.70rem;
    font-weight: 600;
    padding: 0.18rem 0.5rem;
    border-radius: 4px;
    border: 1px solid rgba(85, 183, 245, 0.25);
    background: rgba(85, 183, 245, 0.10);
    color: var(--qs-accent);
    white-space: nowrap;
}

.qs-insight-badge-teal {
    border-color: rgba(45, 212, 191, 0.28);
    background: rgba(45, 212, 191, 0.10);
    color: var(--qs-teal);
}

.qs-insight-metric {
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--qs-text);
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
    line-height: 1.15;
    margin-top: 0.15rem;
}

.qs-insight-headline {
    font-size: 0.95rem;
    font-weight: 600;
    color: var(--qs-text);
    line-height: 1.38;
    margin-top: 0.25rem;
}

.qs-insight-body {
    font-size: 0.84rem;
    color: var(--qs-muted);
    line-height: 1.5;
    margin-top: 0.35rem;
}

.qs-insight-why {
    border-top: 1px solid var(--qs-border);
    padding-top: 0.7rem;
}

.qs-insight-why-label {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--qs-muted);
    margin-bottom: 0.25rem;
}

.qs-insight-why-text {
    font-size: 0.82rem;
    color: #CBD5E1;
    line-height: 1.45;
}

/* Result Banner, Summary & Caveats */
.qs-result-banner {
    background: var(--qs-surface);
    border: 1px solid var(--qs-border);
    border-left: 3px solid var(--qs-accent);
    border-radius: 8px;
    padding: 0.9rem 1.15rem;
    margin: 0.85rem 0 1rem 0;
}

.qs-result-kicker {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--qs-accent);
    margin-bottom: 0.2rem;
}

.qs-result-question {
    font-size: 1.02rem;
    font-weight: 600;
    color: var(--qs-text);
}

.qs-result-meta {
    font-size: 0.8rem;
    color: var(--qs-muted);
    margin-top: 0.25rem;
}

.qs-summary-box,
.qs-findings-box {
    background: var(--qs-surface);
    border: 1px solid var(--qs-border);
    border-radius: var(--qs-radius);
    padding: 0.95rem 1.15rem;
    margin-bottom: 0.85rem;
}

.qs-summary-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--qs-accent);
    margin-bottom: 0.35rem;
}

.qs-summary-text {
    font-size: 0.88rem;
    color: var(--qs-text);
    line-height: 1.55;
}

.qs-findings-list {
    margin: 0;
    padding-left: 1.15rem;
    color: #CBD5E1;
    font-size: 0.85rem;
    line-height: 1.55;
}

.qs-caveats-box {
    background: var(--qs-surface);
    border: 1px solid var(--qs-border);
    border-radius: 8px;
    padding: 0.85rem 1.15rem;
    margin-top: 0.65rem;
    margin-bottom: 0.85rem;
}

.qs-caveats-title {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--qs-muted);
    margin-bottom: 0.4rem;
}

.qs-caveats-list {
    margin: 0;
    padding-left: 1.1rem;
    color: var(--qs-muted);
    font-size: 0.82rem;
    line-height: 1.5;
}

/* Responsive Breakpoints */
@media (max-width: 1120px) {
    .qs-insights-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

@media (max-width: 900px) {
    .qs-header {
        flex-direction: column;
        align-items: flex-start;
    }
    .qs-header-meta {
        justify-content: flex-start;
    }
}

@media (max-width: 768px) {
    .qs-kpi-grid,
    .qs-insights-grid {
        grid-template-columns: 1fr;
    }
}
</style>
"""


def _extract_prominent_metric(text: str) -> str | None:
    """Extract the most informative formatted metric token from grounded text."""
    if not text:
        return None
    matches = _METRIC_TOKEN_RE.findall(text)
    if not matches:
        return None

    # Prefer currency, percentage, or multi-digit formatted metrics over plain 1-digit counts.
    for token in matches:
        stripped = token.strip()
        if any(marker in stripped for marker in ("R$", "%", "M", "K", "B", ",", ".")):
            return stripped
    for token in matches:
        stripped = token.strip()
        if len(re.sub(r"\D", "", stripped)) >= 2:
            return stripped
    return matches[0].strip()


def _split_headline_and_body(text: str) -> tuple[str, str]:
    """Split a finding into a crisp headline and supporting explanation."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return "", ""

    sentence_match = re.match(r"^(.+?[.!?])\s+(.+)$", cleaned)
    if sentence_match:
        return sentence_match.group(1).strip(), sentence_match.group(2).strip()

    if len(cleaned) > 90 and ", " in cleaned:
        first, rest = cleaned.split(", ", 1)
        return first.strip() + ".", rest.strip().capitalize()

    return cleaned, ""


def _compact_currency_or_value(value: Any, is_currency: bool = False) -> str:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)

    prefix = "R$ " if is_currency else ""
    abs_num = abs(num)
    if abs_num >= 1_000_000:
        return f"{prefix}{num / 1_000_000:.2f}M"
    if abs_num >= 10_000:
        return f"{prefix}{num:,.0f}"
    if abs_num.is_integer():
        return f"{prefix}{int(num):,}"
    return f"{prefix}{num:,.2f}"


def _extract_extreme_metric(
    extreme_text: str | None,
    dataframe: pd.DataFrame | None,
) -> tuple[str | None, str | None]:
    """Return (label, formatted_metric) from highest_and_lowest text or DataFrame."""
    if not extreme_text:
        return None, None

    if ":" in extreme_text:
        label_part, value_part = extreme_text.split(":", 1)
        return label_part.strip(), value_part.strip()

    metric = _extract_prominent_metric(extreme_text)
    if metric:
        return extreme_text, metric

    if dataframe is not None and not dataframe.empty:
        return extreme_text, None
    return extreme_text, None


def build_insight_cards(
    insights: AnalyticsInsights,
    dataframe: pd.DataFrame | None = None,
) -> list[InsightCard]:
    """Convert validated AnalyticsInsights into structured executive InsightCards."""
    if insights is None:
        return []

    implications = list(insights.business_implications)
    recommendations = list(insights.recommendations)
    patterns = list(insights.patterns_and_trends)
    num_obs = list(insights.numerical_observations)

    def _pick_why(index: int) -> str:
        if index < len(implications):
            return implications[index]
        if index < len(recommendations):
            return recommendations[index]
        if implications:
            return implications[0]
        if recommendations:
            return recommendations[0]
        return "Grounded in the current SQL query results."

    cards: list[InsightCard] = []

    # 1. Executive overview / leader card
    hl = insights.highest_and_lowest or {}
    highest_text = hl.get("highest")
    lowest_text = hl.get("lowest")

    if highest_text:
        h_label, h_metric = _extract_extreme_metric(highest_text, dataframe)
        cards.append(
            InsightCard(
                category="TOP PERFORMER",
                icon_key="trophy",
                metric=h_metric or _extract_prominent_metric(insights.executive_summary),
                headline=f"{h_label} leads the result set." if h_label else "Top-performing segment identified.",
                explanation=insights.executive_summary,
                why_it_matters=_pick_why(0),
                status="Leader",
                tone="teal",
            )
        )
    else:
        cards.append(
            InsightCard(
                category="EXECUTIVE SUMMARY",
                icon_key="compass",
                metric=_extract_prominent_metric(insights.executive_summary),
                headline=_split_headline_and_body(insights.executive_summary)[0],
                explanation=_split_headline_and_body(insights.executive_summary)[1]
                or (patterns[0] if patterns else "Summary derived directly from query output."),
                why_it_matters=_pick_why(0),
                status="Verified",
                tone="accent",
            )
        )

    # 2. Key findings cards (up to 4 cards so total grid stays balanced at 3 or 6 cards)
    for idx, finding in enumerate(insights.key_findings[:3]):
        headline, explanation = _split_headline_and_body(finding)
        metric = _extract_prominent_metric(finding)
        if not explanation and idx < len(num_obs):
            explanation = num_obs[idx]
        elif not explanation and idx < len(patterns):
            explanation = patterns[idx]

        cards.append(
            InsightCard(
                category=f"KEY FINDING {idx + 1}",
                icon_key="trend" if idx == 0 else "layers",
                metric=metric,
                headline=headline,
                explanation=explanation or "Observed directly in the returned query table.",
                why_it_matters=_pick_why(idx + 1),
                status=None,
                tone="accent",
            )
        )

    # 3. Lowest / spread card when applicable
    if lowest_text:
        l_label, l_metric = _extract_extreme_metric(lowest_text, dataframe)
        cards.append(
            InsightCard(
                category="LOWER BOUND",
                icon_key="shield",
                metric=l_metric,
                headline=f"{l_label} sits at the lower end." if l_label else "Lower-end segment observed.",
                explanation=hl.get("summary") or "Represents the lowest observed value in the returned table.",
                why_it_matters=implications[-1] if implications else _pick_why(0),
                status="Baseline",
                tone="muted",
            )
        )

    # 4. Actionable recommendation card
    if recommendations:
        rec_headline, rec_body = _split_headline_and_body(recommendations[0])
        cards.append(
            InsightCard(
                category="RECOMMENDED ACTION",
                icon_key="check",
                metric=_extract_prominent_metric(recommendations[0]),
                headline=rec_headline,
                explanation=rec_body
                or (recommendations[1] if len(recommendations) > 1 else "Actionable next step grounded in observed patterns."),
                why_it_matters=implications[0] if implications else "Aligns operational focus with observed performance.",
                status="Actionable",
                tone="teal",
            )
        )

    return cards


def render_brand_header(dataset_range: str, total_orders_label: str) -> str:
    """Render compact SaaS brand header with safe escaped metadata."""
    safe_range = html.escape(dataset_range, quote=True)
    safe_orders = html.escape(total_orders_label, quote=True)
    return (
        '<div class="qs-header">'
        '<div class="qs-brand-wrap">'
        f'<div class="qs-brand-mark">{get_svg_icon("brand")}</div>'
        '<div>'
        '<div class="qs-brand-title">QuerySense</div>'
        '<div class="qs-brand-subtitle">AI-Powered Business Analytics Copilot</div>'
        '</div>'
        '</div>'
        '<div class="qs-header-meta">'
        f'<span class="qs-meta-pill">Olist Brazil &middot; {safe_orders}</span>'
        f'<span class="qs-meta-pill">{safe_range}</span>'
        '<nav class="qs-nav-links">'
        '<a class="qs-nav-link" href="#overview">Overview</a>'
        '<a class="qs-nav-link" href="#analytics">Analytics</a>'
        '<a class="qs-nav-link" href="#ask-querysense">Ask Copilot</a>'
        '</nav>'
        '</div>'
        '</div>'
    )


def render_kpi_cards(items: list[dict[str, Any]]) -> str:
    """Render KPI cards grid with escaped text and inline SVG icons."""
    cards_html: list[str] = []
    for item in items:
        label = html.escape(str(item.get("label", "")), quote=True)
        value = html.escape(str(item.get("value", "N/A")), quote=True)
        context = html.escape(str(item.get("context", "")), quote=True)
        icon_key = str(item.get("icon", "orders"))
        teal = bool(item.get("teal", False))
        icon_cls = "qs-icon-box qs-icon-box-teal" if teal else "qs-icon-box"
        ctx_cls = (
            "qs-kpi-context qs-kpi-context-teal"
            if teal
            else "qs-kpi-context"
        )
        cards_html.append(
            '<div class="qs-kpi-card">'
            '<div class="qs-kpi-top">'
            '<div class="qs-kpi-label-wrap">'
            f'<span class="{icon_cls}">{get_svg_icon(icon_key)}</span>'
            f'<span class="qs-kpi-label">{label}</span>'
            '</div>'
            '</div>'
            f'<div class="qs-kpi-value">{value}</div>'
            f'<div class="{ctx_cls}">{context}</div>'
            '</div>'
        )
    return f'<div class="qs-kpi-grid">{"".join(cards_html)}</div>'


def render_insight_cards(cards: list[InsightCard]) -> str:
    """Render responsive executive Business Insight cards safely."""
    if not cards:
        return ""

    rendered: list[str] = []
    for card in cards:
        cat = html.escape(card.category, quote=True)
        headline = html.escape(card.headline, quote=True)
        explanation = html.escape(card.explanation, quote=True)
        why = html.escape(card.why_it_matters, quote=True)

        icon_cls = (
            "qs-icon-box qs-icon-box-teal"
            if card.tone == "teal"
            else "qs-icon-box"
        )
        badge_html = ""
        if card.status:
            badge_cls = (
                "qs-insight-badge qs-insight-badge-teal"
                if card.tone == "teal"
                else "qs-insight-badge"
            )
            badge_html = (
                f'<span class="{badge_cls}">'
                f'{html.escape(card.status, quote=True)}</span>'
            )

        metric_html = (
            f'<div class="qs-insight-metric">{html.escape(card.metric, quote=True)}</div>'
            if card.metric
            else ""
        )

        rendered.append(
            '<div class="qs-insight-card">'
            '<div>'
            '<div class="qs-insight-head">'
            '<div class="qs-insight-cat-wrap">'
            f'<span class="{icon_cls}">{get_svg_icon(card.icon_key)}</span>'
            f'<span class="qs-insight-category">{cat}</span>'
            '</div>'
            f'{badge_html}'
            '</div>'
            f'{metric_html}'
            f'<div class="qs-insight-headline">{headline}</div>'
            f'<div class="qs-insight-body">{explanation}</div>'
            '</div>'
            '<div class="qs-insight-why">'
            '<div class="qs-insight-why-label">Why it matters</div>'
            f'<div class="qs-insight-why-text">{why}</div>'
            '</div>'
            '</div>'
        )
    return f'<div class="qs-insights-grid">{"".join(rendered)}</div>'


def render_data_caveats(limitations: list[str]) -> str:
    """Render grounded data caveats list safely."""
    if not limitations:
        return ""
    items_html = "".join(
        f"<li>{html.escape(item, quote=True)}</li>" for item in limitations
    )
    return (
        '<div class="qs-caveats-box">'
        '<div class="qs-caveats-title">Data Limitations &amp; Caveats</div>'
        f'<ul class="qs-caveats-list">{items_html}</ul>'
        '</div>'
    )

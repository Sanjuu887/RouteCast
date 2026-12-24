"""Shared design system and HTML helpers for RouteCast.

Restrained dark product theme:
- Background: #0F1115 (neutral charcoal-dark)
- Surfaces:   #151921 (sidebar / subtle panel), #191E28 (elevated control)
- Hairlines:  #252B36
- Accent:     #2FA398 (muted teal — interactive controls & active nav only)
- Typography: #E6E8ED (primary), #B8BFCC (body), #8B93A4 (muted)
- Semantic:   #DC5A5A (late/high), #D49B3E (medium/warning), #3BA87A (on-time/low)

All HTML builders are pure functions that escape inserted strings so they
can be unit-tested cleanly without Streamlit.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from html import escape
from typing import Any

import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
BG_APP = "#0F1115"
BG_SURFACE = "#151921"
BG_ELEVATED = "#1B202A"
CARD_BORDER = "#252B36"
PAPER = BG_SURFACE

# Single restrained accent + semantic status colors
NAVY = "#2FA398"
TEAL = "#2FA398"
GOLD = "#8B93A4"  # kept as muted secondary alias for chart compatibility
AMBER = "#D49B3E"
RED = "#DC5A5A"
GREEN = "#3BA87A"
INK = "#E6E8ED"
TEXT_SECONDARY = "#B8BFCC"
SLATE = "#8B93A4"
GRID = "#1F2430"

FONT_BODY = "Inter, system-ui, -apple-system, sans-serif"
FONT_DISPLAY = "Space Grotesk, Inter, system-ui, sans-serif"
FONT_MONO = "IBM Plex Mono, ui-monospace, monospace"

# tone -> (text color, subtle background, hairline edge color)
TONES: dict[str, tuple[str, str, str]] = {
    "problem": (RED, "rgba(220, 90, 90, 0.12)", "#3A262A"),
    "caution": (AMBER, "rgba(212, 155, 62, 0.12)", "#3A3123"),
    "good": (GREEN, "rgba(59, 168, 122, 0.12)", "#22362F"),
    "neutral": (TEAL, "rgba(47, 163, 152, 0.10)", CARD_BORDER),
    "gold": (TEXT_SECONDARY, "rgba(184, 191, 204, 0.08)", CARD_BORDER),
}


def tone_colors(tone: str) -> tuple[str, str, str]:
    """Return (text, subtle background, border) colors for a tone."""
    return TONES.get(tone, TONES["neutral"])


def tone_for_probability(probability: float) -> str:
    """Map a late probability to a tone using consistent risk boundaries."""
    if probability >= 0.70:
        return "problem"
    if probability >= 0.40:
        return "caution"
    return "good"


def tone_for_category(category: str) -> str:
    """Map a risk category label to its semantic tone."""
    lower = category.lower()
    if "critical" in lower or "high" in lower:
        return "problem"
    if "medium" in lower:
        return "caution"
    if "low" in lower:
        return "good"
    return "neutral"


def _e(text: object) -> str:
    return escape(str(text), quote=True)


# ---------------------------------------------------------------------------
# CSS — calm, neutral, editorial product styling
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
  --bg: #0F1115;
  --surface: #151921;
  --elevated: #1B202A;
  --line: #252B36;
  --accent: #2FA398;
  --accent-hover: #278E84;
  --ink: #E6E8ED;
  --text-2: #B8BFCC;
  --muted: #8B93A4;
  --red: #DC5A5A;
  --amber: #D49B3E;
  --green: #3BA87A;
}

.stApp, [data-testid="stAppViewContainer"] {
  background: var(--bg);
  color: var(--ink);
}

[data-testid="stHeader"] {
  background: var(--bg);
  border-bottom: 1px solid var(--line);
  height: 3.5rem;
}

html, body, p, li, label, .stMarkdown, [data-testid="stWidgetLabel"] {
  font-family: 'Inter', system-ui, -apple-system, sans-serif;
  color: var(--text-2);
  font-size: 14px;
  line-height: 1.55;
}

h1, h2, h3, h4, h5 {
  font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
  letter-spacing: -0.015em;
  color: var(--ink) !important;
  font-weight: 600 !important;
}

h2 {
  font-size: 18px !important;
  margin-top: 1.6rem !important;
  margin-bottom: 0.45rem !important;
}

h3 {
  font-size: 15px !important;
  margin-top: 1.15rem !important;
  margin-bottom: 0.35rem !important;
}

/* Clear Streamlit's fixed top header cleanly on all pages (sidebar open or collapsed) */
.block-container,
[data-testid="stMainBlockContainer"] {
  padding-top: 5rem !important;
  padding-bottom: 3.5rem !important;
  padding-left: 2.5rem !important;
  padding-right: 2.5rem !important;
  max-width: 1120px;
}

/* Ensure sidebar stays clear of the top header bar */
[data-testid="stSidebar"] {
  background: var(--surface);
  border-right: 1px solid var(--line);
  min-width: 248px !important;
  max-width: 276px !important;
}
[data-testid="stSidebar"] > div:first-child {
  padding: 0 !important;
  box-sizing: border-box;
}
[data-testid="stSidebarContent"],
[data-testid="stSidebarUserContent"] {
  padding: 1.1rem 1rem 1.5rem 1rem !important;
  box-sizing: border-box !important;
  overflow-x: hidden !important;
}
[data-testid="stSidebar"] .stRadio > div {
  gap: 2px;
  width: 100%;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
  background: transparent;
  border: 1px solid transparent;
  border-radius: 6px;
  padding: 7px 10px;
  margin: 0;
  width: 100%;
  box-sizing: border-box;
  color: var(--text-2);
  font-size: 13.5px;
  font-weight: 400;
  white-space: normal;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
  background: var(--elevated);
  color: var(--ink);
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
  background: rgba(47, 163, 152, 0.12);
  color: var(--ink);
  font-weight: 600;
}

/* Brand block in sidebar */
.rc-brand {
  padding: 2px 10px 14px 10px;
  margin: 0 0 12px 0;
  border-bottom: 1px solid var(--line);
  box-sizing: border-box;
}
.rc-brand-name {
  font: 600 17px/1.2 'Space Grotesk', system-ui, sans-serif;
  letter-spacing: -0.01em;
  color: var(--ink);
}
.rc-brand-sub {
  font: 400 11.5px/1.3 'Inter', system-ui, sans-serif;
  color: var(--muted);
  margin-top: 2px;
}

/* Bordered containers — subtle neutral surface only */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--surface) !important;
  border: 1px solid var(--line) !important;
  border-radius: 8px !important;
  padding: 8px 12px;
  overflow: visible;
}

/* Page header — plain, clean, no box or accent bar */
.ld-header {
  padding: 0 0 14px 0;
  margin: 0 0 20px 0;
  border-bottom: 1px solid var(--line);
}
.ld-eyebrow {
  font: 500 12px 'Inter', system-ui, sans-serif;
  color: var(--muted);
  margin-bottom: 4px;
}
.ld-headline {
  font: 600 24px/1.22 'Inter', system-ui, sans-serif;
  letter-spacing: -0.02em;
  color: var(--ink);
  margin: 0 0 6px 0;
}
.ld-summary {
  font-size: 14.5px;
  line-height: 1.5;
  color: var(--muted);
  max-width: 780px;
  margin: 0;
}
.ld-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
.ld-chip {
  font: 400 12px 'IBM Plex Mono', monospace;
  color: var(--text-2);
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 5px;
  padding: 2px 8px;
}

/* Tooltip */
.ld-i {
  display: inline-flex; align-items: center; justify-content: center;
  width: 14px; height: 14px; margin-left: 5px; border-radius: 50%;
  border: 1px solid #3A4252; color: var(--muted);
  font: 600 9px 'Inter', sans-serif;
  cursor: help; position: relative; vertical-align: middle;
}
.ld-i:hover { border-color: var(--text-2); color: var(--ink); }
.ld-i:hover::after {
  content: attr(data-def); position: absolute; left: 0; top: 1.8em; z-index: 90;
  background: #1B202A; color: var(--ink); font: 400 12px/1.45 'Inter', sans-serif;
  width: 260px; padding: 9px 11px; border-radius: 6px; border: 1px solid var(--line);
  white-space: normal; text-align: left;
  box-shadow: 0 6px 20px rgba(0, 0, 0, .4);
}

/* Decision summary — subtle neutral surface, no loud left stripe */
.ld-bl {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 16px 18px 14px;
  margin: 6px 0 18px;
}
.ld-bl-label {
  font: 500 12px 'Inter', sans-serif;
  color: var(--muted);
}
.ld-bl-q {
  font: 600 16px/1.3 'Inter', system-ui, sans-serif;
  margin: 3px 0 8px;
  color: var(--ink);
}
.ld-verdict {
  display: inline-block;
  font: 600 12.5px 'Inter', sans-serif;
  padding: 3px 10px;
  border-radius: 5px;
  margin-bottom: 8px;
  color: var(--tone);
  background: var(--soft-bg);
}
.ld-verdict.small {
  font-size: 11.5px;
  padding: 2px 8px;
  margin: 2px 0 0;
}
.ld-bl p {
  margin: 0 0 5px;
  font-size: 13.5px;
  line-height: 1.5;
  color: var(--text-2);
  max-width: 820px;
}
.ld-bl-foot {
  display: flex; flex-wrap: wrap; gap: 10px 28px;
  margin-top: 10px; padding-top: 10px;
  border-top: 1px solid var(--line);
}
.ld-bl-foot .lab {
  font: 500 11.5px 'Inter', sans-serif;
  color: var(--muted);
  display: block;
  margin-bottom: 1px;
}
.ld-bl-foot .val { font-size: 13px; color: var(--ink); font-weight: 500; }

/* Card / section heading */
.ld-card-head { margin: 0 0 8px; }
.ld-card-title {
  font: 600 14.5px 'Inter', system-ui, sans-serif;
  color: var(--ink);
}
.ld-takeaway {
  font-size: 12.5px;
  color: var(--muted);
  margin: 2px 0 0;
  line-height: 1.45;
}

/* Simple workflow list (Project Guide) */
.pg-steps {
  border-left: 1px solid var(--line);
  margin: 10px 0 14px 6px;
  padding: 2px 0 2px 18px;
}
.pg-step-row {
  position: relative;
  margin: 0 0 12px 0;
}
.pg-step-row:last-child { margin-bottom: 0; }
.pg-step-row strong {
  color: var(--ink);
  font-size: 14px;
}
.pg-step-row span {
  display: block;
  color: var(--muted);
  font-size: 13.5px;
  line-height: 1.45;
  margin-top: 1px;
}

/* Compact stat strip — calm typography, no glowing boxes */
.ld-tiles {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 14px;
  margin: 8px 0 16px;
}
.ld-tile {
  border: 1px solid var(--line);
  border-radius: 7px;
  padding: 12px 14px;
  background: var(--surface);
}
.ld-tile .lab {
  font: 400 12px 'Inter', sans-serif;
  color: var(--muted);
}
.ld-tile .num {
  font: 600 22px/1.25 'Inter', system-ui, sans-serif;
  margin-top: 3px;
  color: var(--tone, var(--ink));
  letter-spacing: -0.015em;
}
.ld-tile .sub {
  font: 400 11.5px 'Inter', sans-serif;
  color: var(--muted);
  margin-top: 2px;
}
.ld-tiles.small .num { font-size: 18px; }
.ld-tiles.stack { grid-template-columns: 1fr; gap: 8px; }
.ld-tiles.four { grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 8px 0 18px; }
.ld-tiles.five { grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px; margin: 8px 0 18px; }

/* Source strip — plain neutral note */
.ld-source {
  font-size: 12.5px;
  color: var(--muted);
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 8px 12px;
  margin: 4px 0 16px;
}
.ld-source.warn {
  border-color: #3A3123;
  color: var(--text-2);
}

/* Sidebar labels */
.ld-side-title {
  font: 500 11.5px 'Inter', sans-serif;
  color: var(--muted);
  margin: 8px 10px 6px;
}
.ld-side-foot {
  font-size: 11.5px;
  color: var(--muted);
  margin: 8px 10px 0;
  line-height: 1.5;
}
.ld-side-foot a { color: var(--text-2); text-decoration: none; border-bottom: 1px solid var(--line); }
.ld-side-foot a:hover { color: var(--ink); }

/* Interactive buttons */
.stButton > button[kind="primary"] {
  background: var(--accent);
  border-color: var(--accent);
  color: #071917;
  font-weight: 600;
  border-radius: 6px;
}
.stButton > button[kind="primary"]:hover {
  background: var(--accent-hover);
  border-color: var(--accent-hover);
  color: #FFFFFF;
}
.stButton > button[kind="secondary"],
.stDownloadButton > button {
  background: var(--elevated);
  border-color: var(--line);
  color: var(--ink);
  border-radius: 6px;
  font-weight: 500;
}
.stButton > button[kind="secondary"]:hover,
.stDownloadButton > button:hover {
  border-color: #3A4252;
  background: #202632;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 6px;
  border-bottom: 1px solid var(--line);
  margin-bottom: 10px;
}
.stTabs [data-baseweb="tab"] {
  padding: 8px 14px;
  font-family: 'Inter', sans-serif;
  font-size: 13.5px;
  font-weight: 500;
  color: var(--muted);
}
.stTabs [aria-selected="true"] { color: var(--ink); font-weight: 600; }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--accent); height: 2px; }

/* Tables & expanders */
[data-testid="stDataFrame"] {
  border: 1px solid var(--line);
  border-radius: 6px;
  overflow: hidden;
}
[data-testid="stExpander"] {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 6px;
}

/* Markdown tables (Guide & About) */
.stMarkdown table {
  border-collapse: collapse;
  width: 100%;
  margin: 10px 0 14px;
  font-size: 13.5px;
}
.stMarkdown th {
  text-align: left;
  color: var(--ink);
  font-weight: 600;
  border-bottom: 1px solid var(--line);
  padding: 8px 10px;
}
.stMarkdown td {
  color: var(--text-2);
  border-bottom: 1px solid #1C212C;
  padding: 8px 10px;
  vertical-align: top;
}

.js-plotly-plot, .plot-container { max-width: 100% !important; }
.ov-head { min-height: 3.8em; }
.ov-foot { font-size: 12px; color: var(--muted); margin: 14px 0 0; }
[data-testid="stSelectbox"] label p { font-size: 12.5px; color: var(--muted); }

hr { border-color: var(--line) !important; margin: 1.2rem 0 !important; }

.author-foot {
  margin-top: 32px;
  padding-top: 14px;
  border-top: 1px solid var(--line);
  font: 400 12px/1.6 'Inter', system-ui, sans-serif;
  color: var(--muted);
}
.author-foot a {
  color: var(--text-2);
  text-decoration: none;
  border-bottom: 1px solid var(--line);
}
.author-foot a:hover { color: var(--ink); }

@media (max-width: 1024px) {
  .ld-tiles.five, .ld-tiles.four { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .ov-head { min-height: 0; }
}
@media (max-width: 720px) {
  .block-container,
  [data-testid="stMainBlockContainer"] {
    padding-top: 4.5rem !important;
    padding-left: 1.25rem !important;
    padding-right: 1.25rem !important;
  }
  .ld-headline { font-size: 21px; }
}
</style>
"""


def brand_mark() -> str:
    """Return clean sidebar brand block for RouteCast."""
    return (
        '<div class="rc-brand">'
        '<div class="rc-brand-name">RouteCast</div>'
        '<div class="rc-brand-sub">Delivery risk prediction</div>'
        "</div>"
    )


def info(text: str) -> str:
    """Return a small circled i that shows text on hover."""
    return f'<span class="ld-i" data-def="{_e(text)}">i</span>'


def chip(label: str, tip: str | None = None) -> str:
    """Return one subtle mono chip, with an optional hover tooltip."""
    tip_html = info(tip) if tip else ""
    return f'<span class="ld-chip">{_e(label)}{tip_html}</span>'


def header(
    eyebrow: str,
    headline: str,
    summary: str,
    chips: Sequence[tuple[str, str | None]] = (),
) -> str:
    """Return the page header: concise label, title, one-line purpose, optional chips."""
    chips_html = "".join(chip(label, tip) for label, tip in chips)
    chips_block = f'<div class="ld-chips">{chips_html}</div>' if chips_html else ""
    eyebrow_block = f'<div class="ld-eyebrow">{_e(eyebrow)}</div>' if eyebrow else ""
    return (
        '<div class="ld-header">'
        f"{eyebrow_block}"
        f'<div class="ld-headline">{_e(headline)}</div>'
        f'<p class="ld-summary">{_e(summary)}</p>'
        f"{chips_block}</div>"
    )


def bottom_line(
    question: str,
    answer: str,
    tone: str,
    sentences: Sequence[str],
    act: str | None = None,
    confidence: str | None = None,
    confidence_why: str | None = None,
    would_change: str | None = None,
) -> str:
    """Return a calm summary block: question, short status label, plain explanation."""
    text, soft, _ = tone_colors(tone)
    paragraphs = "".join(f"<p>{_e(s)}</p>" for s in sentences)
    foot_parts: list[str] = []
    if act:
        foot_parts.append(
            f'<div class="act"><span class="lab">Recommended action</span>'
            f'<span class="val">{_e(act)}</span></div>'
        )
    if confidence:
        why = info(confidence_why) if confidence_why else ""
        foot_parts.append(
            f'<div><span class="lab">Confidence</span>'
            f'<span class="val">{_e(confidence)}{why}</span></div>'
        )
    if would_change:
        foot_parts.append(
            f'<div><span class="lab">What would change this</span>'
            f'<span class="val">{_e(would_change)}</span></div>'
        )
    foot = f'<div class="ld-bl-foot">{"".join(foot_parts)}</div>' if foot_parts else ""
    return (
        '<div class="ld-bl">'
        '<div class="ld-bl-label">Summary</div>'
        f'<div class="ld-bl-q">{_e(question)}</div>'
        f'<div class="ld-verdict" style="--tone:{text};--soft-bg:{soft}">{_e(answer)}</div>'
        f"{paragraphs}{foot}</div>"
    )


def card_heading(
    title: str, takeaway: str | None = None, tip: str | None = None
) -> str:
    """Return a quiet section/card heading with optional takeaway and tooltip."""
    tip_html = info(tip) if tip else ""
    take = f'<div class="ld-takeaway">{_e(takeaway)}</div>' if takeaway else ""
    return (
        '<div class="ld-card-head">'
        f'<div class="ld-card-title">{_e(title)}{tip_html}</div>{take}</div>'
    )


def tile(
    label: str,
    value: str,
    tone: str = "neutral",
    sub: str | None = None,
    tip: str | None = None,
) -> str:
    """Return one clean stat tile; neutral values stay primary text color."""
    color = tone_colors(tone)[0] if tone in ("problem", "caution", "good") else INK
    sub_html = f'<div class="sub">{_e(sub)}</div>' if sub else ""
    tip_html = info(tip) if tip else ""
    return (
        f'<div class="ld-tile" style="--tone:{color}">'
        f'<div class="lab">{_e(label)}{tip_html}</div>'
        f'<div class="num">{_e(value)}</div>{sub_html}</div>'
    )


def tiles(items: Sequence[str], variant: str = "") -> str:
    """Wrap stat tiles in a clean responsive grid."""
    return f'<div class="ld-tiles {_e(variant)}">{"".join(items)}</div>'


def tag(text: str, tone: str = "neutral") -> str:
    """Return a small semantic status label."""
    color, soft, _ = tone_colors(tone)
    return (
        f'<span class="ld-verdict small" style="--tone:{color};--soft-bg:{soft}">'
        f"{_e(text)}</span>"
    )


def source_note(text: str, warn: bool = False) -> str:
    """Return a quiet one-line data-source note."""
    cls = "ld-source warn" if warn else "ld-source"
    return f'<div class="{cls}">{_e(text)}</div>'


def side_title(text: str) -> str:
    """Return a quiet sidebar section label."""
    return f'<div class="ld-side-title">{_e(text)}</div>'


# ---------------------------------------------------------------------------
# Plotly
# ---------------------------------------------------------------------------
def plotly_layout(**overrides: Any) -> dict[str, Any]:
    """Return shared calm dark Plotly layout settings."""
    base: dict[str, Any] = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": FONT_BODY, "color": INK, "size": 12},
        "title": {"text": None},
        "hoverlabel": {
            "bgcolor": BG_ELEVATED,
            "bordercolor": CARD_BORDER,
            "font": {"family": FONT_BODY, "color": INK, "size": 12},
        },
        "xaxis": {
            "gridcolor": GRID,
            "zeroline": False,
            "linecolor": CARD_BORDER,
            "title": {"font": {"color": SLATE, "size": 12}},
            "tickfont": {"color": SLATE},
        },
        "yaxis": {
            "gridcolor": GRID,
            "zeroline": False,
            "linecolor": CARD_BORDER,
            "title": {"font": {"color": SLATE, "size": 12}},
            "tickfont": {"color": SLATE},
        },
    }
    base.update(overrides)
    return base


def style_figure(fig: go.Figure) -> go.Figure:
    """Apply the shared calm dark layout without modifying margins."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT_BODY, "color": INK},
        hoverlabel={
            "bgcolor": BG_ELEVATED,
            "bordercolor": CARD_BORDER,
            "font": {"family": FONT_BODY, "color": INK, "size": 12},
        },
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=CARD_BORDER, tickfont={"color": SLATE})
    fig.update_yaxes(gridcolor=GRID, linecolor=CARD_BORDER, tickfont={"color": SLATE})
    return fig


# ---------------------------------------------------------------------------
# Streamlit helpers
# ---------------------------------------------------------------------------
def inject_css() -> None:
    """Inject fonts and the stylesheet once per run."""
    st.markdown(CSS, unsafe_allow_html=True)


def author_footer(note: str = "") -> str:
    """Footer with RouteCast label and optional context note."""
    tail = f" · {note}" if note else ""
    return f'<div class="author-foot">RouteCast{tail}</div>'


def render(html: str) -> None:
    """Render a builder's HTML string."""
    st.markdown(html, unsafe_allow_html=True)


@contextmanager
def card(
    title: str, takeaway: str | None = None, tip: str | None = None
) -> Iterator[None]:
    """Subtle bordered section with a quiet heading and optional takeaway."""
    with st.container(border=True):
        render(card_heading(title, takeaway, tip))
        yield

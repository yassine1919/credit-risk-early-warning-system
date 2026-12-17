"""Institutional Tier-1 European Banking (BNP Paribas) Visual Design System.

Provides a shared color palette, Matplotlib/Seaborn executive theme, axis and
annotation helpers, diverging colormap, and Streamlit CSS styling so Phase 3
EDA visuals, Phase 4 SHAP/ROC-AUC diagnostics, and Phase 5 interactive web
dashboards inherit a consistent executive aesthetic.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Iterable, Optional, Tuple

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig_credit_risk")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# -----------------------------------------------------------------------------
# Corporate Banking Color Palette
# -----------------------------------------------------------------------------
SLATE_NAVY = "#1E293B"
BNP_EMERALD = "#007A53"
STEEL_BLUE = "#3B82F6"
WARM_AMBER = "#D97706"
CRIMSON = "#DC2626"
MUTED_GRAY = "#64748B"
TICK_GRAY = "#475569"
GRID_GRAY = "#CBD5E1"
LIGHT_SURFACE = "#F8FAFC"

PALETTE = {
    "slate_navy": SLATE_NAVY,
    "bnp_emerald": BNP_EMERALD,
    "steel_blue": STEEL_BLUE,
    "warm_amber": WARM_AMBER,
    "crimson": CRIMSON,
    "muted_gray": MUTED_GRAY,
    "grid_gray": GRID_GRAY,
    "light_surface": LIGHT_SURFACE,
}

RISK_TIER_COLORS = {
    "Low": BNP_EMERALD,
    "Medium": STEEL_BLUE,
    "High": WARM_AMBER,
    "Critical": CRIMSON,
}

DEFAULT_FOOTNOTE = "Source: Synthetic Banking Risk Warehouse | n = 12,500 Loans"

# -----------------------------------------------------------------------------
# Shared Streamlit Custom CSS (Phase 5)
# -----------------------------------------------------------------------------
STREAMLIT_CUSTOM_CSS = f"""
<style>
    .stApp {{
        background-color: {LIGHT_SURFACE};
        color: {SLATE_NAVY};
        font-family: "Inter", "Segoe UI", Arial, sans-serif;
    }}
    .bnp-header-banner {{
        background: linear-gradient(90deg, {SLATE_NAVY} 0%, #0F172A 65%, {BNP_EMERALD} 100%);
        color: #FFFFFF;
        padding: 1.25rem 1.5rem;
        border-radius: 10px;
        margin-bottom: 1.25rem;
        border-left: 6px solid {BNP_EMERALD};
    }}
    .bnp-kpi-card {{
        background-color: #FFFFFF;
        border: 1px solid {GRID_GRAY};
        border-top: 4px solid {BNP_EMERALD};
        border-radius: 8px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    }}
    .bnp-kpi-card.risk-alert {{
        border-top-color: {CRIMSON};
    }}
    .bnp-kpi-card.risk-warn {{
        border-top-color: {WARM_AMBER};
    }}
    .bnp-kpi-card.risk-info {{
        border-top-color: {STEEL_BLUE};
    }}
    .st-key-copilot_card_frame {{
        background-color: #FFFFFF;
        border: 1px solid #D0D7DE !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 16px rgba(15, 61, 62, 0.08);
        padding: 1rem 1.2rem;
    }}
    .copilot-card-header {{
        background-color: #0F3D3E;
        color: #FFFFFF;
        padding: 0.9rem 1.25rem;
        border-radius: 8px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
        margin-bottom: 0.9rem;
    }}
    .copilot-card-title {{
        font-size: 1.12rem;
        font-weight: 700;
        letter-spacing: 0.01em;
        color: #FFFFFF;
    }}
    .copilot-card-subtitle {{
        font-size: 0.8rem;
        color: #CBD5E1;
        margin-top: 0.15rem;
    }}
    .status-pill-gemini {{
        background-color: {BNP_EMERALD};
        color: #FFFFFF;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid rgba(255, 255, 255, 0.25);
    }}
    .status-pill-failsafe {{
        background-color: #1E293B;
        color: #FDE68A;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid {WARM_AMBER};
    }}
    .lineage-audit-badge {{
        background-color: {LIGHT_SURFACE};
        border: 1px solid #D0D7DE;
        border-left: 3px solid #0F3D3E;
        border-radius: 6px;
        padding: 0.35rem 0.65rem;
        margin-top: 0.5rem;
        font-size: 0.75rem;
        color: #334155;
        font-family: "Consolas", "Courier New", monospace;
    }}
</style>
"""


def apply_banking_theme() -> None:
    """Configure Matplotlib rcParams for clean 300-DPI executive banking charts."""
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial", "Helvetica"],
            "axes.edgecolor": GRID_GRAY,
            "axes.linewidth": 0.8,
            "axes.labelcolor": SLATE_NAVY,
            "axes.labelsize": 10,
            "axes.labelweight": "semibold",
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": SLATE_NAVY,
            "axes.axisbelow": True,
            "xtick.color": TICK_GRAY,
            "ytick.color": TICK_GRAY,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": GRID_GRAY,
            "legend.fontsize": 9,
        }
    )


def style_axis(ax: plt.Axes, grid_axis: Optional[str] = "y") -> plt.Axes:
    """Remove top/right spines and apply subtle dashed gridlines behind bars."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID_GRAY)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_color(GRID_GRAY)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="both", which="both", length=0)
    ax.set_axisbelow(True)
    ax.grid(False)

    if grid_axis in ("x", "y"):
        ax.grid(
            True,
            axis=grid_axis,
            linestyle="--",
            alpha=0.25,
            color="#94A3B8",
            linewidth=0.75,
        )
    return ax


def add_executive_header(
    fig: plt.Figure,
    title: str,
    subtitle: str,
    footnote: str = DEFAULT_FOOTNOTE,
    title_y: float = 0.965,
    subtitle_y: float = 0.922,
    footnote_y: float = 0.012,
    left_x: float = 0.015,
) -> None:
    """Add left-aligned 14pt bold Title, 10pt muted Subtitle, and bottom Footnote."""
    fig.text(
        left_x,
        title_y,
        title,
        fontsize=14,
        fontweight="bold",
        color=SLATE_NAVY,
        ha="left",
        va="top",
    )
    fig.text(
        left_x,
        subtitle_y,
        subtitle,
        fontsize=10,
        fontweight="normal",
        color=MUTED_GRAY,
        ha="left",
        va="top",
    )
    if footnote:
        fig.text(
            left_x,
            footnote_y,
            footnote,
            fontsize=8.5,
            style="italic",
            color=MUTED_GRAY,
            ha="left",
            va="bottom",
        )


def annotate_bars(
    ax: plt.Axes,
    bars: Iterable,
    labels: Iterable[str],
    orientation: str = "v",
    xytext: Optional[Tuple[int, int]] = None,
    fontsize: float = 8.5,
    color: str = SLATE_NAVY,
    fontweight: str = "semibold",
    pad_ratio: float = 0.20,
) -> None:
    """Annotate bar patches cleanly with offset spacing and auto-extended axis limits."""
    bar_list = list(bars)
    label_list = list(labels)
    if not bar_list:
        return

    effective_pad = max(0.15, pad_ratio)

    if orientation == "h":
        offset = xytext if xytext is not None else (5, 0)
        max_w = max(b.get_width() for b in bar_list)
        cur_xmin, cur_xmax = ax.get_xlim()
        ax.set_xlim(cur_xmin, max(cur_xmax, max_w * (1.0 + effective_pad)))
        for bar, label in zip(bar_list, label_list):
            ax.annotate(
                label,
                xy=(bar.get_width(), bar.get_y() + bar.get_height() / 2.0),
                xytext=offset,
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=fontsize,
                color=color,
                fontweight=fontweight,
            )
    else:
        offset = xytext if xytext is not None else (0, 5)
        max_h = max(b.get_height() for b in bar_list)
        cur_ymin, cur_ymax = ax.get_ylim()
        ax.set_ylim(cur_ymin, max(cur_ymax, max_h * (1.0 + effective_pad)))
        for bar, label in zip(bar_list, label_list):
            ax.annotate(
                label,
                xy=(bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
                xytext=offset,
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=fontsize,
                color=color,
                fontweight=fontweight,
            )


def get_banking_diverging_cmap() -> LinearSegmentedColormap:
    """Return a clean emerald -> off-white -> crimson diverging colormap."""
    return LinearSegmentedColormap.from_list(
        "bnp_risk_diverging",
        [BNP_EMERALD, LIGHT_SURFACE, CRIMSON],
        N=256,
    )


def save_executive_figure(
    fig: plt.Figure,
    output_path: Path | str,
    dpi: int = 300,
) -> None:
    """Save executive figure at 300 DPI with generous padding and close it."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out,
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.3,
        facecolor="white",
    )
    plt.close(fig)

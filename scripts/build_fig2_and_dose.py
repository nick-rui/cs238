#!/usr/bin/env python3
"""
Generate publication-grade vector PDFs and 300 DPI PNG previews for:
  - severity.pdf   (Figure 2, left panel:  2.0in x 2.1in)
  - dose.pdf       (Figure 2, right panel: 3.4in x 2.1in)
  - dose_full.pdf  (Appendix D.2 full-width: 5.2in x 2.8in)

Design system: BugBasher Editorial System (CS238 Final Report).
All data are loaded verbatim from the repository's CSV files.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pymupdf


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_FIG_DIR = Path("/tmp/work/cs238/reports/final_report/figures")
OUT_DIR = Path("/tmp/work/output_figures")
FONT_DIR = Path("/tmp/fonts/inter/extras/ttf")

OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Design Tokens (BugBasher Editorial System)
# ---------------------------------------------------------------------------
BG_WHITE = "#FFFFFF"
INK_PRIMARY = "#1F2733"
INK_SECONDARY = "#5B6576"
INK_MUTED = "#8C95A6"
FILL_MIST = "#EEF1F5"
FILL_SLATE = "#D8DEE6"
GRID_HAIRLINE = "#E6EAEF"
BASELINE_GRAY = "#BCC4CF"
SPINE_GRAY = "#CBD2DC"
HERO_VERMILION = "#D84B16"
HERO_TINT = "#FCEEE8"

SERIES_SPEC = [
    {
        "family": "SGD",
        "color": "#D84B16",
        "linestyle": "-",
        "marker": "o",
        "offset": -1.60,
        "lw": 1.45,
        "ms": 4.2,
        "err_lw": 0.95,
        "zorder": 5,
    },
    {
        "family": "Adam",
        "color": "#1F2733",
        "linestyle": (0, (3.2, 1.8)),
        "marker": "s",
        "offset": -0.53,
        "lw": 1.15,
        "ms": 3.7,
        "err_lw": 0.80,
        "zorder": 4,
    },
    {
        "family": "AdamW",
        "color": "#4A7488",
        "linestyle": (0, (1.2, 1.5)),
        "marker": "^",
        "offset": 0.53,
        "lw": 1.20,
        "ms": 4.1,
        "err_lw": 0.80,
        "zorder": 3,
    },
    {
        "family": "RMSprop",
        "color": "#8C95A6",
        "linestyle": (0, (3.2, 1.3, 1.0, 1.3)),
        "marker": "D",
        "offset": 1.60,
        "lw": 1.10,
        "ms": 3.5,
        "err_lw": 0.80,
        "zorder": 2,
    },
]


# ---------------------------------------------------------------------------
# Font & Matplotlib Configuration
# ---------------------------------------------------------------------------
def configure_typography() -> str:
    """Register bundled Inter TTF fonts if present, else fall back cleanly."""
    font_name = "DejaVu Sans"
    if FONT_DIR.exists():
        ttf_files = sorted(FONT_DIR.glob("Inter-*.ttf"))
        for ttf in ttf_files:
            fm.fontManager.addfont(str(ttf))
        if ttf_files:
            font_name = "Inter"

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [font_name, "Liberation Sans", "DejaVu Sans"],
            "pdf.fonttype": 42,  # TrueType embedding for crisp vector PDFs
            "ps.fonttype": 42,
            "axes.unicode_minus": True,
            "figure.facecolor": BG_WHITE,
            "axes.facecolor": BG_WHITE,
            "savefig.facecolor": BG_WHITE,
            "savefig.edgecolor": "none",
            "text.color": INK_PRIMARY,
        }
    )
    return font_name


# ---------------------------------------------------------------------------
# Data Loading (Verbatim from CSVs)
# ---------------------------------------------------------------------------
def load_severity_csv(csv_path: Path) -> dict[str, np.ndarray]:
    bins, means, lows, highs = [], [], [], []
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            bins.append(int(row["bin"]))
            means.append(float(row["mean_difference"]))
            lows.append(float(row["ci_low"]))
            highs.append(float(row["ci_high"]))
    return {
        "bin": np.array(bins, dtype=float),
        "mean": np.array(means, dtype=float),
        "ci_low": np.array(lows, dtype=float),
        "ci_high": np.array(highs, dtype=float),
    }


def load_dose_csv(csv_path: Path) -> dict[str, np.ndarray]:
    quotas, gains, lows, highs = [], [], [], []
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            quotas.append(float(row["quota"]))
            gains.append(float(row["gain_pp"]))
            lows.append(float(row["ci_low"]))
            highs.append(float(row["ci_high"]))
    return {
        "quota": np.array(quotas, dtype=float),
        "gain": np.array(gains, dtype=float),
        "ci_low": np.array(lows, dtype=float),
        "ci_high": np.array(highs, dtype=float),
    }


# ---------------------------------------------------------------------------
# Shared Editorial Axis Styling
# ---------------------------------------------------------------------------
def style_editorial_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_WHITE)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(SPINE_GRAY)
    ax.spines["bottom"].set_linewidth(0.8)

    ax.yaxis.grid(True, color=GRID_HAIRLINE, linewidth=0.65, linestyle="-", zorder=0)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)

    ax.tick_params(axis="y", which="both", length=0, pad=4.0, colors=INK_MUTED, labelsize=6.8)
    ax.tick_params(
        axis="x",
        which="both",
        length=2.5,
        width=0.75,
        color=SPINE_GRAY,
        pad=3.5,
        colors=INK_MUTED,
        labelsize=6.8,
    )


def format_signed_pp(val: float) -> str:
    if abs(val) < 1e-9:
        return "0"
    if val > 0:
        return f"+{int(val)}"
    return f"\u2212{int(abs(val))}"


def render_pdf_to_png(pdf_path: Path, png_path: Path, dpi: int = 300) -> None:
    doc = pymupdf.open(str(pdf_path))
    page = doc[0]
    zoom = dpi / 72.0
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    pix.save(str(png_path))
    doc.close()


# ---------------------------------------------------------------------------
# Figure 2 (Left): severity.pdf — 2.0in x 2.1in
# ---------------------------------------------------------------------------
def build_severity() -> None:
    data = load_severity_csv(REPO_FIG_DIR / "severity_sgd.csv")
    x = data["bin"]
    y = data["mean"]
    yerr_lo = y - data["ci_low"]
    yerr_hi = data["ci_high"] - y

    fig = plt.figure(figsize=(2.0, 2.1), dpi=300)
    # Identical vertical plot bounds [0.215, 0.575] with dose.pdf for side-by-side alignment
    ax = fig.add_axes([0.165, 0.215, 0.80, 0.575])
    style_editorial_axes(ax)

    # Zero baseline
    ax.axhline(0.0, color=BASELINE_GRAY, linewidth=0.85, linestyle=(0, (3.0, 2.0)), zorder=1)

    # Subtle vermilion tint column highlighting Q5, capped cleanly at the +6 gridline
    ax.fill_between(
        [4.62, 5.38],
        -4.9,
        6.0,
        color=HERO_TINT,
        alpha=0.75,
        linewidth=0,
        zorder=0.5,
    )

    # Connecting line: Q1-Q4 in cool slate, Q4->Q5 transitioning to hero vermilion
    ax.plot(x[:4], y[:4], color=INK_SECONDARY, linewidth=1.3, zorder=3)
    ax.plot(x[3:5], y[3:5], color=HERO_VERMILION, linewidth=1.4, zorder=3.5)

    # Q1-Q4 error bars + white-ringed markers in cool slate
    ax.errorbar(
        x[:4],
        y[:4],
        yerr=[yerr_lo[:4], yerr_hi[:4]],
        fmt="o",
        color=INK_SECONDARY,
        ecolor=INK_MUTED,
        elinewidth=1.0,
        capsize=0,
        markersize=4.6,
        markerfacecolor=INK_SECONDARY,
        markeredgecolor=BG_WHITE,
        markeredgewidth=0.9,
        zorder=4,
    )

    # Q5 hero point + CI bar in burnt signal vermilion
    ax.errorbar(
        x[4:5],
        y[4:5],
        yerr=[yerr_lo[4:5], yerr_hi[4:5]],
        fmt="o",
        color=HERO_VERMILION,
        ecolor=HERO_VERMILION,
        elinewidth=1.25,
        capsize=0,
        markersize=5.4,
        markerfacecolor=HERO_VERMILION,
        markeredgecolor=BG_WHITE,
        markeredgewidth=1.0,
        zorder=5,
    )

    # Direct editorial callout for Q5 (+3.2 pp), kept clear of +4 gridline
    q5_val = y[4]
    ax.annotate(
        f"+{q5_val:.1f} pp",
        xy=(4.88, q5_val),
        xytext=(4.12, 4.65),
        ha="right",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=HERO_VERMILION,
        arrowprops={
            "arrowstyle": "-",
            "color": SPINE_GRAY,
            "lw": 0.75,
            "shrinkA": 2.5,
            "shrinkB": 3.5,
            "connectionstyle": "arc3,rad=-0.10",
        },
        zorder=6,
    )
    ax.text(
        4.12,
        3.45,
        "most severe",
        ha="right",
        va="center",
        fontsize=6.1,
        fontweight="normal",
        color=INK_SECONDARY,
        zorder=6,
    )

    ax.set_xlim(0.55, 5.45)
    ax.set_ylim(-4.9, 6.45)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"])
    yticks = [-4, -2, 0, 2, 4, 6]
    ax.set_yticks(yticks)
    ax.set_yticklabels([format_signed_pp(v) for v in yticks])

    ax.set_xlabel("Ordering severity", fontsize=6.8, color=INK_SECONDARY, labelpad=4.5)

    # Left-aligned editorial title & subtitle
    fig.text(0.03, 0.945, "Generated orderings (SGD)", ha="left", va="top", fontsize=8.4, fontweight="bold", color=INK_PRIMARY)
    fig.text(0.03, 0.855, "Policy minus cosine (pp)", ha="left", va="top", fontsize=6.7, fontweight="normal", color=INK_SECONDARY)

    pdf_path = OUT_DIR / "severity.pdf"
    png_path = OUT_DIR / "severity_preview.png"
    fig.savefig(pdf_path, format="pdf")
    plt.close(fig)
    render_pdf_to_png(pdf_path, png_path, dpi=300)


# ---------------------------------------------------------------------------
# Figure 2 (Right): dose.pdf — 3.4in x 2.1in
# ---------------------------------------------------------------------------
def build_dose_compact() -> None:
    fig = plt.figure(figsize=(3.4, 2.1), dpi=300)
    # Identical vertical plot bounds [0.215, 0.575] with severity.pdf
    ax = fig.add_axes([0.115, 0.215, 0.86, 0.575])
    style_editorial_axes(ax)

    ax.axhline(0.0, color=BASELINE_GRAY, linewidth=0.85, linestyle=(0, (3.0, 2.0)), zorder=1)

    datasets = {}
    for spec in SERIES_SPEC:
        fam = spec["family"]
        d = load_dose_csv(REPO_FIG_DIR / f"dose_{fam}.csv")
        datasets[fam] = d
        x = d["quota"] + spec["offset"]
        y = d["gain"]
        yerr_lo = y - d["ci_low"]
        yerr_hi = d["ci_high"] - y

        ax.plot(
            x,
            y,
            color=spec["color"],
            linestyle=spec["linestyle"],
            linewidth=spec["lw"],
            zorder=spec["zorder"],
        )
        ax.errorbar(
            x,
            y,
            yerr=[yerr_lo, yerr_hi],
            fmt=spec["marker"],
            color=spec["color"],
            ecolor=spec["color"],
            elinewidth=spec["err_lw"],
            alpha=0.95,
            capsize=0,
            markersize=spec["ms"],
            markerfacecolor=spec["color"],
            markeredgecolor=BG_WHITE,
            markeredgewidth=0.7,
            zorder=spec["zorder"] + 0.1,
        )

    # Subtle direct annotation at q=56 for adaptive dip
    adam_56 = datasets["Adam"]["gain"][datasets["Adam"]["quota"] == 56][0]
    ax.annotate(
        "Adaptive \u221210 pp",
        xy=(54.5, adam_56),
        xytext=(43.2, -13.8),
        ha="right",
        va="center",
        fontsize=6.6,
        fontweight="bold",
        color=INK_PRIMARY,
        arrowprops={
            "arrowstyle": "-",
            "color": SPINE_GRAY,
            "lw": 0.75,
            "shrinkA": 2.5,
            "shrinkB": 3.0,
            "connectionstyle": "arc3,rad=0.10",
        },
        zorder=7,
    )

    ax.set_xlim(-4.5, 68.5)
    ax.set_ylim(-21.5, 22.0)
    ax.set_xticks([0, 8, 16, 24, 32, 44, 56, 64])
    yticks = [-20, -10, 0, 10, 20]
    ax.set_yticks(yticks)
    ax.set_yticklabels([format_signed_pp(v) for v in yticks])

    # Clean borderless horizontal 4-column legend centered below x-axis
    handles = [
        Line2D(
            [0],
            [0],
            color=s["color"],
            linestyle=s["linestyle"],
            linewidth=s["lw"],
            marker=s["marker"],
            markersize=s["ms"],
            markerfacecolor=s["color"],
            markeredgecolor=BG_WHITE,
            markeredgewidth=0.65,
            label=s["family"],
        )
        for s in SERIES_SPEC
    ]
    leg = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.545, 0.015),
        ncol=4,
        frameon=False,
        fontsize=6.6,
        handlelength=1.8,
        handletextpad=0.45,
        columnspacing=1.15,
        labelcolor=INK_SECONDARY,
    )
    leg.get_texts()[0].set_color(HERO_VERMILION)
    leg.get_texts()[0].set_fontweight("bold")

    # Left-aligned editorial title & subtitle
    fig.text(0.02, 0.945, "Ordering-bias sweep (all optimizers)", ha="left", va="top", fontsize=8.4, fontweight="bold", color=INK_PRIMARY)
    fig.text(0.02, 0.855, "Policy minus cosine (pp) vs. reserved class slots q (of 64)", ha="left", va="top", fontsize=6.7, fontweight="normal", color=INK_SECONDARY)

    pdf_path = OUT_DIR / "dose.pdf"
    png_path = OUT_DIR / "dose_preview.png"
    fig.savefig(pdf_path, format="pdf")
    plt.close(fig)
    render_pdf_to_png(pdf_path, png_path, dpi=300)


# ---------------------------------------------------------------------------
# Appendix D.2: dose_full.pdf — 5.2in x 2.8in
# ---------------------------------------------------------------------------
def build_dose_full() -> None:
    fig = plt.figure(figsize=(5.2, 2.8), dpi=300)
    ax = fig.add_axes([0.088, 0.245, 0.89, 0.565])
    style_editorial_axes(ax)
    ax.tick_params(axis="y", labelsize=7.5, pad=5.0)
    ax.tick_params(axis="x", labelsize=7.5, pad=4.0)

    ax.axhline(0.0, color=BASELINE_GRAY, linewidth=0.9, linestyle=(0, (3.5, 2.2)), zorder=1)

    datasets = {}
    for spec in SERIES_SPEC:
        fam = spec["family"]
        d = load_dose_csv(REPO_FIG_DIR / f"dose_{fam}.csv")
        datasets[fam] = d
        x = d["quota"] + spec["offset"]
        y = d["gain"]
        yerr_lo = y - d["ci_low"]
        yerr_hi = d["ci_high"] - y

        ax.plot(
            x,
            y,
            color=spec["color"],
            linestyle=spec["linestyle"],
            linewidth=spec["lw"] * 1.1,
            zorder=spec["zorder"],
        )
        ax.errorbar(
            x,
            y,
            yerr=[yerr_lo, yerr_hi],
            fmt=spec["marker"],
            color=spec["color"],
            ecolor=spec["color"],
            elinewidth=spec["err_lw"] * 1.05,
            alpha=0.95,
            capsize=0,
            markersize=spec["ms"] * 1.12,
            markerfacecolor=spec["color"],
            markeredgecolor=BG_WHITE,
            markeredgewidth=0.8,
            zorder=spec["zorder"] + 0.1,
        )

    # Direct annotation 1: q=56 adaptive dip
    adam_56 = datasets["Adam"]["gain"][datasets["Adam"]["quota"] == 56][0]
    adamw_56 = datasets["AdamW"]["gain"][datasets["AdamW"]["quota"] == 56][0]
    rmsp_56 = datasets["RMSprop"]["gain"][datasets["RMSprop"]["quota"] == 56][0]
    ax.annotate(
        "Adaptive families \u221210 pp",
        xy=(54.5, adam_56),
        xytext=(42.5, -11.8),
        ha="right",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color=INK_PRIMARY,
        arrowprops={
            "arrowstyle": "-",
            "color": SPINE_GRAY,
            "lw": 0.75,
            "shrinkA": 3.0,
            "shrinkB": 3.5,
            "connectionstyle": "arc3,rad=0.10",
        },
        zorder=7,
    )
    ax.text(
        42.5,
        -15.6,
        f"Adam {adam_56:.1f}, AdamW {adamw_56:.1f}, RMSprop {rmsp_56:.1f}".replace("-", "\u2212"),
        ha="right",
        va="center",
        fontsize=6.5,
        color=INK_SECONDARY,
        zorder=7,
    )

    # Direct annotation 2: q=64 SGD lead vs absolute accuracy caveat
    sgd_64 = datasets["SGD"]["gain"][datasets["SGD"]["quota"] == 64][0]
    ax.annotate(
        f"SGD +{sgd_64:.1f} pp at q = 64",
        xy=(64.0 - 1.60 - 0.6, sgd_64),
        xytext=(50.0, 17.5),
        ha="right",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color=HERO_VERMILION,
        arrowprops={
            "arrowstyle": "-",
            "color": SPINE_GRAY,
            "lw": 0.75,
            "shrinkA": 3.0,
            "shrinkB": 4.0,
            "connectionstyle": "arc3,rad=-0.08",
        },
        zorder=7,
    )
    ax.text(
        50.0,
        13.7,
        "SGD reaches only 26.3% abs.",
        ha="right",
        va="center",
        fontsize=6.6,
        color=INK_SECONDARY,
        zorder=7,
    )

    ax.set_xlim(-4.5, 68.5)
    ax.set_ylim(-21.5, 22.0)
    ax.set_xticks([0, 8, 16, 24, 32, 44, 56, 64])
    yticks = [-20, -10, 0, 10, 20]
    ax.set_yticks(yticks)
    ax.set_yticklabels([format_signed_pp(v) for v in yticks])
    ax.set_xlabel("Reserved class slots q (of 64)", fontsize=7.5, color=INK_SECONDARY, labelpad=3.5)

    # Borderless 4-column horizontal legend centered cleanly below x-axis
    handles = [
        Line2D(
            [0],
            [0],
            color=s["color"],
            linestyle=s["linestyle"],
            linewidth=s["lw"] * 1.1,
            marker=s["marker"],
            markersize=s["ms"] * 1.12,
            markerfacecolor=s["color"],
            markeredgecolor=BG_WHITE,
            markeredgewidth=0.75,
            label=s["family"],
        )
        for s in SERIES_SPEC
    ]
    leg = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.015),
        ncol=4,
        frameon=False,
        fontsize=7.4,
        handlelength=2.1,
        handletextpad=0.55,
        columnspacing=1.8,
        labelcolor=INK_SECONDARY,
    )
    leg.get_texts()[0].set_color(HERO_VERMILION)
    leg.get_texts()[0].set_fontweight("bold")

    # Left-aligned editorial title & subtitle
    fig.text(0.018, 0.955, "Ordering-bias sweep (all optimizers)", ha="left", va="top", fontsize=9.6, fontweight="bold", color=INK_PRIMARY)
    fig.text(0.018, 0.878, "Policy minus cosine (pp) vs. reserved class slots q (of 64); 95% bootstrap CIs", ha="left", va="top", fontsize=7.4, fontweight="normal", color=INK_SECONDARY)

    pdf_path = OUT_DIR / "dose_full.pdf"
    png_path = OUT_DIR / "dose_full_preview.png"
    fig.savefig(pdf_path, format="pdf")
    plt.close(fig)
    render_pdf_to_png(pdf_path, png_path, dpi=300)


def main() -> None:
    font_used = configure_typography()
    print(f"Using font: {font_used}")
    build_severity()
    build_dose_compact()
    build_dose_full()
    for p in sorted(OUT_DIR.iterdir()):
        print(f"  {p.name:24s}  {p.stat().st_size:8d} bytes")


if __name__ == "__main__":
    main()

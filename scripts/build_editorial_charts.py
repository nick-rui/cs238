#!/usr/bin/env python3
"""Build clean, uncluttered, paper-scale editorial charts for the CS238 final report.

Every figure is sized at its exact final print dimensions (in inches) so it embeds
at 1:1 scale in LaTeX (NeurIPS 2025 textwidth = 5.5 in) with 8.5–9.5 pt Inter
typography, hairline horizontal grids, and zero chartjunk.

Design system: BugBasher Editorial (charcoal slate #1F2733, cool slate neutrals,
signal vermilion #D84B16 reserved for SGD / the learned policy).
"""

from __future__ import annotations

import csv
import gzip
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports/final_report/figures"

# Palette (BugBasher Editorial System)
BG = "#FFFFFF"
INK = "#1F2733"
SLATE = "#525C6B"
MUTED = "#6E7787"
GRID = "#E6EAEF"
SPINE = "#CBD2DC"
ZERO_LINE = "#B8C0CC"
BAND_FILL = "#EEF1F5"
BAND_EDGE = "#D8DEE6"
HERO = "#D84B16"
HERO_TINT = "#FCEEE8"

SERIES = [
    ("SGD",     "#D84B16", "-",                    "o", -1.65, 1.65, 4.4, 0.95, 5),
    ("Adam",    "#1F2733", (0, (3.2, 1.8)),        "s", -0.55, 1.25, 3.8, 0.75, 4),
    ("AdamW",   "#4A7488", (0, (1.2, 1.4)),        "^",  0.55, 1.30, 4.1, 0.75, 3),
    ("RMSprop", "#8C95A6", (0, (3.2, 1.3, 1, 1.3)), "D",  1.65, 1.20, 3.6, 0.75, 2),
]


def setup_style() -> None:
    for p in Path("/usr/share/fonts/truetype/inter").glob("*.ttf"):
        try:
            fm.fontManager.addfont(str(p))
        except Exception:
            pass
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Liberation Sans", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "text.color": INK,
        "axes.labelcolor": SLATE,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 0.0,
    })


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(SPINE)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)


def build_severity() -> None:
    rows = list(csv.DictReader((FIG_DIR / "severity_sgd.csv").open()))
    xs = np.array([float(r["bin"]) for r in rows])
    ys = np.array([float(r["mean_difference"]) for r in rows])
    lo = ys - np.array([float(r["ci_low"]) for r in rows])
    hi = np.array([float(r["ci_high"]) for r in rows]) - ys

    fig = plt.figure(figsize=(1.98, 1.92))
    ax = fig.add_axes([0.24, 0.25, 0.73, 0.58])
    style_axes(ax)

    # Subtle highlight column for Q5
    ax.axvspan(4.55, 5.45, color=HERO_TINT, alpha=0.85, lw=0, zorder=0)
    ax.axhline(0, color=ZERO_LINE, linestyle="--", linewidth=0.9, zorder=1)

    # Connecting segments: Q1-Q4 slate, Q4-Q5 vermilion
    ax.plot(xs[:4], ys[:4], color=SLATE, lw=1.6, zorder=3)
    ax.plot(xs[3:], ys[3:], color=HERO, lw=1.7, zorder=3)

    # Q1-Q4 errorbars & markers
    ax.errorbar(
        xs[:4], ys[:4], yerr=[lo[:4], hi[:4]],
        fmt="o", color=SLATE, ecolor="#7A8494", elinewidth=1.1, capsize=0,
        markersize=5.0, markeredgecolor=BG, markeredgewidth=1.0, zorder=4,
    )
    # Q5 hero point
    ax.errorbar(
        xs[4:], ys[4:], yerr=[lo[4:], hi[4:]],
        fmt="o", color=HERO, ecolor=HERO, elinewidth=1.35, capsize=0,
        markersize=5.8, markeredgecolor=BG, markeredgewidth=1.1, zorder=5,
    )
    # Single crisp value label at Q5 (no leader line needed)
    ax.text(
        4.35, 3.35, "+3.2 pp", color=HERO, fontsize=8.5, fontweight="bold",
        ha="right", va="center", zorder=6,
    )

    ax.set_xlim(0.55, 5.45)
    ax.set_ylim(-4.6, 6.4)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"], fontsize=8.5)
    ax.set_yticks([-4, -2, 0, 2, 4, 6])
    ax.set_yticklabels(["−4", "−2", "0", "+2", "+4", "+6"], fontsize=8.5)
    ax.tick_params(axis="x", pad=4)
    ax.tick_params(axis="y", pad=4)
    ax.set_xlabel("Severity quintile", fontsize=8.5, labelpad=4)
    ax.set_ylabel("Policy − cosine (pp)", fontsize=8.5, labelpad=3)

    fig.text(0.03, 0.90, "Generated orderings (SGD)", fontsize=9.2, fontweight="bold", color=INK)
    fig.savefig(FIG_DIR / "severity.pdf")
    plt.close(fig)


def _plot_dose_core(ax: plt.Axes, ms_scale: float = 1.0, lw_scale: float = 1.0) -> list[Line2D]:
    ax.axhline(0, color=ZERO_LINE, linestyle="--", linewidth=0.9, zorder=1)
    handles = []
    for fam, color, ls, marker, offset, lw, ms, elw, zo in SERIES:
        rows = list(csv.DictReader((FIG_DIR / f"dose_{fam}.csv").open()))
        qx = np.array([float(r["quota"]) + offset for r in rows])
        gy = np.array([float(r["gain_pp"]) for r in rows])
        lo = gy - np.array([float(r["ci_low"]) for r in rows])
        hi = np.array([float(r["ci_high"]) for r in rows]) - gy

        ax.plot(qx, gy, color=color, linestyle=ls, lw=lw * lw_scale, zorder=zo)
        ax.errorbar(
            qx, gy, yerr=[lo, hi],
            fmt=marker, color=color, ecolor=color,
            elinewidth=elw * lw_scale, capsize=0, alpha=0.85,
            markersize=ms * ms_scale, markeredgecolor=BG, markeredgewidth=0.75,
            zorder=zo + 0.2,
        )
        handles.append(
            Line2D(
                [0], [0], color=color, linestyle=ls, lw=lw * lw_scale,
                marker=marker, markersize=ms * ms_scale,
                markerfacecolor=color, markeredgecolor=BG, markeredgewidth=0.7,
                label=fam,
            )
        )
    return handles


def build_dose() -> None:
    fig = plt.figure(figsize=(3.42, 1.92))
    ax = fig.add_axes([0.13, 0.25, 0.85, 0.58])
    style_axes(ax)
    handles = _plot_dose_core(ax, ms_scale=0.95, lw_scale=0.95)

    ax.set_xlim(-4.5, 68.5)
    ax.set_ylim(-21, 22)
    ax.set_xticks([0, 8, 16, 24, 32, 44, 56, 64])
    ax.set_xticklabels(["0", "8", "16", "24", "32", "44", "56", "64"], fontsize=8.5)
    ax.set_yticks([-20, -10, 0, 10, 20])
    ax.set_yticklabels(["−20", "−10", "0", "+10", "+20"], fontsize=8.5)
    ax.tick_params(axis="x", pad=4)
    ax.tick_params(axis="y", pad=4)
    ax.set_xlabel("Reserved class slots q (of 64)", fontsize=8.5, labelpad=4)

    fig.text(0.02, 0.90, "Ordering-bias sweep (all optimizers)", fontsize=9.2, fontweight="bold", color=INK)

    leg = ax.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.03),
        ncol=2, frameon=False, fontsize=8.2, handlelength=1.6, columnspacing=1.0,
        labelspacing=0.35, handletextpad=0.45,
    )
    for txt in leg.get_texts():
        if txt.get_text() == "SGD":
            txt.set_color(HERO)
            txt.set_fontweight("bold")
        else:
            txt.set_color(SLATE)

    fig.savefig(FIG_DIR / "dose.pdf")
    plt.close(fig)


def build_dose_full() -> None:
    fig = plt.figure(figsize=(5.35, 2.30))
    ax = fig.add_axes([0.11, 0.21, 0.86, 0.73])
    style_axes(ax)
    handles = _plot_dose_core(ax, ms_scale=1.1, lw_scale=1.05)

    ax.set_xlim(-4.5, 68.5)
    ax.set_ylim(-21, 22)
    ax.set_xticks([0, 8, 16, 24, 32, 44, 56, 64])
    ax.set_xticklabels(["0", "8", "16", "24", "32", "44", "56", "64"], fontsize=8.8)
    ax.set_yticks([-20, -10, 0, 10, 20])
    ax.set_yticklabels(["−20", "−10", "0", "+10", "+20"], fontsize=8.8)
    ax.tick_params(axis="x", pad=4)
    ax.tick_params(axis="y", pad=5)
    ax.set_xlabel("Reserved class slots q (of 64)", fontsize=9.0, labelpad=5)
    ax.set_ylabel("Policy − cosine (pp)", fontsize=9.0, labelpad=5)

    leg = ax.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.01, 1.01),
        ncol=2, frameon=False, fontsize=8.8, handlelength=2.0, columnspacing=1.5,
        labelspacing=0.4, handletextpad=0.5,
    )
    for txt in leg.get_texts():
        if txt.get_text() == "SGD":
            txt.set_color(HERO)
            txt.set_fontweight("bold")
        else:
            txt.set_color(SLATE)

    fig.savefig(FIG_DIR / "dose_full.pdf")
    plt.close(fig)


def build_momentum() -> None:
    src = ROOT / "results/optimizer_families/SGD_traces.csv"
    rows = list(csv.DictReader(src.open() if src.exists() else gzip.open(str(src) + ".gz", "rt")))

    series = {}
    for order in ("mixed", "single_middle"):
        lo, med, hi = [], [], []
        for end in range(5, 201, 5):
            rr = [
                r for r in rows
                if r["variant"] == "gradient" and r["order"] == order and int(r["step"]) == end
            ]
            assert len(rr) == 40 and len(set(r["policy_seed"] for r in rr)) == 2
            vals = np.array([float(r["momentum"]) for r in rr], dtype=float)
            q25, q50, q75 = np.quantile(vals, [0.25, 0.5, 0.75])
            lo.append(q25)
            med.append(q50)
            hi.append(q75)
        series[order] = (np.array(lo), np.array(med), np.array(hi))

    xx = np.arange(0, 201, 5)
    fig = plt.figure(figsize=(4.65, 1.48))
    ax = fig.add_axes([0.11, 0.28, 0.86, 0.62])
    style_axes(ax)

    # Shaded class block (updates 80–96)
    ax.axvspan(80, 96, color=BAND_FILL, lw=0, zorder=1)
    ax.axvline(80, color=BAND_EDGE, lw=0.7, zorder=1)
    ax.axvline(96, color=BAND_EDGE, lw=0.7, zorder=1)
    ax.text(88, 0.855, "Class block", ha="center", va="bottom", fontsize=8.3, color=SLATE, fontweight="medium")

    # Shuffled
    lo_m, med_m, hi_m = series["mixed"]
    ax.fill_between(xx, np.r_[lo_m, lo_m[-1]], np.r_[hi_m, hi_m[-1]], step="post", color="#8C95A6", alpha=0.11, lw=0, zorder=2)
    l_shuf, = ax.step(xx, np.r_[med_m, med_m[-1]], where="post", color="#7A8494", ls="--", lw=1.25, zorder=3, label="Shuffled")

    # Class-block
    lo_s, med_s, hi_s = series["single_middle"]
    ax.fill_between(xx, np.r_[lo_s, lo_s[-1]], np.r_[hi_s, hi_s[-1]], step="post", color=HERO, alpha=0.13, lw=0, zorder=2)
    l_blk, = ax.step(xx, np.r_[med_s, med_s[-1]], where="post", color=HERO, ls="-", lw=1.75, zorder=4, label="Class-block")

    ax.set_xlim(0, 200)
    ax.set_ylim(0.14, 0.85)
    ax.set_xticks([0, 40, 80, 120, 160, 200])
    ax.set_xticklabels(["0", "40", "80", "120", "160", "200"], fontsize=8.5)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8"], fontsize=8.5)
    ax.tick_params(axis="x", pad=4)
    ax.tick_params(axis="y", pad=4)
    ax.set_xlabel("Classifier updates", fontsize=8.8, labelpad=4)
    ax.set_ylabel("Momentum", fontsize=8.8, labelpad=5)

    leg = ax.legend(
        handles=[l_blk, l_shuf], loc="upper right", bbox_to_anchor=(1.0, 1.02),
        ncol=2, frameon=False, fontsize=8.3, handlelength=1.8, columnspacing=1.2,
        handletextpad=0.45,
    )
    leg.get_texts()[0].set_color(HERO)
    leg.get_texts()[0].set_fontweight("bold")
    leg.get_texts()[1].set_color(SLATE)

    fig.savefig(FIG_DIR / "momentum_block.pdf")
    plt.close(fig)


def build_quadratic() -> None:
    rows = list(csv.DictReader((FIG_DIR / "quadratic.csv").open()))
    ts = np.array([float(r["t"]) for r in rows])
    learned = np.array([float(r["learned"]) for r in rows])
    low = np.array([float(r["low"]) for r in rows])
    high = np.array([float(r["high"]) for r in rows])
    optimal = np.array([float(r["optimal"]) for r in rows])
    constant = np.array([float(r["constant"]) for r in rows])

    fig = plt.figure(figsize=(4.85, 1.82))
    ax = fig.add_axes([0.12, 0.24, 0.85, 0.68])
    style_axes(ax)

    ax.fill_between(ts, low, high, color=HERO, alpha=0.13, lw=0, zorder=2)
    l_const, = ax.plot(ts, constant, color="#8C95A6", linestyle=(0, (3.2, 1.4, 1.0, 1.4)), lw=1.25, zorder=3, label="Best constant")
    l_opt, = ax.plot(ts, optimal, color=INK, linestyle=(0, (4.0, 2.0)), lw=1.35, zorder=4, label="Optimal open-loop")
    l_lrn, = ax.plot(ts, learned, color=HERO, linestyle="-", lw=1.8, zorder=5, label="Learned policy")

    ax.set_xlim(0, 39)
    ax.set_ylim(0.0, 0.105)
    ax.set_xticks([0, 10, 20, 30, 39])
    ax.set_xticklabels(["0", "10", "20", "30", "39"], fontsize=8.8)
    ax.set_yticks([0.0, 0.05, 0.10])
    ax.set_yticklabels(["0", "0.05", "0.10"], fontsize=8.8)
    ax.tick_params(axis="x", pad=4)
    ax.tick_params(axis="y", pad=5)
    ax.set_xlabel("Update t", fontsize=9.0, labelpad=4)
    ax.set_ylabel("Learning rate", fontsize=9.0, labelpad=5)

    leg = ax.legend(
        handles=[l_lrn, l_opt, l_const], loc="upper right", bbox_to_anchor=(1.0, 1.0),
        frameon=False, fontsize=8.5, handlelength=2.0, labelspacing=0.45,
        handletextpad=0.5,
    )
    leg.get_texts()[0].set_color(HERO)
    leg.get_texts()[0].set_fontweight("bold")
    leg.get_texts()[1].set_color(INK)
    leg.get_texts()[2].set_color(SLATE)

    fig.savefig(FIG_DIR / "quadratic.pdf")
    plt.close(fig)


def main() -> None:
    setup_style()
    build_severity()
    build_dose()
    build_dose_full()
    build_momentum()
    build_quadratic()
    print("Rebuilt severity.pdf, dose.pdf, dose_full.pdf, momentum_block.pdf, quadratic.pdf")


if __name__ == "__main__":
    main()

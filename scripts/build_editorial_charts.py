#!/usr/bin/env python3
"""Build all 6 CS238 report figures in a unified, luminous academic visual system
inspired by Deng et al. ("Generative Modeling via Drifting"):
  - Warm Orange (#E87A24) vs. Academic Cobalt Blue (#3B6EC2) duality
  - Delicate 4-sided hairline plot frames (#CFD6E0, 0.75 pt) & whisper grids (#EEF1F6)
  - 1:1 physical print sizing (NeurIPS 2025 textwidth = 5.5 in) so every label renders
    at crisp 8.5–9.2 pt Inter/serif math with zero downscaling and zero clutter.

Outputs in reports/final_report/figures/:
  - method.pdf         (Figure 1: 5.25 in x 1.55 in)
  - severity.pdf       (Figure 2 left:  1.98 in x 1.88 in)
  - dose.pdf           (Figure 2 right: 3.42 in x 1.88 in)
  - momentum_block.pdf (Figure 3: 4.65 in x 1.48 in)
  - quadratic.pdf      (Appendix Figure D.1: 4.85 in x 1.82 in)
  - dose_full.pdf      (Appendix Figure D.2: 5.35 in x 2.30 in)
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports/final_report/figures"

# Luminous Academic Palette (Drifting-inspired Orange + Cobalt Blue duality)
BG = "#FFFFFF"
INK = "#222A35"
SLATE = "#4E5969"
MUTED = "#768294"
FRAME = "#CFD6E0"
GRID = "#EEF1F6"
ZERO_LINE = "#B8C2D0"

ORANGE = "#E87A24"       # Hero / Learned policy / SGD
ORANGE_SOFT = "#FDF1E6"  # Warm orange tint
ORANGE_EDGE = "#EFA76A"  # Soft orange border

BLUE = "#3B6EC2"         # Reference / Shuffled / Optimal / AdamW
BLUE_SOFT = "#EDF3FC"    # Cool blue tint
BLUE_EDGE = "#9CB8E6"    # Soft blue border

CHARCOAL = "#2E3746"     # Adam
GRAY = "#8D96A5"         # RMSprop / Best constant
NEUTRAL_BG = "#F7F9FC"

SERIES = [
    ("SGD",     ORANGE,   "-",                    "o", -1.65, 1.65, 4.4, 0.95, 5),
    ("Adam",    CHARCOAL, (0, (3.2, 1.8)),        "s", -0.55, 1.25, 3.8, 0.75, 4),
    ("AdamW",   BLUE,     (0, (1.3, 1.4)),        "^",  0.55, 1.35, 4.1, 0.75, 3),
    ("RMSprop", GRAY,     (0, (3.2, 1.3, 1, 1.3)), "D",  1.65, 1.20, 3.6, 0.75, 2),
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
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "text.color": INK,
        "axes.labelcolor": SLATE,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": FRAME,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
    })


def style_drifting_axes(ax: plt.Axes) -> None:
    """Delicate 4-sided light hairline box + whisper horizontal & vertical grid."""
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(FRAME)
        ax.spines[side].set_linewidth(0.75)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.45, alpha=0.7, zorder=0)
    ax.set_axisbelow(True)


def build_method() -> None:
    """Figure 1: Clean, airy POMDP control loop in Orange (policy) + Blue (environment)."""
    fig = plt.figure(figsize=(5.35, 1.56))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 5.35)
    ax.set_ylim(0, 1.56)
    ax.axis("off")

    def card(x: float, y: float, w: float, h: float, fc: str, ec: str, lw: float = 0.8, zorder: int = 2) -> None:
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.06",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
        ))

    def arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#8B97A8", lw: float = 0.95) -> None:
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>,head_length=3.6,head_width=2.2",
            color=color, linewidth=lw, mutation_scale=1.0, zorder=4,
        ))

    # Subtle bracket framing the unobserved state (cards 1 & 2)
    ax.plot([0.08, 0.08, 2.38, 2.38], [1.34, 1.41, 1.41, 1.34], color=BLUE_EDGE, lw=0.75, zorder=1)
    ax.text(1.23, 1.445, "Unobserved state  $s_t$", ha="center", va="bottom",
            fontsize=7.6, color=BLUE, fontweight="medium")

    y0, h = 0.44, 0.86

    # 1. Class-biased stream (soft blue card)
    card(0.06, y0, 1.04, h, BLUE_SOFT, BLUE_EDGE, lw=0.75)
    ax.text(0.58, y0 + h - 0.13, "Biased stream", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=INK, zorder=3)
    # Minimal class-block visual: 3 groups of 3 clean micro-bars (blue, gray, orange)
    block_colors = [BLUE, BLUE, BLUE, "#9AA6B8", "#9AA6B8", "#9AA6B8", ORANGE, ORANGE, ORANGE]
    bx0 = 0.17
    for idx, col in enumerate(block_colors):
        gap = (idx // 3) * 0.075
        bx = bx0 + idx * 0.075 + gap
        ax.add_patch(FancyBboxPatch(
            (bx, y0 + 0.30), 0.052, 0.28, boxstyle="round,pad=0.0,rounding_size=0.015",
            facecolor=col, edgecolor="none", alpha=0.88, zorder=3,
        ))
    ax.text(0.58, y0 + 0.14, "Class blocks", ha="center", va="center",
            fontsize=7.3, color=SLATE, zorder=3)

    # 2. Classifier + Optimizer (clean neutral card with blue-tinted theta)
    card(1.26, y0, 1.14, h, NEUTRAL_BG, FRAME, lw=0.8)
    ax.text(1.83, y0 + h - 0.13, "Classifier & Opt.", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=INK, zorder=3)
    ax.add_patch(Circle((1.83, y0 + 0.46), 0.155, facecolor=BG, edgecolor=BLUE_EDGE, lw=0.95, zorder=3))
    ax.text(1.83, y0 + 0.455, r"$\theta$", ha="center", va="center",
            fontsize=10.5, color=INK, zorder=4)
    ax.text(1.83, y0 + 0.14, "SGD / Adam / RMSprop", ha="center", va="center",
            fontsize=6.9, color=SLATE, zorder=3)

    # 3. Observation o_t (clean white card)
    card(2.56, y0, 1.44, h, BG, FRAME, lw=0.8)
    ax.text(2.67, y0 + h - 0.13, "Observation", ha="left", va="center",
            fontsize=8.2, fontweight="bold", color=INK, zorder=3)
    ax.text(3.90, y0 + h - 0.13, r"$o_t$", ha="right", va="center",
            fontsize=8.6, color=BLUE, zorder=3)
    obs_lines = [
        "Probe loss & progress",
        "Gradient norm & cosine",
        "Time & current settings",
    ]
    for i, label in enumerate(obs_lines):
        ly = y0 + 0.52 - i * 0.185
        ax.add_patch(Circle((2.71, ly), 0.022, facecolor=BLUE, edgecolor="none", alpha=0.75, zorder=3))
        ax.text(2.78, ly, label, ha="left", va="center", fontsize=7.4, color=SLATE, zorder=3)

    # 4. Learned Policy (warm orange card — Drifting hero)
    card(4.16, y0, 1.13, h, ORANGE_SOFT, ORANGE_EDGE, lw=0.95)
    ax.text(4.725, y0 + h - 0.13, r"Policy $\pi_\phi$", ha="center", va="center",
            fontsize=8.4, fontweight="bold", color=INK, zorder=3)
    # Minimal 3-4-3 neural network glyph in warm orange
    layers = [
        (4.42, [y0 + 0.56, y0 + 0.44, y0 + 0.32]),
        (4.725, [y0 + 0.60, y0 + 0.49, y0 + 0.38, y0 + 0.27]),
        (5.03, [y0 + 0.56, y0 + 0.44, y0 + 0.32]),
    ]
    for (x1, ys1), (x2, ys2) in zip(layers, layers[1:]):
        for ya in ys1:
            for yb in ys2:
                ax.plot([x1, x2], [ya, yb], color=ORANGE, alpha=0.28, lw=0.55, zorder=3)
    for xl, ysl in layers:
        for yl in ysl:
            ax.add_patch(Circle((xl, yl), 0.028, facecolor=BG, edgecolor=ORANGE, lw=0.85, zorder=4))
    ax.text(4.725, y0 + 0.125, "REINFORCE · 16-unit", ha="center", va="center",
            fontsize=7.1, color=ORANGE, fontweight="medium", zorder=3)

    # Forward arrows
    mid_y = y0 + h * 0.5
    arrow(1.10, mid_y, 1.26, mid_y)
    arrow(2.40, mid_y, 2.56, mid_y)
    arrow(4.00, mid_y, 4.16, mid_y)

    # Orange feedback loop from Policy -> Classifier & Opt.
    fy = 0.165
    ax.plot([4.725, 4.725, 1.83], [y0, fy, fy], color=ORANGE, lw=1.15, zorder=3)
    ax.add_patch(FancyArrowPatch(
        (1.83, fy), (1.83, y0), arrowstyle="-|>,head_length=4.0,head_width=2.4",
        color=ORANGE, linewidth=1.15, mutation_scale=1.0, zorder=4,
    ))
    # Clean pill label on feedback line
    pill_w, pill_h = 2.02, 0.22
    pill_x = 3.28 - pill_w / 2
    card(pill_x, fy - pill_h / 2, pill_w, pill_h, BG, ORANGE_EDGE, lw=0.75, zorder=4)
    ax.text(3.28, fy, r"$\eta,\;\mu/\beta/\alpha,\;\lambda$   (every 5 updates)",
            ha="center", va="center", fontsize=7.6, color=INK, zorder=5)

    fig.savefig(FIG_DIR / "method.pdf")
    plt.close(fig)


def build_severity() -> None:
    rows = list(csv.DictReader((FIG_DIR / "severity_sgd.csv").open()))
    xs = np.array([float(r["bin"]) for r in rows])
    ys = np.array([float(r["mean_difference"]) for r in rows])
    lo = ys - np.array([float(r["ci_low"]) for r in rows])
    hi = np.array([float(r["ci_high"]) for r in rows]) - ys

    fig = plt.figure(figsize=(1.98, 1.88))
    ax = fig.add_axes([0.24, 0.24, 0.73, 0.62])
    style_drifting_axes(ax)

    # Soft orange highlight band for Q5
    ax.axvspan(4.55, 5.45, color=ORANGE_SOFT, alpha=0.95, lw=0, zorder=0)
    ax.axhline(0, color=ZERO_LINE, linestyle="--", linewidth=0.85, zorder=1)

    # Connecting segments: Q1-Q4 blue, Q4-Q5 orange
    ax.plot(xs[:4], ys[:4], color=BLUE, lw=1.55, zorder=3)
    ax.plot(xs[3:], ys[3:], color=ORANGE, lw=1.65, zorder=3)

    # Q1-Q4 points
    ax.errorbar(
        xs[:4], ys[:4], yerr=[lo[:4], hi[:4]],
        fmt="o", color=BLUE, ecolor=BLUE, elinewidth=1.05, capsize=0, alpha=0.88,
        markersize=4.8, markeredgecolor=BG, markeredgewidth=0.9, zorder=4,
    )
    # Q5 hero point
    ax.errorbar(
        xs[4:], ys[4:], yerr=[lo[4:], hi[4:]],
        fmt="o", color=ORANGE, ecolor=ORANGE, elinewidth=1.3, capsize=0,
        markersize=5.6, markeredgecolor=BG, markeredgewidth=1.0, zorder=5,
    )
    ax.text(
        4.35, 3.35, "+3.2 pp", color=ORANGE, fontsize=8.3, fontweight="bold",
        ha="right", va="center", zorder=6,
    )

    ax.set_xlim(0.55, 5.45)
    ax.set_ylim(-4.6, 6.4)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"], fontsize=8.3)
    ax.set_yticks([-4, -2, 0, 2, 4, 6])
    ax.set_yticklabels(["−4", "−2", "0", "+2", "+4", "+6"], fontsize=8.3)
    ax.tick_params(axis="both", pad=3.5)
    ax.set_xlabel("Severity quintile", fontsize=8.4, labelpad=4)
    ax.set_ylabel("Policy − cosine (pp)", fontsize=8.4, labelpad=3)
    ax.set_title("Generated orderings (SGD)", fontsize=8.8, fontweight="medium", color=INK, pad=6)

    fig.savefig(FIG_DIR / "severity.pdf")
    plt.close(fig)


def _plot_dose_core(ax: plt.Axes, ms_scale: float = 1.0, lw_scale: float = 1.0) -> list[Line2D]:
    ax.axhline(0, color=ZERO_LINE, linestyle="--", linewidth=0.85, zorder=1)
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
            markersize=ms * ms_scale, markeredgecolor=BG, markeredgewidth=0.7,
            zorder=zo + 0.2,
        )
        handles.append(
            Line2D(
                [0], [0], color=color, linestyle=ls, lw=lw * lw_scale,
                marker=marker, markersize=ms * ms_scale,
                markerfacecolor=color, markeredgecolor=BG, markeredgewidth=0.65,
                label=fam,
            )
        )
    return handles


def build_dose() -> None:
    fig = plt.figure(figsize=(3.42, 1.88))
    ax = fig.add_axes([0.13, 0.24, 0.85, 0.62])
    style_drifting_axes(ax)
    handles = _plot_dose_core(ax, ms_scale=0.95, lw_scale=0.95)

    ax.set_xlim(-4.5, 68.5)
    ax.set_ylim(-21, 22)
    ax.set_xticks([0, 8, 16, 24, 32, 44, 56, 64])
    ax.set_xticklabels(["0", "8", "16", "24", "32", "44", "56", "64"], fontsize=8.3)
    ax.set_yticks([-20, -10, 0, 10, 20])
    ax.set_yticklabels(["−20", "−10", "0", "+10", "+20"], fontsize=8.3)
    ax.tick_params(axis="both", pad=3.5)
    ax.set_xlabel("Reserved class slots $q$ (of 64)", fontsize=8.4, labelpad=4)
    ax.set_title("Ordering-bias sweep (all optimizers)", fontsize=8.8, fontweight="medium", color=INK, pad=6)

    leg = ax.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.99),
        ncol=2, frameon=True, facecolor=BG, edgecolor="none", framealpha=0.88,
        fontsize=8.0, handlelength=1.6, columnspacing=1.0, labelspacing=0.32,
        handletextpad=0.45, borderpad=0.25,
    )
    for txt in leg.get_texts():
        if txt.get_text() == "SGD":
            txt.set_color(ORANGE)
            txt.set_fontweight("bold")
        else:
            txt.set_color(SLATE)

    fig.savefig(FIG_DIR / "dose.pdf")
    plt.close(fig)


def build_dose_full() -> None:
    fig = plt.figure(figsize=(5.35, 2.28))
    ax = fig.add_axes([0.11, 0.21, 0.86, 0.73])
    style_drifting_axes(ax)
    handles = _plot_dose_core(ax, ms_scale=1.08, lw_scale=1.05)

    ax.set_xlim(-4.5, 68.5)
    ax.set_ylim(-21, 22)
    ax.set_xticks([0, 8, 16, 24, 32, 44, 56, 64])
    ax.set_xticklabels(["0", "8", "16", "24", "32", "44", "56", "64"], fontsize=8.6)
    ax.set_yticks([-20, -10, 0, 10, 20])
    ax.set_yticklabels(["−20", "−10", "0", "+10", "+20"], fontsize=8.6)
    ax.tick_params(axis="both", pad=4)
    ax.set_xlabel("Reserved class slots $q$ (of 64)", fontsize=8.8, labelpad=5)
    ax.set_ylabel("Policy − cosine (pp)", fontsize=8.8, labelpad=5)

    leg = ax.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.015, 0.985),
        ncol=2, frameon=True, facecolor=BG, edgecolor="none", framealpha=0.88,
        fontsize=8.5, handlelength=1.9, columnspacing=1.4, labelspacing=0.38,
        handletextpad=0.5, borderpad=0.3,
    )
    for txt in leg.get_texts():
        if txt.get_text() == "SGD":
            txt.set_color(ORANGE)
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
    ax = fig.add_axes([0.11, 0.27, 0.86, 0.61])
    style_drifting_axes(ax)

    # Soft blue shaded single-digit block (updates 80–96)
    ax.axvspan(80, 96, color=BLUE_SOFT, alpha=0.95, lw=0, zorder=1)
    ax.axvline(80, color=BLUE_EDGE, lw=0.65, zorder=1)
    ax.axvline(96, color=BLUE_EDGE, lw=0.65, zorder=1)
    ax.text(88, 0.865, "Class block", ha="center", va="bottom",
            fontsize=8.1, color=BLUE, fontweight="medium")

    # Shuffled (Cobalt Blue dashed + soft blue IQR)
    lo_m, med_m, hi_m = series["mixed"]
    ax.fill_between(xx, np.r_[lo_m, lo_m[-1]], np.r_[hi_m, hi_m[-1]],
                    step="post", color=BLUE, alpha=0.11, lw=0, zorder=2)
    l_shuf, = ax.step(xx, np.r_[med_m, med_m[-1]], where="post",
                      color=BLUE, ls="--", lw=1.3, zorder=3, label="Shuffled")

    # Class-block (Warm Orange solid + soft orange IQR)
    lo_s, med_s, hi_s = series["single_middle"]
    ax.fill_between(xx, np.r_[lo_s, lo_s[-1]], np.r_[hi_s, hi_s[-1]],
                    step="post", color=ORANGE, alpha=0.14, lw=0, zorder=2)
    l_blk, = ax.step(xx, np.r_[med_s, med_s[-1]], where="post",
                     color=ORANGE, ls="-", lw=1.7, zorder=4, label="Class-block")

    ax.set_xlim(0, 200)
    ax.set_ylim(0.14, 0.85)
    ax.set_xticks([0, 40, 80, 120, 160, 200])
    ax.set_xticklabels(["0", "40", "80", "120", "160", "200"], fontsize=8.3)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8"], fontsize=8.3)
    ax.tick_params(axis="both", pad=3.5)
    ax.set_xlabel("Classifier updates", fontsize=8.6, labelpad=4)
    ax.set_ylabel("Momentum", fontsize=8.6, labelpad=5)

    leg = ax.legend(
        handles=[l_blk, l_shuf], loc="upper right", bbox_to_anchor=(0.99, 0.99),
        ncol=2, frameon=True, facecolor=BG, edgecolor="none", framealpha=0.88,
        fontsize=8.1, handlelength=1.8, columnspacing=1.1, handletextpad=0.45,
        borderpad=0.25,
    )
    leg.get_texts()[0].set_color(ORANGE)
    leg.get_texts()[0].set_fontweight("bold")
    leg.get_texts()[1].set_color(BLUE)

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
    style_drifting_axes(ax)

    ax.fill_between(ts, low, high, color=ORANGE, alpha=0.14, lw=0, zorder=2)
    l_const, = ax.plot(ts, constant, color=GRAY, linestyle=(0, (2.2, 1.6)), lw=1.25, zorder=3, label="Best constant")
    l_opt, = ax.plot(ts, optimal, color=BLUE, linestyle=(0, (4.2, 2.0)), lw=1.45, zorder=4, label="Optimal open-loop")
    l_lrn, = ax.plot(ts, learned, color=ORANGE, linestyle="-", lw=1.8, zorder=5, label="Learned policy")

    ax.set_xlim(0, 39)
    ax.set_ylim(0.0, 0.105)
    ax.set_xticks([0, 10, 20, 30, 39])
    ax.set_xticklabels(["0", "10", "20", "30", "39"], fontsize=8.6)
    ax.set_yticks([0.0, 0.05, 0.10])
    ax.set_yticklabels(["0", "0.05", "0.10"], fontsize=8.6)
    ax.tick_params(axis="both", pad=4)
    ax.set_xlabel("Update $t$", fontsize=8.8, labelpad=4)
    ax.set_ylabel("Learning rate", fontsize=8.8, labelpad=5)

    leg = ax.legend(
        handles=[l_lrn, l_opt, l_const], loc="upper right", bbox_to_anchor=(0.985, 0.97),
        frameon=True, facecolor=BG, edgecolor=GRID, framealpha=0.92,
        fontsize=8.3, handlelength=2.0, labelspacing=0.42, handletextpad=0.5,
        borderpad=0.45,
    )
    leg.get_texts()[0].set_color(ORANGE)
    leg.get_texts()[0].set_fontweight("bold")
    leg.get_texts()[1].set_color(BLUE)
    leg.get_texts()[2].set_color(SLATE)

    fig.savefig(FIG_DIR / "quadratic.pdf")
    plt.close(fig)


def main() -> None:
    setup_style()
    build_method()
    build_severity()
    build_dose()
    build_dose_full()
    build_momentum()
    build_quadratic()
    print("Rebuilt all 6 figures: method, severity, dose, dose_full, momentum_block, quadratic")


if __name__ == "__main__":
    main()

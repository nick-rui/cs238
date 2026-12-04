"""Reproduce Figure 3 (SGD momentum across a class block) in the BugBasher editorial style.

Loads saved evaluation traces verbatim from results/optimizer_families/SGD_traces.csv(.gz)
(variant == "gradient", order in ("mixed", "single_middle"), step in range(5, 201, 5))
with no smoothing, computing medians and 25th-75th percentile IQRs across 20 episodes x 2 policy seeds.
"""

import csv
import gzip
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

# Register local Inter fonts if installed so pdf.fonttype=42 embeds Inter crisply.
_LOCAL_FONTS = Path.home() / ".local/share/fonts"
if _LOCAL_FONTS.exists():
    for _ttf in sorted(_LOCAL_FONTS.glob("Inter-*.ttf")):
        try:
            fm.fontManager.addfont(str(_ttf))
        except Exception:
            pass

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)

source = ROOT / "results/optimizer_families/SGD_traces.csv"
rows = list(
    csv.DictReader(
        source.open() if source.exists() else gzip.open(str(source) + ".gz", "rt")
    )
)

# BugBasher Editorial Palette
BG = "#FFFFFF"
INK_PRIMARY = "#1F2733"
INK_SECONDARY = "#5B6576"
INK_MUTED = "#8C95A6"
BAND_FILL = "#EEF1F5"
BAND_EDGE = "#D8DEE6"
GRID_COLOR = "#E6EAEF"
SPINE_COLOR = "#CBD2DC"
HERO_VERMILION = "#D84B16"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Inter",
            "DM Sans",
            "Helvetica Neue",
            "Helvetica",
            "Arial",
            "Liberation Sans",
            "DejaVu Sans",
        ],
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "text.color": INK_PRIMARY,
        "axes.labelcolor": INK_SECONDARY,
        "axes.edgecolor": SPINE_COLOR,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
    }
)

# Compute exact median and IQR across 20 episodes x 2 policy seeds (n = 40 per step)
records = []
series_data = {}
for order in ("mixed", "single_middle"):
    lo, med, hi = [], [], []
    for end in range(5, 201, 5):
        rr = [
            r
            for r in rows
            if r["variant"] == "gradient"
            and r["order"] == order
            and int(r["step"]) == end
        ]
        assert len(rr) == 40 and len(set(r["policy_seed"] for r in rr)) == 2
        vals = np.array([float(r["momentum"]) for r in rr], dtype=float)
        q25, q50, q75 = np.quantile(vals, [0.25, 0.5, 0.75])
        lo.append(q25)
        med.append(q50)
        hi.append(q75)
        records.append(
            dict(
                order=order,
                interval_start=end - 5,
                interval_end=end,
                n=len(rr),
                q25=q25,
                median=q50,
                q75=q75,
            )
        )
    series_data[order] = (np.array(lo), np.array(med), np.array(hi))

# Exact figure dimensions: 4.6in x 1.95in
fig = plt.figure(figsize=(4.6, 1.95), dpi=300, facecolor=BG)
ax = fig.add_axes([0.105, 0.215, 0.715, 0.535])
ax.set_facecolor(BG)

# Top-left editorial title and subtitle
fig.text(
    0.015,
    0.955,
    "SGD policy lowers momentum during a class block, then rebounds",
    fontsize=9.8,
    fontweight="bold",
    color=INK_PRIMARY,
    ha="left",
    va="top",
)
fig.text(
    0.015,
    0.842,
    "Median and IQR across 20 episodes \u00d7 2 policy seeds",
    fontsize=8.0,
    fontweight="normal",
    color=INK_SECONDARY,
    ha="left",
    va="top",
)

# Shaded class block band (updates 80-96) with hairline vertical edges
ax.axvspan(80, 96, color=BAND_FILL, alpha=1.0, lw=0, zorder=0)
ax.axvline(80, color=BAND_EDGE, lw=0.65, zorder=1)
ax.axvline(96, color=BAND_EDGE, lw=0.65, zorder=1)
ax.text(
    88,
    0.922,
    "Single-digit block",
    ha="center",
    va="top",
    fontsize=7.0,
    fontweight="medium",
    color=INK_SECONDARY,
    zorder=6,
)

# Hairline horizontal gridlines only
ax.set_yticks([0.2, 0.4, 0.6, 0.8])
ax.grid(axis="y", color=GRID_COLOR, lw=0.65, zorder=1)
ax.set_axisbelow(True)

# Plot step curves and IQR bands (post-step: interval [end-5, end] uses value at `end`)
xx = np.arange(0, 201, 5)

# 1. Shuffled ordering (mixed) - muted cool slate dashed
lo_m, med_m, hi_m = series_data["mixed"]
ax.fill_between(
    xx,
    np.r_[lo_m, lo_m[-1]],
    np.r_[hi_m, hi_m[-1]],
    step="post",
    color=INK_MUTED,
    alpha=0.10,
    lw=0,
    zorder=2,
)
ax.step(
    xx,
    np.r_[med_m, med_m[-1]],
    where="post",
    color=INK_MUTED,
    ls=(0, (3.2, 2.0)),
    lw=1.25,
    zorder=3,
)

# 2. Class-block ordering (single_middle) - hero signal vermilion solid
lo_s, med_s, hi_s = series_data["single_middle"]
ax.fill_between(
    xx,
    np.r_[lo_s, lo_s[-1]],
    np.r_[hi_s, hi_s[-1]],
    step="post",
    color=HERO_VERMILION,
    alpha=0.12,
    lw=0,
    zorder=2,
)
ax.step(
    xx,
    np.r_[med_s, med_s[-1]],
    where="post",
    color=HERO_VERMILION,
    ls="-",
    lw=1.75,
    zorder=4,
)

# BugBasher-style inline annotations: hollow white-filled vermilion-stroked circle + delicate #CBD2DC leader
# 1. Drop inside block: interval [85, 90] (index 17)
drop_idx = 17  # end = 90 -> interval [85, 90]
drop_x = 87.5
drop_y = float(med_s[drop_idx])
ax.plot(
    drop_x,
    drop_y,
    marker="o",
    markersize=4.3,
    markerfacecolor=BG,
    markeredgecolor=HERO_VERMILION,
    markeredgewidth=1.25,
    zorder=7,
)
ax.plot(
    [71.5, drop_x - 2.2],
    [0.320, drop_y + 0.012],
    color=SPINE_COLOR,
    lw=0.75,
    zorder=5,
)
ax.text(
    69.5,
    0.358,
    "Drops inside block",
    fontsize=7.1,
    fontweight="bold",
    color=HERO_VERMILION,
    ha="right",
    va="center",
    zorder=7,
)
ax.text(
    69.5,
    0.265,
    "cuts stale momentum",
    fontsize=6.7,
    fontweight="normal",
    color=INK_SECONDARY,
    ha="right",
    va="center",
    zorder=7,
)

# 2. Post-switch rebound: interval [100, 105] (index 20)
rebound_idx = 20  # end = 105 -> interval [100, 105]
rebound_x = 102.5
rebound_y = float(med_s[rebound_idx])
ax.plot(
    rebound_x,
    rebound_y,
    marker="o",
    markersize=4.3,
    markerfacecolor=BG,
    markeredgecolor=HERO_VERMILION,
    markeredgewidth=1.25,
    zorder=7,
)
ax.plot(
    [rebound_x + 2.1, 122.0],
    [rebound_y + 0.018, 0.822],
    color=SPINE_COLOR,
    lw=0.75,
    zorder=5,
)
ax.text(
    124.0,
    0.860,
    "Post-switch rebound",
    fontsize=7.1,
    fontweight="bold",
    color=INK_PRIMARY,
    ha="left",
    va="center",
    zorder=7,
)
ax.text(
    124.0,
    0.758,
    "briefly raises momentum",
    fontsize=6.7,
    fontweight="normal",
    color=INK_SECONDARY,
    ha="left",
    va="center",
    zorder=7,
)

# Direct end-of-line labels at right margin (x = 200) with clean non-colliding separation
end_m = float(med_m[-1])
end_s = float(med_s[-1])
ax.plot(
    [200.8, 205.2],
    [end_m, 0.605],
    color=SPINE_COLOR,
    lw=0.65,
    clip_on=False,
    zorder=5,
)
ax.text(
    206.8,
    0.605,
    "Shuffled",
    fontsize=7.3,
    fontweight="normal",
    color=INK_SECONDARY,
    ha="left",
    va="center",
    clip_on=False,
)
ax.plot(
    [200.8, 205.2],
    [end_s, 0.450],
    color=HERO_VERMILION,
    alpha=0.45,
    lw=0.65,
    clip_on=False,
    zorder=5,
)
ax.text(
    206.8,
    0.450,
    "Class-block",
    fontsize=7.3,
    fontweight="bold",
    color=HERO_VERMILION,
    ha="left",
    va="center",
    clip_on=False,
)

# Axes formatting: bottom spine only, clean tabular ticks
ax.set_xlim(0, 200)
ax.set_ylim(0.13, 0.94)
ax.set_xticks([0, 40, 80, 120, 160, 200])
ax.set_xlabel("Classifier updates", fontsize=7.6, color=INK_SECONDARY, labelpad=3.5)
ax.set_ylabel("Momentum", fontsize=7.6, color=INK_SECONDARY, labelpad=4.0)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_color(SPINE_COLOR)
ax.spines["bottom"].set_linewidth(0.85)

ax.tick_params(axis="x", which="both", length=3.0, width=0.75, color=SPINE_COLOR, pad=2.5)
ax.tick_params(axis="y", which="both", length=0, pad=4.0)

# Save deliverables (vector PDF, SVG, high-res PNG)
for ext in ("pdf", "svg", "png"):
    fig.savefig(OUT / f"momentum_block.{ext}", dpi=300, facecolor=BG)

# Also save summary CSV verbatim
with (OUT / "momentum_summary.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(records)

plt.close(fig)
print("Saved:", OUT / "momentum_block.pdf")

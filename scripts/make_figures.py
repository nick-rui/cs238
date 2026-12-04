"""Draw every figure in the final report with matplotlib.

Visual style follows Deng et al., "Generative Modeling via Drifting":
DejaVu Sans at one small size, thin black axes frames, light gray grid,
dark orange and royal blue as the only accents, pale tinted panels, and
small panels linked to a timeline by thin orange lines.

All plotted numbers are read from the CSV files saved by the experiments.
Each figure is written at its final print size and included at scale 1.
"""
import csv
import gzip
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch, Ellipse, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports/final_report/figures"

ORANGE = "#FF8C00"   # matplotlib darkorange
BLUE = "#4169E1"     # matplotlib royalblue
INK = "#000000"
GRAY = "#8C8C8C"
PANEL_EDGE = "#9A9A9A"
PANEL_BG = "#FCF9F7"
GRID = "#E7E7E7"
FS = 6.0             # one text size for everything

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": FS, "mathtext.fontset": "dejavusans",
    "axes.labelsize": FS, "axes.titlesize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
    "legend.fontsize": FS, "axes.linewidth": 0.5, "axes.edgecolor": INK,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2, "axes.titlepad": 3,
    "grid.color": GRID, "grid.linewidth": 0.4, "axes.grid": True, "axes.axisbelow": True,
    "legend.frameon": True, "legend.framealpha": 0.9, "legend.edgecolor": "#CCCCCC",
    "legend.fancybox": True, "legend.borderpad": 0.4, "legend.handlelength": 1.8,
    "patch.linewidth": 0.5, "pdf.fonttype": 42, "savefig.pad_inches": 0.02,
})


def read(name):
    return list(csv.DictReader((FIG / name).open()))


def check_text(fig, inside=()):
    """Fail if any text leaves the canvas or, for (text, patch) pairs, its panel."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_text().strip() or not t.get_visible():
            continue
        b = t.get_window_extent(r)
        assert b.x0 >= 0 and b.y0 >= 0 and b.x1 <= W and b.y1 <= H, ("off canvas", t.get_text())
    for t, p in inside:
        b, q = t.get_window_extent(r), p.get_window_extent(r)
        assert b.x0 > q.x0 + 2 and b.x1 < q.x1 - 2 and b.y0 > q.y0 + 1 and b.y1 < q.y1 - 1, ("outside panel", t.get_text())


def save(fig, name, inside=()):
    check_text(fig, inside)
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------------------------------------------------------- Figure 1
def method():
    fig = plt.figure(figsize=(5.5, 1.46))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 5.5); ax.set_ylim(0, 1.46); ax.axis("off")
    y0, h = 0.42, 0.68
    xs = [(0.08, 1.12), (1.42, 1.00), (2.64, 1.52), (4.38, 1.04)]
    titles = ["Class-biased minibatches", "Classifier + optimizer",
              r"Observation $o_t$", r"Policy $\pi_\phi$"]
    panels, inside = [], []
    for (x, w), title in zip(xs, titles):
        p = Rectangle((x, y0), w, h, fc=PANEL_BG, ec=PANEL_EDGE, lw=0.5)
        ax.add_patch(p); panels.append(p)
        ax.text(x + w / 2, y0 + h + 0.05, title, ha="center", va="bottom")
    # 1: stream of minibatches, one tick per batch, a class block in the middle
    x, w = xs[0]
    n = 32
    for i in range(n):
        block = 12 <= i < 20
        ax.add_patch(Rectangle((x + 0.085 + i * 0.03, y0 + 0.30), 0.018, 0.24,
                               fc=ORANGE if block else BLUE, ec="none", alpha=0.9 if block else 0.45))
    inside.append((ax.text(x + 0.085 + 16 * 0.03 - 0.006, y0 + 0.15, "one-class block", color=ORANGE, ha="center", va="center"), panels[0]))
    # 2: loss contours with the current parameters and one update step
    x, w = xs[1]
    cx, cy = x + 0.58, y0 + 0.30
    for k, s in enumerate([0.95, 0.72, 0.50, 0.30, 0.13]):
        for kw in (dict(fc=BLUE, ec="none", alpha=0.07), dict(fc="none", ec=BLUE, alpha=0.35, lw=0.4)):
            e = Ellipse((cx, cy), 1.0 * s, 0.62 * s, angle=18, **kw)
            ax.add_patch(e); e.set_clip_path(panels[1])
    px, py = x + 0.27, y0 + 0.50
    ax.add_patch(FancyArrowPatch((px, py), (px + 0.20, py - 0.10), arrowstyle="-|>", mutation_scale=5, lw=0.9, color=INK, shrinkA=0, shrinkB=0))
    ax.plot([px], [py], "o", ms=3, color=INK)
    inside.append((ax.text(px - 0.02, py + 0.07, r"$\theta$", ha="center", va="center"), panels[1]))
    # 3: what the policy sees
    x, w = xs[2]
    for i, s in enumerate(["probe loss and its change", "gradient norm", "gradient and memory cosines", "time, current settings"]):
        yy = y0 + h - 0.11 - i * 0.15
        ax.plot([x + 0.10], [yy], "o", ms=1.8, color=BLUE)
        inside.append((ax.text(x + 0.17, yy, s, ha="left", va="center"), panels[2]))
    # 4: small network
    x, w = xs[3]
    layers = [(x + 0.30, [0.22, 0.34, 0.46]), (x + 0.52, [0.16, 0.28, 0.40, 0.52]), (x + 0.74, [0.22, 0.34, 0.46])]
    for (xa, ya), (xb, yb) in zip(layers, layers[1:]):
        for a in ya:
            for b in yb:
                ax.plot([xa, xb], [y0 + a, y0 + b], color=ORANGE, lw=0.35, alpha=0.5)
    for xa, ya in layers:
        ax.plot([xa] * len(ya), [y0 + a for a in ya], "o", ms=2.6, mfc="white", mec=ORANGE, mew=0.6)
    # arrows left to right
    ym = y0 + h / 2
    for (xa, wa), (xb, _) in zip(xs, xs[1:]):
        ax.add_patch(FancyArrowPatch((xa + wa, ym), (xb, ym), arrowstyle="-|>", mutation_scale=5, lw=0.5, color=INK, shrinkA=1, shrinkB=1))
    # feedback
    xp, xc, yf = xs[3][0] + 0.52, xs[1][0] + xs[1][1] / 2, 0.14
    ax.plot([xp, xp, xc], [y0, yf, yf], color=ORANGE, lw=0.8, solid_joinstyle="miter", solid_capstyle="projecting")
    ax.add_patch(FancyArrowPatch((xc, yf), (xc, y0), arrowstyle="-|>", mutation_scale=6, lw=0.8, color=ORANGE, shrinkA=0, shrinkB=0))
    ax.text((xp + xc) / 2, yf, r"action every 5 updates:  $\eta,\ \mu\,/\,\beta\,/\,\alpha,\ \lambda$", ha="center", va="center",
            bbox=dict(fc="white", ec="none", pad=2))
    # hidden state bracket
    xa, xb, yb = xs[0][0], xs[1][0] + xs[1][1], y0 + h + 0.21
    ax.plot([xa, xa, xb, xb], [yb - 0.03, yb, yb, yb - 0.03], color=GRAY, lw=0.5)
    ax.text((xa + xb) / 2, yb + 0.03, r"state $s_t$, hidden from the policy", color="#555555", ha="center", va="bottom")
    save(fig, "method.pdf", inside)


# ---------------------------------------------------------------- Figure 2
OPT = [("SGD", ORANGE, "-", "o", -1.65), ("Adam", BLUE, "-", "s", -0.55),
       ("AdamW", BLUE, (0, (2, 1.5)), "^", 0.55), ("RMSprop", GRAY, "-", "D", 1.65)]


def dose_axes(ax):
    ax.axhline(0, color=INK, lw=0.4, ls=(0, (3, 3)))
    for fam, col, ls, mk, off in OPT:
        rows = read(f"dose_{fam}.csv")
        x = np.array([float(r["quota"]) for r in rows]) + off
        y = np.array([float(r["gain_pp"]) for r in rows])
        lo = y - np.array([float(r["ci_low"]) for r in rows]); hi = np.array([float(r["ci_high"]) for r in rows]) - y
        ax.errorbar(x, y, yerr=[lo, hi], color=col, ls=ls, lw=0.9, marker=mk, ms=2.4, mec="white", mew=0.3,
                    elinewidth=0.5, capsize=0, label=fam, zorder=4 if fam == "SGD" else 3)
    ax.set_xlim(-4, 68); ax.set_ylim(-22, 24)
    ax.set_xticks([0, 8, 16, 24, 32, 44, 56, 64]); ax.set_yticks([-20, -10, 0, 10, 20])
    ax.set_xlabel(r"Reserved class slots $q$ (of 64)")
    ax.legend(loc="upper left", ncol=2, columnspacing=1.2)


def fig2():
    fig = plt.figure(figsize=(5.5, 1.4))
    a = fig.add_axes([0.075, 0.215, 0.255, 0.645]); b = fig.add_axes([0.40, 0.215, 0.59, 0.645])
    rows = read("severity_sgd.csv")
    x = np.array([float(r["bin"]) for r in rows]); y = np.array([float(r["mean_difference"]) for r in rows])
    lo = y - np.array([float(r["ci_low"]) for r in rows]); hi = np.array([float(r["ci_high"]) for r in rows]) - y
    a.axvspan(4.5, 5.5, color=ORANGE, alpha=0.08, lw=0)
    a.axhline(0, color=INK, lw=0.4, ls=(0, (3, 3)))
    a.plot(x, y, color=INK, lw=0.9, zorder=2)
    a.errorbar(x[:4], y[:4], yerr=[lo[:4], hi[:4]], fmt="o", color=BLUE, ms=3, mec="white", mew=0.3, elinewidth=0.6, zorder=3)
    a.errorbar(x[4:], y[4:], yerr=[lo[4:], hi[4:]], fmt="o", color=ORANGE, ms=3.4, mec="white", mew=0.3, elinewidth=0.7, zorder=3)
    a.set_xlim(0.5, 5.5); a.set_ylim(-5, 7); a.set_xticks([1, 2, 3, 4, 5]); a.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"])
    a.set_yticks([-4, -2, 0, 2, 4, 6]); a.set_xlabel("Ordering severity"); a.set_ylabel("Policy − cosine (pp)")
    a.set_title("Generated orderings (SGD)")
    dose_axes(b); b.set_title("Ordering-bias sweep (all optimizers)")
    save(fig, "severity_dose.pdf")


def dose_full():
    fig = plt.figure(figsize=(4.4, 1.75))
    ax = fig.add_axes([0.09, 0.17, 0.89, 0.80])
    dose_axes(ax); ax.set_ylabel("Policy − cosine (pp)")
    save(fig, "dose_full.pdf")


# ---------------------------------------------------------------- Figure 3
def momentum():
    src = ROOT / "results/optimizer_families/SGD_traces.csv"
    rows = list(csv.DictReader(src.open() if src.exists() else gzip.open(str(src) + ".gz", "rt")))
    q = {}
    for order in ("mixed", "single_middle"):
        out = []
        for end in range(5, 201, 5):
            v = [float(r["momentum"]) for r in rows if r["variant"] == "gradient" and r["order"] == order and int(r["step"]) == end]
            assert len(v) == 40
            out.append(np.quantile(v, [0.25, 0.5, 0.75]))
        out.append(out[-1]); q[order] = np.array(out)
    t = np.arange(0, 201, 5)

    fig = plt.figure(figsize=(5.5, 1.55))
    ax = fig.add_axes([0.075, 0.19, 0.905, 0.42])
    ax.axvspan(80, 96, color=ORANGE, alpha=0.10, lw=0)
    ax.fill_between(t, q["mixed"][:, 0], q["mixed"][:, 2], step="post", color=BLUE, alpha=0.12, lw=0)
    ax.fill_between(t, q["single_middle"][:, 0], q["single_middle"][:, 2], step="post", color=INK, alpha=0.10, lw=0)
    ax.step(t, q["mixed"][:, 1], where="post", color=BLUE, lw=0.8, ls=(0, (3, 2)), label="Shuffled")
    ax.step(t, q["single_middle"][:, 1], where="post", color=INK, lw=1.0, label="One-class block")
    ax.set_xlim(0, 200); ax.set_ylim(0.15, 0.85); ax.set_xticks(range(0, 201, 20)); ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("Classifier update"); ax.set_ylabel(r"Momentum $\mu$")
    ax.legend(loc="lower left")

    # small panels: class make-up of the minibatch at five moments, linked to the curve
    marks = [20, 60, 87.5, 102.5, 160]
    names = ["update 20", "update 60", "updates 80–96", "update 102", "update 160"]
    pw, ph = 0.105, 0.20
    for k, (m, name) in enumerate(zip(marks, names)):
        cx = 0.075 + 0.905 * (0.10 + 0.20 * k)
        p = fig.add_axes([cx - pw / 2, 0.70, pw, ph])
        in_block = 80 <= m < 96
        hgt = np.zeros(10); 
        if in_block: hgt[3] = 1.0
        else: hgt[:] = 0.1
        p.bar(range(10), hgt, width=0.7, color=ORANGE if in_block else BLUE, alpha=0.9 if in_block else 0.6, lw=0)
        p.set_xlim(-0.8, 9.8); p.set_ylim(0, 1.12); p.set_xticks([]); p.set_yticks([]); p.grid(False)
        p.set_facecolor(PANEL_BG)
        for s in p.spines.values(): s.set_color(PANEL_EDGE)
        p.set_title(name)
        idx = int(m // 5); yv = q["single_middle"][idx, 1]
        ax.plot([m], [yv], "o", ms=3, color=ORANGE, mec="white", mew=0.3, zorder=5, clip_on=False)
        fig.add_artist(ConnectionPatch((0.5, 0), (m, yv), coordsA=p.transAxes, coordsB=ax.transData, color=ORANGE, alpha=0.45, lw=0.6))
    fig.text(0.008, 0.80, "Classes in\nminibatch", ha="left", va="center")
    save(fig, "momentum_block.pdf")


# ---------------------------------------------------------------- Figure 4
def quadratic():
    r = read("quadratic.csv"); g = lambda k: np.array([float(x[k]) for x in r])
    fig = plt.figure(figsize=(4.4, 1.55))
    ax = fig.add_axes([0.09, 0.19, 0.89, 0.78])
    ax.fill_between(g("t"), g("low"), g("high"), color=ORANGE, alpha=0.18, lw=0)
    ax.plot(g("t"), g("learned"), color=ORANGE, lw=1.1, label="Learned policy")
    ax.plot(g("t"), g("optimal"), color=INK, lw=0.9, label="Optimal open-loop schedule")
    ax.plot(g("t"), g("constant"), color=BLUE, lw=0.8, ls=(0, (3, 2)), label="Best constant")
    ax.set_xlim(0, 39); ax.set_ylim(0, 0.105); ax.set_xticks([0, 10, 20, 30, 39]); ax.set_yticks([0, 0.05, 0.10])
    ax.set_xlabel(r"Update $t$"); ax.set_ylabel("Learning rate"); ax.legend(loc="upper right")
    save(fig, "quadratic.pdf")


if __name__ == "__main__":
    method(); fig2(); dose_full(); momentum(); quadratic()
    print("ok")

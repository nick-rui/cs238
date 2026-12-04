#!/usr/bin/env python3
"""Generate Appendix Figure D.1 (Noisy Quadratic Schedule Recovery) in the
BugBasher editorial visual design system.

Reads data verbatim from `reports/final_report/figures/quadratic.csv` and
produces:
  - quadratic.pdf          (5.2in x 2.2in true vector PDF with embedded Inter)
  - quadratic_preview.png  (300 DPI rasterization for visual inspection)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from xml.sax.saxutils import escape

import cairosvg
import pymupdf

# ---------------------------------------------------------------------------
# Design tokens (BugBasher Editorial System)
# ---------------------------------------------------------------------------
BG = "#FFFFFF"
INK_PRIMARY = "#1F2733"
INK_SECONDARY = "#5B6576"
INK_MUTED = "#8C95A6"
GRID_HAIRLINE = "#E6EAEF"
SPINE_COLOR = "#CBD2DC"
LEADER_COLOR = "#CBD2DC"
HERO_VERMILION = "#D84B16"

FONT_STACK = "Inter, Liberation Sans, DejaVu Sans, sans-serif"

# Canvas dimensions in typographic points (1 in = 72 pt)
WIDTH_IN = 5.2
HEIGHT_IN = 2.2
W = WIDTH_IN * 72.0   # 374.4 pt
H = HEIGHT_IN * 72.0  # 158.4 pt

# Plot frame (pt)
PLOT_LEFT = 28.0
PLOT_RIGHT = 282.0
PLOT_TOP = 44.0
PLOT_BOTTOM = 132.0
PLOT_W = PLOT_RIGHT - PLOT_LEFT
PLOT_H = PLOT_BOTTOM - PLOT_TOP

X_MIN, X_MAX = 0.0, 39.0
Y_MIN, Y_MAX = 0.0, 0.105


def sx(x: float) -> float:
    return PLOT_LEFT + (x - X_MIN) / (X_MAX - X_MIN) * PLOT_W


def sy(y: float) -> float:
    return PLOT_BOTTOM - (y - Y_MIN) / (Y_MAX - Y_MIN) * PLOT_H


def load_data(csv_path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    with csv_path.open(newline="") as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) for k, v in r.items()})
    return rows


def polyline_points(xs: list[float], ys: list[float]) -> str:
    return " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in zip(xs, ys))


def build_svg(rows: list[dict[str, float]]) -> str:
    ts = [r["t"] for r in rows]
    learned = [r["learned"] for r in rows]
    low = [r["low"] for r in rows]
    high = [r["high"] for r in rows]
    optimal = [r["optimal"] for r in rows]
    constant = [r["constant"] for r in rows]

    # Shaded band polygon between low and high across t=0..39
    upper_pts = [f"{sx(x):.2f},{sy(y):.2f}" for x, y in zip(ts, high)]
    lower_pts = [f"{sx(x):.2f},{sy(y):.2f}" for x, y in zip(reversed(ts), reversed(low))]
    band_path = "M " + " L ".join(upper_pts) + " L " + " L ".join(lower_pts) + " Z"

    learned_pts = polyline_points(ts, learned)
    optimal_pts = polyline_points(ts, optimal)
    constant_pts = polyline_points(ts, constant)

    # Endpoint coordinates (t = 39)
    end_x = sx(39.0)
    end_const_y = sy(constant[-1])
    end_opt_y = sy(optimal[-1])
    end_learn_y = sy(learned[-1])

    # Spaced right-margin label y-positions (zero overlap, generous breathing room)
    lbl_x = end_x + 11.0
    lbl_const_y = end_const_y + 2.3        # inline with constant line
    lbl_opt_y = end_opt_y + 0.6            # gently lifted above endpoint
    lbl_learn_y = end_learn_y + 8.8        # cleanly separated below optimal

    # BugBasher-style inline callout anchored on the learned trajectory at t = 6
    callout_idx = 6
    cx = sx(ts[callout_idx])
    cy = sy(learned[callout_idx])
    # Leader ends neatly in open whitespace above the decay curve
    lx_end = 112.0
    ly_end = 56.5
    text_x = lx_end + 5.0

    # Gridlines & y-ticks
    y_ticks = [(0.0, "0"), (0.05, "0.05"), (0.10, "0.10")]
    x_ticks = [0, 10, 20, 30, 39]

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.2f}pt" height="{H:.2f}pt" '
        f'viewBox="0 0 {W:.2f} {H:.2f}">',
        "<style>",
        f"  text {{ font-family: {FONT_STACK}; font-variant-numeric: tabular-nums; }}",
        "</style>",
        f'<rect x="0" y="0" width="{W:.2f}" height="{H:.2f}" fill="{BG}"/>',
        "",
        "<!-- Title & Subtitle -->",
        f'<text x="4.0" y="13.5" font-size="9.2" font-weight="700" fill="{INK_PRIMARY}" '
        f'letter-spacing="-0.15">'
        f'{escape("LR-only policy recovers 90% of the constant-to-optimal gap on a noisy quadratic")}'
        f"</text>",
        f'<text x="4.0" y="25.0" font-size="7.6" font-weight="400" fill="{INK_SECONDARY}">'
        f'{escape("Learning rate schedule across 40 updates (mean and range across 5 policy seeds)")}'
        f"</text>",
        "",
        "<!-- Hairline Horizontal Gridlines & Y-Axis Ticks -->",
    ]

    for val, label in y_ticks:
        yy = sy(val)
        if val > 0:
            parts.append(
                f'<line x1="{PLOT_LEFT:.2f}" y1="{yy:.2f}" x2="{PLOT_RIGHT:.2f}" y2="{yy:.2f}" '
                f'stroke="{GRID_HAIRLINE}" stroke-width="0.75"/>'
            )
        parts.append(
            f'<text x="{PLOT_LEFT - 5.5:.2f}" y="{yy + 2.4:.2f}" text-anchor="end" '
            f'font-size="6.8" font-weight="400" fill="{INK_MUTED}">{label}</text>'
        )

    # Bottom spine only
    parts.append("")
    parts.append("<!-- Bottom Spine & X-Axis Ticks -->")
    parts.append(
        f'<line x1="{PLOT_LEFT:.2f}" y1="{PLOT_BOTTOM:.2f}" x2="{PLOT_RIGHT:.2f}" y2="{PLOT_BOTTOM:.2f}" '
        f'stroke="{SPINE_COLOR}" stroke-width="0.9"/>'
    )
    for xt in x_ticks:
        xx = sx(float(xt))
        parts.append(
            f'<line x1="{xx:.2f}" y1="{PLOT_BOTTOM:.2f}" x2="{xx:.2f}" y2="{PLOT_BOTTOM + 3.0:.2f}" '
            f'stroke="{SPINE_COLOR}" stroke-width="0.75"/>'
        )
        parts.append(
            f'<text x="{xx:.2f}" y="{PLOT_BOTTOM + 11.0:.2f}" text-anchor="middle" '
            f'font-size="6.8" font-weight="400" fill="{INK_MUTED}">{xt}</text>'
        )

    # X-axis label (plain text avoids CairoSVG tspan kerning drift)
    parts.append(
        f'<text x="{(PLOT_LEFT + PLOT_RIGHT) / 2.0:.2f}" y="{PLOT_BOTTOM + 22.0:.2f}" '
        f'text-anchor="middle" font-size="7.3" font-weight="500" fill="{INK_SECONDARY}">'
        f"Update t</text>"
    )

    # Callout leader line drawn beneath curves for clean intersections
    parts.append("")
    parts.append("<!-- Editorial Callout Leader (under curves) -->")
    parts.append(
        f'<line x1="{cx:.2f}" y1="{cy:.2f}" x2="{lx_end:.2f}" y2="{ly_end:.2f}" '
        f'stroke="{LEADER_COLOR}" stroke-width="0.75"/>'
    )

    # Data series
    parts.append("")
    parts.append("<!-- Data Series -->")
    # 1. Learned policy shaded band (min-max across 5 policy seeds)
    parts.append(
        f'<path d="{band_path}" fill="{HERO_VERMILION}" fill-opacity="0.12" stroke="none"/>'
    )
    # 2. Best constant LR (dash-dot, muted cool slate)
    parts.append(
        f'<polyline points="{constant_pts}" fill="none" stroke="{INK_MUTED}" '
        f'stroke-width="1.2" stroke-dasharray="4.5,2.2,1.2,2.2" stroke-linecap="round"/>'
    )
    # 3. Best open-loop schedule (crisp dashed, deep charcoal slate)
    parts.append(
        f'<polyline points="{optimal_pts}" fill="none" stroke="{INK_PRIMARY}" '
        f'stroke-width="1.4" stroke-dasharray="4.2,2.6" stroke-linecap="round" stroke-linejoin="round"/>'
    )
    # 4. Learned policy (hero signal vermilion, solid)
    parts.append(
        f'<polyline points="{learned_pts}" fill="none" stroke="{HERO_VERMILION}" '
        f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
    )
    # Subtle terminal dot on hero series
    parts.append(
        f'<circle cx="{end_x:.2f}" cy="{end_learn_y:.2f}" r="2.2" '
        f'fill="{HERO_VERMILION}" stroke="{BG}" stroke-width="0.9"/>'
    )

    # Direct right-margin labels with delicate leader connectors
    parts.append("")
    parts.append("<!-- Direct End-of-Line Labels -->")
    # Best constant (direct inline alignment)
    parts.append(
        f'<line x1="{end_x + 2.5:.2f}" y1="{end_const_y:.2f}" '
        f'x2="{lbl_x - 2.5:.2f}" y2="{end_const_y:.2f}" '
        f'stroke="{LEADER_COLOR}" stroke-width="0.75"/>'
    )
    parts.append(
        f'<text x="{lbl_x:.2f}" y="{lbl_const_y:.2f}" font-size="7.1" font-weight="500" '
        f'fill="{INK_MUTED}">Best constant</text>'
    )
    # Optimal open-loop
    parts.append(
        f'<path d="M {end_x + 2.5:.2f},{end_opt_y:.2f} L {end_x + 5.5:.2f},{end_opt_y:.2f} '
        f'L {lbl_x - 2.5:.2f},{lbl_opt_y - 2.2:.2f}" fill="none" stroke="{LEADER_COLOR}" stroke-width="0.75"/>'
    )
    parts.append(
        f'<text x="{lbl_x:.2f}" y="{lbl_opt_y:.2f}" font-size="7.1" font-weight="600" '
        f'fill="{INK_PRIMARY}">Optimal open-loop</text>'
    )
    # Learned policy
    parts.append(
        f'<path d="M {end_x + 3.2:.2f},{end_learn_y:.2f} L {end_x + 5.5:.2f},{end_learn_y:.2f} '
        f'L {lbl_x - 2.5:.2f},{lbl_learn_y - 2.2:.2f}" fill="none" stroke="{LEADER_COLOR}" stroke-width="0.75"/>'
    )
    parts.append(
        f'<text x="{lbl_x:.2f}" y="{lbl_learn_y:.2f}" font-size="7.1" font-weight="700" '
        f'fill="{HERO_VERMILION}">Learned policy</text>'
    )

    # BugBasher-style inline callout marker (on top of curves) + 2-line editorial note
    parts.append("")
    parts.append("<!-- Editorial Inline Callout -->")
    parts.append(
        f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="2.5" fill="{BG}" '
        f'stroke="{HERO_VERMILION}" stroke-width="1.35"/>'
    )
    parts.append(
        f'<text x="{text_x:.2f}" y="{ly_end + 0.5:.2f}" font-size="7.2" font-weight="700" '
        f'fill="{INK_PRIMARY}">Tracks 1/(10 + t) decay</text>'
    )
    parts.append(
        f'<text x="{text_x:.2f}" y="{ly_end + 9.5:.2f}" font-size="6.7" font-weight="400" '
        f'fill="{INK_SECONDARY}">Starts high (0.078) to cut early error,</text>'
    )
    parts.append(
        f'<text x="{text_x:.2f}" y="{ly_end + 17.8:.2f}" font-size="6.7" font-weight="400" '
        f'fill="{INK_SECONDARY}">then decays below the constant rate.</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render(csv_path: Path, out_dir: Path, dpi: int = 300) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_data(csv_path)
    svg_str = build_svg(rows)

    svg_path = out_dir / "quadratic.svg"
    pdf_path = out_dir / "quadratic.pdf"
    png_path = out_dir / "quadratic_preview.png"

    svg_path.write_text(svg_str, encoding="utf-8")
    cairosvg.svg2pdf(bytestring=svg_str.encode("utf-8"), write_to=str(pdf_path))

    # Rasterize the exact vector PDF at 300 DPI for inspection
    doc = pymupdf.open(str(pdf_path))
    page = doc[0]
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    pix.save(str(png_path))
    doc.close()

    return svg_path, pdf_path, png_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Appendix Figure D.1 (quadratic.pdf).")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("/home/ubuntu/work/cs238/reports/final_report/figures/quadratic.csv"),
        help="Path to quadratic.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/ubuntu/work/output"),
        help="Output directory for quadratic.pdf and quadratic_preview.png",
    )
    parser.add_argument("--dpi", type=int, default=300, help="PNG preview DPI")
    args = parser.parse_args()

    svg_path, pdf_path, png_path = render(args.csv, args.out_dir, dpi=args.dpi)
    print(f"Wrote:\n  {svg_path}\n  {pdf_path}\n  {png_path}")


if __name__ == "__main__":
    main()

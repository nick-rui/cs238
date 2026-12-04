#!/usr/bin/env python3
"""
Generate Figure 1 (method.pdf) for the Stanford CS238 final report:
POMDP Control Loop Architecture Diagram in the BugBasher editorial design system.

Outputs (written to --out-dir, default current directory):
  - method.pdf         (vector PDF, exact 5.5in x 1.75in for NeurIPS 2025 single-column)
  - method_preview.png (300 DPI rasterization of method.pdf for visual inspection)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Design System Tokens (BugBasher Editorial System)
# ---------------------------------------------------------------------------
CANVAS_BG = "#FFFFFF"
INK_PRIMARY = "#1F2733"
INK_SECONDARY = "#5B6576"
INK_MUTED = "#8C95A6"
FILL_MIST = "#EEF1F5"
BORDER_SLATE = "#D8DEE6"
RULE_HAIRLINE = "#E6EAEF"
RULE_BASELINE = "#CBD2DC"
ACCENT = "#D84B16"
ACCENT_TINT = "#FCEEE8"
ACCENT_STROKE_LIGHT = "#F2B8A2"
ACCENT_DARK = "#B53D10"

# Dimensions: 5.5in x 1.75in (396pt x 126pt), viewBox 880 x 280 (160 units/in)
WIDTH_IN = 5.5
HEIGHT_IN = 1.75
VB_W = 880
VB_H = 280


def build_svg() -> str:
    # --- Block 1: Class-biased minibatch stream (x=10..188, w=178) ---
    # 4 contiguous class blocks of 3 rounded micro-pills each
    block_colors = [INK_PRIMARY, INK_SECONDARY, ACCENT, "#BCC4CF"]
    pill_w = 8.5
    pill_h = 34
    inner_gap = 2.8
    block_gap = 10.0
    n_blocks = len(block_colors)
    pills_per_block = 3
    single_block_w = pills_per_block * pill_w + (pills_per_block - 1) * inner_gap
    total_pills_w = n_blocks * single_block_w + (n_blocks - 1) * block_gap
    start_x = 10 + (178 - total_pills_w) / 2.0
    pill_y = 99  # vertical center of pills = 116 (aligned with theta & MLP)

    pills_svg = [
        f'<rect x="{start_x - 7:.1f}" y="{pill_y - 7:.1f}" '
        f'width="{total_pills_w + 14:.1f}" height="{pill_h + 14:.1f}" '
        f'rx="4" fill="{FILL_MIST}" opacity="0.65"/>'
    ]
    for bi, color in enumerate(block_colors):
        bx = start_x + bi * (single_block_w + block_gap)
        for pi in range(pills_per_block):
            px = bx + pi * (pill_w + inner_gap)
            pills_svg.append(
                f'<rect x="{px:.2f}" y="{pill_y}" width="{pill_w}" height="{pill_h}" '
                f'rx="2.2" fill="{color}"/>'
            )
        pills_svg.append(
            f'<line x1="{bx + 1:.2f}" y1="{pill_y + pill_h + 12}" '
            f'x2="{bx + single_block_w - 1:.2f}" y2="{pill_y + pill_h + 12}" '
            f'stroke="{color}" stroke-width="1.6" stroke-linecap="round" opacity="0.55"/>'
        )
    pills_markup = "\n      ".join(pills_svg)

    # --- Block 4: 3-layer MLP glyph (centered around x=785, y=124) ---
    layers = [
        (745, [100, 124, 148]),
        (785, [92, 113.3, 134.7, 156]),
        (825, [100, 124, 148]),
    ]
    mlp_edges = []
    for (x1, ys1), (x2, ys2) in zip(layers[:-1], layers[1:]):
        for y1 in ys1:
            for y2 in ys2:
                mlp_edges.append(
                    f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                    f'stroke="{ACCENT_STROKE_LIGHT}" stroke-width="1.0"/>'
                )
    mlp_nodes = []
    for lx, ys in layers:
        for ly in ys:
            mlp_nodes.append(
                f'<circle cx="{lx}" cy="{ly}" r="4.8" fill="{CANVAS_BG}" '
                f'stroke="{ACCENT}" stroke-width="1.55"/>'
            )
    mlp_markup = "\n      ".join(mlp_edges + mlp_nodes)

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {VB_W} {VB_H}" width="{VB_W}" height="{VB_H}">
  <defs>
    <marker id="arrow-muted" viewBox="0 0 10 10" refX="8.2" refY="5"
            markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
      <path d="M 1.2 1.6 L 8.6 5 L 1.2 8.4 z" fill="{INK_MUTED}"/>
    </marker>
    <marker id="arrow-accent" viewBox="0 0 10 10" refX="8.2" refY="5"
            markerWidth="6.6" markerHeight="6.6" orient="auto-start-reverse">
      <path d="M 1.2 1.5 L 8.8 5 L 1.2 8.5 z" fill="{ACCENT}"/>
    </marker>
  </defs>

  <!-- Pure white canvas -->
  <rect x="0" y="0" width="{VB_W}" height="{VB_H}" fill="{CANVAS_BG}"/>

  <!-- ================================================================ -->
  <!-- TOP BRACKET: Partially observed state (spans Blocks 1 and 2)     -->
  <!-- ================================================================ -->
  <text x="203" y="18" text-anchor="middle"
        font-size="11.2" font-weight="600" letter-spacing="0.95"
        fill="{INK_MUTED}">PARTIALLY OBSERVED STATE</text>
  <path d="M 12 34 L 12 28 Q 12 25 15 25 L 391 25 Q 394 25 394 28 L 394 34"
        fill="none" stroke="{RULE_BASELINE}" stroke-width="1.15"/>

  <!-- ================================================================ -->
  <!-- BLOCK 1: Class-biased minibatch stream (x=10..188, y=42..204)    -->
  <!-- ================================================================ -->
  <g id="block-stream">
    <rect x="10" y="42" width="178" height="162" rx="6"
          fill="{CANVAS_BG}" stroke="{BORDER_SLATE}" stroke-width="1.15"/>
    <text x="99" y="69" text-anchor="middle"
          font-size="14.5" font-weight="700" fill="{INK_PRIMARY}">Class-biased stream</text>

    <!-- Non-shuffled class blocks (BugBasher micro-pills) -->
    <g id="minibatch-pills">
      {pills_markup}
    </g>

    <text x="99" y="171" text-anchor="middle"
          font-size="12.2" font-weight="500" fill="{INK_SECONDARY}">Non-shuffled minibatches</text>
    <text x="99" y="187" text-anchor="middle"
          font-size="11.0" font-weight="400" fill="{INK_MUTED}">contiguous class blocks</text>
  </g>

  <!-- Connector 1 -> 2 -->
  <line x1="188" y1="123" x2="210" y2="123"
        stroke="{INK_MUTED}" stroke-width="1.45" marker-end="url(#arrow-muted)"/>

  <!-- ================================================================ -->
  <!-- BLOCK 2: Classifier + Optimizer (x=212..396, y=42..204)          -->
  <!-- ================================================================ -->
  <g id="block-optimizer">
    <rect x="212" y="42" width="184" height="162" rx="6"
          fill="{CANVAS_BG}" stroke="{BORDER_SLATE}" stroke-width="1.15"/>
    <text x="304" y="69" text-anchor="middle"
          font-size="14.5" font-weight="700" fill="{INK_PRIMARY}">Classifier + Optimizer</text>

    <!-- Parameter badge theta -->
    <circle cx="304" cy="117" r="21.5" fill="{FILL_MIST}" stroke="{BORDER_SLATE}" stroke-width="1.1"/>
    <text x="304" y="124" text-anchor="middle"
          font-size="22" font-style="italic" font-weight="600" fill="{INK_PRIMARY}">&#x03B8;</text>

    <!-- Four optimizers -->
    <text x="304" y="171" text-anchor="middle"
          font-size="12.2" font-weight="500" fill="{INK_SECONDARY}">SGD / Adam</text>
    <text x="304" y="187" text-anchor="middle"
          font-size="12.2" font-weight="500" fill="{INK_SECONDARY}">AdamW / RMSprop</text>
  </g>

  <!-- Connector 2 -> 3 -->
  <line x1="396" y1="123" x2="418" y2="123"
        stroke="{INK_MUTED}" stroke-width="1.45" marker-end="url(#arrow-muted)"/>

  <!-- ================================================================ -->
  <!-- BLOCK 3: Observations o_t (x=420..676, y=42..204)                -->
  <!-- ================================================================ -->
  <g id="block-observations">
    <rect x="420" y="42" width="256" height="162" rx="6"
          fill="{CANVAS_BG}" stroke="{BORDER_SLATE}" stroke-width="1.15"/>

    <!-- Card header -->
    <text x="436" y="68" text-anchor="start"
          font-size="14.5" font-weight="700" fill="{INK_PRIMARY}">Observations</text>
    <text x="660" y="68" text-anchor="end"
          font-size="14.0" font-style="italic" font-weight="600" fill="{INK_MUTED}">o<tspan dy="3" font-size="10.2" font-style="italic">t</tspan></text>
    <line x1="436" y1="78" x2="660" y2="78" stroke="{RULE_HAIRLINE}" stroke-width="1.0"/>

    <!-- Row 1: Probe loss & improvement (y=101) -->
    <g transform="translate(436, 91)">
      <polyline points="1,2 7,5 12,3.5 18,9.5 23,11"
                fill="none" stroke="{ACCENT}" stroke-width="1.5"
                stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="23" cy="11" r="2.3" fill="{CANVAS_BG}" stroke="{ACCENT}" stroke-width="1.4"/>
    </g>
    <text x="470" y="101" font-size="12.8" font-weight="500" fill="{INK_PRIMARY}">Probe loss &amp; improvement</text>

    <!-- Row 2: Gradient norm (y=129) -->
    <g transform="translate(436, 119)">
      <polyline points="1,9 6,2.5 11,8 16,3.5 23,6.5"
                fill="none" stroke="{INK_SECONDARY}" stroke-width="1.45"
                stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="23" cy="6.5" r="2.1" fill="{CANVAS_BG}" stroke="{INK_SECONDARY}" stroke-width="1.3"/>
    </g>
    <text x="470" y="129" font-size="12.8" font-weight="500" fill="{INK_PRIMARY}">Gradient norm</text>

    <!-- Row 3: Gradient & memory cosine (y=157) -->
    <g transform="translate(436, 146)">
      <!-- Subtle angle arc between vectors -->
      <path d="M 11.2 11.6 A 9.2 9.2 0 0 0 9.8 7.5" fill="none" stroke="{ACCENT}" stroke-width="1.25" stroke-linecap="round"/>
      <!-- Vector 1 (gradient) -->
      <line x1="2" y1="12" x2="20.5" y2="3.2" stroke="{INK_SECONDARY}" stroke-width="1.45" stroke-linecap="round"/>
      <path d="M 16.5 2.5 L 21.4 2.8 L 18.5 6.7" fill="none" stroke="{INK_SECONDARY}" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>
      <!-- Vector 2 (memory) -->
      <line x1="2" y1="12" x2="21.8" y2="12" stroke="{INK_MUTED}" stroke-width="1.45" stroke-linecap="round"/>
      <path d="M 18.2 9.7 L 22.5 12 L 18.2 14.3" fill="none" stroke="{INK_MUTED}" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>
    </g>
    <text x="470" y="157" font-size="12.8" font-weight="500" fill="{INK_PRIMARY}">Gradient &amp; memory cosine</text>

    <!-- Row 4: Elapsed time & current settings (y=185) -->
    <g transform="translate(436, 174)">
      <line x1="1" y1="7" x2="23" y2="7" stroke="{BORDER_SLATE}" stroke-width="1.8" stroke-linecap="round"/>
      <line x1="1" y1="7" x2="14" y2="7" stroke="{INK_SECONDARY}" stroke-width="1.8" stroke-linecap="round"/>
      <circle cx="14" cy="7" r="2.8" fill="{CANVAS_BG}" stroke="{INK_SECONDARY}" stroke-width="1.45"/>
    </g>
    <text x="470" y="185" font-size="12.8" font-weight="500" fill="{INK_PRIMARY}">Elapsed time &amp; current settings</text>
  </g>

  <!-- Connector 3 -> 4 -->
  <line x1="676" y1="123" x2="698" y2="123"
        stroke="{INK_MUTED}" stroke-width="1.45" marker-end="url(#arrow-muted)"/>

  <!-- ================================================================ -->
  <!-- BLOCK 4: Learned Policy pi_phi (x=700..870, y=42..204)           -->
  <!-- ================================================================ -->
  <g id="block-policy">
    <rect x="700" y="42" width="170" height="162" rx="6"
          fill="{ACCENT_TINT}" stroke="{ACCENT}" stroke-width="1.4"/>
    <text x="785" y="69" text-anchor="middle" font-size="14.5" font-weight="700" fill="{INK_PRIMARY}">Learned Policy<tspan dx="6" font-style="italic" font-weight="700" fill="{ACCENT}">&#x03C0;</tspan><tspan dy="3" font-size="10.2" font-style="italic" font-weight="700" fill="{ACCENT}">&#x03C6;</tspan></text>

    <!-- Minimal 3-layer MLP glyph -->
    <g id="mlp-glyph">
      {mlp_markup}
    </g>

    <text x="785" y="187" text-anchor="middle"
          font-size="11.5" font-weight="600" fill="{ACCENT_DARK}">REINFORCE · 16-unit MLP</text>
  </g>

  <!-- ================================================================ -->
  <!-- FEEDBACK LOOP: Policy -> Classifier + Optimizer                  -->
  <!-- ================================================================ -->
  <g id="feedback-loop">
    <path d="M 785 204 L 785 239 Q 785 249 775 249 L 314 249 Q 304 249 304 239 L 304 206"
          fill="none" stroke="{ACCENT}" stroke-width="1.8"
          stroke-linejoin="round" marker-end="url(#arrow-accent)"/>

    <!-- Pill badge centered on horizontal segment (midpoint x=544.5, y=249) -->
    <rect x="421.5" y="236" width="246" height="26" rx="13"
          fill="{CANVAS_BG}" stroke="{ACCENT_STROKE_LIGHT}" stroke-width="1.2"/>
    <text x="544.5" y="253.2" text-anchor="middle" font-size="13.0" fill="{ACCENT}">
      <tspan font-weight="700">&#x03B7;, &#x03BC; / &#x03B2; / &#x03B1;, &#x03BB;</tspan>
      <tspan dx="10" font-weight="500" fill="{INK_SECONDARY}" font-size="12.0">every 5 updates</tspan>
    </text>
  </g>
</svg>'''
    return svg


def build_html(svg: str) -> str:
    font_regular = "/opt/.devin/browser-fonts/InterVariable.ttf"
    font_italic = "/opt/.devin/browser-fonts/InterVariable-Italic.ttf"
    font_css = ""
    if os.path.exists(font_regular):
        font_css += f"""
        @font-face {{
          font-family: 'Inter';
          src: url('file://{font_regular}') format('truetype');
          font-weight: 100 900;
          font-style: normal;
        }}
        """
    if os.path.exists(font_italic):
        font_css += f"""
        @font-face {{
          font-family: 'Inter';
          src: url('file://{font_italic}') format('truetype');
          font-weight: 100 900;
          font-style: italic;
        }}
        """

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  {font_css}
  @page {{
    size: {WIDTH_IN}in {HEIGHT_IN}in;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}
  html, body {{
    width: {WIDTH_IN}in;
    height: {HEIGHT_IN}in;
    overflow: hidden;
    background: {CANVAS_BG};
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  svg {{
    display: block;
    width: {WIDTH_IN}in;
    height: {HEIGHT_IN}in;
    font-family: 'Inter', 'DM Sans', 'Helvetica Neue', 'Liberation Sans', 'Arial', 'DejaVu Sans', sans-serif;
  }}
</style>
</head>
<body>
{svg}
</body>
</html>
"""


def render(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    svg = build_svg()
    html = build_html(svg)

    svg_path = out_dir / "method.svg"
    pdf_path = out_dir / "method.pdf"
    png_path = out_dir / "method_preview.png"

    svg_path.write_text(svg, encoding="utf-8")

    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as f:
        f.write(html)
        html_path = f.name

    try:
        cmd = [
            "google-chrome",
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            f"file://{html_path}",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    finally:
        os.unlink(html_path)

    # Verify PDF page count & dimensions, and rasterize at 300 DPI via pypdfium2
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf_path))
    assert len(doc) == 1, f"Expected 1 page, got {len(doc)}"
    page = doc[0]
    w_pt, h_pt = page.get_size()
    print(f"Generated {pdf_path} ({w_pt:.2f}pt x {h_pt:.2f}pt = {w_pt/72:.3f}in x {h_pt/72:.3f}in)")

    scale = 300 / 72.0
    bitmap = page.render(scale=scale)
    pil_img = bitmap.to_pil()
    pil_img.save(png_path, dpi=(300, 300))
    print(f"Generated {png_path} ({pil_img.size[0]}x{pil_img.size[1]} px @ 300 DPI)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Figure 1 (method.pdf) for CS238 report.")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/work/out"))
    args = parser.parse_args()
    render(args.out_dir)


if __name__ == "__main__":
    main()

"""Shared SVG primitives for the ISPD 2027 guide. Run ispd27_figures.py to redraw."""

from html import escape
from math import hypot
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "assets/img/posts/ispd-2027"
INTRO = ["capture-window", "clock-routes", "two-samples", "intro-edge", "arrival-detector"]
MAIN = """placement net-path toolchain ideal-clock clock slack-window
timing-graph endpoint-slack cell-choice pin-swap slew-load wire-rc
nand-grid branch cell-power ppa-tradeoff polarity legal-site corners scan-chain
scan normalization cost slew-excess physical-cost score-swing aes-hold
aes six-cases local-flow timing-report path-ledger vt-trial checkpoint
launcher path-switch edit-ranking conflicts tree-dp top-recall
runtime generalization policy delivery skew-recap""".split()
# Preserve existing figure numbers as readers follow links between sections.
AFTER = {
    "ideal-clock": "longer-period",
    "timing-graph": "one-endpoint",
    "wire-rc": "buffer-delay",
    "branch": "branch-load",
    "legal-site": "corner-arrivals",
    "cost": "hold-distribution",
    "aes": "reference-gap",
    "local-flow": "endpoint-rows",
    "path-ledger": "hold-ledger",
    "conflicts": "hold-window-cost",
    "top-recall": "matched-trials",
}
LABELS = {name: f"1{suffix}" for name, suffix in zip(INTRO, "ABCDE")}
for number, name in enumerate(MAIN, 2):
    LABELS[name] = f"{number:02d}"
    if name in AFTER:
        LABELS[AFTER[name]] = f"{number}A"
ORDER = list(LABELS)

INK = "#142e45"
MUTED = "#52677b"
TEAL = "#007964"
BLUE = "#275bb2"
RED = "#bd432d"
AMBER = "#a85a13"
PALE = "#f5f8fa"
GRID = "#cddae2"
WHITE = "#fff"
MINT = "#e2f4ee"
SKY = "#eaf1fd"
ROSE = "#fcece6"
SAND = "#fcf1df"


def figure_label(slug):
    return LABELS[slug]


def _dash(value):
    return f' stroke-dasharray="{value}"' if value else ""


class Fig:
    def __init__(self, slug, height, category, heading, *, numbered=True):
        self.slug = slug
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="540" height="{height}" '
            f'viewBox="0 0 540 {height}" font-family="system-ui, Helvetica Neue, Arial, sans-serif" '
            'style="font-variant-numeric:tabular-nums;letter-spacing:-.24px">',
            f"<title>{escape(heading)}</title>",
        ]
        self.rect(0.6, 0.6, 538.8, height - 1.2, PALE, "#dce5eb", 10, 1.2)
        category_x = 23
        if numbered:
            number = figure_label(slug)
            self.text(23, 34, number, 18, TEAL, weight=700)
            divider = 68 if len(number) > 2 else 58
            self.line(divider, 20, divider, 35, "#aebfc8", 1.4)
            category_x = divider + 14
        self.text(category_x, 33, category, 15, MUTED, weight=620, tracking=0.85)
        self.text(22, 67, heading, 24, INK, weight=680, tracking=-0.65)

    def raw(self, svg):
        self.parts.append(svg)

    def text(self, x, y, s, size=19, color=INK, anchor="start", weight=500, *, tracking=None):
        ls = "" if tracking is None else f' letter-spacing="{tracking}"'
        self.raw(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
            f'font-size="{size}" font-weight="{weight}"{ls}>{escape(str(s))}</text>'
        )

    def rect(self, x, y, w, h, fill=WHITE, stroke="none", r=5, sw=1.5):
        if fill == WHITE and stroke == "none" and w >= 480 and h >= 40:
            stroke, sw = "#e1e9ef", 1
        self.raw(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
        )

    def circle(self, cx, cy, r, fill=INK, stroke="none", sw=1.5):
        self.raw(
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
        )

    def line(self, x1, y1, x2, y2, color=INK, sw=2, dash=None):
        self.path(f"M{x1} {y1}L{x2} {y2}", color, sw, dash=dash)

    def path(self, d, color=INK, sw=2, fill="none", dash=None):
        self.raw(
            f'<path d="{d}" stroke="{color}" stroke-width="{sw}" stroke-linecap="round" '
            f'stroke-linejoin="round" fill="{fill}"{_dash(dash)}/>'
        )

    def arrow(self, x1, y1, x2, y2, color=INK, sw=2):
        length = hypot(x2 - x1, y2 - y1)
        dx, dy = (x2 - x1) / length, (y2 - y1) / length
        a = min(6.5 + sw, length * 0.55)
        x, y = x2 - a * dx, y2 - a * dy
        self.line(x1, y1, x + dx, y + dy, color, sw)
        self.path(
            f"M{x2} {y2}L{x - dy * a * 0.46} {y + dx * a * 0.46}L{x + dy * a * 0.46} {y - dx * a * 0.46}Z",
            "none",
            0,
            color,
        )

    def save(self):
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / (self.slug + ".svg")).write_text(
            "\n".join(self.parts + ["</svg>", ""]), encoding="utf-8"
        )

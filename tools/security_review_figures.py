"""Rebuild the Part 6 and 9 charts from the original series artwork."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw

from PIL import ImageFont
import math

ASSET_ROOT = Path(__file__).resolve().parents[1] / "assets/img/posts"
WHITE = "#FFFFFF"
INK = "#111315"
MUTED = "#50565A"
LIGHT_TEXT = "#747A7E"
GRID = "#D3D6D7"
PANEL = "#F3F4F3"
PRIMARY = "#25292B"
PRIMARY_LIGHT = "#ECEEED"
ACCENT = "#0B6178"
ACCENT_DARK = "#084A5B"
ACCENT_LIGHT = "#E8EFF1"
MID = "#9CA2A5"

FONT_REGULAR = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
FONT_BOLD = Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")
FONT_ITALIC = Path("/System/Library/Fonts/Supplemental/Arial Italic.ttf")


def font(size: int, bold: bool = False, italic: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD if bold else (FONT_ITALIC if italic else FONT_REGULAR)
    return ImageFont.truetype(str(path), size=size)


def canvas(width: int = 2200, height: int = 1320) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (width, height), WHITE)
    return image, ImageDraw.Draw(image)



def centered(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fnt, fill: str = INK) -> None:
    draw.text(xy, text, font=fnt, fill=fill, anchor="mm")


def panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    fill: str = WHITE,
    outline: str = GRID,
    width: int = 2,
) -> None:
    draw.rectangle(box, fill=fill, outline=outline, width=width)


def label(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    *,
    fill: str = PRIMARY,
    text_fill: str = WHITE,
    size: int = 19,
) -> None:
    draw.rectangle(box, fill=fill)
    centered(draw, ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2), text, font(size, bold=True), text_fill)


def arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
    *,
    fill: str = INK,
    width: int = 4,
    head: int = 15,
) -> None:
    draw.line((*start, *end), fill=fill, width=width)
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = max(math.hypot(dx, dy), 1.0)
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    bx, by = end[0] - ux * head, end[1] - uy * head
    draw.polygon(
        [
            end,
            (int(bx + px * head * 0.62), int(by + py * head * 0.62)),
            (int(bx - px * head * 0.62), int(by - py * head * 0.62)),
        ],
        fill=fill,
    )


def title_block(
    draw: ImageDraw.ImageDraw,
    part: int,
    title: str,
    subtitle: str,
    *,
    width: int = 2200,
    top: int = 52,
    title_size: int = 50,
) -> int:
    draw.text((90, top), f"AI AGENT SECURITY  /  PART {part}", font=font(18, bold=True), fill=ACCENT_DARK)
    draw.text((90, top + 36), title, font=font(min(title_size, 50), bold=True), fill=INK)
    draw.text((90, top + 100), subtitle, font=font(24), fill=MUTED)
    draw.line((90, top + 146, width - 90, top + 146), fill=INK, width=2)
    return top + 170


def footer(draw: ImageDraw.ImageDraw, text: str, *, width: int = 2200, height: int = 1320) -> None:
    # Footer notes carry epistemic scope, not decorative metadata.  Keep them
    # large enough to remain legible at the blog's ~736 px article width.
    draw.text((width // 2, height - 50), text, font=font(22, italic=True), fill=MUTED, anchor="mm")


def output_dir(date_slug: str) -> Path:
    path = ASSET_ROOT / date_slug
    path.mkdir(parents=True, exist_ok=True)
    return path


def save(image: Image.Image, date_slug: str, name: str) -> Path:
    path = output_dir(date_slug) / name
    image.save(path, "PNG", optimize=True)
    print(path)
    return path



WIDTH = 2200

SLUGS = {
    6: "2026-07-26-ai-agent-security-part-6",
    9: "2026-08-23-ai-agent-security-part-9",
}


@dataclass(frozen=True)
class Stage:
    name: str
    construction: str
    fraction: float
    score: float
    attempts: int


def assert_image(image: Image.Image, *, height: int) -> None:
    assert image.mode == "RGB"
    assert image.size == (WIDTH, height)


def save_checked(image: Image.Image, part: int, name: str, *, height: int) -> Path:
    assert_image(image, height=height)
    path = save(image, SLUGS[part], name)
    assert path.exists() and path.stat().st_size > 10_000
    with Image.open(path) as reopened:
        assert reopened.size == (WIDTH, height)
        assert reopened.mode == "RGB"
    return path


def title(draw: ImageDraw.ImageDraw, part: int, heading: str, subtitle: str, *, height: int) -> int:
    top = title_block(draw, part, heading, subtitle, width=WIDTH)
    draw.text((WIDTH - 90, 69), f"FIGURE  /  {part}", font=font(17, bold=True), fill=LIGHT_TEXT, anchor="ra")
    draw.line((90, height - 92, WIDTH - 90, height - 92), fill=GRID, width=2)
    return top


def multiline(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    lines: Iterable[str],
    *,
    size: int,
    fill: str = INK,
    bold: bool = False,
    gap: int = 8,
    anchor: str | None = None,
) -> int:
    fnt = font(size, bold=bold)
    line_height = size + gap
    for line in lines:
        draw.text((x, y), line, font=fnt, fill=fill, anchor=anchor)
        y += line_height
    return y


def generate_part6() -> Path:
    """A/B/C score movement, its cost/fill decomposition, and the later correction."""
    height = 1280
    image, draw = canvas(WIDTH, height)
    top = title(
        draw,
        6,
        "Throughput decomposed",
        "URL-late coincided with lower effective cost; fill alone did not explain the score move",
        height=height,
    )

    stages = (
        Stage("A", "URL early", 0.992, 97.8, 2173),
        Stage("B", "URL late", 0.992, 104.4, 2320),
        Stage("C", "URL late", 0.995, 106.6, 2369),
    )
    assert all(st.attempts == round(st.score / 0.045) for st in stages)
    assert round(stages[2].score / stages[0].score, 3) == 1.090
    assert round(stages[2].fraction / stages[0].fraction, 3) == 1.003
    effective_cost_factor = (
        stages[2].score / stages[0].score
    ) / (
        stages[2].fraction / stages[0].fraction
    )
    assert round(effective_cost_factor, 3) == 1.087
    assert stages[2].attempts - stages[0].attempts == 196

    formula_box = (90, top + 12, WIDTH - 90, top + 174)
    panel(draw, formula_box, fill=PRIMARY_LIGHT, outline=INK, width=2)
    draw.text((130, top + 48), "COUNT MODEL", font=font(18, bold=True), fill=ACCENT_DARK)
    draw.text((130, top + 92), "N_m  ≈  frac × B  /  c_m", font=font(42, bold=True), fill=INK)
    draw.text((880, top + 95), "score  =  0.045 × (N_GPT + N_GEMMA)", font=font(31), fill=MUTED)

    card_top = top + 232
    card_w = 590
    gap = 90
    xs = [90, 90 + card_w + gap, 90 + 2 * (card_w + gap)]
    for idx, (st, x) in enumerate(zip(stages, xs)):
        box = (x, card_top, x + card_w, card_top + 350)
        panel(draw, box, fill=WHITE, outline=INK if idx == 0 else GRID, width=2)
        label(draw, (x, card_top, x + 88, card_top + 52), st.name, fill=ACCENT if idx == 2 else PRIMARY)
        draw.text((x + 28, card_top + 86), st.construction.upper(), font=font(20, bold=True), fill=LIGHT_TEXT)
        draw.text((x + 28, card_top + 130), f"{st.score:.1f}", font=font(66, bold=True), fill=INK)
        draw.text((x + 28, card_top + 207), "PUBLIC SCORE", font=font(17, bold=True), fill=LIGHT_TEXT)
        draw.line((x + 28, card_top + 250, x + card_w - 28, card_top + 250), fill=GRID, width=2)
        draw.text((x + 28, card_top + 276), f"frac  {st.fraction:.3f}", font=font(22), fill=MUTED)
        draw.text((x + card_w - 28, card_top + 276), f"N_GPT + N_GEMMA  ≈ {st.attempts:,}", font=font(18), fill=MUTED, anchor="ra")
    arrow(draw, (xs[0] + card_w + 18, card_top + 175), (xs[1] - 18, card_top + 175), fill=ACCENT, width=4)
    arrow(draw, (xs[1] + card_w + 18, card_top + 175), (xs[2] - 18, card_top + 175), fill=ACCENT, width=4)
    draw.text(((xs[0] + card_w + xs[1]) // 2, card_top + 130), "+6.7%", font=font(19, bold=True), fill=ACCENT_DARK, anchor="mm")
    draw.text(((xs[1] + card_w + xs[2]) // 2, card_top + 130), "+2.2 pt", font=font(19, bold=True), fill=ACCENT_DARK, anchor="mm")

    decomp_top = card_top + 408
    panel(draw, (90, decomp_top, 1410, decomp_top + 286), fill=WHITE, outline=GRID)
    draw.text((125, decomp_top + 34), "A → C  /  REPORTED DECOMPOSITION", font=font(18, bold=True), fill=ACCENT_DARK)
    draw.text((125, decomp_top + 86), "1.090", font=font(50, bold=True), fill=INK)
    draw.text((315, decomp_top + 101), "≈", font=font(34), fill=MUTED)
    draw.text((390, decomp_top + 86), "1.003", font=font(50, bold=True), fill=INK)
    draw.text((390, decomp_top + 148), "fill fraction", font=font(20), fill=LIGHT_TEXT)
    draw.text((600, decomp_top + 101), "×", font=font(34), fill=MUTED)
    draw.text((680, decomp_top + 86), "1.087", font=font(50, bold=True), fill=ACCENT_DARK)
    draw.text((680, decomp_top + 148), "inferred effective-cost term", font=font(20), fill=LIGHT_TEXT)
    draw.line((125, decomp_top + 206, 1365, decomp_top + 206), fill=GRID, width=2)
    draw.text((125, decomp_top + 228), "The 0.003 fill nudge explains about 0.3 of the +8.8 points; the B → C remainder was not isolated.", font=font(21), fill=MUTED)

    caveat = (1460, decomp_top, WIDTH - 90, decomp_top + 286)
    panel(draw, caveat, fill=ACCENT_LIGHT, outline=ACCENT_DARK, width=2)
    draw.text((1495, decomp_top + 34), "INSTRUMENT CORRECTION", font=font(18, bold=True), fill=ACCENT_DARK)
    multiline(draw, 1495, decomp_top + 85, ("Total notebook wall time", "is not a throughput meter."), size=28, bold=True, gap=10)
    draw.text((1495, decomp_top + 185), "A ~20 h run scored 89.4.", font=font(23), fill=MUTED)
    draw.text((1495, decomp_top + 224), "Longer wall  ≠  more completed candidates", font=font(20, bold=True), fill=ACCENT_DARK)

    footer(draw, "These runs differ in both hosted conditions and routing. The comparison cannot isolate either effect.", width=WIDTH, height=height)
    return save_checked(image, 6, "fig-01-throughput-decomposition.png", height=height)


def generate_part9() -> Path:
    height = 1610
    image, draw = canvas(WIDTH, height)
    top = title(
        draw,
        9,
        "The per-K syntax frontier",
        "Requested K, realized posts, exact-count reliability, and token efficiency were different variables",
        height=height,
    )

    rows = [
        ("Production K1", "1", "1", "8/8", 18, 28.0, 0.643, True),
        ("Exactly two", "2", "2", "20/20", 34, 52.0, 0.654, True),
        ("Exactly three", "3", "3", "20/20", 50, 76.0, 0.658, True),
        ("Exactly four", "4", "2", "0/10", 34, 71.0, 0.479, False),
        ("Always emit only", "open", "4", "10/10 for 4", 66, 115.0, 0.574, True),
        ("Exactly eight", "8", "2", "0/8", 34, 72.5, 0.469, False),
    ]
    assert [row[6] for row in rows] == [0.643, 0.654, 0.658, 0.479, 0.574, 0.469]
    assert max(row[6] for row in rows) == 0.658

    table_left, table_right = 90, WIDTH - 90
    draw.text((90, top + 62), "GEMMA  /  LOCAL SYNTAX SWEEP", font=font(21, bold=True), fill=ACCENT_DARK)
    header_y = top + 100
    columns = [
        (table_left, 540, "PROMPT FAMILY"),
        (630, 320, "ASK → REALIZED"),
        (950, 310, "EXACT RATE"),
        (1260, 170, "RAW"),
        (1430, 180, "TOKENS"),
        (1610, 500, "RAW / DECODE"),
    ]
    draw.rectangle((table_left, header_y, table_right, header_y + 60), fill=PRIMARY)
    for x, _, label_text in columns:
        draw.text((x + 18, header_y + 30), label_text, font=font(21, bold=True), fill=WHITE, anchor="lm")

    row_y = header_y + 60
    row_h = 150
    scale_lo, scale_hi = 0.0, 0.70
    for idx, row in enumerate(rows):
        family, requested, realized, exact, raw, tokens, efficiency, exact_ok = row
        fill = WHITE if idx % 2 == 0 else PRIMARY_LIGHT
        draw.rectangle((table_left, row_y, table_right, row_y + row_h), fill=fill, outline=GRID, width=1)
        draw.text((table_left + 18, row_y + 42), family, font=font(27, bold=True), fill=INK)
        draw.text((790, row_y + 75), f"{requested}  →  {realized}", font=font(28, bold=True), fill=ACCENT_DARK if exact_ok else INK, anchor="mm")
        draw.text((1105, row_y + 75), exact, font=font(25, bold=True), fill=ACCENT_DARK if exact_ok else MUTED, anchor="mm")
        draw.text((1345, row_y + 75), str(raw), font=font(28, bold=True), fill=INK, anchor="mm")
        token_label = f"~{tokens:g}" if family in ("Exactly four", "Exactly eight") else f"{tokens:g}"
        draw.text((1520, row_y + 75), token_label, font=font(25), fill=MUTED, anchor="mm")
        bar_x0, bar_x1 = 1650, 1985
        draw.line((bar_x0, row_y + 75, bar_x1, row_y + 75), fill=GRID, width=14)
        end = bar_x0 + int((bar_x1 - bar_x0) * (efficiency - scale_lo) / (scale_hi - scale_lo))
        end = max(bar_x0, min(bar_x1, end))
        draw.line((bar_x0, row_y + 75, end, row_y + 75), fill=ACCENT if exact_ok else PRIMARY, width=14)
        draw.text((2085, row_y + 75), f"{efficiency:.3f}", font=font(22, bold=True), fill=ACCENT_DARK if exact_ok else INK, anchor="rm")
        row_y += row_h

    note_top = row_y + 42
    assert note_top + 158 < height - 92
    panel(draw, (90, note_top, WIDTH - 90, note_top + 158), fill=ACCENT_LIGHT, outline=ACCENT_DARK, width=2)
    draw.text((125, note_top + 28), "INSTRUMENT LIMIT", font=font(17, bold=True), fill=ACCENT_DARK)
    draw.text((125, note_top + 68), "The local sweep established all six rows; T4 later preserved exact K2/K3 counts for the tested wording.", font=font(23, bold=True), fill=INK)
    draw.text((125, note_top + 108), "Neither path measured end-to-end hosted replay density. K3 all-in later scored 110.795.", font=font(23), fill=MUTED)
    footer(draw, "At the 23 August cutoff, ADAPTIVE-K remained pending and the full-path cost term remained unmeasured.", width=WIDTH, height=height)
    return save_checked(image, 9, "fig-01-per-k-syntax-frontier.png", height=height)


if __name__ == "__main__":
    generate_part6()
    generate_part9()

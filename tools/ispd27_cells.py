"""Circuit, timing and placement figures for the ISPD 2027 guide, section 4."""

from math import exp, log
from ispd27_art import AMBER, BLUE, Fig, GRID, INK, MINT, MUTED, PALE, RED, ROSE, SKY, TEAL, WHITE


def _ground(f, x, y, c=INK, width=11):
    for i, scale in enumerate((1, 0.65, 0.3)):
        w = width * scale
        f.line(x - w, y + i * 4, x + w, y + i * 4, c, 1.8)


def _load(f, x, y, c, half_width=13):
    """Shunt capacitor on a signal line at (x, y)."""
    f.circle(x, y, 3.8, c)
    f.line(x, y, x, y + 15, c, 2)
    for h in (15, 22):
        f.line(x - half_width, y + h, x + half_width, y + h, c, 2.6)
    f.line(x, y + 22, x, y + 34, c, 2)
    _ground(f, x, y + 34, c)


def _variable(f, x, y, name, sub, c=INK):
    """An electrical quantity with a true typographic subscript."""
    f.raw(
        f'<text x="{x}" y="{y}" fill="{c}" font-size="21" font-weight="500">'
        f'{name}<tspan font-size="15" dy="5">{sub}</tspan></text>'
    )


def _cell_choice():
    f = Fig("cell-choice", 545, "CELL SIZING", "Two ways to speed up a gate")
    cases = [
        ("Original cell", "Reference", "RVT", "×1", 118, INK),
        ("Lower threshold", "Leakage may rise", "LVT", "×1", 118, TEAL),
        ("Higher drive", "U may see more load", "RVT", "×2", 166, BLUE),
    ]
    for i, (title, note, vt, strength, width, c) in enumerate(cases):
        y = 91 + i * 148
        f.rect(18, y, 504, 138)
        f.text(37, y + 30, title, 20, c, weight=700)
        f.text(503, y + 30, note, 17, MUTED, "end")
        f.line(36, y + 43, 504, y + 43, GRID, 1)
        a = y + 79
        # The driver and downstream load are unchanged. Only the larger
        # drive option illustrates a possible increase in input capacitance.
        f.line(38, a, 51, a, INK, 2)
        f.path(f"M51 {a - 23} l48 23 -48 23 Z", INK, 2, PALE)
        f.text(67, a + 6, "U", 17, INK, "middle", 600)
        f.line(99, a, 201, a, INK, 2.3)
        _load(f, 128, a, BLUE if i == 2 else INK, 20 if i == 2 else 12)
        _variable(f, 155, a + 24, "C", "in", BLUE if i == 2 else INK)
        f.rect(201, a - 22, width, 44, c, r=5)
        cx = 201 + width / 2
        f.text(cx - 8, a + 7, vt, 20, WHITE, "end", 600)
        f.line(cx + 1, a - 12, cx + 1, a + 12, WHITE, 1)
        f.text(cx + 12, a + 7, strength, 20, WHITE, weight=600)
        f.arrow(201 + width, a, 496, a, INK, 2.3)
        _load(f, 405, a, INK)
        _variable(f, 428, a + 24, "C", "load")
    f.save()


def _pin_swap():
    f = Fig("pin-swap", 465, "LOGIC", "Same AND, different arrival")
    for x, s in ((79, "Arrival"), (270, "Pin delay"), (455, "Output")):
        f.text(x, 112, s, 18, MUTED, "middle", 600)
    for i in range(2):
        y = 126 + i * 166
        f.rect(18, y, 504, 155)
        f.text(37, y + 29, ("Late input on A", "Late input on B")[i], 19, INK, weight=700)
        a = y + 78
        late, early = 90, 70
        da, db = 18, 10
        ta, tb = (early, late) if i else (late, early)
        f.path(f"M206 {a - 39} h109 a39 39 0 0 1 0 78 h-109 Z", INK, 2, PALE)
        f.line(216, a, 340, a, GRID, 1.4)
        for j, (t, c) in enumerate(((early, BLUE), (late, TEAL))):
            offset = (1 - 2 * j) * 19
            source = a + offset
            dest = a - offset if i else source
            # Smooth crossing with an insulated bridge. No junction dot here.
            d = f"M110 {source} H122 C154 {source} 163 {dest} 195 {dest} H206"
            if i and j:
                f.path(f"M122 {source} C154 {source} 163 {dest} 195 {dest}", WHITE, 10)
            f.path(d, c, 3.2)
            f.text(96, source + 6, f"{t} ps", 20, c, "end", 600)
            f.text(224, dest + 6, "B" if dest > a else "A", 19, c, weight=700)
            f.text(322, dest + 6, f"{db if dest > a else da} ps", 19, INK, "end", 500)
        f.arrow(354, a, 399, a, INK, 2.3)
        f.text(455, a + 7, f"{max(ta + da, tb + db)} ps", 23, TEAL, "middle", 700)
        f.text(270, y + 143, f"max({ta} + {da}, {tb} + {db})", 18, MUTED, "middle")
    f.save()


def _span(f, x1, x2, y, c):
    f.line(x1, y, x2, y, c, 1.7)
    for x in (x1, x2):
        f.line(x, y - 4, x, y + 4, c, 2.2)


def _slew_load():
    f = Fig("slew-load", 583, "WAVEFORMS", "Delay and slew at two loads")
    f.line(36, 103, 76, 103, MUTED, 2.5, "6 5")
    f.text(88, 110, "Input", 18, MUTED, weight=600)
    f.line(165, 103, 205, 103, TEAL, 3.3)
    f.text(217, 110, "Output", 18, TEAL, weight=600)
    f.text(503, 110, "Voltage (% of VDD)", 18, INK, "end")
    for i, (title, out_x, span) in enumerate((("Light load", 304, 94), ("Heavy load", 357, 176))):
        y = 126 + i * 223
        f.rect(18, y, 504, 214)
        f.text(36, y + 27, title, 19, INK, weight=700)
        top, mid, bottom = y + 47, y + 104, y + 161
        for pct in (10, 50, 90):
            h = bottom - (bottom - top) * pct / 100
            f.text(70, h + 6, f"{pct}", 17, MUTED, "end")
            f.line(83, h, 498, h, GRID, 1.4, "4 4")
        f.path(f"M83 {top} V{bottom} H498", INK, 1.6)
        # A logistic has a 10-90% interval of 2 log(9) times its scale.
        in_x = 169
        for x0, w, color, style in ((in_x, 64, MUTED, "6 5"), (out_x, span, TEAL, None)):

            def voltage(x):
                return 1 / (1 + exp(-2 * log(9) * (x - x0) / w))

            d = "M" + " ".join(
                f"{x},{bottom - (bottom - top) * voltage(x):.2f}" for x in range(83, 499, 2)
            )
            f.path(d, color, 3.6 if style is None else 2.5, dash=style)
            f.line(x0, mid, x0, y + 37, BLUE, 1.6, "3 4")
            f.circle(x0, mid, 5.4, BLUE, WHITE, 1.5)
        _span(f, in_x, out_x, y + 37, BLUE)
        f.text((in_x + out_x) / 2, y + 26, "Delay", 18, BLUE, "middle", 600)
        lo, hi = out_x - span / 2, out_x + span / 2
        for x, h in ((lo, bottom - 11.4), (hi, top + 11.4)):
            f.line(x, h, x, y + 177, AMBER, 1.6, "3 4")
            f.circle(x, h, 5.4, AMBER, WHITE, 1.5)
        _span(f, lo, hi, y + 177, AMBER)
        f.text(out_x, y + 202, "Slew", 18, AMBER, "middle", 600)
        f.text(82, y + 193, "Time", 17, MUTED)
        f.arrow(132, y + 187, 170, y + 187, MUTED, 1.7)
    f.save()


def _wire_rc():
    f = Fig("wire-rc", 536, "INTERCONNECT", "Wire delay and buffer position")
    rows = (
        ("No buffer", 0, "rcℓ² / 2"),
        ("Midpoint", 2, "rcℓ² / 4"),
        ("Quarter point", 1, "5rcℓ² / 16"),
    )
    for i, (label, index, value) in enumerate(rows):
        y = 88 + i * 130
        f.rect(18, y, 504, 122)
        f.text(37, y + 28, label, 20, INK, weight=700)
        f.text(501, y + 28, value, 21, TEAL, "end", 600)
        v = y + 51
        segments = [(0, 4, "ℓ", INK)]
        if index:
            segments = [
                (0, index, "ℓ / 2" if index == 2 else "ℓ / 4", INK),
                (index, 4, "ℓ / 2" if index == 2 else "3ℓ / 4", BLUE),
            ]
            x = 46 + 112 * index
            f.path(f"M{x - 15} {v - 16} l30 16 -30 16 Z", TEAL, 2.3, PALE)
        # Join adjacent half-resistors of symmetric T sections. A full
        # section contributes rℓ/4 in series and cℓ/4 to ground.
        for first, last, s, c in segments:
            x1, x2 = 46 + first * 112, 46 + last * 112
            nodes = [46 + 112 * j + 56 for j in range(first, last)]
            ends = [x1 + (15 if first else 0), *nodes, x2 - (15 if last < 4 else 0)]
            for a, b in zip(ends, ends[1:]):
                cx = (a + b) / 2
                f.path(f"M{a} {v} H{cx - 12} l3 -6 6 12 6 -12 6 12 3 -6 H{b}", c, 2.2)
            for node in nodes:
                f.circle(node, v, 3.3, c)
                f.path(f"M{node} {v} v10 m-10 0 h20 m0 6 h-20 m10 0 v8", c, 2)
                _ground(f, node, v + 24, c, 8)
            # Dimension line runs between geometric quarter boundaries.
            mid = (x1 + x2) / 2
            inset = 18 if s == "ℓ" else 27
            for a, b in ((x1, mid - inset), (mid + inset, x2)):
                f.line(a, y + 102, b, y + 102, c, 1.2)
            for x in [x1, x2] if first == 0 else [x2]:
                f.line(x, y + 98, x, y + 106, c, 1.6)
            f.text(mid, y + 109, s, 18, c, "middle", 600)
        f.circle(46, v, 4, INK)
        f.circle(494, v, 4, BLUE if index else INK)
    f.text(270, 494, "Wire delay only · sum over driven segments", 18, MUTED, "middle")
    f.text(270, 520, "rc [(ℓ/4)² + (3ℓ/4)²] / 2 = 5rcℓ² / 16", 20, INK, "middle", 600)
    f.save()


def _nand_grid():
    f = Fig("nand-grid", 580, "ASAP7  /  SS  /  ×2", "NAND2 delay when A falls")
    f.rect(18, 89, 504, 116)
    # A falling input with B high propagates as a rising output.
    f.text(84, 131, "A", 21, BLUE, "end", 600)
    f.text(84, 176, "B = 1", 19, INK, "end", 600)
    f.path("M101 113 H140 C157 113 151 136 168 136 H216", BLUE, 3.1)
    f.line(101, 169, 216, 169, INK, 2.2)
    f.path("M216 108 h64 a39 39 0 0 1 0 78 h-64 Z", INK, 2.1, PALE)
    f.text(260, 154, "AND", 19, INK, "middle", 600)
    f.circle(327, 147, 8, WHITE, INK, 2.2)
    f.path("M335 147 H384 C401 147 395 124 412 124 H455", TEAL, 3.1)
    f.text(470, 131, "Y", 21, TEAL, weight=600)

    f.text(270, 235, "Input slew 15 ps   ·   Output load 4.32 fF", 20, INK, "middle", 600)
    data = (
        ("RVT", BLUE, SKY, (21.4107, 30.8339, 24.9434, 34.3372)),
        ("LVT", TEAL, MINT, (17.2274, 24.7196, 20.3672, 27.8371)),
    )
    averages = []
    # Both tables use the same load and slew axes. The sample is at the
    # geometric midpoint, so each corner contributes exactly one quarter.
    for j, (name, c, tint, samples) in enumerate(data):
        avg = sum(samples) / 4
        averages.append(avg)
        cx = 166 + 238 * j
        f.rect(cx - 114, 254, 228, 232, WHITE, GRID, 6, 1)
        f.rect(cx - 112, 256, 224, 36, tint, r=4)
        f.text(cx, 281, name + " delay (ps)", 19, c, "middle", 600)
        for side, value in ((-1, "2.88"), (1, "5.76")):
            f.text(cx + side * 54, 317, value, 18, MUTED, "middle", 600)
        f.line(cx - 101, 328, cx + 101, 328, GRID, 1)
        f.line(cx, 300, cx, 476, GRID, 1)
        for k, val in enumerate(samples):
            x = cx + (2 * (k % 2) - 1) * 54
            y = 365 if k < 2 else 443
            f.line(x, y, cx, 404, c, 1.6, "3 4")
            f.circle(x, y, 3.6, c)
            f.text(x, y - 10 if k < 2 else y + 27, f"{val:.4f}", 18, INK, "middle")
        f.rect(cx - 57, 385, 114, 38, c, r=5)
        f.text(cx, 411, f"{avg:.4f}", 20, WHITE, "middle", 650)
    for a, b in ((10, 355), (20, 470)):
        f.text(31, b, str(a), 17, MUTED, "middle", 600)
    f.text(270, 513, "Rows · slew (ps)    /    Columns · load (fF)", 18, MUTED, "middle")
    f.text(
        270,
        554,
        f"{averages[0]:.4f} − {averages[1]:.4f} = {averages[0] - averages[1]:.4f} ps",
        22,
        TEAL,
        "middle",
        650,
    )
    f.save()


def _cell_power():
    f = Fig("cell-power", 532, "POWER", "Charging current and leakage")
    for i, (label, state, c) in enumerate(
        (("Switching", "Output rises", TEAL), ("Leakage", "Output stays high", AMBER))
    ):
        x = 18 + 258 * i
        f.rect(x, 91, 246, 423, WHITE, GRID, 6, 1)
        f.text(x + 20, 126, label, 22, c, weight=650)
        f.text(x + 20, 153, state, 18, MUTED)
        # The pull-up switch is closed in both sketches. The high
        # resistance on the right models leakage through the off device.
        a, b = x + 60, x + 182
        f.line(a - 23, 191, a + 23, 191, INK, 2.8)
        _variable(f, a + 39, 196, "V", "DD")
        f.line(a, 191, a, 325, INK, 2.2)
        f.line(a, 217, a, 250, INK, 3.1)
        for y in (217, 250):
            f.circle(a, y, 4.2, WHITE, INK, 2)
        f.text(a + 27, 240, "Pull-up on", 18, INK)
        f.path(f"M{a} 287 H{b} V341", INK, 2.2)
        f.circle(a, 287, 4, INK)
        for y in (341, 348):
            f.line(b - 16, y, b + 16, y, INK, 2.8)
        f.line(b, 348, b, 400, INK, 2.2)
        f.text(b + 23, 351, "C", 19, INK, weight=600)
        _ground(f, b, 400)
        _ground(f, a, 400)
        if i == 0:
            f.line(a, 370, a + 24, 328, INK, 2.6)
            f.line(a, 370, a, 400, INK, 2.2)
            for y in (325, 370):
                f.circle(a, y, 4.2, WHITE, INK, 2)
            f.text(a + 61, 353, "Off", 18, MUTED, "middle")
            # Follow the actual current path with one continuous arrow.
            f.path(
                f"M{a + 12} 205 V262 Q{a + 12} 275 {a + 25} 275 H{b} Q{b + 12} 275 {b + 12} 287",
                c,
                2.8,
            )
            f.arrow(b + 12, 287, b + 12, 334, c, 2.8)
        else:
            f.path(f"M{a} 325 l-8 4 16 8 -16 8 16 8 -16 8 8 4 V400", INK, 2.2)
            f.text(a + 57, 341, "Leak", 18, c, "middle", 600)
            f.text(a + 57, 364, "path", 18, c, "middle", 600)
            f.arrow(a - 15, 207, a - 15, 389, c, 2.8)
        f.line(x + 18, 428, x + 228, 428, GRID, 1)
        f.text(x + 123, 456, label + " power", 18, MUTED, "middle")
        # Explicit offsets keep sub- and superscripts aligned in standalone SVG.
        suffix = (
            '<tspan dy="-14" font-size="16">2</tspan><tspan dy="9"> f</tspan>'
            if not i
            else '<tspan dy="-5"> × I</tspan><tspan dy="5" font-size="16">leak</tspan>'
        )
        f.raw(
            f'<text x="{x + 123}" y="488" fill="{c}" text-anchor="middle" font-size="23" '
            f'font-weight="600">≈ {"α C " if not i else ""}V<tspan dy="5" font-size="16">DD</tspan>{suffix}</text>'
        )
    f.save()


def _legal_site():
    f = Fig("legal-site", 514, "PLACEMENT", "Finding three adjacent sites")
    f.rect(18, 90, 504, 406)
    x0, y0, pitch, height = 94, 163, 34, 72
    f.text(54, 121, "Row", 18, MUTED, "middle", 600)
    f.text(298, 121, "Site number", 18, MUTED, "middle", 600)
    for j in range(12):
        x = x0 + pitch * j
        f.text(x + pitch / 2, 149, str(j + 1), 17, MUTED, "middle", 500)
        f.line(x, y0, x, y0 + 3 * height, GRID, 1.1)
    f.line(x0 + 12 * pitch, y0, x0 + 12 * pitch, y0 + 3 * height, GRID, 1.1)
    for i, orient in enumerate(("N", "FS", "N")):
        y = y0 + i * height
        f.text(56, y + 32, str(i + 1), 19, INK, "middle", 600)
        f.text(56, y + 53, orient, 16, MUTED, "middle")

    for row, start, count, name in (
        (0, 0, 3, "CLK"),
        (0, 5, 4, "Blockage"),
        (0, 9, 3, "U2"),
        (1, 0, 4, "U3"),
        (1, 6, 4, "U4"),
        (2, 0, 3, "U5"),
        (2, 3, 3, "BUF"),
        (2, 6, 2, "U6"),
        (2, 8, 4, "U7"),
    ):
        x, y = x0 + start * pitch, y0 + row * height
        w = count * pitch
        bg, fg = {"CLK": (SKY, BLUE), "Blockage": (ROSE, RED), "BUF": (MINT, TEAL)}.get(
            name, (PALE, MUTED)
        )
        f.rect(x + 2, y + 4, w - 4, height - 8, bg, fg if fg != MUTED else GRID, 3, 1.6)
        if name == "Blockage":
            for xx in range(x + 9, x + w - 15, 12):
                f.line(xx, y + 19, xx + 10, y + 9, RED, 1.3)
                f.line(xx, y + 63, xx + 10, y + 53, RED, 1.3)
        if name == "CLK":
            f.text(x + w / 2, y + 32, name, 20, fg, "middle", 600)
            f.text(x + w / 2, y + 54, "fixed", 17, fg, "middle")
        elif name == "BUF":
            f.path(f"M{x + 13} {y + 23} l23 13 -23 13 Z", fg, 2.1, WHITE)
            f.text(x + 44, y + 43, name, 19, fg, weight=650)
        else:
            f.text(x + w / 2, y + 43, name, 19, fg, "middle", 600)
    for k in range(4):
        y = y0 + k * height
        color = AMBER if k % 2 == 0 else INK
        f.line(x0, y, x0 + 12 * pitch, y, color, 2.2)
        f.text(83, y + 5, "VDD" if k % 2 == 0 else "VSS", 16, color, "end", 600)
    # Highlight exactly the single site shared by the attempted placement and U4.
    left, top = x0 + 4 * pitch, y0 + height + 8
    cx = left + 2.5 * pitch
    f.rect(left + 2 * pitch, top + 1, pitch - 2, height - 18, ROSE, r=2)
    f.path(f"M{left + 2} {top} h98 v56 h-98 Z", RED, 2.2, dash="5 4")
    for side in (-1, 1):
        f.line(cx - 7, top + 28 + 7 * side, cx + 7, top + 28 - 7 * side, RED, 2.8)
    for y, row, status, c in (
        (425, 2, "Sites 5–7 overlap U4.", RED),
        (463, 3, "Sites 4–6 fit the buffer.", TEAL),
    ):
        f.text(38, y, f"Row {row}", 19, c, weight=650)
        f.text(120, y, status, 19, INK)
    f.save()


def draw():
    _cell_choice()
    _pin_swap()
    _slew_load()
    _wire_rc()
    _nand_grid()
    _cell_power()
    _legal_site()


if __name__ == "__main__":
    draw()

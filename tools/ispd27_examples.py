"""Diagrams linking the sensor, timing graph and report examples."""

from ispd27_art import AMBER, BLUE, Fig, GRID, INK, MINT, MUTED, PALE, RED, ROSE, SKY, TEAL, WHITE


def _mid(f, x, y, text, color=INK, size=18, weight=600):
    f.text(x, y, text, size, color, "middle", weight)


def detector():
    f = Fig("arrival-detector", 466, "SENSOR  /  LOGIC", "Which pair signals a new arrival?")
    f.rect(16, 86, 508, 152)
    f.text(34, 131, "Left Q", 18, TEAL, weight=650)
    f.text(34, 198, "Right Q", 18, BLUE, weight=650)
    f.line(118, 125, 306, 125, TEAL, 2.6)
    f.line(118, 192, 161, 192, BLUE, 2.6)
    f.path("M161 172 L202 192 L161 212 Z", BLUE, 2.2, SKY)
    f.circle(208, 192, 6, WHITE, BLUE, 2)
    f.path("M214 192 H263 V165 H306", BLUE, 2.6)
    _mid(f, 183, 161, "NOT", BLUE, 16)
    f.path("M306 107 H352 A38 38 0 0 1 352 183 H306 Z", INK, 2.3, PALE)
    _mid(f, 345, 151, "AND")
    f.arrow(390, 145, 438, 145, TEAL, 2.6)
    f.text(448, 151, "rose", 20, TEAL, weight=680)
    f.rect(16, 250, 508, 200)
    cols = [77, 188, 324, 461]
    for x, name in zip(cols, ("Left Q", "Right Q", "NOT Right Q", "rose")):
        _mid(f, x, 280, name, MUTED, 17)
    f.line(30, 293, 510, 293, GRID, 1.4)
    for i, (left, right) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
        result = left & (1 - right)
        y = 319 + 36 * i
        if result:
            f.rect(29, y - 23, 482, 34, MINT)
        for x, value in zip(cols, (left, right, 1 - right, result)):
            _mid(f, x, y, str(value), TEAL if result else INK, 19, 720 if result else 500)
    f.save()


def period():
    f = Fig("longer-period", 422, "CLOCK PERIOD  /  EXAMPLE", "A slower clock moves the next edge")
    f.rect(16, 88, 508, 318)
    _mid(f, 141, 120, "First edge", BLUE)
    _mid(f, 407, 120, "Next edge", BLUE)
    # Both periods share the same time axis, with the first right CK at 40 ps.
    for x in (141, 405, 471):
        f.line(x, 132, x, 307, GRID, 1.8, "4 5")
    for i, t in enumerate((800, 1000)):
        x = 141 + t * 0.33
        y = 191 + i * 97
        f.text(110, y + 6, f"{t:,} ps", 17, INK, "end", 620)
        f.rect(141, y - 20, 35 * 0.33, 40, MINT, r=0)
        f.rect(x - 40 * 0.33, y - 20, 40 * 0.33, 40, SKY, r=0)
        f.path(f"M121 {y+12} H141 v-24 H{(141+x)/2} v24 H{x} v-24 H497", BLUE, 2.6)
        _mid(f, 141, y - 30, "40", BLUE)
        _mid(f, x, y - 30, f"{t+40:,}", BLUE)
    f.line(33, 320, 507, 320, GRID, 1.4)
    for x, fill, title, note in ((36, MINT, "Hold until", "75 → 75 ps"), (272, SKY, "Setup deadline", "800 → 1,000 ps")):
        f.rect(x, 337, 19, 18, fill, INK, 2, 1)
        f.text(x + 30, 352, title, 17, MUTED, weight=620)
        f.text(x + 30, 383, note, 20, TEAL if fill == MINT else BLUE, weight=700)
    f.save()


def endpoint():
    f = Fig("one-endpoint", 425, "SETUP  /  TWO PATHS", "Two late arrivals at one D pin")
    f.rect(16, 87, 508, 203)
    f.text(34, 120, "At Y", 18, MUTED, weight=640)
    _mid(f, 234, 120, "Same wire", MUTED)
    _mid(f, 428, 120, "At D", MUTED)
    for i, (letter, arrival, at_d, color) in enumerate((("A", 60, 70, RED), ("B", 45, 55, BLUE))):
        y = 159 + i * 46
        f.text(35, y + 6, f"Via {letter}   {arrival} ps", 17, color, weight=650)
        f.arrow(156, y, 355, y, color, 2.3)
        f.rect(191, y - 15, 86, 30, WHITE, r=0)
        _mid(f, 234, y + 6, "+10 ps", color, 17)
        _mid(f, 428, y + 6, f"{at_d} ps", color, 19, 680)
    f.line(34, 234, 505, 234, GRID, 1.2)
    _mid(f, 270, 266, "Setup deadline at D = 50 ps", INK, 19)
    f.rect(16, 302, 508, 107)
    for x, s, c in ((146, "50 − 70 = −20 ps", RED), (392, "50 − 55 = −5 ps", BLUE)):
        _mid(f, x, 335, s, c, 19)
    f.rect(33, 353, 474, 40, ROSE)
    _mid(f, 270, 380, "D contributes −20 ps to TNS", RED, 20, 690)
    f.save()


def reference_gap():
    """Draw all three scores on a single linear scale. X is hypothetical."""
    f = Fig("reference-gap", 404, "AES  /  BEFORE RUNTIME", "A negative score can still be a gain")
    f.rect(16, 87, 508, 301)
    first, last = 68, 470
    base, ref, gain = -0.362165, 0.591343, 0.100000
    scale = (last - first) / (ref - base)
    trial, zero = first + gain * scale, first - base * scale
    _mid(f, 270, 123, f"Gap to reference = {ref - base:.6f}", INK, 19, 650)
    f.line(first, 145, last, 145, MUTED, 1.8)
    for x in (first, last):
        f.line(x, 137, x, 153, MUTED, 1.8)
        f.line(x, 156, x, 220, GRID, 1.5, "4 4")
    f.line(36, 221, 499, 221, MUTED, 1.9)
    f.line(zero, 205, zero, 276, MUTED, 1.5, "3 4")
    _mid(f, zero, 196, "0", MUTED)
    f.line(first, 221, trial, 221, TEAL, 8)
    for x, c in ((first, INK), (trial, TEAL), (last, BLUE)):
        f.circle(x, 221, 7.7, c, WHITE, 1.7)
    f.line(trial, 189, trial, 210, TEAL, 1.7)
    _mid(f, trial, 181, "X = −0.262165", TEAL, 18, 720)
    for x, title, score, c in [(37, "Input B", "−0.362165", INK), (501, "Reference R", "+0.591343", BLUE)]:
        anchor = "start" if c == INK else "end"
        f.text(x, 260, title, 17, c, anchor, 620)
        f.text(x, 285, score, 19, c, anchor, 680)
    f.rect(33, 305, 474, 67, MINT)
    _mid(f, 270, 332, "Trial X = −0.362165 + 0.10 = −0.262165", TEAL, 18)
    _mid(f, 270, 358, "0.10 / 0.953508 ≈ 10.5% of the gap", TEAL, 18, 700)
    f.save()


def rows():
    f = Fig("endpoint-rows", 448, "BC HOLD  /  EXAMPLE", "Two failures before and after")
    f.rect(16, 88, 508, 208)
    for x, name in zip((81, 195, 304, 440), ("Pin", "Before", "After", "Status")):
        _mid(f, x, 120, name, MUTED)
    f.line(34, 133, 506, 133, GRID, 1.4)
    for i, (pin, prev, curr, status, color) in enumerate((
        ("F/D", 1, -1, "New", RED),
        ("G/D", -6, -7, "Still fails", MUTED),
        ("H/D", -12, 2, "Fixed", TEAL),
    )):
        y = 165 + 49 * i
        _mid(f, 81, y + 6, pin)
        for x, value in ((195, prev), (304, curr)):
            f.rect(x - 48, y - 18, 96, 36, MINT if value >= 0 else ROSE)
            _mid(f, x, y + 6, f"{value:+d} ps".replace("-", "−"), TEAL if value >= 0 else RED)
        _mid(f, 440, y + 6, status, color, 17)
    f.rect(16, 309, 508, 123)
    for i, (name, before, after) in enumerate((("WNS", "−12 ps", "−7 ps"), ("TNS", "−18 ps", "−8 ps"))):
        y = 344 + i * 45
        f.text(46, y + 7, name, 19, INK, weight=650)
        _mid(f, 204, y + 7, before, INK, 20)
        f.arrow(267, y, 333, y, MUTED, 2)
        _mid(f, 414, y + 7, after, TEAL, 20)
    f.save()


def hold_report():
    f = Fig("hold-ledger", 440, "HOLD  /  WORKED EXAMPLE", "Read both sides of a hold check")
    f.rect(16, 86, 508, 338)
    _mid(f, 268, 117, "Time from the clock source (ps)", MUTED, 17)
    x0, scale = 65, 2.34
    for i, (title, parts, col) in enumerate((
        ("Arrival at D", ((100, "Clock to L"), (25, "CK-Q"), (40, "Q to D")), TEAL),
        ("Hold until", ((140, "Clock to R"), (35, "Hold")), BLUE),
    )):
        y = 167 + i * 114
        total = sum(value for value, _ in parts)
        f.text(36, y - 16, title, 19, col, weight=650)
        f.text(160, y - 16, f"{total} ps", 19, col, weight=720)
        x = x0
        for j, (value, name) in enumerate(parts):
            w = value * scale
            f.rect(x, y, w, 37, col if j else PALE, col, 0, 1.3)
            _mid(f, x + w / 2, y + 25, str(value), WHITE if j else col, 18)
            _mid(f, x + w / 2, y + 59, name, MUTED, 16)
            x += w
            if j:
                f.line(x, y + 2, x, y + 35, WHITE, 1.6)
    for v, y in ((165, 207), (175, 280)):
        x = x0 + scale * v
        f.line(x, y, x, 242, RED, 1.7, "3 3")
    left, right = x0 + 165 * scale, x0 + 175 * scale
    f.line(left, 242, right, 242, RED, 2)
    for x in (left, right):
        f.line(x, 237, x, 247, RED)
    f.text(left - 12, 248, "10 ps early", 17, RED, "end", 650)
    f.rect(33, 362, 474, 44, ROSE)
    _mid(f, 270, 391, "Hold slack = 165 − 175 = −10 ps", RED, 20, 680)
    f.save()


def _buffer_delay():
    f = Fig("buffer-delay", 424, "INTERCONNECT  /  MIDPOINT", "When does a buffer save time?")
    for x, c, title in [(36, BLUE, "Wire delay"), (213, AMBER, "Buffer + load change")]:
        f.rect(x, 92, 17, 17, c, r=3)
        f.text(x + 26, 107, title, 18, INK, weight=600)
    for i, delay in enumerate((60, 24)):
        y = 125 + 147 * i
        color, bg = (TEAL, MINT) if not i else (RED, ROSE)
        f.rect(16, y, 508, 136)
        f.text(35, y + 30, ("Long wire", "Short wire")[i], 20, INK, weight=700)
        f.rect(346, y + 8, 161, 30, bg, r=5)
        f.text(426, y + 30, ("10 ps earlier", "8 ps later")[i], 18, color, "middle", 670)
        part = delay // 4
        for k, times in enumerate(((delay,), (part, 20, part))):
            h = y + 46 + 44 * k
            x = 102
            f.text(35, h + 23, ("Before", "After")[k], 17, MUTED, weight=600)
            for j, t in enumerate(times):
                w = t * 5.55
                f.rect(x, h, w - 1, 32, AMBER if j == 1 else BLUE, r=2)
                f.text(x + w / 2, h + 23, t, 18, WHITE, "middle", 660)
                x += w
            f.text(x + 11, h + 23, f"{sum(times)} ps", 18, INK, weight=650)
    f.save()


def _branch_load():
    f = Fig("branch-load", 440, "CAPACITANCE  /  fF", "Who charges each load?")
    for x, c, title in [(34, MUTED, "Wire"), (137, BLUE, "G/A"), (230, TEAL, "F/D"), (321, AMBER, "Buffer input")]:
        f.rect(x, 92, 17, 17, c, r=3)
        f.text(x + 25, 107, title, 18, INK, weight=600)
    for y, title, total, segments in (
        (126, "Before", "25 fF", (((15, MUTED), (2, BLUE), (8, TEAL)),)),
        (256, "After", "14 + 14 = 28 fF", (((9, MUTED), (2, BLUE), (3, AMBER)), ((6, MUTED), (8, TEAL)))),
    ):
        f.rect(16, y, 508, 120 if len(segments) == 1 else 166)
        f.text(35, y + 31, title, 21, INK, weight=700)
        f.text(504, y + 31, total, 20, INK, "end", 700)
        f.line(35, y + 43, 504, y + 43, GRID, 1.2)
        for i, pieces in enumerate(segments):
            x = 110
            h = y + 59 + i * 48
            f.text(35, h + 24, ("U", "BUF")[i], 18, INK, weight=650)
            for value, c in pieces:
                w = value * 13
                f.rect(x, h, w - 1, 34, c, r=2)
                f.text(x + w / 2, h + 24, value, 18, WHITE, "middle", 650)
                x += w
            f.text(x + 12, h + 24, f"{sum(v for v, _ in pieces)} fF", 18, INK, weight=650)
    f.save()


def corner_arrivals():
    f = Fig("corner-arrivals", 386, "HOLD  /  EXAMPLE", "Same buffer, three arrival times")
    f.rect(16, 86, 508, 284)
    f.text(35, 119, "Corner", 17, MUTED, weight=610)
    f.text(204, 119, "Hold until 75 ps", 17, BLUE, "middle", 650)
    f.text(503, 119, "Hold slack", 17, MUTED, "end", 610)
    # Zoom in on F/D around the end of hold. Time 0 is the launch edge.
    limit = 204
    f.rect(119, 137, 85, 208, MINT, r=0)
    f.line(limit, 129, limit, 346, BLUE, 1.7, "4 4")
    for i, (corner, when) in enumerate([("BC", 73), ("TC", 85), ("WC", 93)]):
        y = 165 + i * 72
        slack = when - 75
        x = limit + 10 * slack
        color = RED if slack < 0 else TEAL
        f.text(35, y + 6, corner, 19, INK, weight=660)
        f.path(f"M119 {y + 11}H{x}V{y - 11}H413", color, 2.7)
        f.circle(x, y, 4.4, color, WHITE, 1)
        f.text(x if slack >= 0 else x - 12, y + 32, f"{when} ps", 17, color, "middle", 640)
        f.text(503, y + 6, f"{slack:+} ps".replace("-", "−"), 19, color, "end", 670)
        if i < 2:
            f.line(32, y + 40, 507, y + 40, GRID, 1)
    f.save()


def hold_distribution():
    f = Fig("hold-distribution", 530, "HOLD  /  TWO EXAMPLES", "Which hold limit did we cross?")
    for i, (n, deficit) in enumerate([(50, 12), (200, 6)]):
        y = 86 + 218 * i
        f.rect(16, y, 508, 210)
        f.text(35, y + 29, f"{n} endpoints × {deficit} ps", 19, INK, weight=660)
        f.text(505, y + 29, "WNS cost only" if i == 0 else "TNS cost only", 17, RED, "end", 670)
        # Each vertical bar stands for 10 endpoints with equal hold deficits.
        zero = y + 119
        f.text(35, y + 73, "10 ps", 17, MUTED, weight=570)
        f.line(103, zero, 503, zero, GRID, 1.3)
        for j in range(n // 10):
            x = 106 + 20 * j
            f.rect(x, zero - min(10, deficit) * 5, 14, min(10, deficit) * 5, TEAL, r=1)
            if deficit > 10:
                f.rect(x, zero - deficit * 5, 14, (deficit - 10) * 5, RED, r=1)
        f.line(91, zero - 50, 503, zero - 50, INK, 1.5, "4 4")
        if i == 0:
            f.text(502, y + 104, "Each bar = 10 endpoints", 17, MUTED, "end", 560)
        f.text(35, y + 162, "Sum", 17, INK, weight=660)
        # Total deficit in ps. Both panels use an identical 0-1,200 ps scale.
        total = deficit * n
        scale = 0.25
        end = 103 + 1000 * scale
        f.rect(103, y + 148, 1200 * scale, 16, PALE, GRID, 1, 1)
        f.rect(103, y + 148, min(1000, total) * scale, 16, TEAL, r=1)
        if total > 1000:
            f.rect(end, y + 148, (total - 1000) * scale, 16, RED, r=1)
        f.line(end, y + 138, end, y + 172, INK, 1.6, "4 3")
        f.text(end, y + 193, "1,000 ps", 17, MUTED, "middle", 580)
        f.text(505, y + 162, f"{total:,} ps", 18, RED if total > 1000 else TEAL, "end", 650)
    f.save()


def _hold_window_cost():
    f = Fig("hold-window-cost", 616, "ONE ENDPOINT  /  TWO CORNERS", "How much delay can we add?")
    f.rect(16, 86, 508, 184)
    # Each launch register drives a different AND input. Trace one path
    # with the other input high. Only the common output net is edited.
    for y, color in ((124, TEAL), (195, BLUE)):
        f.rect(34, y - 18, 48, 50, WHITE, INK, 3, 1.8)
        f.path(f"M34 {y + 11}l8 7-8 7", BLUE, 1.8)
        _mid(f, 67, y + 6, "Q", color)
    f.path("M82 124H174V145H205", TEAL, 2.7)
    _mid(f, 139, 114, "Early", TEAL)
    f.path("M82 195H102 M170 195H183V175H205", BLUE, 2.7)
    f.rect(102, 178, 68, 34, SKY, BLUE, 3, 1.8)
    _mid(f, 136, 201, "Logic", BLUE, 17)
    _mid(f, 136, 169, "Late", BLUE)
    f.path("M205 129H232A31 31 0 0 1 232 191H205Z", INK, 2.2, PALE)
    _mid(f, 230, 167, "&", INK, 21, 680)
    f.arrow(263, 160, 432, 160, INK, 2.7)
    f.path("M321 137L363 160L321 183Z", TEAL, 2.4, dash="5 4")
    _mid(f, 337, 120, "Optional buffer", TEAL, 17)
    _mid(f, 337, 207, "Adds b", INK, 18, 650)
    f.rect(432, 140, 68, 59, WHITE, INK, 3, 1.8)
    f.path("M432 176l9 8-9 8", BLUE, 1.8)
    _mid(f, 466, 126, "R", INK, 19, 670)
    _mid(f, 448, 166, "D")
    _mid(f, 483, 166, "Q")
    hold_limit, setup_limit = 3, 10
    _mid(f, 143, 253, f"BC hold: b ≥ {hold_limit} ps", TEAL, 18, 660)
    _mid(f, 384, 253, f"WC setup: b ≤ {setup_limit} ps", BLUE, 18, 660)

    f.rect(16, 279, 508, 321)
    f.text(35, 310, "Added delay b", 17, INK, weight=650)
    f.text(338, 310, "Slack (ps)", 17, INK, "middle", 650)

    def x(value):
        return 269 + 13 * value

    f.rect(x(-8) - 10, 330, 114, 216, ROSE, r=0)
    f.rect(x(0), 330, 222, 216, MINT, r=0)
    for tick in (-8, -4, 0, 4, 8, 12, 16):
        f.line(x(tick), 330, x(tick), 546, INK if tick == 0 else GRID,
               1.8 if tick == 0 else 1, None if tick == 0 else "3 4")
        f.text(x(tick), 569, str(tick).replace("-", "−"), 17, MUTED, "middle")
    for i, delay in enumerate((0, hold_limit, 16)):
        y = 366 + 72 * i
        f.text(34, y + 6, f"{delay} ps", 18, INK, weight=650)
        for row, value, label, color in (
            (y - 14, delay - hold_limit, "Hold", TEAL),
            (y + 14, setup_limit - delay, "Setup", BLUE),
        ):
            f.text(143, row + 6, label, 16, color, "end", 640)
            c = RED if value < 0 else color
            if value:
                f.line(x(0), row, x(value), row, c, 3)
            f.circle(x(value), row, 5.6, c, WHITE, 1.2)
            s = f"{value:+d}".replace("-", "−") if value else "0"
            width = 35 if value >= 10 else 25
            f.rect(x(value) + (-8 - width if value < 0 else 8), row - 10,
                   width, 21, ROSE if value < 0 else MINT, r=0)
            f.text(x(value) + (-10 if value < 0 else 10), row + 6,
                   s, 17, c, "end" if value < 0 else "start", 710)
        if i < 2:
            f.line(33, y + 36, 491, y + 36, WHITE, 3)
            f.line(33, y + 36, 145, y + 36, GRID, 1)
    f.text(211, 590, "Fail", 16, RED, "middle", 650)
    f.text(379, 590, "Pass", 16, TEAL, "middle", 650)
    f.save()


def _matched_trials():
    f = Fig("matched-trials", 428, "TWO RULES  /  SAME INPUT", "Which rule wins the comparison?")
    for y0, title, score, values in (
        (90, "20 edits each", "Score before runtime", (60, 40)),
        (254, "60 seconds each", "Full score", (50, 80)),
    ):
        f.rect(16, y0, 508, 155)
        f.text(34, y0 + 30, title, 19, INK, weight=670)
        f.text(504, y0 + 30, score, 17, MUTED, "end")
        f.line(35, y0 + 44, 505, y0 + 44, GRID, 1.2)
        f.line(163, y0 + 55, 163, y0 + 139, GRID, 1.6)
        for i, (rule, color) in enumerate((("A", BLUE), ("B", TEAL))):
            y = y0 + 74 + i * 47
            count = 50 if i and y0 == 254 else 20
            f.text(37, y + 6, rule, 19, color, weight=740)
            f.text(72, y + 6, f"{count} edits", 17, INK)
            width = values[i] * 3.35
            f.rect(163, y - 12, width, 24, color, r=2)
            f.text(173 + width, y + 6, f"{values[i] / 1000:.3f}", 18, color, weight=690)
    f.save()


def draw():
    detector()
    period()
    endpoint()
    _buffer_delay()
    _branch_load()
    corner_arrivals()
    hold_distribution()
    reference_gap()
    rows()
    hold_report()
    _hold_window_cost()
    _matched_trials()

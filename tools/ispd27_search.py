"""Decision diagrams for the ISPD 2027 article, sections 9-11."""

from ispd27_art import BLUE, Fig, GRID, INK, MINT, MUTED, PALE, RED, ROSE, TEAL, WHITE


def _label(f, x, y, value, size=19, color=INK, weight=600):
    f.text(x, y, value, size, color, "middle", weight)


def _register(f, x, y, label, color=INK, send=False):
    """The data terminal lies at y. The triangle marks the clock input."""
    f.rect(x, y - 17, 56, 57, WHITE, INK, 3, 1.8)
    f.path(f"M{x} {y + 14}l9 8-9 8", BLUE, 1.8)
    _label(f, x + 28, y - 26, label, 18, color, 700)
    _label(f, x + (41 if send else 15), y + 6, "Q" if send else "D", 18, color)


def _vt_trial():
    f = Fig("vt-trial", 508, "THRESHOLD VOLTAGE", "One faster gate, two timing checks")
    f.rect(18, 88, 504, 185)
    _register(f, 39, 161, "L", send=True)
    f.line(95, 161, 143, 161, INK, 2.2)
    f.text(120, 151, "A", 17, MUTED)
    f.text(82, 231, "B = 1", 17, MUTED, "end")
    f.path("M91 225H115V193H143", INK, 2.2)
    # Shared NAND. The inversion bubble is tangent to the semicircle.
    f.path("M143 145 H177 A32 32 0 0 1 177 209 H143 Z", BLUE, 2.3, PALE)
    _label(f, 173, 184, "U", 21, BLUE, 700)
    f.circle(216, 177, 7, WHITE, BLUE, 2.3)
    f.line(223, 177, 263, 177, BLUE, 2.6)
    f.text(231, 166, "Y", 17, BLUE)
    _label(f, 177, 244, "RVT → LVT", 18, BLUE)
    for y, label, color in ((134, "S", TEAL), (222, "H", RED)):
        f.path(f"M263 177V{y}H309", color, 2.6)
        _register(f, 444, y, label, color)
        f.arrow(309, y, 444, y, color, 2.6)
    f.circle(263, 177, 4.5, BLUE)
    f.rect(308, 115, 85, 38, WHITE, TEAL, 4, 1.8)
    _label(f, 350, 140, "Logic", 18, TEAL)
    _label(f, 350, 210, "Short path", 17, RED)
    # Compare slacks, not arrival times. The same speedup changes their
    # signs in opposite directions. Both rows share one calibrated axis.
    zero, scale = 394, 52
    f.text(29, 307, "Slack (ps)", 19, INK, weight=660)
    f.circle(214, 301, 6.5, WHITE, INK, 2.2)
    f.text(230, 307, "Before", 17, INK, weight=580)
    f.circle(357, 301, 7.5, INK, WHITE, 1.6)
    f.text(373, 307, "After", 17, INK, weight=580)
    f.rect(zero - 4.5 * scale, 347, 4.5 * scale, 143, ROSE, r=0)
    f.rect(zero, 347, 2.15 * scale, 143, MINT, r=0)
    for tick in range(-4, 3):
        x = zero + tick * scale
        _label(f, x, 339, str(tick).replace("-", "−"), 16, INK if not tick else MUTED)
        f.line(x, 347, x, 490, GRID if tick else INK, 1 if tick else 1.8)
    for y, title, outcome, color, before, gain in (
        (374, "S: WC setup", "Pass", TEAL, -4, 5.34),
        (448, "H: BC hold", "Violation", RED, 1, -2.12),
    ):
        after = before + gain
        start, end = zero + before * scale, zero + after * scale
        f.text(29, y + 4, title, 18, INK, weight=660)
        f.text(29, y + 29, outcome, 18, color, weight=620)
        f.arrow(start, y, end - (9 if gain > 0 else -9), y, color, 3)
        f.circle(start, y, 6.5, WHITE, INK, 2.2)
        f.circle(end, y, 8, color, WHITE, 1.6)
        for x, width in [(start, 32), (end, 58)]:
            f.rect(x - width / 2, y + 12, width, 23, ROSE if x < zero else MINT, r=0)
        _label(f, start, y + 30, f"{before:+d}".replace("-", "−"), 18, INK)
        _label(f, end, y + 30, f"{after:+.2f}".replace("-", "−"), 19, color, 720)
    f.save()


def _path_switch():
    f = Fig("path-switch", 457, "RECONVERGENCE", "Which path sets the limit?")
    f.rect(18, 88, 504, 145)
    _register(f, 39, 160, "L", send=True)
    _register(f, 444, 160, "R")
    f.line(95, 160, 130, 160, INK, 2.3)
    for y, pin_y, name, color in ((127, 146, "A   −5 ps", BLUE), (193, 174, "B", TEAL)):
        f.path(f"M130 160 V{y} H168", color, 2.5)
        f.rect(168, y - 19, 107, 38, WHITE, color, 4, 1.8)
        _label(f, 221.5, y + 6, name, 19, color)
        f.path(f"M275 {y} H316 V{pin_y}", color, 2.5)
        f.arrow(316, pin_y, 351, pin_y, color, 2.5)
    f.circle(130, 160, 4.5)
    f.rect(351, 131, 52, 58, PALE, INK, 4, 1.8)
    _label(f, 377, 167, "G", 20)
    f.arrow(403, 160, 444, 160, INK, 2.3)
    # Slope chart on a common slack axis. Only the lower point is critical.
    f.text(28, 264, "Setup slack", 18, MUTED)
    for x, s in ((186, "Before"), (354, "After")):
        _label(f, x, 264, s, 18, MUTED)
        f.line(x, 279, x, 396, GRID, 1.3)
    for name, color, old, new in (("A", BLUE, -40, -35), ("B", TEAL, -39, -39)):
        left, right = (285 + 21 * (-35 - s) for s in (old, new))
        f.line(186, left, 354, right, color, 2.8)
        for x, y, value, critical in ((186, left, old, old == -40), (354, right, new, new == -39)):
            f.circle(x, y, 6, color if critical else WHITE, color, 2.3)
            text = f"{name}    −{abs(value)} ps"
            is_left = x == 186
            f.text(
                163 if is_left else 377,
                y + 6,
                text,
                18,
                color,
                "end" if is_left else "start",
                700 if critical else 500,
            )
    f.line(28, 406, 512, 406, GRID, 1)
    _label(f, 270, 437, "Path A gains 5 ps. WNS gains 1 ps.", 20, INK, 600)
    f.save()


def _edit_ranking():
    f = Fig("edit-ranking", 531, "ENDPOINT SLACK", "Which edit wins on both metrics?")
    # A single scale lets us compare rows. Stop TNS at the zero line.
    zero, scale = 378, 7.2
    for v in (-40, -30, -20, -10, 0):
        _label(f, zero + v * scale, 108, str(v).replace("-", "−"), 17, MUTED, 500)
    f.text(494, 108, "ps", 17, MUTED, "end")
    base = (-40, -38, -5)
    f.rect(18, 121, 504, 392)
    for i, (label, gains) in enumerate((
        ("Original", (0, 0, 0)),
        ("Edit A: +20 ps at D1", (20, 0, 0)),
        ("Edit B: +8 ps each", (8, 8, 8)),
    )):
        new = tuple(s + gain for s, gain in zip(base, gains))
        y = 121 + 130 * i
        if i:
            f.line(30, y, 510, y, GRID, 1.2)
        f.text(37, y + 28, label, 19, INK, weight=700)
        wns, tns = min(new), sum(min(0, s) for s in new)
        metrics = (
            (f"WNS  {wns}", f"TNS  {tns}")
            if not i
            else (f"ΔWNS  +{wns - min(base)}", f"ΔTNS  +{tns - sum(base)}")
        )
        for x, metric in zip((359, 494), metrics):
            f.text(x, y + 28, metric.replace("-", "−"), 18, TEAL if i else INK, "end", 600)
        for v in (-40, -30, -20, -10, 0):
            x = zero + v * scale
            f.line(x, y + 40, x, y + 115, GRID if v else MUTED, 1 if v else 1.6)
        for j, s in enumerate(new):
            cy = y + 52 + 26 * j
            _label(f, 52, cy + 6, f"D{j + 1}", 18, MUTED)
            color = TEAL if s > 0 else (RED if s == wns else BLUE)
            tip = zero + s * scale
            f.line(zero, cy, tip, cy, color, 4)
            f.circle(tip, cy, 6.5, color, WHITE, 1.4)
            f.text(494, cy + 6, f"{s:+d}".replace("-", "−"), 18, color, "end", 700)
    f.save()


def _conflicts():
    f = Fig("conflicts", 436, "CONFLICT GRAPH", "Which edits can share a batch?")
    f.rect(18, 88, 504, 160)
    _register(f, 39, 168, "L", send=True)
    f.arrow(95, 168, 148, 168, INK, 2.3)
    f.line(200, 168, 254, 168, INK, 2.3)
    for y, name, endpoint in ((128, "A", "D1"), (208, "C", "D2")):
        f.path(f"M254 168 V{y}", INK, 2.3)
        f.arrow(254, y, 308, y, INK, 2.3)
        f.line(360, y, 426, y, TEAL, 2.3)
        # Endpoint terminals show only the receiving pin.
        f.path(f"M438 {y - 17}H496V{y + 17}H438L426 {y}Z", TEAL, 1.8, WHITE)
        _label(f, 463, y + 6, endpoint, 18, TEAL)
        f.rect(308, y - 18, 52, 36, WHITE, TEAL, 4, 1.8)
        _label(f, 334, y + 6, name, 19, TEAL, 700)
    f.circle(254, 168, 4.5)
    f.rect(148, 150, 52, 36, PALE, MUTED, 4, 1.8)
    _label(f, 174, 174, "B", 19, MUTED, 700)
    _label(f, 270, 282, "An edge marks a shared endpoint", 19, INK)
    f.line(92, 342, 448, 342, MUTED, 2.2)
    for x, name in ((181, "D1"), (359, "D2")):
        _label(f, x, 329, name, 18, MUTED)
    for x, name in ((92, "A"), (270, "B"), (448, "C")):
        chosen = name != "B"
        f.circle(x, 342, 24, TEAL if chosen else WHITE, TEAL if chosen else MUTED, 2)
        _label(f, x, 349, name, 21, WHITE if chosen else MUTED, 700)
    f.line(28, 386, 512, 386, GRID, 1)
    _label(f, 270, 415, "Try A and C together. Verify both.", 20, TEAL)
    f.save()


def _tree_dp():
    f = Fig("tree-dp", 538, "BUFFER PLACEMENT", "Work back from the two loads")
    f.rect(18, 88, 504, 156)
    f.rect(36, 148, 80, 38, WHITE, INK, 4, 1.8)
    _label(f, 76, 173, "Driver", 18)
    f.line(116, 167, 151, 167, INK, 2.4)
    f.path("M151 143 L197 167 L151 191 Z", BLUE, 2.2, PALE)
    _label(f, 170, 126, "Optional buffer", 17, BLUE)
    _label(f, 170, 220, "1 fF input, 12 ps delay", 18, BLUE)
    f.line(197, 167, 331, 167, INK, 2.5)
    _label(f, 264, 152, "1 kΩ, 2 fF", 18)
    for y, label in ((127, "(2, 100)"), (207, "(3, 90)")):
        f.line(331, 167, 331, y, INK, 2.3)
        f.arrow(331, y, 387, y, INK, 2.3)
        f.rect(388, y - 18, 111, 36, WHITE, TEAL, 4, 1.7)
        _label(f, 443, y + 6, label, 19, TEAL)
    f.circle(331, 167, 4.5)
    for x, heading, anchor in (
        (31, "Step", "start"),
        (247, "C (fF), Q (ps)", "middle"),
        (502, "Result", "end"),
    ):
        f.text(x, 273, heading, 17, MUTED, anchor, 600)
    f.line(28, 284, 512, 284, GRID, 1.2)
    for i, (name, rule, result) in enumerate(
        (
            ("Fork", "2 + 3, min(100, 90)", "(5, 90)"),
            ("Wire", "5 + 2, 90 − 1 × (5 + 1)", "(7, 84)"),
            ("Buffer", "1, 84 − 12", "(1, 72)"),
        )
    ):
        y = 311 + 36 * i
        f.text(31, y, name, 19, BLUE if i == 2 else INK, weight=600)
        _label(f, 247, y, rule, 18, INK, 500)
        f.text(502, y, result, 19, TEAL, "end", 600)
    f.rect(18, 402, 504, 117)
    f.text(36, 432, "Driver input deadline", 19, INK, weight=650)
    f.text(502, 432, "3 ps per fF", 18, MUTED, "end")
    f.line(36, 444, 502, 444, GRID, 1)
    for y, name, rule, value, color in (
        (472, "No buffer", "84 − 3 × 7", "63 ps", INK),
        (503, "With buffer", "72 − 3 × 1", "69 ps", TEAL),
    ):
        f.text(36, y, name, 19, color, weight=600)
        _label(f, 285, y, rule, 19, color, 500)
        _label(f, 391, y, "=", 19, MUTED, 500)
        f.text(502, y, value, 20, color, "end", 700)
    f.save()


def _rank_mark(f, x, y, missed):
    if missed:
        f.rect(x - 19, y, 38, 15, WHITE, RED, 2, 1.8)
        for k in range(4):
            f.line(x - 17 + 9 * k, y + 13, x - 10 + 9 * k, y + 2, RED, 1.4)
    else:
        f.rect(x - 19, y, 38, 15, TEAL, r=2)


def _top_recall():
    f = Fig("top-recall", 356, "FILTER QUALITY", "Did the fast filter keep the best?")
    f.rect(18, 88, 504, 159)
    f.text(36, 119, "Rank after full evaluation", 19, INK, weight=600)
    for rank in range(1, 11):
        x = 59 + 47 * (rank - 1)
        missed = rank in (2, 7)
        col = RED if missed else TEAL
        _label(f, x, 156, str(rank), 19, col if missed else INK, 600)
        _rank_mark(f, x, 168, missed)
    for x, missed, label in ((98, False, "8 retained"), (336, True, "2 missed")):
        _rank_mark(f, x, 209, missed)
        f.text(x + 32, 223, label, 18, RED if missed else TEAL, weight=600)
    f.line(270, 203, 270, 226, GRID, 1.4)
    f.text(31, 297, "Top-10 recall", 21, INK, weight=600)
    f.text(370, 297, "8 / 10  =", 21, MUTED, "end", 500)
    f.text(508, 298, "80%", 37, TEAL, "end", 700)
    f.text(31, 333, "The sample includes rejected edits.", 18, MUTED)
    f.save()


def _generalization():
    f = Fig("generalization", 474, "GENERALIZATION", "Hold out an entire circuit family")
    f.rect(18, 88, 504, 278)
    f.text(35, 121, "Six public cases", 19, INK, weight=650)
    f.text(502, 121, "Four experiments", 18, MUTED, "end")
    f.text(35, 161, "Family", 17, MUTED, weight=600)
    for j in range(4):
        _label(f, 270 + j * 68, 161, f"Fold {j + 1}", 17, MUTED)
    f.line(35, 174, 502, 174, GRID, 1.2)
    for i, title in enumerate(("AES + AES scan", "JPEG + JPEG scan", "Nyuzi", "Coral NPU")):
        y = 198 + 44 * i
        if i:
            f.line(35, y - 22, 502, y - 22, GRID, 0.85)
        f.text(35, y + 6, title, 18, INK, weight=550)
        for j in range(4):
            x = 270 + 68 * j
            held = i == j
            if held:
                f.rect(x - 29, y - 16, 58, 32, TEAL, r=4)
            _label(
                f,
                x,
                y + 6,
                "Test" if held else "Dev",
                18,
                WHITE if held else MUTED,
                650 if held else 500,
            )
    f.text(30, 402, "Final ranking", 20, INK, weight=650)
    f.text(30, 434, "8 hidden cases", 18, MUTED)
    # Each chip silhouette denotes one hidden case, separate from all public folds.
    for j in range(8):
        x = 222 + j * 39
        for offset in (-7, 0, 7):
            f.line(x + offset, 395, x + offset, 429, BLUE, 1.5)
            f.line(x - 16, 412 + offset, x + 16, 412 + offset, BLUE, 1.5)
        f.rect(x - 12, 400, 24, 24, WHITE, BLUE, 2.5, 1.6)
        f.rect(x - 7, 405, 14, 14, BLUE, r=1.5)
    f.save()


def draw():
    _vt_trial()
    _path_switch()
    _edit_ranking()
    _conflicts()
    _tree_dp()
    _top_recall()
    _generalization()


if __name__ == "__main__":
    draw()

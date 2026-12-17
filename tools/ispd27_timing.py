"""Circuit and timing diagrams for the paired ISPD 2027 guide."""

from ispd27_art import AMBER, BLUE, Fig, GRID, INK, MINT, MUTED, PALE, RED, ROSE, SKY, TEAL, WHITE


def _measure(f, start, end, y, color=BLUE):
    """Dimension line with precise, flat end caps."""
    f.line(start, y, end, y, color, 1.6)
    for x in (start, end):
        f.line(x, y - 5, x, y + 5, color, 1.6)


def _edge(f, start, t, end, y, color=BLUE):
    f.path(f"M{start} {y + 11} H{t} v-22 H{end}", color, 3)


def _register(f, x, y, width, *, show_d=True, show_q=True):
    """Data pins at y, clock at y + 27."""
    f.rect(x, y - 21, width, 67, WHITE, INK, 4, 2)
    f.path(f"M{x} {y + 19} l10 8 -10 8", BLUE, 2)
    f.text(x + 17, y + 33, "CK", 17, BLUE, weight=600)
    if show_d:
        f.text(x + 17, y + 6, "D", 18, INK, "middle", 600)
    if show_q:
        f.text(x + width - 17, y + 6, "Q", 18, INK, "middle", 600)


def _clock(f, x1, x2, y, level, label, source):
    for x in (x1, x2):
        f.path(f"M{source} {level} H{x - 18} V{y + 27} H{x}", BLUE, 2.4)
    f.circle(source, level, 4, BLUE)
    f.line(source, level, source, level + 10, BLUE, 2.4)
    f.text(source, level - 10, label, 17, BLUE, "middle", 600)


def _capture_window():
    """Show the aperture at D separately from the delayed response at Q."""
    f = Fig("capture-window", 488, "D FLIP-FLOP", "One rising edge saves one bit")
    _register(f, 223, 113, 94)
    f.text(104, 119, "Input", 19, TEAL, "end", 620)
    f.arrow(119, 113, 223, 113, TEAL, 2.8)
    f.text(104, 146, "Clock", 19, BLUE, "end", 620)
    f.arrow(119, 140, 223, 140, BLUE, 2.8)
    f.arrow(317, 113, 402, 113, INK, 2.8)
    f.text(416, 119, "Output", 19, INK, weight=620)

    f.rect(16, 178, 508, 293)
    left, edge, right = 166, 302, 421
    for x1, x2, name, color, fill in [
        (left, edge, "Setup  40 ps", BLUE, SKY),
        (edge, right, "Hold  35 ps", TEAL, MINT),
    ]:
        f.rect(x1, 223, x2 - x1, 115, fill, r=0)
        f.text((x1 + x2) / 2, 210, name, 18, color, "middle", 650)
        _measure(f, x1, x2, 222, color)
    for x, t in [(left, "−40"), (edge, "0"), (right, "+35")]:
        f.line(x, 226, x, 412 if x == edge else 338, BLUE if x == edge else MUTED, 1.4, "4 4")
        f.text(x, 452, t, 18, INK, "middle", 590)
    for y, name, c in [(252, "CK", BLUE), (314, "D", TEAL), (387, "Q", INK)]:
        f.text(45, y + 6, name, 20, c, weight=650)
    _edge(f, 91, edge, 503, 252)
    f.path("M91 325 H130 V303 H460 V325 H503", TEAL, 3)
    f.circle(edge, 303, 6, WHITE, TEAL, 3)
    f.text(240, 293, "1", 19, TEAL, "middle", 670)
    f.text(483, 315, "0", 19, TEAL, "middle", 650)
    _edge(f, 91, 387, 503, 387, INK)
    f.text(121, 388, "0", 19, INK, "middle", 650)
    f.text(479, 399, "1", 19, INK, "middle", 650)
    f.line(387, 365, 387, 376, MUTED, 1.4, "3 3")
    _measure(f, edge, 387, 361, INK)
    f.text(286, 367, "Clock-to-Q", 17, INK, "end", 610)
    f.line(90, 425, 504, 425, GRID, 1.5)
    f.text(35, 452, "Time (ps)", 17, MUTED)
    f.save()


def _cycle_pair():
    """Two equal-scale views of the SAME pair of registers, one period apart."""
    f = Fig("two-samples", 505, "TWO CLOCK CYCLES", "Right Q waits for the second edge")
    f.rect(16, 88, 508, 399)
    for y, name, color in [(171, "Left CK", BLUE), (219, "Right CK", BLUE),
                           (271, "Left Q", INK), (327, "Right D", TEAL), (387, "Right Q", INK)]:
        f.text(31, y + 6, name, 17, color, weight=650)

    f.line(309, 101, 309, 463, GRID, 1.6, "4 5")
    for cycle, start in enumerate((130, 334)):
        def at(ps):
            return start + 1.6 * ps

        x0, end = at(-9), at(106)
        a, b, q, data, stored = [at(t) for t in (0, 40, 25, 85, 65)]
        f.text(start + 76, 115, f"Edge {cycle + 1}", 20, INK, "middle", 690)
        f.rect(a, 303, at(75) - a, 51, MINT, r=0)
        for x, t, top in [(a, 0, 149), (b, 40, 149)]:
            f.line(x, top, x, 405, BLUE, 1.4, "3 5")
            f.text(x, 143, f"{800 * cycle + t}", 17, BLUE, "middle", 620)
        _edge(f, x0, a, end, 171)
        _edge(f, x0, b, end, 219)
        f.circle(b, 220, 3.8, BLUE)
        if not cycle:
            _edge(f, x0, q, end, 271, INK)
            _edge(f, x0, data, end, 327, TEAL)
            f.line(x0, 398, end, 398, INK, 3)
            f.text(q, 252, "25", 16, INK, "middle", 580)
            f.text(data, 306, "85", 17, TEAL, "middle", 620)
            f.text(at(69), 389, "0", 20, INK, "middle", 690)
        else:
            f.line(x0, 260, end, 260, INK, 3)
            f.line(x0, 316, end, 316, TEAL, 3)
            _edge(f, x0, stored, end, 387, INK)
            f.text(stored, 366, "865", 17, INK, "middle", 610)
            f.text(at(94), 399, "1", 20, INK, "middle", 690)
        value, y = ("1", 316) if cycle else ("0", 338)
        f.circle(b, y, 5, WHITE, TEAL, 2.8)
        f.text(b - 15, y - 9, value, 17, TEAL, "end", 680)
        f.rect(x0, 426, end - x0, 42, SKY, r=6)
        f.text((x0 + end) / 2, 454, "10" if not cycle else "11", 24, INK, "middle", 700, tracking=3)
    f.text(31, 143, "ps", 16, MUTED, weight=560)
    f.text(31, 453, "State", 18, INK, weight=660)
    f.save()


def _intro():
    """Compare arrivals on one time axis. The violation does not predict Q."""
    f = Fig("intro-edge", 435, "RIGHT D  /  FIRST EDGE", "Why 65 ps is too early")
    f.rect(16, 89, 508, 328)
    def pos(ps):
        return 144 + 3.7 * ps
    zero, edge, early, end, safe = [pos(v) for v in (0, 40, 65, 75, 85)]
    for lo, hi, color, fill, name in [(zero, edge, BLUE, SKY, "Setup  40 ps"),
                                       (edge, end, TEAL, MINT, "Hold  35 ps")]:
        f.rect(lo, 134, hi - lo, 192, fill, r=0)
        f.text((lo + hi) / 2, 120, name, 18, color, "middle", 660)
        _measure(f, lo, hi, 132, color)
    f.rect(early, 258, end - early, 68, ROSE, r=0)
    for x, t, color, y in [(zero, 0, BLUE, 135), (edge, 40, BLUE, 135), (early, 65, RED, 252),
                             (end, 75, TEAL, 135), (safe, 85, TEAL, 206)]:
        f.line(x, y, x, 334, color, 1.4, "3 4")
        f.text(x, 355, t, 17, color, "middle", 630)
    for y, name, t, c in [(164, "Right CK", edge, BLUE), (224, "D at 85", safe, TEAL),
                            (285, "D at 65", early, RED)]:
        f.text(32, y + 6, name, 18, c, weight=650)
        _edge(f, 121, t, 505, y, c)
        if t != edge:
            f.text(212, y + 2, "0", 19, c, "middle", 680)
            f.text(485, y + 13, "1", 19, c, "middle", 680)
    _measure(f, end, safe, 194, TEAL)
    _measure(f, early, end, 314, RED)
    f.text(32, 355, "Time (ps)", 17, MUTED)
    f.text(37, 394, "85 − 75 = +10 ps", 19, TEAL, weight=680)
    f.text(502, 394, "65 − 75 = −10 ps", 19, RED, "end", 680)
    f.save()


def _clock_models():
    f = Fig("ideal-clock", 490, "CLOCK MODELS", "When does each register see the edge?")
    for real, top in [(False, 91), (True, 289)]:
        f.rect(18, top, 504, 182)
        year, model = ("2027", "Propagated") if real else ("2026", "Ideal")
        f.text(35, top + 30, year, 19, MUTED, weight=600)
        f.text(95, top + 30, model, 21, INK, weight=700)
        f.text(503, top + 30, "Setup + hold" if real else "Setup only", 18, TEAL, "end", 600)
        y = top + 93
        f.circle(42, y, 5, WHITE, BLUE, 2)
        f.line(47, y, 78, y, BLUE, 2.5)
        f.line(78, y - 24, 78, y + 24, BLUE, 2.5)
        f.circle(78, y, 4, BLUE)
        for i, name in enumerate(("Launch", "Capture")):
            level = y - 24 + i * 48
            f.line(78, level, 210, level, BLUE, 2.5, None if real else "6 6")
            if real:
                for x in [103, 157] if i else [130]:
                    f.path(f"M{x} {level - 12} l24 12 -24 12 Z", BLUE, 2, SKY)
            f.rect(210, level - 18, 105, 36, PALE, GRID, 4)
            f.text(262, level + 6, name, 18, INK, "middle", 600)
        t1, t2 = 378, 455 if real else 378
        if real:
            f.rect(t1, y - 40, t2 - t1, 80, MINT, r=0)
        for x in sorted({t1, t2}):
            f.line(x, y - 41, x, y + 42, TEAL if real else MUTED, 1.5, "3 5")
        _edge(f, 338, t1, 502, y - 24)
        _edge(f, 338, t2, 502, y + 24)
        if real:
            _measure(f, t1, t2, y, TEAL)
        f.text(35, top + 163, "Fixed clock tree" if real else "Ideal delivery", 18, MUTED)
        f.text(420, top + 163, "+40 ps skew" if real else "Aligned edges", 18, TEAL, "middle", 600)
    f.save()


def _slack_window():
    f = Fig("slack-window", 484, "SOURCE CLOCK TIME", "Which side of the limit is safe?")
    # Align both required times, with the same scale on the two time axes.
    r = 278
    for setup, top in [(True, 91), (False, 286)]:
        f.rect(18, top, 504, 180)
        arrival, limit, clock = (870, 900, 940) if setup else (165, 175, 140)
        a, edge = [r + 4 * (t - limit) for t in (arrival, clock)]
        y = top + 106
        status = TEAL if setup else RED
        f.text(35, top + 30, "Setup" if setup else "Hold", 22, INK, weight=700)
        delta = "900 − 870 = +30 ps" if setup else "165 − 175 = −10 ps"
        f.text(503, top + 30, delta, 21, status, "end", 700)
        safe, end = (40, r) if setup else (r, 500)
        f.rect(safe, y - 11, end - safe, 22, MINT, r=2)
        if not setup:
            f.rect(a, y - 11, r - a, 22, ROSE, r=0)
        f.line(40, y, 500, y, GRID, 2)
        f.arrow(r, y, 40 if setup else 500, y, TEAL, 2.5)
        f.line(a, y, r, y, status, 4)
        f.line(r, y - 17, r, y + 17, INK, 2.7)
        f.circle(a, y, 7, status, WHITE, 2)
        # An upright clock edge and its setup/hold requirement.
        f.path(f"M{edge - 16} {y + 11} H{edge} v-22 h16", BLUE, 2.5)
        _measure(f, min(r, edge), max(r, edge), y + 28)
        f.text((r + edge) / 2, y + 56, f"{abs(clock - limit)} ps", 18, BLUE, "middle", 600)
        f.text(144 if setup else 403, y + 51, "Earlier" if setup else "Later", 18, TEAL, "middle", 600)
        for x, value, name, color in [
            (a if setup else a - 22, arrival, "Arrival", status),
            (r if setup else r + 26, limit, "Limit", INK),
            (edge, clock, "Edge", BLUE),
        ]:
            f.text(x, y - 48, name, 17, MUTED, "middle")
            f.text(x, y - 25, str(value), 20, color, "middle", 700)
        if not setup:
            for x, offset, color in [(a, -22, RED), (r, 26, INK)]:
                f.path(f"M{x + offset} {y - 19} h{-offset * 0.5} L{x} {y - 12}", color, 1.4)
    f.save()


def _timing_graph():
    f = Fig("timing-graph", 462, "STATIC TIMING", "Add the arc delay before comparing")
    f.rect(18, 92, 504, 223)
    f.text(36, 123, "Arrival at Q = 0 ps", 19, INK, weight=600)
    f.text(501, 123, "Fixed delays (ps)", 18, MUTED, "end")
    # A and B belong to a single gate. A pin-specific delay is added after each wire delay.
    f.rect(227, 139, 267, 159, PALE, GRID, 8)
    f.text(346, 225, "Gate", 17, MUTED, "middle")
    f.path("M85 219 H119 V177 H199 M119 219 V261 H199", BLUE, 2.6)
    f.circle(119, 219, 4.5, BLUE)
    for y, pin, net, delay, color in [(177, "A", 20, 40, TEAL), (261, "B", 35, 10, AMBER)]:
        f.arrow(198, y, 236, y, BLUE, 2.6)
        f.text(169, y - 12, f"+{net}", 19, BLUE, "middle", 600)
        f.arrow(281, y, 421, 219 + (y - 219) * 0.15, color, 3)
        f.text(349, y - 5 if y < 219 else y + 18, f"+{delay}", 20, color, "middle", 600)
        f.circle(259, y, 22, WHITE, color, 2)
        f.text(259, y + 7, pin, 20, color, "middle", 700)
    for x, pin in [(61, "Q"), (445, "Y")]:
        f.circle(x, 219, 24, WHITE, INK, 2)
        f.text(x, 226, pin, 20, INK, "middle", 700)

    # A common time scale makes the change in arrival order visible.
    for y, pin, net, delay, mode, color in [
        (355, "A", 20, 40, "Latest", TEAL),
        (416, "B", 35, 10, "Earliest", AMBER),
    ]:
        total = net + delay
        f.text(33, y + 8, f"Via {pin}", 19, INK, weight=600)
        f.text(111, y - 2, f"{net} + {delay} = {total} ps", 19, INK, weight=600)
        f.text(502, y + 8, mode, 18, color, "end", 600)
        f.rect(111, y + 10, 285, 10, GRID, r=2)
        f.rect(111, y + 10, net * 4.75 - 1, 10, BLUE, r=2)
        f.rect(111 + net * 4.75 + 1, y + 10, delay * 4.75 - 1, 10, color, r=2)
    f.save()


def _endpoint_slack():
    f = Fig("endpoint-slack", 515, "ENDPOINT SLACK", "The worst endpoint changes")
    f.rect(18, 91, 504, 258)
    before = [-80, -50, -10, 20]
    after = [-40, -50, -10, 20]
    zero = 271
    f.text(35, 123, "Setup slack (ps)", 19, INK, weight=600)
    for x, word in [(387, "Before"), (475, "After")]:
        f.text(x, 123, word, 18, MUTED, "middle", 600)
    for tick in (-80, -40, 0, 20):
        x = zero + tick * 2.35
        f.line(
            x,
            141,
            x,
            303,
            INK if tick == 0 else GRID,
            1.6 if tick == 0 else 1,
            None if tick == 0 else "3 4",
        )
        f.text(x, 329, str(tick).replace("-", "−"), 17, MUTED, "middle")
    for i, name in enumerate("ABCD"):
        y = 157 + 43 * i
        f.text(38, y + 7, name, 20, INK, weight=600)
        if i:
            f.line(35, y - 21.5, 502, y - 21.5, GRID, 1)
        a, b = (zero + values[i] * 2.35 for values in (before, after))
        if a != b:
            f.arrow(a, y, b, y, TEAL, 3)
            f.circle(a, y, 5.5, WHITE, MUTED, 2)
            f.text(b + 11, y + 6, "+40", 17, TEAL, weight=600)
        else:
            f.circle(b, y, 5.5, INK)
        for x, vals in ((387, before), (475, after)):
            v = vals[i]
            worst = v == min(vals)
            if worst:
                f.rect(x - 31, y - 16, 62, 32, ROSE, r=5)
            f.text(
                x,
                y + 7,
                f"{v:+d}".replace("-", "−"),
                19,
                RED if worst else INK,
                "middle",
                700 if worst else 500,
            )
    f.text(32, 387, "Metric", 18, MUTED, weight=600)
    for x, title in [(193, "Before"), (330, "After"), (465, "Gain")]:
        f.text(x, 387, title, 18, MUTED, "middle", 600)
    f.line(32, 401, 506, 401, GRID, 1.4)
    for y, name, stat in [(436, "WNS", min), (481, "TNS", lambda vals: sum(min(0, v) for v in vals))]:
        f.text(32, y, name, 20, INK, weight=700)
        old, new = stat(before), stat(after)
        for x, v in [(193, old), (330, new), (465, new - old)]:
            f.text(
                x,
                y,
                f"{v:+d} ps".replace("-", "−"),
                20,
                TEAL if v > 0 else INK,
                "middle",
                650 if v > 0 else 500,
            )
    f.save()


def _scan_chain():
    f = Fig("scan-chain", 538, "SCAN CHAIN", "One register, two data inputs")
    for scan, top in [(False, 91), (True, 312)]:
        f.rect(18, top, 504, 207)
        f.text(35, top + 30, "Scan shift" if scan else "Functional", 21, INK, weight=700)
        f.text(502, top + 30, f"scan_enable = {int(scan)}", 18, BLUE, "end", 600)
        y = top + 105
        # Only the selected path and its internal switch are highlighted.
        dc, sc = (MUTED, TEAL) if scan else (TEAL, MUTED)
        dsw, ssw = (1.7, 3.3) if scan else (3.3, 1.7)
        f.path(f"M147 {y} V{y - 31} H304", dc, dsw)
        f.path(f"M147 {y} V{y + 31} H304", sc, ssw)
        f.line(125, y, 147, y, TEAL, 3.3)
        f.circle(147, y, 4.5, TEAL)
        f.rect(165, y - 50, 85, 38, PALE if scan else MINT, dc, 4, 1.7)
        f.text(207, y - 25, "Logic", 18, dc, "middle", 600)
        f.text(278, y - 41, "D", 18, dc, "middle", 600)
        f.text(278, y + 21, "SI", 18, sc, "middle", 600)
        f.path(f"M304 {y - 54} l62 18 v72 l-62 18 Z", INK, 2, WHITE)
        for alt, c in [(0, dc), (1, sc)]:
            sign = 1 if alt else -1
            f.text(319, y + 31 * sign + 6, str(alt), 17, c, "middle", 600)
            f.circle(338, y + 25 * sign, 3.4, c if alt == scan else WHITE, c, 1.6)
        f.line(338, y + (25 if scan else -25), 366, y, TEAL, 3.3)
        f.arrow(366, y, 416, y, TEAL, 3.3)
        f.line(335, y + 45, 335, y + 55, BLUE, 2)
        f.text(335, y + 75, f"S = {int(scan)}", 17, BLUE, "middle", 600)
        _register(f, 53, y, 72, show_d=False)
        _register(f, 416, y, 72)
        _clock(f, 53, 416, y, y + 82, "Test clock" if scan else "Clock", 169)
        f.arrow(488, y, 506, y, TEAL, 2.6)
    f.save()


def draw():
    _capture_window()
    _cycle_pair()
    _intro()
    _clock_models()
    _slack_window()
    _timing_graph()
    _endpoint_slack()
    _scan_chain()


if __name__ == "__main__":
    draw()

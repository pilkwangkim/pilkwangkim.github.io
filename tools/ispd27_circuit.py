"""Connectivity, placement and clock sketches for the two ISPD 2027 posts."""

from ispd27_art import AMBER, BLUE, GRID, INK, MINT, MUTED, PALE, SKY, TEAL, WHITE, Fig


def _reg(f, x, y, name, clocks=False):
    """Register with the D and Q pins on y and the clock pin on y + 25."""
    f.rect(x, y - 20, 78, 65, WHITE, INK, 3, 2)
    f.path(f"M{x} {y + 17}l10 8-10 8", BLUE, 2)
    f.text(x + 39, y - 31, name, 18, INK, "middle", 630)
    f.text(x + 16, y + 6, "D", 17, INK, "middle", 550)
    f.text(x + 62, y + 6, "Q", 17, INK, "middle", 550)
    if clocks:
        f.text(x + 34, y + 31, "CK", 16, BLUE, "middle", 580)


def _buffer(f, x, y, tag, color=TEAL, fill=MINT):
    f.path(f"M{x} {y - 20}l40 20-40 20Z", color, 2, fill)
    f.text(x + 16, y - 31, tag, 18, color, "middle", 650)


def placement():
    f = Fig("placement", 414, "PHYSICAL DESIGN", "One netlist, one physical layout")
    f.rect(16, 86, 508, 312)
    f.text(34, 115, "Logic synthesis", 18, TEAL, weight=650)
    f.text(505, 115, "Connectivity", 17, MUTED, "end")
    _reg(f, 40, 175, "U1")
    _reg(f, 422, 175, "U3")
    _buffer(f, 250, 175, "U2")
    for a, b, n in [(118, 250, "n1"), (290, 422, "n2")]:
        f.arrow(a, 175, b, 175, TEAL, 2.6)
        f.text((a + b) / 2, 162, n, 17, TEAL, "middle")
    f.line(34, 235, 506, 235, GRID, 1)
    f.text(34, 264, "Placement", 18, TEAL, weight=650)
    f.text(506, 264, "Clock tree", 18, BLUE, "end", 650)
    # 16 sites at a fixed pitch. The input and output registers are aligned above.
    f.rect(38, 283, 464, 54, PALE, GRID, 0, 1.2)
    for i in range(1, 16):
        f.line(38 + i * 29, 283, 38 + i * 29, 337, GRID, 1.1)
    for x, w, tag in [(38, 87, "U1"), (241, 58, "U2"), (415, 87, "U3")]:
        f.rect(x, 283, w, 54, MINT, TEAL, 1, 1.7)
        f.text(x + w / 2, 316, tag, 18, TEAL, "middle", 650)
    for a, b in [(125, 241), (299, 415)]:
        f.rect(a + 1, 305, b - a - 2, 10, PALE, r=0)
        f.arrow(a, 310, b, 310, TEAL, 2.6)
    f.path("M81.5 337V362H458.5V337 M270 362V385", BLUE, 2.6)
    for x in (81.5, 458.5):
        f.rect(x - 4, 332, 8, 9, BLUE, WHITE, 1, 1)
    f.circle(270, 362, 4.5, BLUE)
    f.circle(270, 384, 4, WHITE, BLUE, 2)
    f.text(285, 389, "CLK", 16, BLUE, weight=640)
    f.save()


def net_path():
    f = Fig("net-path", 324, "CONNECTIVITY", "One net can feed two paths")
    f.rect(16, 86, 508, 222)
    _reg(f, 38, 186, "Launch")
    _reg(f, 422, 136, "F")
    _reg(f, 422, 245, "G")
    f.path("M116 186H202 M202 136V245", TEAL, 3)
    f.arrow(202, 136, 422, 136, TEAL, 3)
    f.arrow(202, 245, 296, 245, TEAL, 3)
    f.circle(202, 186, 5, TEAL)
    _buffer(f, 296, 245, "U")
    f.arrow(336, 245, 422, 245, AMBER, 3)
    f.text(159, 171, "n1", 19, TEAL, "middle", 640)
    f.text(378, 231, "n2", 19, AMBER, "middle", 640)
    f.text(282, 231, "A", 16, MUTED, "middle")
    f.text(350, 231, "Y", 16, MUTED, "middle")
    f.text(39, 266, "1 driver", 18, TEAL, weight=630)
    f.text(39, 289, "2 loads on n1", 17, MUTED)
    f.save()


def clock():
    f = Fig("clock", 356, "PROPAGATED CLOCKS", "Two registers, one clock source")
    f.rect(16, 86, 508, 254)
    _reg(f, 51, 143, "Launch", True)
    _reg(f, 428, 143, "Capture", True)
    f.path("M129 143H196", TEAL, 3)
    f.rect(196, 121, 146, 44, MINT, TEAL, 4, 1.8)
    f.text(269, 149, "Logic + RC", 18, TEAL, "middle", 615)
    f.arrow(342, 143, 428, 143, TEAL, 3)
    for x, y, end, txt, xt in [(32, 168, 51, "L = 100 ps", 127), (401, 168, 428, "C = 140 ps", 346)]:
        f.path(f"M{x} {y}V234H270", BLUE, 2.6)
        f.arrow(x, y, end, y, BLUE, 2.6)
        f.text(xt, 221, txt, 18, BLUE, "middle", 620)
    f.line(270, 234, 270, 271, BLUE, 2.6)
    f.circle(270, 234, 5, BLUE)
    f.circle(270, 271, 4, WHITE, BLUE, 2)
    f.text(286, 276, "Clock source", 17, BLUE, weight=560)
    f.path("M184 276h9v-16h18v16h18v-16h16", BLUE, 2)
    f.line(34, 294, 506, 294, GRID, 1)
    f.text(35, 323, "Clock skew", 18, MUTED)
    f.text(504, 323, "s = C − L = +40 ps", 20, INK, "end", 660)
    f.save()


def branch():
    f = Fig("branch", 438, "DATA NET", "One driver, two loads")
    for i, heading in enumerate(["Before", "After"]):
        top = 86 + i * 172
        y = top + 94
        f.rect(16, top, 508, 162)
        f.text(34, top + 30, heading, 18, TEAL if i else MUTED, weight=650)
        f.text(504, top + 30, "Buffer only F/D" if i else "Both loads on n₁", 17, MUTED, "end")
        f.rect(38, y - 20, 80, 40, PALE, INK, 3, 1.75)
        f.text(78, y + 6, "U/Y", 19, INK, "middle", 580)
        f.line(118, y, 195, y, TEAL, 3)
        f.line(195, y - 31, 195, y + 31, TEAL, 3)
        f.circle(195, y, 5, TEAL)
        f.text(154, y - 13, "n₁", 18, TEAL, "middle", 650)
        for ypin, tag in [(y - 31, "F/D"), (y + 31, "G/A")]:
            change = bool(i and tag == "F/D")
            c = BLUE if change else TEAL
            f.rect(420, ypin - 21, 80, 42, SKY if change else WHITE, c, 3, 1.8)
            f.text(460, ypin + 6, tag, 18, c, "middle", 620)
            if change:
                f.line(195, ypin, 276, ypin, TEAL, 3)
                f.path(f"M276 {ypin - 19}l37 19-37 19Z", BLUE, 2, SKY)
                f.text(291, ypin + 40, "BUF", 16, BLUE, "middle", 630)
                f.text(364, ypin - 13, "n₂", 18, BLUE, "middle", 650)
            f.arrow(313 if change else 195, ypin, 420, ypin, c, 3)
    f.save()


def path_ledger():
    f = Fig("path-ledger", 490, "SETUP  /  WORKED EXAMPLE", "Read one row at a time")
    f.rect(16, 86, 508, 131)
    _reg(f, 39, 141, "L")
    _reg(f, 423, 141, "R")
    _buffer(f, 250, 141, "U")
    f.arrow(117, 141, 250, 141, BLUE, 2.7)
    f.arrow(290, 141, 423, 141, BLUE, 2.7)
    f.text(234, 130, "A", 16, TEAL, "middle")
    f.text(305, 130, "Y", 16, TEAL, "middle")
    for x, v, c in [(182, "+110", BLUE), (268, "+320", TEAL), (356, "+260", BLUE)]:
        f.text(x, 190, v, 18, c, "middle", 620)
    f.rect(16, 225, 508, 249)
    for x, txt, anchor in [
        (39, "Pin", "start"),
        (134, "Segment", "start"),
        (347, "Incr (ps)", "end"),
        (495, "Path (ps)", "end"),
    ]:
        f.text(x, 252, txt, 17, MUTED, anchor, 590)
    f.line(35, 265, 505, 265, GRID, 1.25)
    for i, (pin, kind, delay, total, c) in enumerate(
        [
            ("L/CK", "Clock", "—", 100, MUTED),
            ("L/Q", "CK to Q", "+80", 180, TEAL),
            ("U/A", "Wire", "+110", 290, BLUE),
            ("U/Y", "Gate", "+320", 610, TEAL),
            ("R/D", "Wire", "+260", 870, BLUE),
        ]
    ):
        y = 289 + 30 * i
        f.text(39, y, pin, 18, INK, weight=560)
        f.text(134, y, kind, 18, c)
        f.text(347, y, delay, 18, c, "end", 590)
        f.text(495, y, total, 18, INK, "end", 650 if i == 4 else 520)
    f.rect(28, 425, 484, 39, MINT, r=3)
    f.text(40, 451, "Setup slack", 18, TEAL, weight=620)
    f.text(495, 451, "900 − 870 = +30 ps", 19, TEAL, "end", 670)
    f.save()


def draw():
    for render in (placement, net_path, clock, branch, path_ledger):
        render()

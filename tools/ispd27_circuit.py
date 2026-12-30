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


def _clock_pair(f, *, intro):
    """One clock tree, shown with a direct data net or the full logic path."""
    f.rect(16, 88, 508, 233)
    for x, name in [(75, "Left" if intro else "Launch"), (408, "Right" if intro else "Capture")]:
        _reg(f, x, 152, name, True)
    if intro:
        f.text(31, 158, "1", 19, TEAL, weight=660)
        f.arrow(47, 152, 75, 152, TEAL, 2.8)
        f.arrow(153, 152, 408, 152, TEAL, 3)
        f.text(280, 139, "Data", 19, TEAL, "middle", 650)
    else:
        f.path("M153 152H208", TEAL, 3)
        f.rect(208, 130, 135, 44, MINT, TEAL, 4, 1.8)
        f.text(275, 158, "Logic + RC", 18, TEAL, "middle", 615)
        f.arrow(343, 152, 408, 152, TEAL, 3)
    # A blue triangle is a clock buffer. Both routes share the trunk up to the dot.
    f.path("M235 296V240H48V177", BLUE, 2.6)
    f.arrow(48, 177, 75, 177, BLUE, 2.6)
    f.path("M235 240H382V177", BLUE, 2.6)
    f.arrow(382, 177, 408, 177, BLUE, 2.6)
    for x, sign in [(156, -1), (266, 1), (329, 1)]:
        f.path(f"M{x} 226l{sign * 27} 14 {-sign * 27} 14Z", BLUE, 2, SKY)
    f.circle(235, 240, 5, BLUE)
    f.circle(235, 296, 5, WHITE, BLUE, 2)
    f.text(253, 302, "Clock source", 18, BLUE, weight=620)
    f.path("M140 301h14v-16h18v16h18v-16h16", BLUE, 2)
    f.text(139, 218, "100 ps" if intro else "L = 100 ps", 19, BLUE, "middle", 670)
    f.text(305, 218, "140 ps" if intro else "C = 140 ps", 19, BLUE, "middle", 670)


def clock_routes():
    f = Fig("clock-routes", 509, "CLOCK SKEW", "One clock edge takes two routes")
    _clock_pair(f, intro=True)
    f.rect(16, 337, 508, 156)
    # The bars, unlike the schematic, encode delay to scale.
    for name, y, branch in [("Left CK", 357, 50), ("Right CK", 407, 90)]:
        f.text(33, y + 23, name, 18, INK, weight=600)
        f.rect(126, y, 130, 32, SKY, r=3)
        f.rect(256, y, 2.6 * branch, 32, BLUE, r=3)
        f.text(191, y + 22, "50 ps", 18, INK, "middle", 620)
        f.text(256 + 1.3 * branch, y + 22, f"+ {branch} ps", 18, WHITE, "middle", 640)
    f.line(256, 350, 256, 445, MUTED, 1.5, "3 5")
    f.text(191, 474, "Shared", 17, MUTED, "middle", 600)
    f.text(373, 474, "Branch", 17, BLUE, "middle", 650)
    f.save()


def clock():
    f = Fig("clock", 392, "PROPAGATED CLOCKS", "Two registers, one clock source")
    _clock_pair(f, intro=False)
    f.text(31, 361, "Clock skew", 19, MUTED)
    f.text(506, 361, "s = C − L = +40 ps", 21, INK, "end", 660)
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
        (347, "Delay (ps)", "end"),
        (495, "Time (ps)", "end"),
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
    for render in (placement, net_path, clock_routes, clock, branch, path_ledger):
        render()

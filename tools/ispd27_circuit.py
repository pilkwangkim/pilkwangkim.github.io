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


def contest_overview():
    """Compare two independent edits to the same inverter and data net."""
    f = Fig("contest-overview", 494, "ISPD 2027  /  EXAMPLE",
            "Change the data path, keep the clock", numbered=False)
    f.rect(16, 86, 508, 392)
    f.line(353, 101, 353, 462, GRID, 1)
    # The original D edge stays registered across all three traces. Shifts
    # illustrate possible outcomes, not an assumed delay law for either edit.
    for i, (edit, shift, effect) in enumerate([
        ("Original circuit", 0, "D rises"),
        ("Add a buffer", 37, "Later"),
        ("Use a stronger inverter", -37, "Earlier"),
    ]):
        y = 151 + 128 * i
        if i:
            f.line(29, y - 68, 511, y - 68, GRID, 1)
        f.text(32, y - 37, edit, 19, INK, weight=660)
        # Both CK pins share a fixed tree. Only the active data pins are shown.
        for x, pin in ((51, "Q"), (275, "D")):
            f.rect(x, y - 17, 55, 55, WHITE, INK, 3, 1.8)
            f.path(f"M{x} {y + 12}l9 8-9 8", BLUE, 1.8)
            f.text(x + (40 if pin == "Q" else 15), y + 6, pin, 18, INK, "middle", 650)
            f.text(x + 29, y + 26, "CK", 17, BLUE, "middle", 600)
        f.path(f"M128 {y + 46}H33V{y + 20} M186 {y + 46}H257V{y + 20}", BLUE, 2.1)
        for x in (33, 257):
            f.arrow(x, y + 20, x + 18, y + 20, BLUE, 2.1)
        f.text(157, y + 52, "CLK", 17, BLUE, "middle", 650)
        # Inverter: input at x=136. The inversion bubble is tangent to its tip.
        w, h = (53, 24) if i == 2 else (36, 20)
        c = TEAL if i == 2 else INK
        f.line(106, y, 136, y, INK, 2.3)
        f.path(f"M110 {y - 22}h11v11h11", MUTED, 1.8)
        f.path(f"M136 {y - h}l{w} {h}-{w} {h}Z", c, 2, MINT if i == 2 else PALE)
        f.circle(142 + w, y, 6, WHITE, c, 2)
        f.text(178, y + 28, "X2" if i == 2 else "X1", 17, c, "middle", 660)
        if i == 1:
            f.line(148 + w, y, 208, y, INK, 2.3)
            f.path(f"M208 {y - 19}l34 19-34 19Z", TEAL, 2.2, MINT)
        f.arrow(242 if i == 1 else 148 + w, y, 275, y, TEAL if i else INK, 2.3)
        # The falling edge at Q becomes a rising edge at D in all three cases.
        c = TEAL if i else MUTED
        f.text(438, y - 37, effect, 18, c, "middle", 650)
        f.line(438, y - 21, 438, y + 32, MUTED, 1.5, "3 5")
        f.path(f"M369 {y + 22}H{438 + shift}V{y - 10}H506", c, 3)
        if shift:
            f.arrow(438, y + 37, 438 + shift, y + 37, c, 2)
        else:
            f.text(371, y + 45, "Time", 16, MUTED)
            f.arrow(417, y + 40, 506, y + 40, MUTED, 1.6)
    f.save()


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


def _clock_pair(f):
    """One clock tree with a direct data net in the two-register example."""
    f.rect(16, 88, 508, 233)
    for x, name in [(75, "Left"), (408, "Right")]:
        _reg(f, x, 152, name, True)
    f.text(31, 158, "1", 19, TEAL, weight=660)
    f.arrow(47, 152, 75, 152, TEAL, 2.8)
    f.arrow(153, 152, 408, 152, TEAL, 3)
    f.text(280, 139, "Data", 19, TEAL, "middle", 650)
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
    f.text(139, 218, "100 ps", 19, BLUE, "middle", 670)
    f.text(305, 218, "140 ps", 19, BLUE, "middle", 670)


def clock_routes():
    f = Fig("clock-routes", 509, "CLOCK SKEW", "One clock edge takes two routes")
    _clock_pair(f)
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
    f = Fig("clock", 472, "PROPAGATED CLOCKS", "Two paths share the last wire")
    f.rect(16, 86, 508, 268)
    for x, y, pin, time in ((51, 148, "L1", 100), (51, 275, "L2", 100), (427, 211, "R", 140)):
        _reg(f, x, y, pin, True)
        f.arrow(x - 22, y + 25, x, y + 25, BLUE, 2.5)
        f.text(x + 39, y + 67, f"{time} ps", 18, BLUE, "middle", 650)
    # Separate pins on a two-input AND; each path is sensitized with
    # the other input held high. No junction between the two drivers.
    f.text(187, 136, "Short", 18, TEAL, "middle", 630)
    f.path("M129 148H202V196H254", TEAL, 2.8)
    f.text(189, 240, "Long", 18, AMBER, "middle", 630)
    f.line(129, 275, 151, 275, AMBER, 2.8)
    f.rect(151, 255, 76, 40, PALE, AMBER, 3, 1.8)
    f.text(189, 281, "Logic", 17, AMBER, "middle", 620)
    f.path("M227 275H240V226H254", AMBER, 2.8)
    f.path("M254 179H282A32 32 0 0 1 282 243H254Z", INK, 2.2, PALE)
    f.text(280, 218, "&", 21, INK, "middle", 680)
    # The unbroken net is the original connection; the dashed symbol
    # identifies where the proposed buffer would split it.
    f.arrow(314, 211, 427, 211, INK, 2.7)
    f.path("M349 188L391 211L349 234Z", TEAL, 2.4, dash="5 4")
    f.text(363, 145, "Optional", 17, TEAL, "middle", 600)
    f.text(363, 167, "buffer", 17, TEAL, "middle", 600)
    f.line(365, 177, 365, 190, TEAL, 1.5)
    f.text(505, 322, "Skew = 140 − 100 = +40 ps", 18, BLUE, "end", 630)
    f.text(28, 386, "Launch CK to R/D, before buffering", 19, INK, weight=650)
    f.text(28, 413, "Both delays include clock-to-Q.", 17, MUTED)
    for x, pin, delay, color in ((28, "L1", 65, TEAL), (279, "L2", 770, AMBER)):
        f.text(x, 448, f"{pin} → R: {delay} ps", 21, color, weight=660)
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
            ("L/CK", "Clock", "-", 100, MUTED),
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
    for render in (contest_overview, placement, net_path, clock_routes, clock, branch, path_ledger):
        render()

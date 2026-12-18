"""Regenerate all numbered diagrams with python3 -B tools/ispd27_figures.py."""

from xml.etree import ElementTree
from ispd27_art import (
    Fig,
    figure_label,
    ORDER,
    OUT,
    INK,
    MUTED,
    TEAL,
    BLUE,
    RED,
    AMBER,
    PALE,
    GRID,
    WHITE,
    MINT,
    ROSE,
    SKY,
)


def mid(f, x, y, text, color=INK, size=19, weight=600):
    f.text(x, y, text, size, color, "middle", weight)


def label(f, x, y, text, color=MUTED, size=17):
    f.text(x, y, text, size, color, weight=620)


def corners():
    f = Fig("corners", 348, "MCMM  /  AES", "One circuit, three clock periods")
    f.rect(16, 86, 508, 246)
    left = 153
    for i, (corner, condition, period) in enumerate(
        [("BC", "Fast", 248), ("TC", "Typical", 308), ("WC", "Slow", 429)]
    ):
        y = 155 + 76 * i
        w = period * 0.74
        f.text(35, y - 20, corner, 19, INK, weight=655)
        f.text(35, y + 5, condition, 17, MUTED)
        f.rect(left, y - 24, w / 2, 24, SKY, r=0)
        f.line(128, y, 504, y, GRID, 1.2)
        f.path(f"M128 {y}H{left}v-24h{w / 2}v24h{w / 2}v-24h24", BLUE, 2.5)
        for x in [left, left + w]:
            f.line(x, y - 48, x, y + 6, MUTED, 1.1, "2 4")
            f.circle(x, y - 24, 3.3, BLUE)
        center = left + w / 2
        for x, sign in [(left, 1), (left + w, -1)]:
            f.arrow(center - 46 * sign, y - 42, x, y - 42, MUTED, 1.45)
        mid(f, center, y - 36, f"{period} ps", BLUE, 19, 630)
        if i < 2:
            f.line(33, y + 16, 505, y + 16, GRID, 0.9)
    f.save()


def scan():
    f = Fig("scan", 421, "SCENE WEIGHTS", "Which checks enter the score?")
    f.rect(16, 86, 508, 297)
    cols = [183, 275, 363, 458]
    for x, txt in zip(cols, ["Setup", "Power", "ERC", "Hold"]):
        mid(f, x, 119, txt, INK, 18, 620)
    for x in cols:
        f.rect(x - 42, 133, 84, 117, MINT if x != 458 else SKY, r=4)
        f.rect(x - 42, 262, 84, 117, PALE if x != 458 else SKY, r=4)
    for i, corner in enumerate(["BC", "TC", "WC", "BC_test", "TC_test", "WC_test"]):
        y = 158 + i * 39 + (12 if i >= 3 else 0)
        f.text(35, y, corner, 17, INK, weight=580)
        for x in cols:
            val, c = ("1/6", BLUE) if x == 458 else (("1/3", TEAL) if i < 3 else ("0", MUTED))
            mid(f, x, y, val, c, 19, 650 if val != "0" else 460)
    f.line(34, 256, 505, 256, GRID, 1)
    f.text(34, 406, "Scan design  ·  Provisional weights", 16, MUTED)
    f.save()


def normalization():
    f = Fig("normalization", 345, "SETUP  /  NORMALIZATION", "How much is a 50 ps gain worth?")
    f.rect(16, 86, 508, 242)
    label(f, 34, 117, "Setup WNS (ps)", INK, 18)
    f.text(503, 117, "Relative gain", 18, INK, "end", 620)
    zero = 330
    scale = 0.288
    for base, y in [(200, 175), (1000, 258)]:
        x = zero - base * scale
        f.text(40, y - 17, f"−{base:,} → −{base - 50:,}", 18, INK)
        f.rect(x, y - 3, zero - x, 16, GRID, r=1)
        f.rect(x, y - 3, 50 * scale, 16, TEAL, r=1)
        f.text(501, y - 4, f"+{50 / (base - 0.001):.2f}", 24, TEAL, "end", 670)
        f.text(501, y + 21, f"50 / {base:,}", 17, MUTED, "end")
    f.line(zero, 134, zero, 287, INK, 1.35)
    mid(f, zero, 311, "0", MUTED, 17)
    f.rect(41, 296, 14, 14, TEAL, r=1)
    f.text(66, 309, "50 ps recovered", 17, TEAL, weight=570)
    f.save()


def physical_cost():
    f = Fig("physical-cost", 367, "PHYSICAL PENALTIES", "Moving cells and routing wires")
    f.rect(16, 86, 508, 123)
    label(f, 35, 115, "Displacement", INK, 19)
    f.text(501, 115, "2 µm", 19, TEAL, "end", 645)
    for j in range(10):
        f.rect(40 + 29 * j, 145, 29, 39, PALE, GRID, 0, 1)
    f.rect(40, 145, 58, 39, WHITE, MUTED, 1, 1.55)
    f.rect(272, 145, 58, 39, MINT, TEAL, 1, 1.7)
    mid(f, 69, 171, "U", MUTED)
    mid(f, 301, 171, "U", TEAL)
    f.arrow(98, 165, 271, 165, TEAL, 2.6)
    f.text(502, 156, "Δx = 2 µm", 18, INK, "end")
    f.text(502, 183, "Δy = 0 µm", 18, MUTED, "end")
    f.rect(16, 217, 508, 134)
    label(f, 35, 245, "Routing overflow", INK, 19)
    f.text(501, 245, "4 − 3 = 1", 19, RED, "end", 660)
    f.rect(75, 261, 199, 55, SKY, r=2)
    for j in range(4):
        y = 271 + j * 17
        c = BLUE if j < 3 else RED
        f.line(45, y, 307, y, c, 2.6)
        for x in [43, 309]:
            f.circle(x, y, 3.9, WHITE, c, 1.7)
    f.path("M326 262h8v52h-8", BLUE, 1.7)
    f.text(501, 294, "3 tracks", 18, BLUE, "end", 575)
    f.text(501, 328, "1 extra wire", 18, RED, "end", 615)
    f.save()


def score_swing():
    f = Fig("score-swing", 377, "AES  /  EXAMPLE", "A 2 ps change reverses the decision")
    f.rect(16, 86, 508, 275)
    zero = 275
    scale = 9650
    f.text(36, 115, "Change in score", 17, MUTED)
    f.text(504, 115, "Points", 17, MUTED, "end")
    for j, (title, v) in enumerate(
        [
            ("Before time cost", 0.019),
            ("Add 10 seconds", 0.01104),
            ("Hold WNS falls to −11 ps", -0.02229),
        ]
    ):
        y = 162 + 70 * j
        c = TEAL if v > 0 else RED
        f.text(37, y - 13, title, 17, INK, weight=550)
        f.text(503, y - 13, f"{v:+.4f}".replace("-", "−"), 19, c, "end", 655)
        f.rect(38, y, 464, 15, PALE, r=2)
        f.rect(min(zero, zero + v * scale), y, abs(v * scale), 15, c, r=1)
    f.line(zero, 128, zero, 325, MUTED, 1.35, "4 4")
    mid(f, zero, 346, "0", INK, 17)
    f.text(38, 346, "Loss", 16, RED)
    f.text(502, 346, "Gain", 16, TEAL, "end")
    f.save()


def aes_hold():
    f = Fig("aes-hold", 369, "AES  /  BC HOLD", "How seven violations cost zero")
    f.rect(16, 86, 508, 265)
    f.text(35, 116, "Deficit as a share of tolerance", 18, INK, weight=620)
    left, scale = 159, 1.32
    threshold = left + 100 * scale
    for i, (metric, original, ref, tol) in enumerate(
        [("WNS", 18.5681, 0.7747, 10), ("TNS", 1.379746, 0.002786, 1)]
    ):
        y = 158 + i * 93
        f.text(32, y + 22, metric, 17, INK, weight=630)
        for k, val in enumerate((original, ref)):
            pct = val / tol * 100
            c = TEAL if k else RED
            level = y + k * 34
            f.text(146, level + 6, "Ref." if k else "Input", 16, MUTED, "end")
            f.rect(left, level - 7, scale * 190, 14, PALE, r=1)
            f.rect(left, level - 7, scale * pct, 14, c, r=0)
            if k:
                f.line(left + scale * pct, level - 7, left + scale * pct, level + 7, c, 1.65)
            f.text(505, level + 6, f"{pct:.2f}%", 17, c, "end", 640)
    f.line(34, 221, 505, 221, GRID, 1)
    for y0, y1 in [(133, 151), (165, 244), (258, 307)]:
        f.line(threshold, y0, threshold, y1, INK, 1.6, "4 4")
    for level in (158, 251):
        f.line(threshold, level - 7, threshold, level + 7, WHITE, 1.6, "4 4")
    mid(f, threshold, 332, "100%  ·  penalty threshold", MUTED, 17)
    f.save()


def aes():
    """Waterfall: start every contribution at the previous running score."""
    f = Fig("aes", 432, "PUBLIC AES", "What adds up to the reference score?")
    f.rect(16, 86, 508, 330)
    f.text(37, 116, "Reference score", 18, INK, weight=630)
    f.text(501, 116, "Runtime excluded", 17, MUTED, "end")
    bottom = 300

    def y(v):
        return bottom - 219 * v

    xvals = (95, 211, 328, 444)
    for j, (x, name, start, end, delta, c) in enumerate(
        zip(
            xvals,
            ["Setup", "Power", "− ERC", "Total"],
            [0, 0.6157, 0.5580, 0],
            [0.6157, 0.5580, 0.5913, 0.5913],
            [0.6157, -0.0577, 0.0333, 0.5913],
            [TEAL, RED, TEAL, BLUE],
        )
    ):
        top = min(y(start), y(end))
        if j < 3:
            f.line(x + 36, y(end), xvals[j + 1] - 36, y(end), MUTED, 1.35, "4 3")
        f.rect(x - 36, top, 72, abs((end - start) * 219), c, r=1)
        mid(f, x, 145, f"{delta:+.4f}".replace("-", "−"), c, 18, 660)
        mid(f, x, 328, name, INK, 18, 590)
    f.line(37, 300, 503, 300, INK, 1.3)
    f.rect(32, 351, 476, 49, SKY, r=4)
    f.text(47, 382, "Setup + power", 18, BLUE, weight=600)
    f.text(490, 382, "0.6157 − 0.0577 = 0.5580", 18, INK, "end", 595)
    f.save()


def ppa_tradeoff():
    f = Fig("ppa-tradeoff", 602, "PPA  /  T = 800 ps", "How much delay should the buffer add?")
    options = [("No buffer", 0, 25, 0, 0), ("Small", 20, 14, 14, 2), ("Stronger", 8, 16, 14, 4)]
    f.rect(16, 86, 508, 253)
    label(f, 32, 116, "Slack (ps)", INK, 18)
    for x, txt, c in [(262, "Setup", BLUE), (402, "Hold", TEAL)]:
        f.line(x - 11, 110, x + 11, 110, c, 2.2)
        f.circle(x, 110, 5, c, WHITE, 1)
        f.text(x + 19, 116, txt, 17, c, weight=620)
    zero, scale = 240, 7.35
    f.rect(zero - 11 * scale, 156, 11 * scale, 169, ROSE, r=0)
    for tick in [-10, 0, 10, 20, 30]:
        x = zero + scale * tick
        f.line(x, 156, x, 325, MUTED if not tick else GRID, 1.2)
        mid(f, x, 147, str(tick).replace("-", "−"), MUTED, 16)
    f.rect(16, 348, 508, 237)
    label(f, 32, 380, "Buffer", INK, 18)
    label(f, 153, 380, "Net loads (fF)", INK, 18)
    mid(f, 368, 380, "Total", INK, 17)
    mid(f, 455, 380, "Sites", INK, 18)
    for i, (name, delay, first, second, sites) in enumerate(options):
        y = 183 + i * 56
        f.text(32, y + 6, name, 17, INK, weight=590)
        for v, level, c in [(30 - delay, y - 11, BLUE), (delay - 10, y + 11, TEAL)]:
            x = zero + scale * v
            f.line(zero, level, x, level, c, 3.4)
            f.circle(x, level, 5.4, c, WHITE, 1.2)
            f.text(
                x + (10 if v >= 0 else -10),
                level + 6,
                f"{v:+d}".replace("-", "−"),
                17,
                c if v >= 0 else RED,
                "start" if v >= 0 else "end",
                625,
            )
        y = 414 + i * 50
        f.text(32, y + 6, name, 17, INK, weight=590)
        x = 142
        for val, c in [(first, BLUE), (second, TEAL)]:
            if val:
                w = val * 6.3
                f.rect(x, y - 13, w, 26, c, r=1)
                mid(f, x + w / 2, y + 6, val, WHITE, 17, 630)
                x += w
        f.text(378, y + 6, str(first + second), 17, INK, "end", 640)
        for j in range(4):
            f.rect(
                411 + 23 * j,
                y - 10,
                19,
                20,
                AMBER if j < sites else PALE,
                AMBER if j < sites else GRID,
                1,
                1,
            )
    f.line(32, 542, 507, 542, GRID, 1)
    for x, t, c in [(38, "Original net", BLUE), (203, "New net", TEAL), (360, "Added sites", AMBER)]:
        f.rect(x, 557, 14, 14, c, r=1)
        f.text(x + 22, 570, t, 16, INK)
    f.save()


def polarity():
    f = Fig("polarity", 442, "LOGIC PRESERVATION", "Count inversions on each branch")

    def inverter(x, y):
        f.path(f"M{x} {y - 17}l34 17-34 17Z", INK, 2, PALE)
        f.circle(x + 40, y, 5.5, WHITE, INK, 2)

    for i, title in enumerate(["One inverter before the fork", "Both inverters after the fork"]):
        y = 182 + 174 * i
        f.rect(16, y - 94, 508, 163)
        f.text(34, y - 65, title, 18, INK, weight=615)
        f.text(505, y - 65, "Match" if i else "Mismatch", 17, TEAL if i else RED, "end", 630)
        mid(f, 52, y + 6, "X", INK, 20)
        fork = 202 if not i else 113
        f.line(70, y, fork, y, INK, 2.25)
        if not i:
            inverter(102, y)
        f.path(f"M{fork} {y + 35}v-65H339", INK, 2.25)
        f.circle(fork, y, 4.5, INK)
        if i:
            inverter(149, y - 30)
        inverter(245, y - 30)
        for yy, pin, sig, c in [
            (y - 30, "F/D", "X", TEAL),
            (y + 35, "G/A", "X" if i else "¬X", TEAL if i else RED),
        ]:
            f.arrow(339 if pin == "F/D" else fork, yy, 382, yy, c, 2.45)
            f.text(397, yy + 6, pin, 18, INK, weight=570)
            f.text(447, yy + 6, f"= {sig}", 18, c, weight=650)
    f.save()


def hold_cost():
    f = Fig("cost", 424, "HOLD COST", "Where does the WNS penalty start?")
    f.rect(16, 86, 508, 322)
    f.text(35, 118, "Penalty before scene weighting", 18, INK, weight=610)
    left, top, right, bottom = 78, 144, 488, 330

    def point(ps):
        return left + (right - left) * ps / 18, bottom - (bottom - top) * max(0, ps - 10) / 10.001 / 0.8

    limit = point(10)[0]
    f.rect(left, top, limit - left, bottom - top, MINT, r=0)
    for step in range(5):
        y = bottom - (bottom - top) * step / 4
        f.line(left, y, right, y, GRID, 1)
        f.text(left - 12, y + 6, f"{step * 0.2:.1f}", 17, MUTED, "end")
    f.path(f"M{left} {top}V{bottom}H{right}", MUTED, 1.6)
    f.line(limit, top, limit, bottom, TEAL, 1.6, "4 4")
    for ps in [0, 3, 6, 10, 12, 15, 18]:
        mid(f, point(ps)[0], 357, str(ps), TEAL if ps == 10 else MUTED, 17, 650 if ps == 10 else 480)
    f.line(left, bottom, limit, bottom, TEAL, 3.8)
    f.line(limit, bottom, *point(18), RED, 3.5)
    f.circle(limit, bottom, 5.5, TEAL, WHITE, 1.35)
    px, py = point(12)
    f.line(px, py, px, bottom, RED, 1.4, "3 4")
    f.line(px, py, right, py, RED, 1.25, "3 4")
    f.circle(px, py, 6, RED, WHITE, 1.6)
    f.rect(110, 195, 159, 64, MINT, r=0)
    mid(f, 189, 220, "No penalty", TEAL, 20, 650)
    mid(f, 189, 246, "up to 10 ps", TEAL, 18)
    f.text(488, 312, "12 ps → 0.200", 17, RED, "end", 625)
    mid(f, 280, 391, "Magnitude of hold WNS (ps)", INK, 18)
    f.save()


def six_cases():
    f = Fig("six-cases", 439, "PUBLIC RESULTS", "How much hold penalty remains?")
    f.rect(16, 89, 508, 334)
    label(f, 34, 118, "Case", INK, 18)
    label(f, 168, 118, "H(R) as a share of H(B)", INK, 18)
    for pct in range(0, 21, 5):
        x = 168 + pct * 12
        f.line(x, 140, x, 386, GRID, 1.05)
        mid(f, x, 408, f"{pct}%", MUTED, 17, 500)
    # Rounded public inputs in Section 7. Compute each ratio before formatting.
    data = [
        ("AES", 0.4122, 0),
        ("AES scan", 5.2810, 0.8584),
        ("JPEG", 1.3946, 0),
        ("JPEG scan", 12.9677, 0.1754),
        ("Nyuzi", 247.7076, 6.8010),
        ("Coral NPU", 373.5708, 1.8767),
    ]
    for i, (name, b, r) in enumerate(data):
        y, pct = 157 + 42 * i, 100 * r / b
        c = TEAL if r == 0 else BLUE
        f.text(34, y + 6, name, 18)
        if i in (1, 3, 4):
            f.line(34, y + 21, 503, y + 21, GRID, 0.9)
        if r:
            f.line(168, y, 168 + 12 * pct, y, c, 3.3)
        f.circle(168 + 12 * pct, y, 6.6, c, WHITE, 1.2)
        f.text(503, y + 6, f"{pct:.2f}%", 18, c, "end", 620)
    f.save()


def runtime():
    f = Fig("runtime", 436, "AES  /  TIME BUDGET", "What can a 0.010 gain buy?")
    f.rect(16, 89, 508, 331)

    def delta(t):
        return 0.010 - 0.0007955 * t

    def x(t):
        return 111 + 18.5 * t

    def y(t):
        return 267 - 11800 * delta(t)

    zero = 0.010 / 0.0007955
    label(f, 35, 119, "Net score change", INK, 18)
    f.rect(111, 149, 370, 118, MINT, r=0)
    f.rect(111, 267, 370, 83, ROSE, r=0)
    for n in [10, 5, 0, -5]:
        Y = 267 - n * 11.8
        f.line(111, Y, 481, Y, INK if not n else GRID, 1.4)
        f.text(98, Y + 6, f"{n / 1000:+.3f}".replace("-", "−") if n else "0", 17, MUTED, "end")
    for t in range(0, 21, 5):
        f.line(x(t), 149, x(t), 350, GRID, 1.2)
        mid(f, x(t), 372, str(t), MUTED, 17)
    for a, b, col in [(0, zero, TEAL), (zero, 20, RED)]:
        f.line(x(a), y(a), x(b), y(b), col, 3.6)
    for t, c in [(0, TEAL), (zero, INK), (15, RED)]:
        f.circle(x(t), y(t), 6.4, c, WHITE, 1.6)
    f.line(x(zero), 204, x(zero), 257, INK, 1.5, "4 4")
    f.line(x(15), y(15) + 7, x(15), 350, RED, 1.4, "3 3")
    mid(f, x(zero), 191, "≈12.6 s", INK, 20, 700)
    f.text(374, 315, "−0.0019", 17, RED, "end", 620)
    mid(f, 293, 400, "Extra seconds on both timers", MUTED, 18)
    f.save()


def slew_excess():
    f = Fig("slew-excess", 405, "ERC  /  EXAMPLE", "How much slew exceeds the limit?")
    f.rect(16, 89, 508, 300)
    label(f, 34, 119, "Pin", INK, 17)
    label(f, 127, 119, "Output slew (ps)", INK, 17)
    label(f, 396, 119, "Excess", INK, 17)
    f.rect(278, 137, 85, 138, ROSE, r=0)
    for tick in (48, 49, 50, 51):
        x = 108 + (tick - 48) * 85
        f.line(x, 137, x, 275, INK if tick == 50 else GRID, 1.6, "5 5" if tick == 50 else None)
        mid(f, x, 296, str(tick), INK if tick == 50 else MUTED, 17)
    for i, value in enumerate((50.6, 49.5, 50.4)):
        y = 157 + i * 53
        c = RED if value > 50 else TEAL
        x = 108 + (value - 48) * 85
        mid(f, 49, y + 6, "ABC"[i], INK, 19)
        f.line(min(278, x), y, max(278, x), y, c, 3.5)
        f.circle(x, y, 6.2, c, WHITE, 1.3)
        if value < 50:
            f.rect(x - 55, y - 15, 45, 30, WHITE, r=2)
        f.text(x - 13 if value < 50 else 265, y + 6, str(value), 18, INK, "end")
        f.text(437, y + 6, f"{max(0, value - 50):.1f} ps", 18, c, "middle", 700)
    mid(f, 278, 323, "50 ps limit", MUTED, 17)
    f.rect(41, 339, 458, 36, ROSE, r=5)
    mid(f, 270, 364, "0.6 + 0 + 0.4 = 1.0 ps", RED, 20, 700)
    f.save()


def skew_recap():
    f = Fig("skew-recap", 421, "TIMING LAB  /  T = 800 ps", "Which check runs out of slack?")
    f.rect(16, 89, 508, 315)
    label(f, 36, 118, "Slack (ps)", INK, 17)
    label(f, 242, 118, "20 ps added data delay", MUTED, 17)
    f.rect(91, 293, 366, 34, ROSE, r=0)
    for v in (-5, 0, 5, 10, 15, 20, 25):
        y = 293 - v * 6
        f.line(91, y, 457, y, MUTED if not v else GRID, 1.4)
        f.text(74, y + 6, str(v).replace("-", "−"), 17, MUTED, "end")
    for idx, s in enumerate([40, 45, 50, 55]):
        x = 100 + 115 * idx
        f.line(x, 143, x, 327, GRID, 1.2, "3 5")
        mid(f, x, 349, str(s), INK, 17)
    for a, b, c in [(10, 25, BLUE), (10, -5, TEAL)]:
        f.line(100, 293 - 6 * a, 445, 293 - 6 * b, c, 3.3)
        for j in range(4):
            x, y = 100 + 115 * j, 293 - 6 * (a + j * (b - a) / 3)
            f.circle(x, y, 6, RED if y > 293 else c, WHITE, 1.5)
    f.rect(214, 149, 67, 24, WHITE, r=1)
    mid(f, 246, 168, "Setup", BLUE, 18, 700)
    mid(f, 162, 284, "Hold", TEAL, 18, 670)
    mid(f, 276, 383, "Capture skew (ps)", INK, 18)
    f.save()


def draw():
    import ispd27_cells
    import ispd27_circuit
    import ispd27_examples
    import ispd27_flow
    import ispd27_search
    import ispd27_timing

    ispd27_cells.draw()
    ispd27_circuit.draw()
    ispd27_examples.draw()
    ispd27_flow.draw()
    ispd27_timing.draw()
    ispd27_search.draw()
    for diagram in (
        corners,
        scan,
        normalization,
        hold_cost,
        physical_cost,
        score_swing,
        aes_hold,
        aes,
        six_cases,
        runtime,
        ppa_tradeoff,
        polarity,
        slew_excess,
        skew_recap,
    ):
        diagram()
    for slug in ORDER:
        root = ElementTree.parse(OUT / f"{slug}.svg").getroot()
        heading = root.find("{*}text").text
        if heading != figure_label(slug):
            raise ValueError(f"Unexpected label on {slug}: {heading}")


if __name__ == "__main__":
    draw()

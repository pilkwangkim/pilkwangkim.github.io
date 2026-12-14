#!/usr/bin/env python3
"""Draw the prediction, packet and platform diagrams with python3 -B tools/compression_llm.py."""

import json
from math import floor, log2, hypot
from pathlib import Path

from build_compression_figures import Diagram, OUT, INK, PAPER, PALE, SLATE, GRID, DARK, TINT, SERIF

DATA = Path(__file__).resolve().parents[1] / "assets/data/compression"
NAVY, STEEL, COPPER, GRAPHITE = DARK.values()
MIST, SAND = TINT["A"], TINT["C"]
LETTERS = "ABCD"
FORECAST = dict(zip(LETTERS, (.4, .3, .2, .1)))


class Fig(Diagram):
    def __init__(self, height, title, description):
        super().__init__(460, height, title, description, scale=2)

    def left(self, x, y, s, size=19, color=SLATE, weight=500):
        self.text(x, y, s, size, color, weight, "start")

    def right(self, x, y, s, size=19, color=SLATE, weight=500):
        self.text(x, y, s, size, color, weight, "end")

    def arrow(self, x1, y1, x2, y2, color=SLATE, width=2.5):
        d = hypot(x2 - x1, y2 - y1)
        u, v = (x2 - x1)/d, (y2 - y1)/d
        self.path(f"M{x1} {y1} L{x2} {y2} m{-7*u+5*v} {-7*v-5*u} "
                  f"L{x2} {y2} l{-7*u-5*v} {-7*v+5*u}", color, width)

    def chip(self, x, y, label, color, w=38, h=36):
        self.rect(x-w/2, y-h/2, w, h, color, 5)
        self.text(x, y+7, label, 21, PAPER, 700, mono=True)

    def brace(self, x0, x1, y, color=SLATE):
        self.path(f"M{x0} {y-6} v6 H{x1} v-6", color)

    def emit(self, key):
        self.save("fig-" + str(key))


def learning():
    c = Fig(242, "A bit saved on the final C",
            "The first three segments are unchanged. Doubling the probability of C shortens its ideal code by one bit.")
    scale = 59
    for i, q in enumerate((.2, .4)):
        costs = [-log2(FORECAST[t]) for t in "ABA"] + [-log2(q)]
        y = 47 + 84*i
        c.left(24, y-13, f"P(C after ABA) = {q:.1f}", 20, INK, 600)
        c.right(436, y-13, f"{sum(costs):.3f} bits", 20, COPPER, 700)
        x = 24
        for t, cost in zip("ABAC", costs):
            w = cost*scale
            c.rect(x, y, w-1, 38, DARK[t], 3)
            c.text(x+(w-1)/2, y+26, t, 21, PAPER, 700)
            x += w
        if i == 0:
            x_end = x
    c.rect(x, 131, scale-1, 38, SAND)
    c.brace(x, x_end, 183, COPPER)
    c.text((x+x_end)/2, 211, "1 bit", 19, COPPER, 700)
    c.left(24, 211, "Mean drops by 0.25 bits/token", 20, INK, 600)
    c.emit(71)

    c = Fig(231, "One hundred observations",
            "Forty of a hundred observations are A. Each contributes one copy of the same ideal cost to the sample mean.")
    for i in range(100):
        x = 19+19*(i % 10)
        y = 22+19*(i // 10)
        c.rect(x, y, 16, 16, NAVY if i < 40 else PALE, 3)
    c.path("M214 23 h7 v72 h-7 M214 99 h7 v109 h-7", SLATE, 2)
    c.left(242, 54, "40 copies of A", 21, NAVY, 700)
    c.left(242, 83, "40 × 1.322 bits", 19, INK)
    c.left(242, 145, "60 other targets", 20, SLATE, 600)
    c.left(242, 174, "B, C or D", 19)
    c.emit(72)

    c = Fig(242, "Two tokenizations of 100 bytes",
            "A regular partition illustrates the same 100 bits distributed across either 50 or 25 tokens.")
    for i, count in enumerate([50, 25]):
        y = 53 + i*80
        bpt = 100//count
        col = (STEEL, NAVY)[i]
        c.left(20, y-15, f"{count} tokens", 21, col, 700)
        c.right(440, y-15, f"{bpt} bits/token", 20, INK)
        for j in range(count):
            w = 420/count
            c.rect(20+w*j, y, w-1.6, 32, col, 1)
    c.brace(20, 439, 180)
    c.text(230, 215, "100 bits ÷ 100 bytes = 1 bit/byte", 22, INK, 600)
    c.emit(73)


def objective():
    c = Fig(304, "From a probability product to mean loss",
            "The selected fractions multiply to an interval of width 0.0096. Its ideal length is 6.703 bits or 1.676 bits per token.")
    lo, width = 0, 1
    for i, target in enumerate("ABAC"):
        x = 18+113*i
        q = FORECAST[target]
        c.text(x+42, 31, target, 22, DARK[target], 700)
        offset = 0
        for symbol, p in FORECAST.items():
            c.rect(x+offset*84, 43, 84*p-1, 21, DARK[target] if symbol == target else PALE, 1)
            if symbol == target:
                lo += offset*width
            offset += p
        width *= q
        c.text(x+42, 90, f"{q:.1f}", 21, DARK[target], 700)
        if i:
            c.text(x-15, 90, "×", 21, SLATE)
    assert abs(lo-.1936) < 1e-10 and abs(width-.0096) < 1e-10
    c.brace(22, 438, 107)
    # Magnify the final interval on [0.19, 0.2068].
    x0 = 20 + (lo-.19)*25000
    x1 = x0 + width*25000
    c.text(230, 138, f"W = {width:.4f}", 22, NAVY, 700)
    c.rect(20, 150, 420, 13, PALE)
    c.rect(x0, 150, x1-x0, 13, NAVY)
    for x, value in ((x0, lo), (x1, lo+width)):
        c.path(f"M{x} 145 V170", INK, 2)
        c.text(x, 192, f"{value:.4f}", 18, SLATE)
    bits = -log2(width)
    c.text(98, 237, "−log₂ W", 20, SLATE)
    c.text(339, 237, "Divide by 4", 20, SLATE)
    c.text(98, 274, f"{bits:.3f} bits", 23, INK, 700)
    c.arrow(170, 266, 234, 266, NAVY)
    c.text(339, 274, f"{bits/4:.3f} bits/token", 22, NAVY, 700)
    c.emit("objective")


def tuning():
    c = Fig(268, "Two learning signals for one prefix",
            "Next-token training uses the digit in the text. Preference training compares two continuations of the same prompt.")
    c.rect(19, 16, 422, 44, INK, 6)
    c.text(230, 45, "Train K742 leaves from platform …", 21, PAPER, 600)
    c.path("M230 61 V76 M104 76 H334", SLATE, 2)
    for x, label in ((104, "Next token"), (334, "Two replies")):
        c.arrow(x, 76, x, 96)
        c.text(x, 122, label, 20, INK, 700)
    c.path("M209 105 V247", GRID, 1.7)
    c.chip(104, 174, "9", STEEL, 67, 63)
    c.text(104, 244, "Recorded target", 19, STEEL, 600)
    c.rect(223, 135, 217, 35, PALE, 5)
    c.text(331, 159, "9.", 19, INK)
    c.rect(223, 177, 217, 36, MIST, 5)
    c.text(315, 202, "9. It moved from 8.", 18, NAVY, 600)
    c.path("M409 195 l6 6 l13 -15", NAVY, 3)
    c.text(331, 244, "Reader’s choice", 19, NAVY, 600)
    c.emit("tuning")


def heldout():
    c = Fig(308, "A held-out minimum at 90 percent",
            "In a binary example, 8 occurs ten times out of ten in training and nine out of ten on a second set. Overconfidence hurts the second set.")
    left, right, base = 57, 418, 242

    def x(q):
        return left + (right-left)*(q-.5)/.499

    def y(h):
        return base-178*h

    def loss(q, p):
        return -p*log2(q) - (1-p)*log2(1-q)

    for text, color, start in [("Train · 10 of 10", STEEL, 24), ("Held out · 9 of 10", COPPER, 242)]:
        c.path(f"M{start} 23 h27", color, 4, dash=color == STEEL)
        c.left(start+35, 30, text, 19, color, 600)
    for h in (0, .25, .5, .75, 1):
        c.path(f"M{left} {y(h)} H{right}", GRID, 1.5)
        c.right(44, y(h)+6, h, 18)
    for label in (50, 60, 70, 80, 90, 99.9):
        c.text(x(label/100), 269, label, 18, SLATE)
    c.text(237, 296, "Probability of 8 (%)", 19, INK)
    c.left(181, 88, "Mean loss (bits)", 18, SLATE)
    for p, color in ((1, STEEL), (.9, COPPER)):
        pts = [(x(i/1000), y(loss(i/1000, p))) for i in range(500, 1000)]
        c.path("M" + " L".join(f"{u:.2f} {v:.2f}" for u, v in pts), color, 3.5, dash=p == 1)
        c.dot(*pts[-1], 4, color)
    px, py = x(.9), y(loss(.9, .9))
    c.path(f"M{px} {py} V{base}", COPPER, 1.5, dash=True)
    c.dot(px, py, 5.5, COPPER)
    c.text(px, py-39, f"{loss(.9, .9):.3f}", 20, COPPER, 700)
    c.arrow(px, py-31, px, py-12, COPPER, 2)
    c.emit("heldout")


def training_details():
    c = Fig(263, "A sequence accumulates surprisal",
            "Each rise adds the cost of the next observed target. The last rise is the cost of C after ABA.")
    total = 0
    x, y = 53, 209
    c.left(18, 31, "Cumulative bits", 19, INK, 600)
    for i, t in enumerate("ABAC"):
        d = -log2(FORECAST[t])
        total += d
        xn, yn = x+95, y-d*24
        c.rect(x, yn, 95, 209-yn, TINT[t])
        c.path(f"M{x} {y} V{yn} H{xn}", DARK[t], 3)
        c.text(x+47.5, yn-10, f"{total:.3f}", 19, DARK[t], 700)
        c.text(x+47.5, 238, t, 20, DARK[t], 700)
        x, y = xn, yn
    c.path("M22 209 H435", SLATE, 2)
    c.left(19, 199, "0")
    c.emit("d15")

    c = Fig(254, "Opposite the gradient",
            "With target C and natural logs, the negative logit gradient raises C and lowers all other scores.")
    c.left(20, 32, "Lower score", 19, SLATE, 600)
    c.right(440, 32, "Higher score", 19, SLATE, 600)
    c.text(203, 32, "y − q", 21, INK, 700)
    c.path("M203 49 V234", GRID, 2)
    for i, t in enumerate(LETTERS):
        val = int(t == "C") - FORECAST[t]
        y = 69 + 48*i
        x = 203 + val*211
        c.chip(41, y, t, DARK[t], 34, 34)
        c.arrow(203, y, x, y, DARK[t], 4)
        c.text(x + (12 if val > 0 else -12), y+7, f"{val:+.1f}".replace("-", "−"),
               19, DARK[t], 700, "start" if val > 0 else "end")
    c.emit("d16")

    c = Fig(286, "Forecasting honestly minimizes expected log loss",
            "Move probability between A and B while C stays at 0.2. The minimum occurs at the true distribution.")
    # Illustration with true P=(.5,.3,.2). Q(A) varies, Q(B)=.8-Q(A).
    def point(a):
        h = -sum(p*log2(q) for p, q in zip((.5, .3, .2), (a, .8-a, .2)))
        return 53 + 480*a, 221 - 167*(h-1.4)
    c.left(17, 30, "Mean loss (bits)", 19, INK, 600)
    c.right(439, 30, "P = (0.5, 0.3, 0.2)", 19)
    for t in (1.5, 1.8, 2.1, 2.4):
        y = 221-167*(t-1.4)
        c.path(f"M54 {y} H438", GRID, 1.5)
        c.right(45, y+6, t, 18)
    for t in (.1, .3, .5, .7):
        x, y = point(t)
        c.text(x, 244, t, 18, SLATE)
    pts = [point(i/1000) for i in range(85, 751)]
    c.path("M" + " L".join(f"{x:.2f} {y:.2f}" for x, y in pts), STEEL, 3.5)
    x, y = point(.5)
    c.path(f"M{x} 221 V{y}", NAVY, 2, dash=True)
    c.dot(x, y, 6, NAVY)
    c.text(x, 146, "Q = P", 22, NAVY, 700)
    c.arrow(x, 156, x, y-13, NAVY)
    c.text(245, 273, "Q(A), with Q(C) fixed at 0.2", 19, INK)
    c.emit("d17")

    c = Fig(231, "Same perplexity, different predictions",
            "Two target costs of one and three bits have the same mean as two costs of two bits.")
    for i, values in enumerate(((1, 3), (2, 2))):
        y = 46+79*i
        x = 25
        for j, v in enumerate(values):
            col = (NAVY, STEEL)[j]
            w = v*102.5
            c.text(x+w/2, y-11, f"p = 1/{2**v}", 19, col, 600)
            c.rect(x, y, w-2, 36, col, 4)
            c.text(x+w/2, y+25, "1 bit" if v == 1 else f"{v} bits", 19, PAPER, 700)
            x += w
    c.text(230, 205, "Mean = 2 bits/token    ·    Perplexity = 4", 20, INK, 600)
    c.emit("d18")

    c = Fig(235, "Which tokens count toward loss?",
            "The prompt stays in context in both cases. In reply-only training, only targets from the answer are scored.")
    c.text(157, 35, "Question", 21, SLATE, 600)
    c.text(368, 35, "Reply", 21, NAVY, 600)
    c.path("M293 16 V92 M293 138 V184", GRID, 1.7, dash=True)
    for i, label in enumerate(("Whole conversation", "Reply only")):
        y = 52+88*i
        for j in range(12):
            left = 22 + 34*j + (8 if j >= 8 else 0)
            c.rect(left, y, 30, 35, NAVY if j >= 8 else (STEEL if not i else PALE), 5)
        start = 302 if i else 22
        c.brace(start, 434, y+48)
        c.text((start+434)/2, y+74, label, 19, INK, 600)
    c.emit("d19")


def repetition(trace, change):
    ko = trace["samples"]["ko"]
    c = Fig(279, "Surprisal at all 34 token positions",
            "Each column is a position in the Korean announcement. More costly tokens are darker. All rows use the same scale.")
    c.left(20, 30, "Korean text", 20, INK, 600)
    c.right(441, 30, "34 tokens per line", 19)
    shades = ("#e8edf0", "#c3d0d8", "#849cb0", "#496479", INK)
    for i, row in enumerate(ko["passes"]):
        y = 63+54*i
        c.left(20, y, f"Line {i+1}", 19, SLATE, 600)
        c.right(441, y, f"{row['bits']:.3f} bits", 20, INK, 700)
        vals = row["surprisal"]
        assert len(vals) == 34 and abs(sum(vals)-row["bits"]) < .00001
        for n, value in enumerate(vals):
            shade = shades[sum(value >= a for a in (.01, .1, 1, 10))]
            c.rect(20+n*12.4, y+8, 10.7, 20, shade, 2)
    c.left(20, 237, "Bits", 18, SLATE, 600)
    for i, color in enumerate(shades):
        x = 80+72*i
        c.rect(x, 220, 72, 18, color)
        if i < 4:
            c.text(x+72, 262, ("0.01", "0.1", "1", "10")[i], 18, SLATE)
    c.emit(81)

    c = Fig(260, "How the first 9 changes the second",
            "The cost of each token on the changed third line. The two nines occur at positions 8 and 26.")
    values = change["changed"]["third_surprisal"]
    ids = change["digit_indices_in_third_line"]
    assert [values[i] for i in ids] == change["changed"]["digit_bits"]
    c.left(20, 30, "Bits per token", 19, INK, 600)
    c.right(440, 30, "Line 3", 19)
    base = 211
    for val in (0, 4, 8, 12):
        y = base-11.5*val
        c.path(f"M49 {y} H439", GRID, 1.4)
        c.right(40, y+6, str(val), 18)
    for i, val in enumerate(values):
        x = 54 + i*11.5
        y = base-11.5*val
        color = SLATE if i not in ids else (COPPER if i == ids[0] else NAVY)
        c.rect(x-4, y, 8, base-y, color)
        if i in ids:
            c.dot(x, y, 5, color)
            c.chip(x, 235, "9", color, 32, 30)
            if i == ids[0]:
                c.left(x+15, y-9, f"First 9   {val:.3f} bits", 19, color, 700)
            else:
                c.text(x-13, 152, f"Next 9   {val:.3f} bits", 19, color, 700)
                c.arrow(x, 162, x, y-12, color)
    c.emit(82)

    c = Fig(291, "Two packets, byte by byte",
            "Each narrow rectangle holds eight bits. Both packets have a four-byte header followed by a bit address and zero padding.")
    head_fill = "#9baebc"
    for i, (kind, row) in enumerate((("original", "8 repeated"), ("changed", "8 changed to 9"))):
        info = change[kind]["codec"]
        count = info["packet_bytes"]
        addr, pad = info["payload_bits"], info["padding_bits"]
        header = info["header_bytes"]
        assert (count - header)*8 == addr + pad and info["verified"]
        y = 83+116*i
        c.left(22, y-13, row, 20, INK, 600)
        c.right(437, y-13, f"{count} bytes", 21, INK, 700)
        for n in range(count):
            x = 22 + n*12.6
            c.rect(x, y, 11, 36, head_fill if n < header else NAVY)
        c.rect(x+11-11*pad/8, y, 11*pad/8, 36, COPPER)
        c.left(22, y+62, f"{addr} address bits  +  {pad} zeros", 19, SLATE)
        c.arrow(316, y+55, x+6, y+41, COPPER, 2)
    for x, text, color in [(22, "Header", head_fill), (162, "Address", NAVY), (305, "Padding", COPPER)]:
        c.rect(x, 16, 17, 17, color, 3)
        c.left(x+24, 31, text, 19, INK)
    c.emit(83)

    c = Fig(290, "The packet and the decoder’s prior knowledge",
            "The two endpoints already share a model, tokenizer and arithmetic rules. Only the short packet crosses the link.")
    c.text(230, 34, "Packet", 21, INK, 700)
    c.text(230, 62, f"{ko['codec']['packet_bytes']} bytes", 20, STEEL, 700)
    for x, label in ((97, "Encoder"), (363, "Decoder")):
        c.rect(x-71, 88, 142, 58, INK, 7)
        c.text(x, 124, label, 22, PAPER, 700)
        c.text(x, 44, "K742 …", 20, SLATE, 600, mono=True)
        c.arrow(x, 189, x, 155, NAVY)
    c.arrow(97, 53, 97, 78)
    c.arrow(363, 79, 363, 54)
    c.arrow(177, 117, 282, 117, STEEL, 3)
    for n in range(4):
        c.rect(203+14*n, 99, 11, 11, STEEL, 2)
    c.rect(22, 195, 416, 76, MIST, 7)
    c.text(230, 223, "Already shared", 20, NAVY, 700)
    c.text(230, 253, "Weights  ·  Tokenizer  ·  Arithmetic", 20, INK, 500)
    c.emit(84)


def packet_details(trace, change):
    base_bits = change["original"]["digit_bits"][0]
    other_bits = change["changed"]["digit_bits"][0]
    gap = other_bits - base_bits
    ratio = 2**gap
    c = Fig(225, "Halving the probability adds a bit",
            "Each tick is one halving of the original probability. By the thirteenth tick, the ratio is 4096 to one.")
    left, step, y = 35, 30, 109
    c.left(19, 32, "Probability relative to 8", 20, INK, 600)
    c.path(f"M{left} {y} h390", SLATE, 2)
    for i in range(14):
        x = left+i*step
        major = i % 4 == 0
        c.path(f"M{x} {y-7} v14", SLATE if major else GRID, 2)
        if major:
            c.text(x, y-22, "1" if i == 0 else f"1/{2**i:,}", 18, SLATE)
    c.dot(left, y, 6, NAVY)
    c.text(left, 147, "8", 21, NAVY, 700)
    x = left+step*gap
    c.dot(x, y, 6, COPPER)
    c.text(x, 147, "9", 21, COPPER, 700)
    c.brace(left, x, 164)
    c.text(230, 202, f"1/{ratio:,.0f} as likely    ·    +{gap:.3f} bits", 21, COPPER, 700)
    c.emit("d20")

    packet = change["original"]["codec"]
    raw = bytes.fromhex(packet["packet_hex"])
    count, addr = (int.from_bytes(raw[i:i+2], "big") for i in (0, 2))
    assert (count, addr) == (packet["count"], packet["payload_bits"])
    c = Fig(248, "The first four bytes and the last byte",
            "The first two big-endian pairs count tokens and address bits. The final byte ends with two padding zeros.")
    for i, value in enumerate(raw[:4]):
        x = 69 + i*96 + 34*(i//2)
        c.chip(x, 40, f"{value:02X}", STEEL if i < 2 else NAVY, 85, 42)
    for i, text in enumerate((f"{count} tokens", f"{addr} address bits")):
        center = 117+226*i
        c.brace(center-90, center+90, 76)
        c.text(center, 105, text, 20, INK, 600)
    c.path("M20 125 H440", GRID, 1.3)
    c.left(23, 177, f"0x{raw[-1]:02X}", 21, INK, 600)
    for i, digit in enumerate(f"{raw[-1]:08b}"):
        c.chip(108+44*i, 169, digit, COPPER if i >= 6 else NAVY, 40, 36)
    c.brace(89, 347, 200, NAVY)
    c.brace(353, 436, 200, COPPER)
    c.text(218, 229, "Last 6 address bits", 18, NAVY, 700)
    c.text(395, 229, "Pad", 18, COPPER, 700)
    c.emit("d21")

    c = Fig(267, "Reserving one slot per candidate",
            "A toy ruler with sixteen slots. Reserving one slot for each of four candidates preserves even the rarest token.")
    weights = (60, 30, 1, 9)
    c.left(22, 32, "Toy ruler", 20, INK, 700)
    c.right(437, 32, "A 60%    B 30%    C 1%    D 9%", 18)
    for i, offset in enumerate((0, 1)):
        y = 93+i*103
        c.left(22, y-13, ("Round cumulative counts down", "Reserve one slot for each ID")[i], 19, INK, 600)
        edges = [j*offset + (16-4*offset)*sum(weights[:j])//100 for j in range(5)]
        assert edges[3]-edges[2] == offset
        for t, a, b in zip(LETTERS, edges, edges[1:]):
            for k in range(a, b):
                x = 22+26*k
                c.rect(x, y, 24, 32, DARK[t], 3)
                c.text(x+12, y+23, t, 18, PAPER, 600)
        c.right(436, y+57, ("No slot for C", "One slot for C")[i], 19, COPPER, 700)
    c.emit("d22")

    savings = trace["samples"]["ko"]["zlib_bytes"] - packet["packet_bytes"]
    target = 1e9/savings/1e6
    c = Fig(284, "One hypothetical model installation",
            "At 79 saved bytes per file, cumulative savings reach a one-billion-byte setup cost after about 12.66 million files.")
    x0, y0, unit = 55, 219, 23.5
    c.left(18, 27, "Bytes saved (billions)", 19, INK, 600)
    for y in (0, .5, 1):
        yp = y0-y*128
        c.path(f"M{x0} {yp} H431", COPPER if y == 1 else GRID, 2, dash=y == 1)
        c.right(43, yp+6, y, 18)
    x, y = x0+unit*target, y0-128
    c.path(f"M{x0} {y0} L{x0+unit*16} {y0-128*16/target}", NAVY, 3.5)
    c.path(f"M{x} {y} V{y0}", NAVY, 1.8, dash=True)
    c.dot(x, y, 6, NAVY)
    c.left(65, 77, "Setup cost", 19, COPPER, 600)
    c.text(x-16, 59, f"{target:.2f} M", 20, NAVY, 700)
    c.right(328, 184, f"+{savings} bytes/file", 19, NAVY, 600)
    for count in range(0, 17, 4):
        c.text(x0+count*unit, y0+26, count, 18, SLATE)
    c.text(239, 273, "Files sent (millions)", 19, INK)
    c.emit("d23")

    c = Fig(247, "A one-slot change in the boundary",
            "The same point falls on B at the sender and A at the receiver when they disagree by one slot.")
    c.text(230, 32, "Same point in both grids", 21, INK, 600)
    for i, name in enumerate(("Encode", "Decode")):
        y = 68+i*83
        c.left(18, y+29, name, 19, INK, 600)
        for j in range(9):
            token = "A" if j < 4+i else "B"
            x = 105+37*j
            c.rect(x, y, 35, 44, TINT[token] if j != 4 else DARK[token], 3)
            c.text(x+17.5, y+29, token, 20, DARK[token] if j != 4 else PAPER, 700)
    x = 105+37*4+17.5
    c.arrow(x, 43, x, 62, COPPER, 3)
    c.arrow(x, 118, x, 145, COPPER, 3)
    c.text(230, 228, "Boundary shifts one slot to the right", 19, SLATE)
    c.emit("d24")


def generation(cases):
    c = Fig(287, "Two uses for the same distribution",
            "Given ABA, the source can specify C with a position in its interval. A greedy generator instead selects A.")
    c.left(21, 34, "After ABA", 21, INK, 700)
    c.right(439, 34, "Same probabilities", 19)
    x = 20
    centers = {}
    for symbol, q in FORECAST.items():
        w = 420*q
        centers[symbol] = x+w/2
        c.text(x+w/2, 74, f"{q:.1f}", 19, DARK[symbol], 600)
        c.rect(x, 85, w-2, 47, DARK[symbol], 4)
        c.text(x+w/2, 116, symbol, 23, PAPER, 700)
        x += w
    for x, t, name, note in [(centers["A"], "A", "Generate", "Largest interval"),
                             (centers["C"], "C", "Decode", "Point from sender")]:
        if t == "C":
            # The ABAC worked example uses the midpoint 51/256.
            prior = FORECAST["A"]*FORECAST["B"]*FORECAST["A"]
            x = 20 + 420*((51/256-.16)/prior)
            c.dot(x, 126, 4, PAPER)
            c.path(f"M{x} 132 V150", COPPER, 2)
        c.arrow(x, 151, x, 173, DARK[t])
        c.chip(x, 196, t, DARK[t])
        c.text(x, 240, name, 20, INK, 700)
        c.text(x, 267, note, 18, SLATE)
    c.emit(90)

    c = Fig(245, "Swap the statements, keep platform 9 current",
            "The model gives 9 more probability than 8 under both orders. Other tokens account for the unassigned mass.")
    rows = {(row["current"], row["order"]): row for row in cases}
    for x, text, color in [(22, "8 (old)", COPPER), (143, "9 (current)", NAVY), (297, "Other tokens", GRID)]:
        c.rect(x, 17, 17, 17, color, 3)
        c.left(x+24, 32, text, 18, INK)
    for i, key in enumerate(("old_then_current", "current_then_old")):
        row = rows["9", key]
        y = 89+i*93
        p8, p9 = (row["probabilities"][k] for k in ("8", "9"))
        c.left(21, y-14, ("Old → current", "Current → old")[i], 20, INK, 600)
        x = 20
        for p, col in ((p8, COPPER), (p9, NAVY), (1-p8-p9, GRID)):
            width = p*420
            c.rect(x, y, width-1, 41, col, 3)
            c.text(x+width/2, y+27, f"{p:.1%}", 18, INK if col == GRID else PAPER, 600)
            x += width
    c.emit(91)

    c = Fig(286, "The preferred answer switches with the wording",
            "The horizontal axis shows old minus current code length. The one-sentence version favors the old platform in both directions.")
    zero, unit = 260, 76
    c.left(21, 32, "Old more likely", 19, COPPER, 600)
    c.right(439, 32, "Current more likely", 19, NAVY, 600)
    for k in (-2, -1, 0, 1, 2):
        x = zero+unit*k
        c.path(f"M{x} 48 V218", SLATE if k == 0 else GRID, 2 if k == 0 else 1.4, dash=k!=0)
        c.text(x, 243, f"{k:+d}".replace("-", "−") if k else "0", 18, SLATE)
    for j, current in enumerate(("9", "8")):
        y = 92 + j*80
        label = "8 → 9" if current == "9" else "9 → 8"
        c.left(20, y+6, label, 18, INK, 600)
        for n, key in enumerate(("old_then_current", "current_then_old", "from_to")):
            delta = rows[current, key]["old_minus_current_bits"]
            x = zero + unit*delta
            if n == 2:
                c.path(f"M{x} {y-11} v22", COPPER, 3)
            else:
                yy = y-11+22*n
                c.path(f"M{zero+unit*rows[current,'from_to']['old_minus_current_bits']} {yy} H{x}", GRID, 2)
                c.dot(x, yy, 7, NAVY)
                if n == 1:
                    c.dot(x, yy, 4, PAPER)
        c.dot(x, y, 7, COPPER)
    c.text(230, 274, "Old − current (bits)", 19, INK)
    c.emit(92)


def departure():
    """A schematic passenger route, with a shared typographic key from the opening table."""
    c = Fig(295, "Platform change for K742",
            "From the old platform 8, follow the marked route across the concourse to platform 9 for K742.")
    c.text(18, 39, "Platform change", 29, INK, 500, "start", face=SERIF)
    c.text(442, 37, "K742", 24, NAVY, 700, "end", mono=True)
    c.path("M18 56 H442", NAVY, 2.3)
    # Two platforms joined by a concourse. The track ties stay outside the route.
    for x in (32, 428):
        for y in range(74, 238, 12):
            c.path(f"M{x-14} {y} h28", GRID, 2)
        c.path(f"M{x-8} 72 v166 M{x+8} 72 v166", SLATE, 1.45)
    c.path("M57 72 H182 V168 H278 V72 H403 V238 H57 Z", GRID, 1.5, PALE)
    for x in (65, 395):
        c.path(f"M{x} 75 V235", SLATE, 1.3, dash=True)
    for x, label, platform in ((120, "Previous", 8), (340, "Current", 9)):
        col = SLATE if platform == 8 else COPPER
        c.text(x, 126, platform, 48, col, 500, mono=True)
        c.text(x, 276, label, 20, col, 600)
    c.text(230, 210, "Concourse", 18, SLATE, 500)
    c.path("M120 154 V180 L143 203 H171 M289 203 H317 L340 180 V155", NAVY, 3.8)
    c.arrow(171, 203, 181, 203, NAVY, 3)
    c.path("M331 172 L340 163 L349 172", NAVY, 3)
    c.dot(120, 148, 9, NAVY)
    c.dot(120, 148, 5.5, PAPER)
    c.dot(340, 148, 9, COPPER)
    c.emit(93)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    trace, change, order = [
        json.loads((DATA/(name+".json")).read_text(encoding="utf-8"))
        for name in ("trace", "change", "order")
    ]
    assert trace["revision"] == change["revision"] == order["revision"]
    assert trace["samples"]["ko"]["codec"] == change["original"]["codec"]
    learning()
    objective()
    tuning()
    heldout()
    training_details()
    repetition(trace, change)
    packet_details(trace, change)
    generation(order["cases"])
    departure()


if __name__ == "__main__":
    main()

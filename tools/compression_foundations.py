#!/usr/bin/env python3
"""Draw the train example, binary codes and entropy bounds in sections 1–3.

Run python3 -B tools/compression_foundations.py from the draft or blog root.
"""
from collections import Counter
from fractions import Fraction
from math import log2
import json
from pathlib import Path

from build_compression_figures import (
    DARK, FIXED, GRID, INK, MESSAGE, OUT, PALE, PAPER, PREFIX, SLATE, TINT, Diagram, SERIF,
)

DATA = Path(__file__).resolve().parents[1] / "assets/data/compression"
EXPERIMENT = json.loads((DATA / "change.json").read_text(encoding="utf-8"))
NAVY, STEEL, COPPER, GRAPHITE = DARK.values()
P = {s: Fraction(n, len(MESSAGE)) for s, n in Counter(MESSAGE).items()}
Q = dict(P, A=P["B"], B=P["A"])
H = sum(-p * log2(p) for p in P.values())
CROSS = sum(-p * log2(Q[k]) for k, p in P.items())
assert H == 1.75 and CROSS == 2


def canvas(height, title, description):
    return Diagram(460, height, title, description, scale=2)


def arrow(c, x, end, y, color=SLATE, w=2.4):
    c.path(f"M{x} {y} H{end} m-7 -6 l7 6 -7 6", color, w)


def opener():
    """A timetable with aligned input/output lengths from the packet experiment."""
    c = canvas(304, "Train K742, platforms 8 and 9",
               "Three Korean announcements take 342 bytes. Changing both platform numbers "
               "in the third announcement adds two bytes to the compressed file.")
    c.text(18, 39, "Platform notices", 29, INK, 500, "start", face=SERIF)
    c.text(442, 37, "K742", 24, NAVY, 700, "end", mono=True)
    c.path("M18 56 H442", NAVY, 2.3)
    for x, name, align in [(88, "Platform", "middle"), (281, "Original", "end"), (441, "Compressed", "end")]:
        c.text(x, 87, name, 19, SLATE, 500, align)
    c.path("M18 101 H442 M18 164 H442", GRID, 1.6)
    totals = []
    for key, y in [("original", 133), ("changed", 197)]:
        trial = EXPERIMENT[key]
        assert trial["codec"]["verified"] and trial["bytes"] == 342
        lines = trial["text"].splitlines()
        assert len(lines) == 3
        for i, line in enumerate(lines):
            digit = line.split("번")[0][-1]
            assert line.count(digit + "번") == 2
            x = 40 + i*48
            if i:
                c.dot(x-24, y, 2, SLATE)
            if digit == "9":
                c.rect(x-17, y-20, 34, 40, TINT["C"])
                c.path(f"M{x-17} {y+20} h34", COPPER, 2.5)
            c.text(x, y+8, digit, 25, COPPER if digit == "9" else INK, 600, mono=True)
        n, size = trial["bytes"], trial["codec"]["packet_bytes"]
        totals.append((n, size))
        c.text(281, y+8, f"{n} B", 23, INK, 500, "end", True)
        arrow(c, 301, 335, y, SLATE, 2)
        c.text(441, y+8, f"{size} B", 24, NAVY if key == "original" else COPPER, 700, "end", True)
    c.path("M18 231 H442", NAVY, 2)
    c.text(18, 273, "Difference", 21, INK, 600, "start")
    for x, a, b in zip((281, 441), *totals):
        c.text(x, 274, f"{b-a:+d} B" if b != a else "0 B", 23, COPPER if b != a else SLATE, 700, "end", True)
    c.save("fig-intro")


def repeats():
    n = EXPERIMENT["original"]["bytes"] * 8 // 3 + 1
    assert n == 913
    c = canvas(236, "The single-bit repeat flag",
               "A 1 introduces a literal line. A 0 repeats the previous line. "
               "A platform change forces the full line to be sent again.")
    c.text(20, 32, "1 + line", 21, STEEL, 700, "start")
    c.text(118, 32, f"{n} bits", 20, SLATE, 500, "start")
    c.text(242, 32, "0", 22, NAVY, 700, "start", True)
    c.text(268, 32, "Repeat last line", 20, SLATE, 500, "start")
    c.path("M18 47H442", GRID)
    for x, name in [(78, "First"), (184, "Second"), (291, "Third"), (403, "Bits")]:
        c.text(x, 77, name, 19, SLATE, 600)
    for i, key in enumerate(["original", "changed"]):
        lines = EXPERIMENT[key]["text"].splitlines()
        y = 115 + i*72
        count = 0
        for j, x in enumerate([78, 184, 291]):
            duplicate = j and lines[j] == lines[j-1]
            if duplicate:
                c.dot(x, y, 20, NAVY)
                c.text(x, y+8, 0, 24, PAPER, 700, mono=True)
                count += 1
            else:
                digit = lines[j].split("번")[0][-1]
                c.rect(x-61, y-21, 122, 42, TINT["B"], 5)
                c.rect(x-61, y-21, 30, 42, STEEL, 5)
                c.text(x-46, y+8, 1, 23, PAPER, 700, mono=True)
                c.text(x+15, y+7, f"Plat. {digit}", 21, COPPER if digit == "9" else STEEL, 700)
                count += n
        c.text(443, y+8, f"{count:,}", 23, INK, 700, "end")
        c.text(151, y+7, "+", 20, SLATE)
        c.text(217, y+7, "+", 20, SLATE)
        c.text(365, y+7, "=", 20, SLATE)
    c.save("fig-11")


def savings():
    c = canvas(264, "Change in bit count for ABACABAD",
               "Four As save four bits. B costs the same. One C and one D add one bit each.")
    c.text(22, 32, "Symbol", 19, SLATE, 600, "start")
    c.text(198, 32, "Bits saved", 19, SLATE, 600)
    c.text(385, 32, "Extra bits", 19, SLATE, 600)
    center = 303
    c.path(f"M{center} 44 V210", SLATE, 2)
    total = 0
    for i, (s, n) in enumerate(Counter(MESSAGE).items()):
        y = 64 + 42*i
        delta = len(PREFIX[s])-len(FIXED[s])
        total += n*delta
        c.text(22, y+7, f"{s} × {n}", 21, DARK[s], 700, "start", True)
        if delta:
            for j in range(n):
                x = center+delta*(22+44*j)
                c.rect(x-20, y-16, 40, 32, TINT[s], 4)
                c.text(x, y+7, "−1" if delta < 0 else "+1", 20, DARK[s], 700)
        else:
            c.dot(center, y, 10, DARK[s])
            c.text(center+25, y+7, "0", 20, DARK[s], 700, "start")
    c.path("M20 220H440", GRID)
    assert total == -2
    c.text(230, 250, "16 − 4 + 1 + 1 = 14 bits", 23, INK, 700)
    c.save("fig-12")


def halves():
    c = canvas(239, "Three decisions identify a cancellation",
               "After each no answer the shaded probability mass falls by half, "
               "from all eight units to four, two and one.")
    for j, k in enumerate(("All", "Not A", "C or D", "D only")):
        y = 69+42*j
        c.text(19, y+7, k, 19, INK, 600, "start")
        for i, letter in enumerate("AAAABBCD"):
            chosen = i >= 8-8//(2**j)
            x = 132+31*i
            c.rect(x, y-16, 29, 32, DARK[letter] if chosen else PALE, 3)
            if chosen:
                c.text(x+14.5, y+7, letter, 20, PAPER, 700, mono=True)
        c.text(442, y+8, Fraction(1, 2**j), 21, INK, 600, "end")
    c.text(19, 30, "Possible outcomes", 20, SLATE, 600, "start")
    c.text(442, 30, "Probability", 20, SLATE, 600, "end")
    c.save("fig-21")


def expected_length(code):
    other = code is Q
    total = sum(-P[s]*log2(code[s]) for s in P)
    c = canvas(288, "Cross-entropy as area" if other else "Entropy as area",
               f"Widths are observed frequencies. Heights are lengths computed from "
               f"{'yesterday’s' if other else 'today’s'} probability table. The mean is {total:g} bits.")
    c.text(19, 32, f"Bits from {'Q' if other else 'P'}", 20, SLATE, 600, "start")
    c.text(440, 32, f"Mean = {total:g} bits", 21, INK, 700, "end")
    for i in range(4):
        y = 201-48*i
        c.path(f"M45 {y} H439", GRID, 1.5)
        c.text(28, y+7, i, 19, SLATE)
    x = 45
    for s, p in P.items():
        w, h = float(392*p), round(-48*log2(code[s]))
        c.rect(x+1, 201-h, w-2, h, DARK[s], 3)
        c.text(x+w/2, 233-h, s, 23, PAPER, 700, mono=True)
        c.text(x+w/2, 228, str(p), 19, DARK[s], 600)
        x += w
    c.text(241, 268, "Width = frequency under P", 20, SLATE, 600)
    c.save("fig-31" if other else "fig-22")


def timetable():
    c = canvas(253, "A single change in a hundred departures",
               "Rows are numbered from 0 to 99. Encode row 37 as 0100101, or 32 + 4 + 1.")
    c.text(107, 31, "100 departures", 20, INK, 700)
    for n in range(100):
        y, x = divmod(n, 10)
        c.rect(18+18*x, 49+18*y, 16, 16, COPPER if n == 37 else GRID, 2)
    c.path("M161 111l9 -10 H213l11 10", COPPER, 2.6)
    c.text(234, 117, "Row 37", 24, COPPER, 700, "start")
    c.text(332, 65, "7-bit index", 20, SLATE, 600)
    index = 37
    for j, bit in enumerate(f"{index:07b}"):
        x = 242+30*j
        c.rect(x-14, 142, 28, 38, INK if bit == "1" else PALE, 3)
        c.text(x, 169, bit, 23, PAPER if bit == "1" else SLATE, 600, mono=True)
    c.text(332, 217, "32 + 4 + 1 = 37", 22, INK, 600)
    c.save("fig-23")


def new_day():
    c = canvas(251, "Two probabilities traded places",
               "A doubles in frequency and B halves. The codebook still gives B the one-bit code.")
    for i, (table, caption) in enumerate([(Q, "Yesterday · Q"), (P, "Today · P")]):
        x = 20
        y = 53+113*i
        c.text(x, y-16, caption, 22, INK, 700, "start")
        c.text(440, y-16, "A → 10   B → 0", 19, SLATE, 600, "end", True)
        for s, p in table.items():
            w = float(p*420)
            main = s in "AB"
            c.rect(x+1, y, w-2, 65, DARK[s] if main else TINT[s], 4)
            color = PAPER if main else DARK[s]
            c.text(x+w/2, y+24, s, 21, color, 700, mono=True)
            c.text(x+w/2, y+53, p, 19, color, 500)
            x += w
    c.save("fig-30")


def mismatch():
    c = canvas(211, "Cross-entropy includes the cost of mismatch",
               "Under P the average is 1.75 bits. Using Q adds a quarter of a bit per train.")
    x = 20
    w = 420 / CROSS
    c.text(x, 33, "Matched code", 21, INK, 600, "start")
    c.text(441, 33, f"{H:g} bits", 22, NAVY, 700, "end")
    c.rect(x, 46, w*H, 36, NAVY, 4)
    c.text(x+12, 71, "Entropy", 20, PAPER, 600, "start")
    c.path(f"M{x+w*H} 87 V98 M{x+w*H} 126 V135", COPPER, 2, dash=True)
    c.text(x, 120, "Yesterday’s code", 21, INK, 600, "start")
    c.text(441, 120, f"{CROSS:g} bits", 22, INK, 700, "end")
    c.rect(x, 135, w*H, 36, NAVY, 4)
    c.rect(x+w*H+1, 135, w*(CROSS-H)-1, 36, COPPER, 4)
    c.text(x+12, 160, "Entropy", 20, PAPER, 600, "start")
    c.text(414, 160, "KL", 20, PAPER, 700)
    c.text(440, 198, f"Extra per train = {CROSS-H:.2f} bits", 19, COPPER, 600, "end")
    c.save("fig-32")


def bound():
    c = canvas(254, "The bound for a block code",
               "For independent draws the rounded code has mean length per symbol "
               "from H up to but excluding H plus one over the block size.")
    left = 68
    xs = [left+i*45 for i in range(9)]
    def y(x):
        return round(182-127/x, 3)
    c.text(20, 29, "Bits per symbol", 20, INK, 600, "start")
    c.text(439, 29, "H + 1/n", 21, STEEL, 700, "end")
    path = "M"+" L".join(f"{left+i/2} {y(1+i/90)}" for i in range(721))
    c.path(path+f" V182 H{left} Z", TINT["B"], 1, TINT["B"])
    c.path(path, STEEL, 2.4, dash=True)
    c.path(f"M{left} 182 H{xs[-1]}", NAVY, 3)
    for x in (1, 2, 4, 8):
        c.text(xs[x-1], 210, x, 18, SLATE)
        c.path(f"M{xs[x-1]} 182V188", SLATE, 1.5)
    for length in (1, 2, 4):
        c.text(56, y(length)+6, f"{H+1/length:g}", 18, SLATE, 500, "end")
    c.text(56, 188, H, 18, NAVY, 700, "end")
    c.text(434, 79, "Upper bound", 18, STEEL, 600, "end")
    c.path(f"M391 87 V{y(8.2)-5}", STEEL, 1.7)
    c.text(139, 173, "H", 19, NAVY, 700)
    c.text(247, 239, "Symbols per block, n", 20, SLATE, 600)
    c.save("fig-33")


def pigeonhole():
    c = canvas(251, "Not enough short messages",
               "All eight three-bit inputs compete for seven shorter bit strings, even counting "
               "the empty string. At least two would have to share one output.")
    c.text(20, 35, "8 originals", 21, INK, 700, "start")
    c.text(440, 35, "3 bits each", 19, SLATE, 500, "end")
    for i in range(8):
        x = 48+52*i
        c.rect(x-24, 50, 48, 40, INK, 4)
        c.text(x, 77, f"{i:03b}", 20, PAPER, 600, mono=True)
        target = min(i, 6)
        color = COPPER if target == 6 else SLATE
        c.path(f"M{x} 95 L{48+52*target} 150", color, 3 if target == 6 else 1.8)
    for i in range(7):
        x = 48+52*i
        label = f"{i+1:b}"[1:] or "ε"
        c.rect(x-24, 155, 48, 40, TINT["C" if i == 6 else "B"], 4)
        c.text(x, 182, label, 21, COPPER if i == 6 else STEEL, 700, mono=True)
    c.text(20, 229, "7 shorter strings", 21, INK, 700, "start")
    c.text(440, 229, "ε = empty", 19, SLATE, 500, "end")
    c.save("fig-d01")


def huffman():
    c = canvas(288, "Huffman merges from the bottom up",
               "Merge C and D into one quarter, then combine with B for one half. "
               "The last merge adds A, giving a total of one.")
    # Internal vertices at successive merges, grouped at their own heights.
    positions = [62, 187, 297, 401]
    for i, (s, x) in enumerate(zip(P, positions)):
        c.rect(x-35, 210, 70, 65, TINT[s], 6)
        c.text(x, 235, s, 22, DARK[s], 700, mono=True)
        c.text(x, 265, P[s], 20, DARK[s], 600)
    # No edge crosses another branch. Each internal node labels the pair it joins.
    prior = (positions[-1], 210)
    for i in range(3):
        j = 2-i
        x, y = [349, 268, 165][i], 167-64*i
        for source, top in [(positions[j], 210), prior]:
            c.path(f"M{source} {top} V{y} H{x}", SLATE, 2.4)
        c.rect(x-32, y-18, 64, 36, INK, 5)
        total = sum(P[s] for s in list(P)[j:])
        c.text(x, y+7, total, 21, PAPER, 700)
        prior = x, y-18
    c.text(445, 45, "Merge upward", 21, INK, 700, "end")
    c.path("M433 154 V76 m-6 7 l6 -7 6 7", NAVY, 3)
    c.save("fig-d02")


def log_information():
    c = canvas(266, "Another halving adds one bit",
               "Surprisal rises by one bit each time probability falls by half, "
               "with a value of about 1.585 bits at one third.")
    c.text(18, 31, "Information (bits)", 20, INK, 600, "start")
    c.text(442, 31, "−log₂ p", 21, STEEL, 700, "end")
    def point(p):
        return 47+384*p, 195+44*log2(p)
    for k in range(4):
        x, y = point(2**-k)
        c.path(f"M47 {y} H{x} V195", GRID, 1.6)
        c.text(32, y+7, k, 19, SLATE, 500, "end")
        c.text(x, 222, Fraction(1, 2**k), 18, INK, 600)
    c.path("M47 52V195H431", SLATE, 1.9)
    curve = "M" + " L".join(f"{x:.2f} {y:.3f}" for x, y in
                              (point(i/256) for i in range(28, 257)))
    c.path(curve, STEEL, 3)
    for k in range(4):
        x, y = point(2**-k)
        c.dot(x, y, 5.5, STEEL)
    x, y = point(1/3)
    c.dot(x, y, 6, COPPER)
    c.path(f"M{x} {y} l35 -47h21", COPPER)
    c.text(244, 84, "1/3 → 1.585 bits", 21, COPPER, 600, "start")
    c.text(242, 253, "Probability, p", 19, SLATE, 600)
    c.save("fig-d03")


def ternary():
    c = canvas(259, "Sharing the rounding overhead",
               "Three equally likely symbols have entropy log2(3). Per-symbol overhead "
               "drops from about 0.082 bits to 0.015 and then to 0.005 in these examples.")
    h = log2(3)
    c.text(20, 32, "Block", 19, SLATE, 600, "start")
    c.text(132, 32, "Above entropy", 19, SLATE, 600, "start")
    c.text(441, 32, "Bits each", 19, SLATE, 600, "end")
    c.path("M113 49V195", INK, 2)
    for i, n in enumerate([1, 10, 100]):
        # The first row uses 0, 10, 11. The longer blocks use indices of a fixed width.
        length = 5/3 if n == 1 else (3**n-1).bit_length()/n
        y = 72+49*i
        c.text(83, y+7, n, 21, INK, 600, "end")
        c.rect(114, y-13, 2450*(length-h), 26, STEEL, 2)
        c.text(441, y+7, f"{length:.3f}", 22, STEEL, 600, "end", True)
    c.path("M20 204H440", GRID)
    c.text(230, 240, f"H = log₂ 3 ≈ {h:.3f} bits", 21, INK, 600)
    c.save("fig-d04")


def jensen():
    c = canvas(295, "A shortfall outweighs an equal surplus",
               "At a probability ratio of one, the logarithm is zero. The mean of "
               "the logs at one half and one and a half lies below zero.")
    def point(ratio):
        return 227+239*(ratio-1), 138-82*log2(ratio)
    c.text(20, 31, "Bits saved", 20, INK, 600, "start")
    c.text(439, 31, "log₂ (Q / P)", 20, STEEL, 600, "end")
    c.path("M50 47V236 M50 138H433", SLATE, 1.6)
    c.text(33, 145, 0, 19, SLATE)
    curve = "M" + " L".join(f"{x:.2f} {y:.2f}" for x, y in
                              (point(i/100) for i in range(45, 184)))
    c.path(curve, STEEL, 3)
    x0, y0 = point(.5)
    x1, y1 = point(1.5)
    mid = (y0+y1)/2
    c.path(f"M{x0} {y0}L{x1} {y1}", COPPER, 2.2, dash=True)
    for t in (.5, 1, 1.5):
        x, y = point(t)
        c.path(f"M{x} {y} V237", GRID, 1.3, dash=True)
        c.dot(x, y, 5.5, STEEL)
        c.text(x, 257, t, 19, SLATE, 600)
    c.dot(227, mid, 5.5, COPPER)
    c.path(f"M227 {mid}l26 29h8", COPPER, 1.7)
    c.rect(266, 172, 143, 23, PAPER)
    c.text(270, 190, "Mean −0.208", 19, COPPER, 600, "start")
    c.text(328, 68, "+0.585", 19, STEEL, 700)
    c.text(123, 226, "−1", 19, STEEL, 700, "start")
    c.text(227, 284, "Probability ratio, Q / P", 18, SLATE, 500)
    c.save("fig-d05")


def kraft():
    c = canvas(263, "How many slots fit at depth three?",
               "A one-bit codeword occupies four slots, a two-bit codeword two and a "
               "three-bit codeword one. The two sets of lengths need eight and nine slots.")
    for i, lengths in enumerate(((1, 2, 3, 3), (1, 2, 2, 3))):
        y = 47 + 110*i
        slots = [2**(3-len_) for len_ in lengths]
        c.text(20, y-15, "Lengths "+", ".join(map(str, lengths)), 20, INK, 600, "start")
        c.text(439, y-15, f"{sum(slots)} slots", 21, NAVY if i == 0 else GRAPHITE, 700, "end")
        x = 22
        for s, n in zip(P, slots):
            w = n*46
            c.rect(x+1, y, w-2, 33, DARK[s], 3)
            c.text(x+w/2, y+24, s, 21, PAPER, 700, mono=True)
            for j in range(n):
                c.rect(x+j*46+1, y+36, 44, 22, TINT[s], 2)
            x += w
        c.path(f"M390 {y-3}v68", INK, 2.3, dash=True)
    c.path("M22 224v7h368v-7", SLATE, 1.7)
    c.text(206, 254, "8 available slots", 19, INK, 600)
    c.save("fig-d06")


def choices():
    c = canvas(292, "How many bits does platform 9 take?",
               "Label the platforms starting at zero. With eight alternatives the last "
               "platform is 111. With two it is 1. With only one, nothing needs to be sent.")
    c.text(168, 30, "Possible platforms", 20, SLATE, 600)
    c.text(392, 30, "Send", 20, SLATE, 600)
    for row, count in enumerate([8, 2, 1]):
        y = 46 + row*82
        width = 304//count
        length = count.bit_length()-1
        for i in range(count):
            number = 10-count+i
            x = 16+i*width
            target = number == 9
            c.rect(x+1, y, width-2, 34, COPPER if target else INK, 3)
            c.rect(x+1, y+35, width-2, 32, TINT["C"] if target else PALE, 3)
            c.text(x+width/2, y+25, number, 22, PAPER, 700, mono=True)
            if length:
                c.text(x+width/2, y+58, f"{i:0{length}b}", 18,
                       COPPER if target else SLATE, 700 if target else 500, mono=True)
            else:
                c.text(x+width/2, y+58, "Already known", 19, COPPER, 600)
        c.text(392, y+26, "1"*length or "—", 24, COPPER, 700, mono=True)
        c.text(392, y+58, "1 bit" if length == 1 else f"{length} bits", 19, INK, 500)
    c.save("fig-choices")


def binary_entropy():
    c = canvas(344, "Entropy of a platform change",
               "With two possible outcomes the mean information rises to one bit at "
               "even odds. At one percent the mean is about 0.0808 bits per train.")
    def entropy(p):
        return sum(-q*log2(q) for q in (p, 1-p) if q)
    def point(p):
        return 48+384*p, 205-147*entropy(p)
    c.text(20, 30, "Mean information (bits per train)", 20, INK, 600, "start")
    for h in (0, .5, 1):
        y = 205-147*h
        c.text(34, y+7, h, 18, SLATE, 500, "end")
        c.path(f"M48 {y} H432", GRID, 1.6)
    c.path("M240 58V133 M240 175V205", GRID, 1.5, dash=True)
    for p in (0, .5, 1):
        x, y = point(p)
        c.text(x+6-14*p, 230, f"{p:.0%}", 18, SLATE, 500)
    c.text(240, 258, "Chance of a change", 19, SLATE, 500)
    line = " L".join(f"{x:.2f} {y:.2f}" for x, y in
                     (point(i/400) for i in range(401)))
    c.path("M"+line, STEEL, 3)
    c.dot(*point(.5), 5, STEEL)
    p = .01
    x, y = point(p)
    c.dot(x, y, 6, COPPER)
    c.path(f"M{x} {y} L119 161 H138", COPPER, 2)
    c.text(148, 168, f"{p:.0%} → {entropy(p):.4f} bits", 21, COPPER, 700, "start")
    c.path("M20 268H440 M230 280V334", GRID, 1.5)
    for x, q, label, color, digits in [(116, 1-p, "No change", STEEL, 4),
                                      (344, p, "Change", COPPER, 2)]:
        c.text(x, 294, f"{label} ({q:.0%})", 19, color, 600)
        c.text(x, 326, f"{-log2(q):.{digits}f} bits", 22, INK, 700)
    c.save("fig-rare")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    opener()
    choices()
    repeats()
    pigeonhole()
    savings()
    huffman()
    halves()
    log_information()
    expected_length(P)
    binary_entropy()
    timetable()
    ternary()
    new_day()
    expected_length(Q)
    mismatch()
    jensen()
    bound()
    kraft()


if __name__ == "__main__":
    main()

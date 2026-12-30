#!/usr/bin/env python3
"""Draw the railway codebook, binary grid, sequence counts and causal prediction diagrams.

Run python3 tools/build_compression_figures.py. Requires rsvg-convert for the covers.
The counts, bit strings, tree coordinates and shifted targets come from the examples.
"""

from collections import Counter
from fractions import Fraction
from html import escape
from math import log2
from pathlib import Path
import struct
import subprocess
from xml.etree import ElementTree

OUT = Path(__file__).resolve().parents[1] / "assets/img/posts/2026-12-14-compression"
MESSAGE = "ABACABAD"
LABELS = dict(A="On time", B="Late", C="Platform change", D="Cancelled")
FIXED = {letter: f"{i:02b}" for i, letter in enumerate(LABELS)}
PREFIX = dict(A="0", B="10", C="110", D="111")
PAPER, INK, SLATE = "#fbfbfa", "#222c34", "#4d5b67"
GRID, PALE = "#c5cdd2", "#edf0f2"
# Print palette. The symbols also have direct labels throughout the article.
DARK = dict(A="#233e54", B="#4c697f", C="#895638", D="#514e55")
TINT = dict(A="#d0dce4", B="#e1e9ef", C="#efe4d8", D="#e3e0e2")
SANS = "Helvetica Neue, Helvetica, Arial, sans-serif"
MONO = "Menlo, Consolas, monospace"
SERIF = "Georgia, Times New Roman, serif"


class Diagram:
    def __init__(self, w, h, title, desc, scale=1, *, cover=False):
        self.size = w * scale, h * scale
        self.is_cover = cover
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w*scale}" height="{h*scale}" '
            f'viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(desc)}</desc>',
        ]
        self.rect(0, 0, w, h, PAPER)

    def rect(self, x, y, w, h, fill, r=0):
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{min(r, 1)}" fill="{fill}"/>')

    def path(self, d, stroke, width=2, fill="none", dash=False):
        style = ' stroke-dasharray="5 4"' if dash else ""
        if not self.is_cover:
            width = max(1, width * (.75 if stroke == GRID else .85))
        self.items.append(f'<path d="{d}" stroke="{stroke}" stroke-width="{width}" '
                          f'fill="{fill}" stroke-linecap="butt" stroke-linejoin="miter"{style}/>')

    def dot(self, x, y, r, color):
        self.items.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')

    def text(self, x, y, label, size=20, color=INK, weight=500, anchor="middle", mono=False,
             *, face=None):
        font = face or (MONO if mono else SANS)
        if not self.is_cover:
            # Keep analytical labels quiet and reserve semibold for key quantities.
            if weight >= 700 and (size >= 21 or color == PAPER):
                weight = 600
            else:
                weight = 500 if weight >= 600 else 400
        self.items.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
                          f'font-family="{font}" font-size="{size}" '
                          f'font-weight="{weight}" fill="{color}">{escape(str(label))}</text>')

    def save(self, name, png=False):
        path = OUT / f"{name}.svg"
        content = "\n".join(self.items + ["</svg>"]) + "\n"
        ElementTree.fromstring(content)
        path.write_text(content, encoding="utf-8")
        if png:
            target = path.with_suffix(".png")
            subprocess.run(["rsvg-convert", str(path), "-o", str(target)], check=True)
            assert struct.unpack(">II", target.read_bytes()[16:24]) == self.size
        print(path.name, *self.size)


def spans(code, left, step):
    result = []
    x = left
    for symbol in MESSAGE:
        right = x + len(code[symbol]) * step
        result.append((x, right))
        x = right
    return result


def cover(phone):
    w, h = (960, 1320) if phone else (1600, 1000)
    streams = ["".join(table[s] for s in MESSAGE) for table in (FIXED, PREFIX)]
    assert streams == ["0001001000010011", "01001100100111"]
    probabilities = dict(A=Fraction(1, 2), B=Fraction(1, 4), C=Fraction(1, 8), D=Fraction(1, 8))
    entropy = sum(-p * log2(p) for p in probabilities.values())
    # The example matches the distribution exactly. Its Huffman lengths
    # coincide with the individual surprisals because these probabilities are dyadic.
    for s, p in probabilities.items():
        assert MESSAGE.count(s) == len(MESSAGE) * p
        assert len(PREFIX[s]) == -log2(p)
    assert entropy == len(streams[1]) / len(MESSAGE)
    c = Diagram(w, h, "Same message, fewer bits",
                f"The same eight symbols, {MESSAGE}, take {len(streams[0])} bits with fixed pairs "
                f"and {len(streams[1])} with a Huffman code. A occurs four times and needs only "
                f"one bit each time. The mean length equals the entropy, {entropy:g} bits per symbol.", cover=True)
    left, right = w//20, 19*w//20
    unit = (right-left)//16
    navy, steel, copper, _ = DARK.values()
    if phone:
        top, bottom, block = 515, 796, 84
        keys = [(left, 217), (504, 217), (left, 299), (504, 299)]
    else:
        top, bottom, block = 399, 606, 80
        keys = [(left, 206), (415, 206), (769, 206), (1151, 206)]

    c.text(left, 107, "Same message, fewer bits", 71 if phone else 88, INK, 400,
           "start", face=SERIF)
    c.path(f"M{left} 144 H{right}", navy, 3)
    # The key relates individual symbol probabilities to their Huffman lengths.
    for symbol, (x, y) in zip(LABELS, keys):
        n = len(PREFIX[symbol])
        prob = float(probabilities[symbol]) * 100
        c.text(x, y, symbol, 49 if phone else 43, DARK[symbol], 600, "start", mono=True)
        c.path(f"M{x+50} {y-34} v40", GRID, 2.5)
        c.text(x+70, y, f"{prob:g}% → {n} bit{'s' if n>1 else ''}", 46 if phone else 38,
               SLATE, 400, "start")
    c.path(f"M{left} {top-165} H{right}", GRID, 2.5)

    # Each straight guide joins the same symbol boundary in both streams.
    # Deliberate gaps separate codewords from the single-bit grid within them.
    upper, lower = spans(FIXED, left, unit), spans(PREFIX, left, unit)
    y1, y2 = top+block, bottom
    for i, ((a,b), (u,v)) in enumerate(zip(upper, lower)):
        if i % 2 == 0:
            c.path(f"M{a} {y1} H{b} L{v} {y2} H{u} Z", "none", 0, PALE)
        c.path(f"M{a} {y1} L{u} {y2}", GRID, 2)
    end = lower[-1][1]
    c.path(f"M{right} {y1} L{end} {y2}", steel, 2.5)
    for i, (table, cells, y) in enumerate(((FIXED, upper, top), (PREFIX, lower, bottom))):
        heading = y+block+157 if i else y-96
        c.text(left, heading, ("Fixed-length code", "Huffman code")[i],
               50 if phone else 47, INK, 500, "start")
        c.text(right, heading, f"{len(streams[i])} bits", 57, navy, 500, "end", mono=True)
        for symbol, (x0, x1) in zip(MESSAGE, cells):
            mid = (x0+x1)/2
            c.text(mid, y+block+65 if i else y-25, symbol, 53, INK, 500, mono=True)
            if i:
                c.rect(x0+2, y, x1-x0-4, block, navy)
            else:
                c.path(f"M{x0} {y} H{x1} v{block} H{x0} Z", steel, 2.6, PAPER)
            for j, bit in enumerate(table[symbol]):
                x = x0 + unit*j
                if j:
                    c.path(f"M{x} {y+13} V{y+block-13}", steel if i else GRID, 1.9)
                c.text(x+unit/2, y+block/2+18, bit, 51, PAPER if i else INK, 600 if i else 400, mono=True)
    c.path(f"M{right} {y1} V{bottom+block} H{end+5}", copper, 2.3, dash=True)
    c.text((end+right)/2, bottom+block/2+17, "−2", 49, copper, 500)
    c.path(f"M{left} {bottom+block+193} H{right}", navy, 2.5)
    c.text(left, h-(153 if phone else 49), "Mean code length = entropy", 56 if phone else 51,
           INK, 400, "start", face=SERIF)
    c.text(left if phone else right, h-50,
           f"{len(streams[1])} ÷ {len(MESSAGE)} = {entropy:g} bits/symbol",
           60 if phone else 54, navy, 500, "start" if phone else "end")
    c.save("cover-mobile" if phone else "cover", png=True)


def prefix_tree():
    c = Diagram(460, 370, "Read a code from root to leaf",
                "Branch left on zero and right on one. Each bit halves the remaining share. "
                "The leaf widths are one half, one quarter, one eighth and one eighth.", 2)
    width = 424
    reverse = {bits: symbol for symbol, bits in PREFIX.items()}

    def branch(bits, x, w, y):
        if bits in reverse:
            s = reverse[bits]
            share = Fraction(1, 2**len(bits))
            assert share == Fraction(MESSAGE.count(s), len(MESSAGE))
            c.path(f"M{x} {y+18} V274", DARK[s], 1.7, dash=True)
            c.dot(x, y, 18, DARK[s])
            c.text(x, y+7, s, 21, PAPER, 700, mono=True)
            c.rect(x-w/2, 274, w, 40, DARK[s])
            c.rect(x-w/2, 314, w, 39, TINT[s])
            c.text(x, 301, bits, 21, PAPER, 700, mono=True)
            c.text(x, 340, share, 20, DARK[s], 600)
            return
        # Paths halve the available width at each fork, including unequal depths.
        for bit, sign in enumerate((-1, 1)):
            nx, ny = x+sign*w/4, y+62
            c.path(f"M{x} {y} L{nx} {ny}", SLATE, 2.4)
            tx, ty = (x+nx)/2, (y+ny)/2-3
            if len(bits) == 2:
                tx += sign * 14
            else:
                c.dot(tx, ty, 13, PAPER)
            c.text(tx, ty+7, bit, 20, INK, 600, mono=True)
            branch(bits+str(bit), nx, w/2, ny)
        c.dot(x, y, 5.7, INK)

    c.text(230, 28, "Start", 21, INK, 600)
    branch("", 230, width, 43)
    c.save("fig-01-prefix")


def binary_grid():
    # The four-symbol model assigns A through D widths of 4, 3, 2 and 1 tenths.
    bounds = dict(A=(0, 4), B=(4, 7), C=(7, 9), D=(9, 10))
    lo, hi = Fraction(0), Fraction(1)
    for symbol in MESSAGE[:4]:
        a, b = bounds[symbol]
        step = (hi-lo)/10
        lo, hi = lo+a*step, lo+b*step
    assert (lo, hi) == (Fraction("0.1936"), Fraction("0.2032"))

    c = Diagram(460, 370, "Which binary cell fits inside ABAC?",
                "The band spans 0.1936 to 0.2032. A six-bit cell is too wide. "
                "The seven-bit cell 0011001 starts at 25/128 and ends at 26/128, "
                "just below the right edge of the band.", 2)
    # Both rows show [24/128, 28/128) at the same scale.
    def x(value):
        return round(22 + 104*float(128*value-24), 4)

    left, right = x(lo), x(hi)
    c.rect(left, 48, right-left, 196, TINT["B"])
    c.path(f"M{left} 103 V48 H{right} V103", DARK["B"], 1.7)
    c.path(f"M{left} 150 V197 M{right} 150 V197", DARK["B"], 1.7)
    c.text((left+right)/2, 36, "ABAC", 22, DARK["B"], 700, mono=True)
    c.text(left-6, 55, float(lo), 20, DARK["B"], 600, "end")
    c.text(right+6, 55, float(hi), 20, DARK["B"], 600, "start")

    for bits, y in [(6, 103), (7, 197)]:
        fits = []
        scale = 2**bits
        width = 104*128//scale
        start = 24*scale//128
        c.text(22, y-13, f"{bits} bits", 22, INK, 700, "start")
        for k in range(start, 28*scale//128):
            a, b = Fraction(k, scale), Fraction(k+1, scale)
            inside = lo <= a and b <= hi
            if inside:
                fits.append(k)
                c.rect(x(a), y, width, 47, DARK["A"])
            c.path(f"M{x(a)} {y} H{x(b)} v47 H{x(a)} Z", SLATE, 1.5)
            c.text(x(a)+width/2, y+31, f"{k:0{bits}b}", 20,
                   PAPER if inside else INK, 700 if inside else 500, mono=True)
        assert fits == ([] if bits == 6 else [25])
        c.text(438, y-13, "One cell fits" if fits else "No cell fits", 20,
               DARK["A"] if fits else SLATE, 600, "end")
    for k in (25, 26):
        mark = x(Fraction(k, 128))
        c.path(f"M{mark} 244 v10", DARK["A"], 2.5)
        c.text(mark, 278, f"{k}/128", 20, DARK["A"], 700)
    c.path("M22 293 H438", GRID)
    c.text(22, 323, "Left edge", 20, SLATE, 600, "start")
    c.text(22, 354, "Right edge", 20, SLATE, 600, "start")
    c.text(438, 323, f"{float(lo)} < {25/128}", 21, INK, 600, "end", mono=True)
    c.text(438, 354, f"{26/128} < {float(hi)}", 21, INK, 600, "end", mono=True)
    c.save("fig-01b-binary-grid")


def context():
    examples = ["AB"*8, "AABB"*4]
    c = Diagram(460, 360, "Two orders, two transition tables",
                "Both sequences contain eight As and eight Bs. For the 15 adjacent pairs "
                "the rows represent the first symbol and columns the second.", 2)
    for i, seq in enumerate(examples):
        assert Counter(seq) == Counter(A=8, B=8)
        y = 34+58*i
        step = 26.5
        for j, sym in enumerate(seq):
            x = 18+j*step
            c.rect(x, y-17, step-1, 35, TINT[sym], 3)
            c.text(x+step/2, y+8, sym, 23, DARK[sym], 700, mono=True)
    c.text(230, 149, "15 transitions in each row", 22, INK, 600)
    for idx, seq in enumerate(examples):
        x0 = 16 + idx*220
        c.text(x0+104, 185, ("AB × 8", "AABB × 4")[idx], 21, INK, 600, mono=True)
        counts = Counter(zip(seq, seq[1:]))
        assert sum(counts.values()) == 15
        c.text(x0+40, 221, "From ↓", 18, SLATE)
        for j, sym in enumerate("AB"):
            c.text(x0+111+62*j, 221, f"To {sym}", 18, SLATE)
            c.text(x0+39, 265+58*j, sym, 22, DARK[sym], 700, mono=True)
        for j, a in enumerate("AB"):
            for k, b in enumerate("AB"):
                n = counts[a, b]
                x, y = x0+81+k*62, 231+j*58
                fill = DARK[b] if n > 4 else TINT[b] if n else PALE
                c.rect(x, y, 59, 55, fill, 4)
                c.text(x+29.5, y+36, n, 25, PAPER if n > 4 else INK, 600, mono=True)
    c.save("fig-02-context")


def shifted_targets():
    c = Diagram(460, 380, "Four next-token predictions",
                "Each row can see the starting marker and earlier tokens only. The four "
                "target tokens are A, B, A and C. Add their bit costs and divide by four.", 2)
    sequence = MESSAGE[:4]
    assert sequence == "ABAC"
    inputs = ["start", *sequence[:-1]]
    c.text(115, 38, "Visible prefix", 21, INK, 600)
    c.text(267, 38, "Next", 21, INK, 600)
    c.text(375, 38, "Bits", 21, INK, 600)
    c.path("M18 56 H442", GRID)
    for i, token in enumerate(sequence):
        y = 93+55*i
        for j, drawn in enumerate(inputs):
            x, w = [(18, 64), (87, 37), (129, 37), (171, 37)][j]
            hidden = j > i
            c.rect(x, y-22, w, 44, PALE if hidden else TINT.get(drawn, GRID), 5)
            if not hidden:
                c.text(x+w/2, y+7, drawn, 21 if j else 19,
                       DARK.get(drawn, INK), 600, mono=j > 0)
        c.path(f"M216 {y} H237 M231 {y-6} L237 {y} L231 {y+6}", SLATE, 2.2)
        c.rect(247, y-22, 40, 44, DARK[token], 5)
        c.text(267, y+8, token, 23, PAPER, 700, mono=True)
        sub = "₁₂₃₄"[i]
        c.text(375, y+7, f"−log₂ q{sub}({token})", 21, INK)
    c.path("M18 296 H442", GRID)
    c.rect(18, 313, 20, 20, PALE, 3)
    c.text(48, 330, "Future input hidden", 19, SLATE, 500, "start")
    c.text(18, 363, "Mean loss = total bits / 4", 22, INK, 600, "start")
    c.save("fig-03-targets")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cover(False)
    cover(True)
    prefix_tree()
    binary_grid()
    context()
    shifted_targets()

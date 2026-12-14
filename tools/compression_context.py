#!/usr/bin/env python3
"""Generate the interval, context and token diagrams with Python's standard library.

Run python3 -B tools/compression_context.py from the article bundle or blog root.
"""
from collections import Counter
from fractions import Fraction
from math import log2
from pathlib import Path
import json

from build_compression_figures import Diagram, OUT, PAPER, INK, SLATE, PALE, GRID, DARK, TINT

DATA = Path(__file__).resolve().parents[1] / "assets/data/compression"
NAVY, STEEL, COPPER, GRAPHITE = DARK.values()
PARTS = (4, 3, 2, 1)
ALPHABET = "ABCD"


def panel(height, title, desc):
    return Diagram(460, height, title, desc, scale=2)


def line(c, x, y, xx, yy, color=SLATE, weight=2, dash=False):
    c.path(f"M{x} {y} L{xx} {yy}", color, weight, dash=dash)


def right(c, x, y, end, color=SLATE):
    c.path(f"M{x} {y} H{end} m-7 -6 l7 6 -7 6", color, 2.2)


def down(c, x, y, end, color=SLATE):
    c.path(f"M{x} {y} V{end} m-6 -7 l6 7 6 -7", color, 2.2)


def label(c, x, y, s, size=19, color=INK, bold=600):
    c.text(x, y, s, size, color, bold, "start")


def area(c, x, y, w, h, s, fill, ink=INK, fs=20, mono=False):
    c.rect(x, y, w, h, fill, 4)
    c.text(x+w/2, y+h/2+fs*.34, s, fs, ink, 600, mono=mono)


def ruler(c, x, y, width, chosen, h=36, letters=True):
    left = x
    for s, n in zip(ALPHABET, PARTS):
        w = n*width/10
        active = s == chosen
        c.rect(left, y, w, h, DARK[s] if active else TINT[s])
        if s != "A":
            line(c, left, y, left, y+h, PAPER, 1.8)
        if letters:
            c.text(left+w/2, y+h/2+7, s, 20, PAPER if active else DARK[s], 700)
        left += w


def zoom():
    c = panel(302, "Zooming into ABAC",
              "Each dark section expands to fill the next row. The final C selects 0.1936 to 0.2032.")
    x, width = 129, 310
    start, end = Fraction(0), Fraction(1)
    log = "ABAC"
    for i, s in enumerate(log):
        y = 18+75*i
        index = ALPHABET.index(s)
        f = sum(PARTS[:index])
        g = f+PARTS[index]
        left, right_edge = x+31*f, x+31*g
        unit = (end-start)/10
        start, end = start+unit*f, start+unit*g
        if i < len(log)-1:
            c.path(f"M{left} {y+40} H{right_edge} L{x+width} {y+75} H{x} Z",
                   TINT[s], 1, TINT[s])
            for edge, target in ((left, x), (right_edge, x+width)):
                line(c, edge, y+40, target, y+75, DARK[s], 1.4)
        ruler(c, x, y, width, s, 40)
        c.text(14, y+12, log[:i+1], 20, DARK[s], 700, "start", True)
        label(c, 14, y+38, f"W = {float(end-start):g}", 18, INK)
    assert (start, end) == (Fraction("0.1936"), Fraction("0.2032"))
    c.save("fig-41")


def padding():
    c = panel(252, "The bits after 001101",
              "Zero padding selects a point inside the band. A one followed by zeros falls outside.")
    origin, edge = .1936, .2032
    p, q = 13/64, 27/128
    assert origin < p < edge < q
    x = lambda v: 22+(v-origin)*416/(14/64-origin)
    label(c, 22, 32, "Final interval for ABAC", 20)
    c.rect(22, 78, x(edge)-22, 109, TINT["B"])
    c.path(f"M22 185 V78 H{x(edge)} V185", STEEL, 1.6)
    for val, anchor in [(origin, "start"), (edge, "middle")]:
        c.text(x(val), 67, val, 18, STEEL, 600, anchor)
    line(c, 22, 109, 438, 109, INK, 2)
    line(c, 438, 101, 438, 117, INK, 2)
    for number, s, text_x, color in [(p, "0", 111, NAVY), (q, "1", 344, GRAPHITE)]:
        a = x(number)
        c.path(f"M{a} 109 V133 L{text_x} 161 V185", color, 2.4)
        c.dot(a, 109, 8, PAPER)
        c.dot(a, 109, 6, color)
        c.text(text_x, 209, f"001101 {s}00…", 20, color, 700, mono=True)
        c.text(text_x, 237, str(number), 19, INK)
    c.save("fig-d07")


def fractions():
    c = panel(294, "Ten As in two bits",
              "Each A keeps 90 percent of the interval. A quarter still fits after ten As.")
    label(c, 20, 30, "Run", 19, SLATE)
    label(c, 94, 30, "Remaining interval", 19, SLATE)
    c.text(440, 30, "Width", 19, SLATE, 600, "end")
    x, w = 94, 255
    for i, n in enumerate((1, 2, 5, 10)):
        y = 46+43*i
        p = .9**n
        label(c, 20, y+22, f"{n} × A", 19)
        c.rect(x, y, w, 30, PALE, 3)
        c.rect(x, y, p*w, 30, NAVY, 3)
        c.text(440, y+22, f"{p:.3f}", 19, INK, 600, "end", True)
    assert 1/4 < p < 1/2
    line(c, x+w/4, 174, x+w/4, 214, PAPER, 2, True)
    line(c, x+w/4, 207, x+w/4, 217, NAVY, 2)
    for j in range(4):
        area(c, x+j*w/4, 217, w/4-1, 34, f"{j:02b}", DARK["B"] if j==0 else TINT["B"],
             PAPER if j==0 else INK, 20, True)
    for j, t in enumerate(("0", "¼", "½", "¾", "1")):
        c.text(x+w*j/4, 278, t, 20, SLATE, 500)
    c.save("fig-43")


def guarantee():
    c = panel(242, "A grid fine enough to guarantee a fit",
              "At most one cell is lost at the left edge. A cell of half the interval width or less always fits.")
    start, end = 90, 328
    left = 77
    c.path(f"M{start} 46 v-9 H{end} v9", INK)
    c.text((start+end)/2, 27, "Width W", 20, INK, 600)
    c.rect(start, 45, end-start, 179, TINT["B"])
    for x in (start, end):
        line(c, x, 52, x, 223, STEEL, 1.5)
    for y, w, title in [(82, 180, "Coarse grid"), (172, 90, "Half the cell width")]:
        c.text((start+end)/2, y-10, title, 19, INK, 600)
        fits = []
        for j in range(-1, 6):
            a, b = left+j*w, left+(j+1)*w
            if a > 440 or b < 20:
                continue
            if start <= a and b <= end:
                c.rect(a, y, w, 36, NAVY)
                c.text(a+w/2, y+25, "Fits", 19, PAPER, 700)
                fits.append(j)
            if 20 <= a <= 440:
                line(c, a, y, a, y+36, SLATE, 2)
        assert fits == ([] if w == 180 else [1])
        for off in (0, 36):
            line(c, 20, y+off, 440, y+off, SLATE, 1.8)
    c.save("fig-d08")


def uncertainty():
    c = panel(254, "A fair choice becomes certain",
              "In an alternating sequence, either letter is equally likely. Once A is observed, only B can follow.")
    for col in (0, 1):
        cx = 116+228*col
        c.text(cx, 33, ["No context", "After A"][col], 21, INK, 700)
        area(c, cx-26, 51, 52, 39, "A" if col else "?", TINT["A"] if col else PALE,
             NAVY if col else INK, 22)
        for i, s in enumerate("AB"):
            x = cx-49+98*i
            off = col == 1 and i == 0
            line(c, cx, 90, x, 144, GRID if off else DARK[s], 2 if off else 3, off)
            area(c, x-25, 144, 50, 37, s, PALE if off else DARK[s], SLATE if off else PAPER, 22)
            c.text(x, 208, ("0%" if off else "100%") if col else "50%", 19, SLATE, 600)
        c.text(cx, 239, "0 bits" if col else "1 bit", 21, NAVY if col else INK, 700)
    line(c, 230, 20, 230, 229, GRID, 1.5)
    c.save("fig-52")


def pairs():
    c = panel(248, "Divide the 15 pairs by their first letter",
              "The next letters are split four to four after A, three to four after B and seven to eight overall.")
    seq = "AABB"*4
    sample = list(zip(seq, seq[1:]))
    label(c, 18, 31, "Context", 19, SLATE)
    label(c, 126, 31, "Next letter", 19, SLATE)
    c.text(441, 31, "Bits", 19, SLATE, 600, "end")
    for i, key in enumerate(("", "A", "B")):
        y = 48+i*60
        counts = Counter(s for prev, s in sample if not key or prev == key)
        total = sum(counts.values())
        h = -sum(n/total*log2(n/total) for n in counts.values())
        label(c, 18, y+25, f"After {key}" if key else "All pairs", 19)
        offset = 124
        for s in "AB":
            w = 230*counts[s]/total
            area(c, offset, y, w-1, 38, f"{counts[s]} × {s}", DARK[s], PAPER, 19)
            offset += w
        c.text(441, y+25, f"{h:.3f}", 19, INK, 600, "end", True)
    c.save("fig-d09")


def rate():
    c = panel(267, "One coin toss spread over many letters",
              "An alternating sequence has one bit of joint entropy at every length. Per letter it falls as 1/n.")
    x = lambda n: round(62+(n-1)*51, 3)
    y = lambda p: round(205-125*p, 3)
    for pos, text, color in [(23, "Total bits", STEEL), (218, "Bits per letter", NAVY)]:
        line(c, pos, 30, pos+32, 30, color, 3, dash=color == STEEL)
        c.dot(pos+16, 30, 5, color)
        if color == STEEL:
            c.dot(pos+16, 30, 2.7, PAPER)
        label(c, pos+44, 37, text, 19, color)
    for p in (0, .5, 1):
        line(c, 62, y(p), 419, y(p), GRID, 1.6)
        c.text(44, y(p)+6, str(p), 18, SLATE, 500, "end")
    line(c, 62, 80, 419, 80, STEEL, 3, dash=True)
    c.path("M"+" L".join(f"{x(n)} {y(1/n)}" for n in range(1,9)), NAVY, 3)
    for n in range(1,9):
        c.dot(x(n), 80, 8 if n == 1 else 5, STEEL)
        c.dot(x(n), 80, 6 if n == 1 else 2.7, PAPER)
        c.dot(x(n), y(1/n), 4 if n==1 else 5, NAVY)
        c.text(x(n), 229, n, 18, SLATE)
    c.text(240, 255, "Sequence length", 19, INK, 600)
    c.text(364, 168, "1/8", 20, NAVY, 600)
    line(c, 386, 163, 415, 183, NAVY, 1.5)
    c.save("fig-d10")


def prequential():
    c = panel(261, "Predict, send, then update",
              "The probability of A increases as As arrive. The previously unseen B keeps one fifth on step four.")
    label(c, 18, 32, "Seen", 19, SLATE)
    label(c, 382, 32, "Sent", 19, SLATE)
    for x, key in ((120, "A"), (240, "B")):
        c.rect(x, 17, 17, 17, DARK[key], 3)
        label(c, x+25, 32, f"q({key})", 19, DARK[key])
    for i, token in enumerate("AAAB"):
        y = 49+i*51
        label(c, 18, y+25, "A"*i if i else "—", 20)
        a = (i+1)/(i+2)*258
        area(c, 99, y, a-1, 37, f"{i+1}/{i+2}", NAVY, PAPER, 19)
        area(c, 99+a, y, 258-a, 37, f"1/{i+2}", STEEL, PAPER, 18)
        right(c, 362, y+18, 378, SLATE)
        area(c, 386, y, 38, 37, token, TINT[token], DARK[token], 20)
    c.save("fig-d11")


def clues():
    c = panel(242, "Two ways to fill a blank",
              "A familiar ending supplies the missing letter. The train number lets us find an earlier platform notice.")
    label(c, 22, 33, "Familiar spelling or ending", 21, INK, 700)
    area(c, 22, 54, 105, 40, "platfor", PALE, INK, 21, True)
    right(c, 134, 74, 162)
    area(c, 170, 54, 40, 40, "m", NAVY, PAPER, 22, True)
    area(c, 248, 54, 106, 40, "출발합니", PALE, INK, 21)
    right(c, 361, 74, 390)
    area(c, 398, 54, 40, 40, "다", NAVY, PAPER, 21)
    line(c, 22, 119, 438, 119, GRID, 1.4)
    label(c, 22, 153, "Earlier notice for the same train", 21, INK, 700)
    area(c, 22, 173, 97, 44, "K742", INK, PAPER, 22, True)
    area(c, 132, 173, 167, 44, "Platform 8", TINT["B"], STEEL, 21)
    right(c, 312, 195, 371)
    area(c, 383, 173, 55, 44, "8", STEEL, PAPER, 24, True)
    c.save("fig-53")


LINES = {
    "A": b"Train K742 will leave from platform 8.\n",
    "B": b"Platform 8 is where train K742 leaves.\n",
    "C": b"The canal froze over just before dawn.\n",
    "X": b"Train K743 will leave from platform 9.\n",
}


def matching_bytes():
    c = panel(235, "The same bytes recur in the same places",
              "Between two lines of 39 bytes, only two digits differ. The longest unchanged span contains 26 bytes.")
    old, new = LINES["A"], LINES["X"]
    assert len(old) == len(new) == 39
    changes = [i for i in range(len(old)) if old[i] != new[i]]
    assert changes == [9, 36]
    x = lambda i: 41+i*10.2
    label(c, 17, 30, "Train K74", 20, INK, 600)
    line(c, x(4.5), 39, x(4.5), 62, STEEL)
    c.text(x(23), 30, "will leave from platform", 20, INK, 600)
    line(c, x(23), 39, x(23), 62, STEEL)
    for y, key in [(65, "A"), (149, "X")]:
        label(c, 13, y+24, key, 21, INK, 700)
        for j, b in enumerate(LINES[key]):
            c.rect(x(j), y, 9.5, 35, COPPER if j in changes else "#a7b7c3", 1.4)
    for i in changes:
        left = x(i)+5
        c.path(f"M{left} 100 V109 M{left} 140 V149", COPPER)
        c.text(left, 131, f"{chr(old[i])} → {chr(new[i])}", 19, COPPER, 700)
    left, right_edge = x(10), x(36)-1
    c.path(f"M{left} 189 v9 H{right_edge} v-9", STEEL)
    c.text((left+right_edge)/2, 223, "26 matching bytes", 19, STEEL, 600)
    c.save("fig-54")


def sizes():
    # File sizes are the article's recorded measurements. zlib versions can differ.
    assert all(len(s) == 39 for s in LINES.values())
    sizes = {"A":56, "B":70, "C":82}
    base = 47
    c = panel(246, "Whole-file size differences after adding X",
              "Each source line compresses to 47 bytes. With X the files measure 56, 70 and 82 bytes.")
    start, unit = 49, 3.83
    middle = start+unit*base
    c.text(start+unit*base/2, 32, "First line alone", 19, SLATE, 600)
    c.text(311, 32, "Increase", 19, STEEL, 600)
    c.text(412, 32, "Total", 19, INK, 600)
    for i, (key, n) in enumerate(sizes.items()):
        y = 53+i*52
        label(c, 18, y+25, key, 20, INK, 700)
        area(c, start, y, base*unit, 36, base, PALE, INK, 20)
        added = n-base
        c.rect(middle, y, added*unit, 36, STEEL, 2)
        if i == 0:
            label(c, start+n*unit+8, y+25, f"+{added}", 20, STEEL)
        else:
            c.text(middle+added*unit/2, y+25, f"+{added}", 20, PAPER, 600)
        c.text(412, y+25, n, 21, INK, 700)
    line(c, middle, 46, middle, 202, SLATE, 1.4, True)
    c.text(230, 228, "Compressed size in bytes", 19, SLATE, 600)
    c.save("fig-d12")


def tokens():
    source = json.loads((DATA/"trace.json").read_text(encoding="utf-8"))["samples"]["ko"]
    target = source["platform"]["index"]
    prefix = source["pieces"][:target]
    assert "".join(piece["text"] for piece in prefix) == "K742 열차는 "
    c = panel(276, "From token IDs to next-token probabilities",
              "Seven tokens end in a space. On the first pass the next token has probability 3.96 percent for 8 and 1.55 percent for 9.")
    label(c, 20, 30, "Seven known tokens", 20, INK, 700)
    c.text(440, 30, "ID below", 18, SLATE, 500, "end")
    x = 20
    for t, w in zip(prefix, [44, 44, 44, 44, 95, 95, 54]):
        area(c, x, 46, w-3, 39, t["text"].replace(" ", "␠"), TINT["B"], STEEL, 21)
        c.text(x+(w-3)/2, 111, t["id"], 18, SLATE, 500, mono=True)
        x += w
    line(c, 20, 131, 440, 131, GRID, 1.5)
    label(c, 20, 161, "Next token", 19, SLATE, 600)
    c.text(440, 161, "First pass", 19, SLATE, 600, "end")
    rows = [
        ("8", source["pieces"][target]["id"], source["passes"][0]["surprisal"][target], NAVY),
        ("9", source["platform"]["alternate_id"], source["platform"]["alt_bits"][0], COPPER),
    ]
    for i, (symbol, idx, bits, color) in enumerate(rows):
        p = 2**(-bits)
        y = 176+i*46
        area(c, 20, y, 37, 36, symbol, color, PAPER, 21)
        label(c, 68, y+25, f"ID {idx}", 18, INK)
        c.rect(143, y+6, p*5200, 24, color, 3)
        c.text(440, y+25, f"{p:.2%}", 20, color, 700, "end")
    c.save("fig-61")


def softmax():
    c = panel(281, "Softmax turns four scores into one ruler",
              "Exponentiating the logits gives 4, 3, 2 and 1. Those ten units fill one interval.")
    x, unit = 20, 42
    for s, n in zip(ALPHABET, PARTS):
        mid = x+n*unit/2
        c.text(mid, 34, f"ln {n}" if n > 1 else "0", 21, INK, 600)
        down(c, mid, 48, 74)
        c.text(mid, 104, n, 22, DARK[s], 700)
        for j in range(n):
            c.rect(x+j*unit+1, 119, unit-2, 30, DARK[s], 3)
        x += unit*n
    c.text(230, 182, "Divide each weight by 10", 19, INK, 600)
    x = 20
    for s, n in zip(ALPHABET, PARTS):
        w = n*unit
        area(c, x+1, 201, w-2, 34, s, TINT[s], DARK[s], 21)
        c.text(x+w/2, 263, f"{n/10:.1f}", 20, INK, 600)
        x += w
    c.save("fig-d13")


def both_ends():
    c = panel(270, "Two ways to identify the same second symbol",
              "With A already known, both sides use the interval from 0 to 0.4. The sender picks B and the receiver locates 0.2 inside B.")
    # The encoder picks the original symbol. The decoder works from a transmitted point.
    for i, msg in enumerate(("Sender reads B", "Receiver locates 0.2")):
        y = 50+126*i
        label(c, 21, y-18, msg, 20, INK, 700)
        c.text(438, y-18, "After A", 18, SLATE, 600, "end")
        ruler(c, 26, y, 408, "B" if not i else None, 37, letters=False)
        for symbol, v in zip(ALPHABET, (.2, .565, .8, .95)):
            c.text(26+408*v, y+26, symbol, 21, PAPER if not i and symbol=="B" else DARK[symbol], 700)
        for v in (0, .16, .28, .4):
            x = 26+408*v/.4
            line(c, x, y+37, x, y+43, SLATE, 1.3)
            c.text(x, y+66, f"{v:g}", 18, SLATE, 600)
    px = 26+.2/.4*408
    c.path(f"M{px} 171 V220", COPPER, 2.6)
    c.dot(px, 195, 6, COPPER)
    c.text(px, 253, "0.2", 19, COPPER, 700)
    c.save("fig-62")


def mask():
    c = panel(278, "A single row of masked attention",
              "At the B input the first three positions remain visible. Masking the last score gives it a weight of zero.")
    label(c, 18, 30, "Example attention row at B", 20, INK, 700)
    x0, w = 128, 78
    for i, name in enumerate(["Input", "Score", "Masked", "Weight"]):
        label(c, 18, 77+54*i, name, 19, SLATE, 600)
    scores = ["0", "ln 2", "0", "ln 4"]
    weights = [1/4, 2/4, 1/4, 0]
    for i, token in enumerate(["Start", "A", "B", "A"]):
        x = x0+i*w
        area(c, x, 52, w-4, 36, token, STEEL if i==2 else TINT["B"] if i<3 else PALE,
             PAPER if i==2 else INK, 19)
        c.text(x+37, 131, scores[i], 19, INK)
        if i == 3:
            c.path(f"M{x+10} 124 h54", GRAPHITE, 2.4)
        c.text(x+37, 185, "−∞" if i==3 else scores[i], 20, GRAPHITE if i==3 else INK, 600)
        c.text(x+37, 239, f"{weights[i]:.0%}", 20, GRAPHITE if i==3 else NAVY, 700)
        if weights[i]:
            line(c, x+5, 255, x+5+weights[i]*128, 255, NAVY, 8)
    line(c, 358, 47, 358, 264, GRAPHITE, 1.4, True)
    line(c, 18, 203, 441, 203, GRID, 1.5)
    c.save("fig-d14")



def walk():
    # Decoding uses the point's position within the selected subinterval.
    p = Fraction(1, 5)
    c = panel(332, "Decode the point 0.2",
              "A point at 0.2 is halfway through A. Its successive relative positions select B, A and C.")
    c.text(53, 32, "Point", 19, SLATE, 600)
    c.text(223, 32, "Local ruler", 19, SLATE, 600)
    c.text(407, 32, "Read", 19, SLATE, 600)
    x, width = 101, 245
    decoded = ""
    for i, label_text in enumerate(["0.2", "0.5", "1/3", "5/6"]):
        y = 62+71*i
        assert p == Fraction(label_text)
        k = next(j for j in range(4) if p*10 < sum(PARTS[:j+1]))
        s = ALPHABET[k]
        decoded += s
        c.text(53, y+20, label_text, 20, INK, 600, mono=True)
        ruler(c, x, y, width, s, 29, False)
        # A single pin marks the current point. Letters sit outside the pin's path.
        mark = x+float(p)*width
        line(c, mark, y-12, mark, y+16, INK, 2.4)
        c.dot(mark, y-12, 5, INK)
        c.dot(mark, y+15, 5, PAPER)
        c.dot(mark, y+15, 2.5, INK)
        for j, letter in enumerate(ALPHABET):
            pos = (sum(PARTS[:j])+PARTS[j]/2)/10
            c.text(x+width*pos, y+48, letter, 18, DARK[letter], 600)
        right(c, 354, y+15, 374)
        area(c, 385, y-4, 43, 38, s, DARK[s], PAPER, 21)
        p = (p*10-sum(PARTS[:k]))/PARTS[k]
    assert decoded == "ABAC"
    c.save("fig-walk")


def neural():
    c = panel(370, "A decoder with four output candidates",
              "Each token ID selects an embedding. Causal layers mix visible positions. "
              "A projection of the last hidden state gives four logits, which softmax converts to probabilities.")
    centers = [194, 264, 334, 404]
    for i, y in enumerate((35, 103, 256, 321)):
        label(c, 18, y, ["Token IDs", "Embeddings", "Logits", "Softmax"][i], 19, INK)
    label(c, 18, 152, "Causal", 19, INK)
    label(c, 18, 179, "blocks", 19, INK)
    label(c, 18, 218, "Projection", 18, SLATE)
    colors = (NAVY, STEEL, COPPER, GRAPHITE)
    for i, x in enumerate(centers):
        area(c, x-26, 14, 52, 32, ["i₁", "i₂", "i₃", "i₄"][i], PALE, INK, 20)
        down(c, x, 50, 69, SLATE)
        # Shades distinguish conceptual vector components, not measured weights.
        for j in range(4):
            c.rect(x-27+j*14, 77, 12, 32, (colors[i] if (j+i)%3 else TINT[ALPHABET[i]]), 2)
        down(c, x, 115, 131, SLATE)
        c.rect(x-29, 148, 58, 38, GRID, 4)
        c.rect(x-29, 143, 58, 38, SLATE, 4)
        c.rect(x-29, 138, 58, 38, INK, 4)
        for j in range(4):
            c.rect(x-23+j*12, 148, 10, 18, TINT[ALPHABET[j]] if j<=i else SLATE, 1)
    # Only the last position supplies logits for the next-token prediction.
    line(c, 404, 186, 404, 198, INK, 2)
    line(c, 194, 198, 404, 198, INK, 2)
    line(c, 194, 272, 404, 272, SLATE, 2)
    for i, x in enumerate(centers):
        down(c, x, 198, 225, INK)
        n = PARTS[i]
        c.text(x, 256, f"ln {n}" if n>1 else "0", 20, INK, 600)
        down(c, x, 272, 285, SLATE)
        line(c, x, 263, x, 272, SLATE, 1.8)
        c.text(x, 356, ALPHABET[i], 19, DARK[ALPHABET[i]], 600)
        c.rect(x-27, 293, 54, 39, TINT[ALPHABET[i]], 4)
        c.text(x, 319, f"{n/10:.1f}", 20, DARK[ALPHABET[i]], 700)
    c.save("fig-neural")



def lag():
    c = panel(228, "Flip the letter two places back",
              "The first eight letters of AABBAABB repeat the same rule on the odd and even positions.")
    sequence = "AABB"*2
    centers = [39+54*j for j in range(len(sequence))]
    c.text(230, 33, "Two positions apart", 21, INK, 700)
    for j, s in enumerate(sequence):
        area(c, centers[j]-22, 91, 44, 40, s, TINT[s], DARK[s], 22, True)
        if j < 2:
            continue
        assert s != sequence[j-2]
        a, b = centers[j-2]+9, centers[j]-9
        above = j%2 == 0
        y, v = (84, -41) if above else (138, 41)
        step = 8 if above else -8
        c.path(f"M{a} {y} C{a+6} {y+v} {b-6} {y+v} {b} {y} "
               f"m-7 {-step} l7 {step} 5 {-step}", DARK[s], 2.2)
        c.dot(a, y, 3.1, DARK[s])
    for i, s in enumerate("AB"):
        t = "BA"[i]
        x = 83+i*183
        c.text(x, 210, s, 21, DARK[s], 700)
        right(c, x+22, 203, x+79)
        c.text(x+101, 210, t, 21, DARK[t], 700)
    c.save("fig-lag")


def branch():
    c = panel(258, "A common prefix leaves two possible endings",
              "AB occupies 0.45 of the original interval. Its 90 to 10 split leaves 0.405 for ABA and 0.045 for ABB.")
    ab = Fraction(1, 2)*Fraction(9, 10)
    x, w = 22, 416
    left, end = x+w*(.5-float(ab)), x+w*.5
    label(c, 22, 29, "Full interval", 19, SLATE)
    c.text(438, 29, "P(AB) = 0.45", 20, INK, 600, "end")
    c.rect(x, 46, w, 33, PALE)
    c.rect(left, 46, end-left, 33, INK)
    c.text((left+end)/2, 69, "AB", 20, PAPER, 700)
    c.path(f"M{left} 79 H{end} L438 124 H22 Z", PALE, 1, PALE)
    for before, after in [(left, x), (end, 438)]:
        line(c, before, 79, after, 124, SLATE, 1.6)
    for s, share, start, center in [("A", 9, x, 114), ("B", 1, x+w*.9, 338)]:
        span = share*w/10
        c.rect(start, 124, span, 33, DARK[s])
        c.text(start+span/2, 147, s, 20, PAPER, 700)
        c.path(f"M{start+span/2} 157 v7 L{center} 181 v8", DARK[s], 2)
        c.text(center, 212, f"{share*10}% after AB", 19, DARK[s], 600)
        p = ab*Fraction(share, 10)
        c.text(center, 242, f"P(AB{s}) = {float(p):g}", 20, INK, 600)
    c.save("fig-branch")


def sparse():
    c = panel(264, "A ten-letter history over a binary alphabet",
              "Even if all 300 observed histories are different, at least 724 of the 1,024 possible histories are unseen.")
    side = 32
    samples, possibilities = 300, 2**10
    assert side**2 == possibilities
    label(c, 20, 32, "10 letters", 20, INK, 700)
    c.text(440, 32, "1,024 possible histories", 20, INK, 600, "end")
    for j in range(possibilities):
        y, x = divmod(j, side)
        c.rect(20+x*6, 54+y*6, 5, 5, NAVY if j<samples else GRID, .4)
    for y, name, value, bound, color in [
            (64, "Seen", samples, "at most", NAVY),
            (165, "Unseen", possibilities-samples, "at least", GRID)]:
        c.rect(239, y, 17, 17, color, 2)
        label(c, 266, y+16, name, 20, INK)
        label(c, 239, y+58, bound, 19, SLATE, 500)
        c.text(437, y+58, f"{value}", 28, NAVY if color==NAVY else INK, 700, "end")
    line(c, 239, 144, 437, 144, GRID, 1.5)
    c.save("fig-sparse")



def runs():
    c = panel(244, "Four common symbols and four rare ones",
              "AAAA takes six zeros and DDDD takes fourteen ones. The first interval is 256 times as wide.")
    widths = [Fraction(n, 10)**4 for n in (4, 1)]
    lengths = []
    for row, (s, width) in enumerate(zip("AD", widths)):
        # The intervals touch 0 and 1 respectively, so the extreme grid cells
        # fit as soon as the cell width is small enough.
        n = 1
        while Fraction(1, 2**n) > width:
            n += 1
        lengths.append(n)
        y = 33+94*row
        c.text(21, y, s*4, 22, DARK[s], 700, "start", True)
        label(c, 101, y, f"Width {float(width):.4f}", 19, SLATE)
        c.text(439, y, f"{n} bits", 20, INK, 700, "end")
        for j in range(n):
            area(c, 21+30*j, y+12, 28, 38, str(row), DARK[s], PAPER, 21, True)
    assert lengths == [6, 14] and widths[0]/widths[1] == 2**8
    c.path("M201 57 v12 H439 v-12", GRAPHITE, 2)
    c.text(320, 57, "8 extra bits", 19, GRAPHITE, 600)
    line(c, 21, 195, 439, 195, GRID, 1.5)
    c.text(230, 226, "0.0256 ÷ 0.0001 = 256 = 2⁸", 21, INK, 600)
    c.save("fig-runs")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    zoom()
    walk()
    runs()
    padding()
    fractions()
    guarantee()
    lag()
    branch()
    uncertainty()
    pairs()
    rate()
    prequential()
    sparse()
    clues()
    matching_bytes()
    sizes()
    tokens()
    neural()
    softmax()
    both_ends()
    mask()

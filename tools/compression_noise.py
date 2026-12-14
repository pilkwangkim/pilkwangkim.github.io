"""Reproduce the conditional bit probabilities and the shared prefix of the two packets."""
from fractions import Fraction
import json
from math import prod
from os.path import commonprefix
from pathlib import Path

from build_compression_figures import (
    DARK, GRID, INK, MESSAGE, OUT, PALE, PAPER, PREFIX, SLATE, TINT, Diagram,
)

DATA = Path(__file__).resolve().parents[1] / "assets/data/compression"
NAVY, COPPER = DARK["A"], DARK["C"]
TODAY = {ch: Fraction(n, 8) for ch, n in zip("ABCD", (4, 2, 1, 1))}
YESTERDAY = dict(PREFIX, A=PREFIX["B"], B=PREFIX["A"])


def forks(book, prefix):
    """Group possible symbols by the next bit, conditioning on the unfinished codeword."""
    groups = [[s for s, word in book.items() if word.startswith(prefix + bit)] for bit in "01"]
    mass = [sum(TODAY[s] for s in group) for group in groups]
    return [(group, p / sum(mass)) for group, p in zip(groups, mass)]


def splits():
    c = Diagram(460, 328, "Predicting the next bit",
                "With today's traffic, yesterday's code starts with 1 three times in four. "
                "In today's code the two branches are equally likely after every unfinished prefix.", 2)
    def row(book, prefix, y, name):
        c.text(15, y+26, name, 18, INK, 500, "start")
        x = 134
        for i, (symbols, p) in enumerate(forks(book, prefix)):
            w = 312 * float(p)
            c.rect(x, y, w-1, 39, TINT["A"] if i == 0 else NAVY)
            label = "".join(symbols) + f"  {float(p):.0%}"
            c.text(x+w/2, y+26, label, 18, INK if i == 0 else PAPER, 600)
            x += w
    for x, text, col in [(137, "Next bit 0", TINT["A"]), (300, "Next bit 1", NAVY)]:
        c.rect(x, 14, 16, 16, col)
        c.text(x+24, 29, text, 18, INK, 500, "start")
    for y, title in [(65, "Yesterday’s code"), (167, "Today’s code")]:
        c.text(15, y, title, 21, INK, 700, "start")
        c.path(f"M197 {y-7} H445", GRID, 1.4)
    row(YESTERDAY, "", 78, "Start")
    for y, prefix in zip((180, 225, 270), ("", "1", "11")):
        row(PREFIX, prefix, y, "After " + prefix if prefix else "Start")
    c.save("fig-fair-forks")


def equally_likely():
    c = Diagram(460, 274, "Two possible starts of the bitstream",
                "Eight zeros and 01001100 each have probability 1/256. Grouping them into "
                "codewords recovers eight As in the first case and ABACA in the second.", 2)
    c.text(17, 30, "First eight bits", 21, INK, 700, "start")
    c.text(444, 30, "Probability", 18, SLATE, 500, "end")
    c.path("M17 44 H444 M17 154 H444", GRID, 1.5)
    for y, text in [(58, "A"*8), (169, MESSAGE[:5])]:
        x = 17
        for i, sym in enumerate(text):
            bits = PREFIX[sym]
            w = len(bits)*39
            c.rect(x, y, w-2, 40, TINT["A"] if i%2 == 0 else PALE)
            for j, bit in enumerate(bits):
                c.text(x+18+j*39, y+28, bit, 23, NAVY, 600, mono=True)
            c.path(f"M{x+2} {y+46} v6 h{w-6} v-6", SLATE, 1.7)
            c.text(x+(w-2)/2, y+79, sym, 21, INK, 600, mono=True)
            x += w
        value = prod(TODAY[s] for s in text)
        assert x == 329 and value == Fraction(1, 256)
        c.text(444, y+29, value, 22, INK, 700, "end", True)
    c.save("fig-fair-prefixes")


def address(trial):
    codec = trial["codec"]
    data = bytes.fromhex(codec["packet_hex"])
    n = int.from_bytes(data[2:4], "big")
    bits = "".join(f"{v:08b}" for v in data[4:])
    assert codec["verified"] and len(data) == codec["packet_bytes"] and codec["header_bytes"] == 4
    assert n == codec["payload_bits"] and bits[n:] == "0"*codec["padding_bits"]
    return bits[:n]


def shared_address():
    trials = json.loads((DATA/"change.json").read_text(encoding="utf-8"))
    a, b = [address(trials[k]) for k in ("original", "changed")]
    same = len(commonprefix((a, b)))
    assert (len(a), len(b), same) == (214, 227, 210)
    c = Diagram(460, 341, "The two addresses agree for 210 bits",
                "After removing headers and padding, the first difference is at bit 211. "
                "The address for the repeated announcement ends at bit 214 and the other at bit 227.", 2)
    c.text(16, 30, "Address only", 21, INK, 700, "start")
    c.text(444, 30, f"{same} shared bits", 19, NAVY, 600, "end")
    left, step = 88, 282/len(b)
    cut = left + same*step
    for y, trial, bits in [(52, trials["original"], a), (92, trials["changed"], b)]:
        c.text(16, y+19, str(trial["codec"]["packet_bytes"])+" B", 19, INK, 500, "start")
        c.rect(left, y, same*step, 25, NAVY)
        c.rect(cut, y, (len(bits)-same)*step, 25, COPPER)
        c.text(444, y+19, str(len(bits)), 19, INK, 600, "end", True)
    c.path(f"M{cut} 42 V127", COPPER, 1.6, dash=True)
    c.path("M16 140 H444", GRID, 1.5)
    # The detail uses one common horizontal scale. A blank is the end of an
    # address, not a zero from the final byte of padding.
    c.text(16, 169, "Last part of each address", 19, INK, 600, "start")
    start, pitch = 206, 16
    x = lambda j: 97 + pitch*(j-start)
    for j in (206, same+1, 214, 227):
        c.text(x(j), 203, j, 17, COPPER if j == same+1 else SLATE, 600)
    for y, bits, tag in [(215, a, "8 · 8 · 8"), (262, b, "8 · 8 · 9")]:
        c.text(16, y+24, tag, 18, INK, 500, "start")
        for j in range(start, len(bits)+1):
            col = NAVY if j <= same else COPPER
            c.rect(x(j)-7.5, y, 15, 34, TINT["A"] if j <= same else TINT["C"])
            c.text(x(j), y+23, bits[j-1], 18, col, 600, mono=True)
    c.path(f"M{x(same+1)-8} 210 h16 v91 h-16 Z", COPPER, 1.8)
    c.text(444, 326, "First difference at bit 211", 19, COPPER, 600, "end")
    c.save("fig-shared-address")


if __name__ == "__main__":
    assert forks(YESTERDAY, "")[1][1] == Fraction(3, 4)
    assert all(p == Fraction(1, 2) for prefix in ("", "1", "11") for _,p in forks(PREFIX, prefix))
    OUT.mkdir(parents=True, exist_ok=True)
    splits()
    equally_likely()
    shared_address()

"""Generate the receiver's two scales and the final comparisons from verified packets."""

from pathlib import Path
import json

from build_compression_figures import Diagram, DARK, TINT, INK, SLATE, PAPER, PALE, GRID

DATA = Path(__file__).resolve().parents[1] / "assets/data/compression"
NAVY, STEEL, COPPER = (DARK[key] for key in "ABC")


def replay_scale(replay):
    first, second = (replay["packets"][k] for k in ("original", "changed"))
    assert first["candidates"] == second["candidates"]
    assert first["prefix"] == second["prefix"] and first["step"] == second["step"] == 76
    eight, nine = (first["candidates"][k] for k in "89")
    assert eight["right"] == nine["left"]
    assert all(p["verified"] and b["left"] <= p["tick"] < b["right"]
               for p, b in [(first, eight), (second, nine)])
    total = replay["counts"]
    chart = Diagram(460, 352, "Decoding token 76",
                    f"The 31-byte stream selects tick {first['tick']:,} inside 8. "
                    f"The 33-byte stream selects tick {second['tick']:,} inside 9. "
                    "The intervals are identical in the two runs.", scale=2)
    left, right = 23, 437
    x = lambda t: left + (right-left)*t/total
    edge = x(nine["left"])
    p = x(first["tick"])
    chart.text(left, 30, "Token 76", 22, INK, 700, "start")
    chart.text(right, 30, f"{total:,} slots", 19, SLATE, 500, "end")
    chart.rect(left, 89, right-left, 42, GRID)
    chart.rect(x(eight["left"]), 89, edge-x(eight["left"]), 42, NAVY)
    chart.rect(edge, 89, x(nine["right"])-edge, 42, COPPER)
    chart.text(233, 117, "8", 23, PAPER, 700)
    chart.path(f"M{p} 103 V72", INK)
    chart.dot(p, 109, 6, PAPER)
    chart.text(p, 65, f"31 B  ·  {first['tick']:,}", 19, NAVY, 700)
    chart.text(left, 154, "0", 17, SLATE, 500, "start")
    chart.path(f"M{edge} 85 v-14 h-45", COPPER)
    chart.text(edge-52, 77, "9", 20, COPPER, 700, "end")
    chart.path(f"M{edge} 133 L{left} 216 M{x(nine['right'])} 133 L{right} 216", SLATE, 1.3, dash=True)
    chart.text(left, 183, "Zoom in on 9", 19, COPPER, 650, "start")
    chart.rect(left, 218, right-left, 42, TINT["C"])
    width = nine["right"]-nine["left"]
    q = left + (right-left)*(second["tick"]-nine["left"])/width
    chart.text(right-12, 246, f"{width:,} slots", 19, COPPER, 700, "end")
    chart.path(f"M{q} 241 V312", COPPER, 2.4)
    chart.dot(q, 239, 6, COPPER)
    for side, tick, align in [(left,nine["left"],"start"),(right,nine["right"],"end")]:
        chart.path(f"M{side} 213 V265", COPPER, 2.5)
        chart.text(side, 289, f"{tick:,}", 18, INK, 500, align, mono=True)
    chart.text(q, 335, f"33 B  ·  {second['tick']:,}", 21, COPPER, 700)
    chart.save("fig-replay")


def comparison(data):
    old, new = [data[k] for k in ("original", "changed")]
    raw = old["bytes"]*8
    assert old["bytes"] == new["bytes"]
    def flags(item):
        lines = item["text"].splitlines(keepends=True)
        return sum(1+(8*len(line.encode()) if not i or lines[i-1] != line else 0)
                   for i, line in enumerate(lines))
    def packet(item):
        assert item["codec"]["verified"]
        return item["codec"]["packet_bytes"]*8
    rows = [("Original UTF-8", [raw,raw]), ("Repeat flag", [flags(old),flags(new)]),
            ("Model + coder", [packet(old),packet(new)])]
    chart = Diagram(460, 330, "Bits for three Korean announcements",
                    "A single change adds 912 bits to the repeat-flag stream. "
                    "It adds 16 bits to the packet made using a shared language model.", scale=2)
    for x, label, color in [(19, "8 · 8 · 8", NAVY), (165, "8 · 8 · 9", COPPER)]:
        chart.rect(x,14,19,19,color,4)
        chart.text(x+29,31,label,20,INK,550,"start")
    chart.text(439,31,"bits",19,SLATE,550,"end")
    for i,(label,pair) in enumerate(rows):
        y=46+92*i
        chart.path(f"M19 {y} H441",GRID,1.2)
        chart.text(19,y+26,label,20,INK,650,"start")
        chart.text(441,y+26,f"+{pair[1]-pair[0]:,}",19,SLATE,600,"end")
        for j,(size,color) in enumerate(zip(pair,[NAVY,COPPER])):
            py=y+36+23*j
            chart.rect(19,py,328,16,PALE,2)
            chart.rect(19,py,328*size/raw,16,color,2)
            chart.text(441,py+15,f"{size:,}",19,color,650,"end",mono=True)
    chart.save("fig-account")


if __name__ == "__main__":
    replay_scale(json.loads((DATA/"replay.json").read_text(encoding="utf-8")))
    comparison(json.loads((DATA/"change.json").read_text(encoding="utf-8")))

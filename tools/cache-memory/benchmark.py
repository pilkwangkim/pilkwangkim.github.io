"""Render Fig. 16 from recorded measurements. No benchmark runs during a build.

Original run: Apple M4 Pro, macOS 27.2.1, Apple clang 21.0.0 with the flags
in assets/notebooks/cache-memory.cpp. Single unpinned thread.
"""

import csv
from pathlib import Path
from statistics import median

assets = Path(__file__).resolve().parents[2] / 'assets'
with (assets / 'notebooks/cache-memory-timings.csv').open() as stream:
    samples = list(csv.DictReader(stream))


def summarize(n, stride):
    expected = sum((73 * i + 19 * j + 1) % 251 for i in range(n) for j in range(n))
    seen = set()
    scans = {'row': [], 'column': []}
    for record in samples:
        if int(record['n']) != n or int(record['stride_elements']) != stride:
            continue
        pair, order = int(record['pair']), int(record['order'])
        assert (pair, order) not in seen
        seen.add((pair, order))
        assert int(record['checksum']) == expected
        scan = ('row', 'column')[(pair + order) % 2]
        assert record['scan'] == scan
        scans[scan].append(int(record['elapsed_ns']) / 1e6)
    assert seen == {(i, j) for i in range(10) for j in range(2)}
    return [(min(t), median(t), max(t)) for t in scans.values()]


assert len(samples) == 80
groups = [(256, 256), (1024, 1024), (2048, 2048), (2048, 2064)]
ranges = [summarize(*g) for g in groups]
blue, orange, ink, grey = '#15588d', '#a54814', '#142f49', '#4a6175'
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="560" height="407" viewBox="0 0 560 407" font-family="Arial, Helvetica, sans-serif">',
    '<title>Elapsed time per 2048 by 2048 scan on Apple M4 Pro</title>',
    '<rect width="560" height="407" fill="#fff"/>',
]


def text(x, y, label, color=ink, size=21, anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="600" text-anchor="{anchor}">{label}</text>')


def line(a, b, c, d, color='#cedbe5', width=1.5):
    svg.append(f'<line x1="{a}" y1="{b}" x2="{c}" y2="{d}" stroke="{color}" stroke-width="{width}"/>')


def interval(y, a, b, c, color):
    line(a, y, c, y, color, 3)
    for x in [a, c]:
        line(x, y-8, x, y+8, color, 2)
    svg.append(f'<circle cx="{b}" cy="{y}" r="6" fill="{color}"/>')


def at(ms):
    assert 0 <= ms <= 8
    return round(111 + 42 * ms, 3)


text(10, 27, '2048 × 2048', ink, 23)
text(541, 27, 'Time per scan (ms)', grey, 20, 'end')
line(10, 42, 550, 42)
for i, stats in enumerate(ranges[-2:]):
    y = 71 + i * 144
    text(10, y, f'Row stride: {groups[i+2][1] * 4:,} B')
    text(540, y, '64 B padding' if i else 'No padding', grey, 20, 'end')
    for k in range(0, 9, 2):
        line(at(k), y+14, at(k), y+100)
    for j, color in enumerate([blue, orange]):
        yy = y + 36 + j * 42
        text(12, yy+7, 'Column' if j else 'Row', color)
        interval(yy, *map(at, stats[j]), color)
        text(540, yy+7, f'{stats[j][1]:.3f}', color, 22, 'end')
for k in range(0, 9, 2):
    text(at(k), 338, k, grey, 20, 'middle')
line(10, 354, 550, 354)
interval(380, 15, 45, 75, grey)
text(98, 387, 'Range and median of 10 scans', grey)

folder = assets / 'img/posts/cache-memory'
folder.mkdir(parents=True, exist_ok=True)
(folder / '16.svg').write_text('\n'.join(svg + ['</svg>', '']), encoding='utf8')

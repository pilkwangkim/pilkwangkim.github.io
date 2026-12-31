#!/usr/bin/env python3
"""Deterministic, article-readable A* figures and their exact input/results.

Run with a Python environment providing NumPy and Matplotlib. Grid movement is
four-way, entering a cell costs its terrain value, and the start costs zero.
Neighbor order is east, south, west, north; heaps break ties by h then insertion.
An expansion examines neighbors; popping the goal is not an expansion.
"""
from __future__ import annotations

from collections import deque
import heapq
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as PlotPath
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/img/posts/2026-10-24-astar-from-scratch"
BLUE, GREEN, GOLD, RED = "#235789", "#18794e", "#be7a10", "#c23a38"
INK, MUTED = "#1c3045", "#576879"
MAP = [
    "#############",
    "#...........#",
    "#..###.###..#",
    "#..#.....#..#",
    "#S.5555555.G#",
    "#..#..5..#..#",
    "#..###.###..#",
    "#...........#",
    "#############",
]
DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))
START, GOAL = (1, 4), (11, 4)


def cost_at(p):
    c = MAP[p[1]][p[0]]
    return int(c) if c.isdigit() else 1


def neighbors(p):
    for dx, dy in DIRS:
        q = (p[0] + dx, p[1] + dy)
        if 0 <= q[1] < len(MAP) and 0 <= q[0] < len(MAP[0]) and MAP[q[1]][q[0]] != "#":
            yield q


def heuristic(p):
    return abs(p[0] - GOAL[0]) + abs(p[1] - GOAL[1])


def search(method="astar", weight=1):
    """Reference implementation independent of the article's JS engine."""
    seq = itertools.count()
    dist, parent, expanded, order = {START: 0}, {}, [], []
    pending = deque([START]) if method in ("bfs", "dfs") else [(weight * heuristic(START), heuristic(START), next(seq), START, 0)]
    while pending:
        if method in ("bfs", "dfs"):
            p = pending.popleft() if method == "bfs" else pending.pop()
            g = dist[p]
        else:
            _, _, _, p, g = heapq.heappop(pending)
            if g != dist.get(p):
                continue
        order.append(p)
        if p == GOAL:
            path = [p]
            while p in parent:
                p = parent[p]
                path.append(p)
            return {"method": method, "weight": weight, "cost": g,
                    "steps": len(path) - 1, "expanded": len(expanded),
                    "path": list(reversed(path)), "expanded_nodes": expanded,
                    "pop_order": order}
        expanded.append(p)
        adjacent = list(neighbors(p))
        # Reverse pushes so DFS visits the first stated neighbor first.
        if method == "dfs":
            adjacent.reverse()
        for q in adjacent:
            candidate = g + cost_at(q)
            if method in ("bfs", "dfs"):
                if q in dist:
                    continue
                dist[q], parent[q] = candidate, p
                pending.append(q)
            elif candidate < dist.get(q, float("inf")):
                dist[q], parent[q] = candidate, p
                priority = (candidate if method == "dijkstra" else
                            heuristic(q) if method == "greedy" else
                            candidate + weight * heuristic(q))
                heapq.heappush(pending, (priority, heuristic(q), next(seq), q, candidate))
    raise RuntimeError("Map must have a path")


def style(mobile):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 15 if mobile else 18,
        "axes.titlesize": 16 if mobile else 20,
        "axes.labelsize": 16 if mobile else 19,
        "xtick.labelsize": 14 if mobile else 16,
        "ytick.labelsize": 14 if mobile else 16,
        "legend.fontsize": 14 if mobile else 16,
        "mathtext.fontset": "stix", "svg.fonttype": "path",
        "svg.hashsalt": "astar-from-scratch-v1", "savefig.facecolor": "white",
        "text.color": INK, "axes.labelcolor": INK,
        "axes.titlepad": 15, "axes.labelpad": 10,
        "figure.constrained_layout.h_pad": .14,
        "figure.constrained_layout.w_pad": .10,
    })


def panels(mobile, n=2, height=4.5):
    cols = 1 if mobile else 2
    rows = (n + cols - 1) // cols
    f, axes = plt.subplots(rows, cols, figsize=(5 if mobile else 10.8, rows*height),
                           layout="constrained", squeeze=False)
    return f, list(axes.flat)


def bare(ax, xlim=(-.5, 4.5), ylim=(-.5, 2.0)):
    ax.set(xlim=xlim, ylim=ylim)
    ax.axis("off")


def node(ax, xy, name, face="white", color=BLUE, radius=.22):
    ax.add_patch(Circle(xy, radius, facecolor=face, edgecolor=color, lw=2.1, zorder=4))
    ax.text(*xy, name, ha="center", va="center", color=color, weight="bold", zorder=5)


def edge(ax, start, end, label="", color=MUTED, width=1.7, style="-", rad=0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=17,
                                shrinkA=18, shrinkB=18, linewidth=width, color=color,
                                linestyle=style, connectionstyle=f"arc3,rad={rad}", zorder=1))
    if label:
        x, y = (start[0]+end[0])/2, (start[1]+end[1])/2
        ax.text(x, y+.13, label, ha="center", va="center", color=color,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.8}, zorder=3)


SMALL_POS = {"S": (0, .6), "A": (1.35, 1.45), "B": (1.15, -.05),
             "C": (2.6, -.05), "G": (3.9, .6)}
SMALL_EDGES = [("S", "A", 2), ("A", "G", 9), ("S", "B", 3),
               ("B", "C", 1), ("C", "G", 1)]


def small_graph(ax, highlight=()):
    bare(ax, (-.45, 4.35), (-.5, 2.0))
    ax.set_aspect("equal", adjustable="box")
    for a, b, c in SMALL_EDGES:
        active = (a, b) in highlight
        edge(ax, SMALL_POS[a], SMALL_POS[b], str(c), GREEN if active else MUTED,
             3.4 if active else 1.5)
    for name, xy in SMALL_POS.items():
        node(ax, xy, name, face="#e6f3ed" if name in ("S", "G") else "white")


def frames(mobile, height, mobile_height, n=2):
    """Use physical points for text, arrow clearances and panel geometry."""
    cols, rows = (1, n) if mobile else (2, n // 2)
    width = 5 if mobile else 10.8
    f = plt.figure(figsize=(width, mobile_height if mobile else height))
    w, h = width*72/cols, f.get_figheight()*72/rows
    axes = []
    for j in range(n):
        ax = f.add_axes([(j % cols)/cols, 1-(1+j//cols)/rows, 1/cols, 1/rows])
        bare(ax, (0, w), (h, 0))
        axes.append(ax)
    return f, axes, w, h


def label(ax, x, y, s, size=16, color=INK, bold=False, align="center", **kwargs):
    return ax.text(x, y, s, va="center", ha=align, color=color, fontsize=size,
                   weight="bold" if bold else "normal", zorder=6, **kwargs)


def vertex(ax, point, name, fill="white", color=BLUE, radius=16):
    ax.add_patch(Circle(point, radius, fc=fill, ec=color, lw=1.9, zorder=4))
    label(ax, *point, name, 17, color, True)


def link(ax, p, q, cost=None, color=MUTED, width=1.8, gap=18, offset=(0, 0)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=15,
                                 shrinkA=gap, shrinkB=gap, lw=width, color=color, zorder=3))
    if cost is not None:
        label(ax, (p[0]+q[0])/2+offset[0], (p[1]+q[1])/2+offset[1],
              str(cost), 17, color, True, bbox=dict(facecolor="white", ec="none", pad=1.3))


def five_positions(w, h):
    return {"S": (32, h/2), "A": (w*.4, 62), "B": (w*.3, h-64),
            "C": (w*.66, h-64), "G": (w-32, h/2)}


def fig01(mobile):
    f, axes, w, h = frames(mobile, 4, 7)
    pos = five_positions(w, h)
    ax = axes[0]
    label(ax, w/2, 21, "One-way roads", 20, INK, True)
    # A road can bend without creating an intersection. Arrows indicate
    # direction, and the labels give travel times rather than lengths.
    mid = h/2
    bends = {("S", "A"): [(32, 62)],
             ("A", "G"): [(w-32, 62)],
             ("S", "B"): [(32, h-64)],
             ("B", "C"): [],
             ("C", "G"): [(w-32, h-64)]}
    for a, b, c in SMALL_EDGES:
        points = [pos[a], *bends[(a, b)], pos[b]]
        ax.plot(*zip(*points), color="#dae3eb", lw=19, solid_joinstyle="round")
        # The arrows sit on the horizontal section of each road.
        x1, x2 = pos[a][0], pos[b][0]
        y = 62 if "A" in (a, b) else h-64
        t = (x1+x2)/2
        link(ax, (t-13, y), (t+13, y), color=BLUE, width=2.4, gap=0)
        label(ax, t, y+(26 if y<mid else -26), str(c), 17, BLUE, True)
    for n, p in pos.items():
        vertex(ax, p, n, "#e6f3ed" if n in "SG" else "white")
    label(ax, w/2, h-19, "Travel time in minutes", 16, MUTED)
    ax = axes[1]
    label(ax, w/2, 21, "Same stops, same costs", 20, INK, True)
    for a, b, cost in SMALL_EDGES:
        link(ax, pos[a], pos[b], cost, GREEN if "A" not in (a, b) else MUTED,
             3 if "A" not in (a, b) else 1.8)
    for n, p in pos.items():
        vertex(ax, p, n, "#e6f3ed" if n in "SG" else "white")
    label(ax, w/2, h-19, "S → B → C → G: 3 + 1 + 1 = 5 min", 16, GREEN, True)
    return f


def fig02(mobile):
    f, axes, w, h = frames(mobile, 4.7, 8)
    pos = {"S": (.50*w, .21*h), "A": (.20*w, .39*h), "B": (.74*w, .39*h),
           "C": (.08*w, .58*h), "D": (.33*w, .58*h),
           "E": (.58*w, .58*h), "G": (.84*w, .58*h)}
    children = {"S": "AB", "A": "CD", "B": "EG"}
    for ax, method in zip(axes, ("DFS", "BFS")):
        stack = method == "DFS"
        label(ax, w/2, 21, "DFS: stack" if stack else "BFS: queue", 20, INK, True)
        frontier, order = ["S"], []
        while frontier:
            u = frontier.pop(-1 if stack else 0)
            order.append(u)
            kids = children.get(u, "")
            frontier.extend(reversed(kids) if stack else kids)
            if u == "A":
                snapshot = frontier[:]
        for a, kids in children.items():
            for b in kids:
                link(ax, pos[a], pos[b], gap=17)
        for name, (x, y) in pos.items():
            vertex(ax, (x, y), name, "#e6f3ed" if name == order[2] else "white",
                   GREEN if name == order[2] else BLUE, 15)
            dx = -29 if name == "A" else 29
            badge = label(ax, x+dx, y, str(order.index(name)+1), 16, RED, True)
            badge.set_gid(f"pop-order-badge-{method}-{name}")
        label(ax, w/2, h*.726, "After expanding S and A", 16, MUTED)
        for i, n in enumerate(snapshot):
            x, y = w/2 + (i-1)*48, h*.867
            active = n == order[2]
            ax.add_patch(Rectangle((x-22, y-19), 44, 38, lw=1.4, ec=GREEN if active else "#cbd6de",
                                   fc=GREEN if active else "#f6f8fb"))
            label(ax, x, y, n, 18, "white" if active else INK, True)
        label(ax, w/2+(113 if stack else -113), h*.867,
              "← next" if stack else "next →", 16, GREEN, True)
    return f


def fig03(mobile):
    f, axes = panels(mobile, height=3.5 if mobile else 4.1)
    small_graph(axes[0], (("S", "A"), ("A", "G")))
    small_graph(axes[1], (("S", "B"), ("B", "C"), ("C", "G")))
    axes[0].set_title("(a) BFS: 2 edges, cost 11")
    axes[1].set_title("(b) Cheapest: 3 edges, cost 5")
    for a, text in zip(axes, (r"$2+9=11$", r"$3+1+1=5$")):
        a.text(1.95, -.68, text, color=GREEN, ha="center", fontsize=24 if not mobile else 21)
        a.set_ylim(-1.05, 2.0)
    return f


def fig04(mobile):
    f, axes, w, h = frames(mobile, 7.4, 12, 4)
    ax = axes[0]
    label(ax, w/2, 21, "After expanding S and A", 20, INK, True)
    pos = five_positions(w, h)
    for a, b, c in SMALL_EDGES:
        seen = a in "SA"
        link(ax, pos[a], pos[b], c, BLUE if seen else "#8493a1", 2.5 if seen else 1.7)
    for n, p in pos.items():
        vertex(ax, p, n, "#e6f3ed" if n in "BG" else "#e3eaf0" if n in "SA" else "white",
               GREEN if n in "BG" else BLUE if n in "SA" else MUTED)
    label(ax, w/2, h-22, "(g, h):   B (3, 2)     G (11, 0)", 16, GREEN, True)
    # The horizontal length always encodes priority on the same 0–11 scale.
    # Separate segments show which costs the algorithm considers.
    costs = {(a, b): c for a, b, c in SMALL_EDGES}
    g = (costs["S", "B"], costs["S", "A"] + costs["A", "G"])
    h_est = (costs["B", "C"] + costs["C", "G"], 0)
    assert g == (3, 11) and h_est == (2, 0)
    for ax, (name, past, future) in zip(axes[1:], [
            ("Dijkstra: g", True, False),
            ("Greedy: h", False, True),
            ("A*: g + h", True, True)]):
        label(ax, w/2, 21, name, 20, INK, True)
        x0, unit = 63, (w-121)/11
        active = []
        for i, n in enumerate("BG"):
            y = h*(.34+i*.26)
            g_used = g[i] if past else 0
            h_used = h_est[i] if future else 0
            score = g_used+h_used
            active.append(score)
            vertex(ax, (32, y), n, "#e6f3ed", GREEN)
            ax.add_patch(Rectangle((x0, y-11), unit*11, 22, fc="#f0f4f6", ec="none"))
            if g_used:
                ax.add_patch(Rectangle((x0, y-11), unit*g_used, 22, fc=BLUE, ec="none"))
            if h_used:
                ax.add_patch(Rectangle((x0+unit*g_used, y-11), unit*h_used, 22,
                                       fc="#eead53", ec="none"))
            if not score:
                ax.plot([x0, x0], [y-11, y+11], color=GOLD, lw=2.4)
            label(ax, x0+unit*11+27, y, str(score), 18, INK, True)
        winner = "BG"[active.index(min(active))]
        label(ax, w/2, h-.15*h, f"Next: {winner}   ({min(active)} < {max(active)})", 17, GREEN, True)
    return f


def fig05(mobile):
    # Explicit rows keep each grid, its formula and its explanatory caption
    # together. In an equal-aspect axes, off-axes text otherwise escapes the
    # allotted panel and crowds the next mobile panel's title.
    cols = 1 if mobile else 2
    f = plt.figure(figsize=(5 if mobile else 10.8, 10.8 if mobile else 5.4),
                   layout="constrained")
    gs = f.add_gridspec(6 if mobile else 3, cols,
                       height_ratios=[4, .6, .5] * (2 if mobile else 1),
                       hspace=.09 if mobile else .02)
    axes = [f.add_subplot(gs[j*3 if mobile else 0, 0 if mobile else j])
            for j in range(2)]
    for j, (ax, diagonal) in enumerate(zip(axes, (False, True))):
        ax.set(xlim=(-.5, 4.5), ylim=(-.5, 3.5), aspect="equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xticks(np.arange(-.5, 5), minor=True)
        ax.set_yticks(np.arange(-.5, 4), minor=True)
        ax.grid(which="minor", color="#b8c6d0", lw=1)
        ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
        path = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 3)] if diagonal else [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 1), (4, 2), (4, 3)]
        ax.plot(*zip(*path), color=GREEN, lw=3, marker="o", ms=5)
        for p, label in (((0, 0), "n"), ((4, 3), "G")):
            ax.text(*p, label, color="white", ha="center", va="center", weight="bold",
                    bbox={"boxstyle": "circle,pad=.2", "fc": BLUE, "ec": "none"})
        ax.set_title("8-way: diagonal cost " + r"$\sqrt{2}$" if diagonal else "4-way: each step costs 1")
        row, col = (3*j, 0) if mobile else (0, j)
        formula = f.add_subplot(gs[row+1, col]); bare(formula, (0, 1), (0, 1))
        formula.text(.5, .5, r"$h_{\rm oct}=3\sqrt{2}+1$" if diagonal else r"$h_{\rm Man}=4+3=7$",
                     ha="center", va="center", fontsize=24 if not mobile else 20)
        caption = f.add_subplot(gs[row+2, col]); bare(caption, (0, 1), (0, 1))
        caption.text(.5, .5, "Remove obstacles; keep move costs.",
                     ha="center", va="center", fontsize=16 if not mobile else 14, color=MUTED)
    return f


def fig06(mobile):
    f, axes, w, h = frames(mobile, 5.9, 9.6)
    est = {"S": 5, "A": 0, "B": 4, "G": 0}
    pos = {"S": (39, h*.394), "A": (w*.5, h*.235),
           "B": (w*.5, h*.565), "G": (w-39, h*.394)}
    edges = [("S", "A", 3), ("S", "B", 1), ("B", "A", 1), ("A", "G", 3), ("B", "G", 100)]
    for j, ax in enumerate(axes):
        label(ax, w/2, 22, "After expanding A" if not j else "After expanding A again", 19, INK, True)
        route = "SBAG" if j else "SAG"
        for a, b, c in edges:
            active = a+b in route
            link(ax, pos[a], pos[b], c, GREEN if active else MUTED, 3 if active else 1.6,
                 offset=(17, 0) if a+b == "BA" else (0, 0))
        for n, (x, y) in pos.items():
            vertex(ax, (x, y), n, "#e6f3ed" if n in route else "white",
                   GREEN if n in route else MUTED)
            label(ax, x, y+(-31 if n=="A" else 33), f"h={est[n]}", 16, MUTED)
        target = "B" if j else "S"
        label(ax, w/2, h*.747, f"parent(A) = {target}      g(A) = {2 if j else 3}", 17, INK, True)
        label(ax, w/2, h*.837, f"{' → '.join(route)}: cost {5 if j else 6}", 17, GREEN, True)
        # Both incoming edges violate consistency, independently of which
        # one supplies the current path to A.
        a = target
        c = next(c for u,v,c in edges if u==a and v=="A")
        assert est[a] > c+est["A"]
        label(ax, w/2, h*.936, f"{a} → A:   {est[a]} > {c} + 0", 17, RED, True)
    return f


MUD = "#ffcf73"
EXPANDED = "#a2caeb"
WALL = "#263f53"


def draw_grid(ax, result, x0, y0, pitch, annotate=False):
    """Keep terrain, expansion footprint and returned route independent."""
    expanded = set(result["expanded_nodes"])
    def center(p):
        return (x0 + (p[0]+.5)*pitch, y0+(p[1]+.5)*pitch)
    # A continuous wall background survives thin browser antialiasing seams.
    ax.add_patch(Rectangle((x0, y0), len(MAP[0])*pitch, len(MAP)*pitch, lw=0, fc=WALL))
    for y, row in enumerate(MAP):
        for x, terrain in enumerate(row):
            if terrain == "#":
                continue
            left, top = x0+x*pitch, y0+y*pitch
            seen = (x, y) in expanded
            fill = MUD if terrain == "5" else EXPANDED if seen else "#f6f8fa"
            ax.add_patch(Rectangle((left, top), pitch, pitch, fc=fill, ec="#cfdae5", lw=.6))
            if terrain == "5":
                if seen:
                    # Preserve the label even when the path crosses this cell.
                    ax.add_patch(Rectangle((left+.025*pitch, top+.73*pitch),
                                           pitch*.95, pitch*.24, lw=0, fc=BLUE))
                if annotate:
                    number = label(ax, left+pitch*.5, top+pitch*.24, "5", pitch*.425,
                                   "#713d00", True)
                    number.set_gid(f"terrain-cost-label-{result['method']}-{x}-{y}")
    points = [center(p) for p in result["path"]]
    for lw, color in ((.22, "white"), (.145, GREEN)):
        ax.plot(*zip(*points), color=color, lw=lw*pitch, zorder=5)
    for p, name in ((START, "S"), (GOAL, "G")):
        xy = center(p)
        ax.add_patch(Circle(xy, pitch*.47, fc=INK, ec="white", lw=.75, zorder=6))
        label(ax, *xy, name, pitch*.61, "white", True)


def fig07(mobile):
    f, axes, w, h = frames(mobile, 9.4, 18.8, 4)
    for ax, method in zip(axes, ("bfs", "dijkstra", "greedy", "astar")):
        r = search(method)
        method_name = {"bfs": "BFS", "dijkstra": "Dijkstra", "greedy": "Greedy", "astar": "A*"}[method]
        label(ax, w/2, 20, f"{method_name}: cost {r['cost']}", 20, INK, True)
        pitch = min((h-86)/len(MAP), (w-22)/len(MAP[0]))
        draw_grid(ax, r, (w-pitch*len(MAP[0]))/2, (h-pitch*len(MAP))/2-2, pitch, True)
        label(ax, w/2, h-24, f"{r['steps']} moves    /    {r['expanded']} expansions", 17, BLUE, True)
    return f


def fig08(mobile):
    f, axes, w, h = frames(mobile, 4.8, 9.6)
    weights = [1, 1.25, 1.5, 2, 3, 5]
    results = [search("astar", weight) for weight in weights]
    scale = (w-127)/40
    for ax, metric, title, color in zip(axes, ("cost", "expanded"),
                                        ("(a) Route cost", "(b) Expansions"), (GREEN, BLUE)):
        label(ax, w/2, 18, title, 19, INK, True)
        # Each row is a separate run, not a uniformly spaced weight value.
        for i, result in enumerate(results):
            y, left = 50+i*25, 78
            value = result[metric]
            label(ax, left-12, y, f"w={result['weight']:g}", 15, MUTED, align="right")
            ax.add_patch(Rectangle((left, y-8), scale*40, 16, fc="#f3f6f9", ec="none"))
            ax.add_patch(Rectangle((left, y-8), scale*value, 16, fc=color, ec="none"))
            label(ax, left+scale*value+7, y, str(value), 16, color, True, "left")
        if metric == "cost":
            at = left+scale*results[0]["cost"]
            ax.plot([at, at], [36, 189], color=INK, lw=1.6, ls=(0, (3, 2)))
    for ax, r in zip(axes, results[3:5]):
        ax.plot([16, w-16], [196, 196], color="#cbd6df", lw=1)
        pitch = (h-215)/len(MAP)
        draw_grid(ax, r, w-17-pitch*len(MAP[0]), 205, pitch)
        x = (w-17-pitch*len(MAP[0]))/2
        label(ax, x, 231, f"w = {r['weight']}", 19, INK, True)
        label(ax, x, 266, f"Cost {r['cost']}", 16, GREEN, True)
        label(ax, x, 296, f"{r['expanded']} expansions", 15, BLUE, True)
    return f


def cover():
    f = plt.figure(figsize=(14, 8))
    ax = f.add_axes([0, 0, 1, 1])
    w, h = 14*72, 8*72
    bare(ax, (0, w), (h, 0))
    label(ax, w/2, 56, "A* vs Dijkstra", 64, INK, True)
    pitch = 35
    a, d = search("astar"), search("dijkstra")
    assert a["path"] == d["path"] and a["cost"] == d["cost"]
    for cx, r, title in [(w*.25, a, "A*"), (w*.75, d, "Dijkstra")]:
        label(ax, cx, 143, f"{title}: {r['expanded']} expanded", 35, BLUE, True)
        draw_grid(ax, r, cx-len(MAP[0])*pitch/2, 183, pitch)
    label(ax, w/2, 540, f"Same route, same cost: {a['cost']}", 39, GREEN, True)
    return f


def verify_layout(f, stem):
    """Reject clipped labels, text collisions and labels on route lines.

    The check uses renderer extents after constrained layout, not estimated
    character widths. Cost labels intentionally cover their own edge with a
    white background. Traversal-order badges avoid graph arrows, and terrain
    labels avoid the green route lines.
    Browser checks are still needed for the article's final rendered size.
    """
    f.canvas.draw()
    renderer = f.canvas.get_renderer()
    texts = list(f.texts)
    for ax in f.axes:
        texts.extend(ax.texts)
        texts.extend([ax.title, ax.xaxis.label, ax.yaxis.label])
        if ax.axison:
            for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
                lower, upper = sorted(limits)
                for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                    # Locators also create ticks outside the view interval;
                    # Matplotlib does not draw those labels.
                    if lower <= tick.get_loc() <= upper:
                        texts.extend([tick.label1, tick.label2])
    entries = [(t, t.get_window_extent(renderer)) for t in texts
               if t.get_visible() and t.get_text().strip()]
    failures = []
    canvas = f.bbox
    for t, box in entries:
        if (box.x0 < canvas.x0-.5 or box.x1 > canvas.x1+.5 or
                box.y0 < canvas.y0-.5 or box.y1 > canvas.y1+.5):
            failures.append(f"clipped text {t.get_text()!r}")
    for j, (a, box_a) in enumerate(entries):
        for b, box_b in entries[j+1:]:
            overlap_x = min(box_a.x1, box_b.x1)-max(box_a.x0, box_b.x0)
            overlap_y = min(box_a.y1, box_b.y1)-max(box_a.y0, box_b.y0)
            if overlap_x > 1 and overlap_y > 1:
                failures.append(f"text collision {a.get_text()!r} / {b.get_text()!r}")
    for ax in f.axes:
        arrows = [p for p in ax.patches if isinstance(p, FancyArrowPatch)]
        for t in ax.texts:
            if (t.get_gid() or "").startswith("pop-order-badge-"):
                box = t.get_window_extent(renderer).expanded(1.15, 1.15)
                # to_polygons removes the unused (0, 0) CLOSEPOLY vertex;
                # testing that dummy vertex creates spurious intersections.
                if any(PlotPath(poly).intersects_bbox(box, filled=False)
                       for p in arrows
                       for poly in p.get_path().transformed(p.get_transform()).to_polygons(closed_only=False)):
                    failures.append(f"pop badge {t.get_text()!r} intersects an arrow")
            if (t.get_gid() or "").startswith("terrain-cost-label-"):
                box = t.get_window_extent(renderer).expanded(1.05, 1.05)
                if any(line.get_path().transformed(line.get_transform()).intersects_bbox(box, filled=False)
                       for line in ax.lines):
                    failures.append(f"terrain cost {t.get_text()!r} intersects a route")
    if failures:
        raise AssertionError(stem + ": " + "; ".join(failures))
    return {"stem": stem, "checked_texts": len(entries),
            "canvas_bounds": "PASS", "text_collisions": "PASS",
            "pop_badges_avoid_arrows": "PASS", "terrain_labels_avoid_routes": "PASS"}


def save(f, stem):
    verify_layout(f, stem)
    svg_path = OUT / f"{stem}.svg"
    f.savefig(svg_path, metadata={"Date": None})
    # Matplotlib emits whitespace-only SVG lines; normalize generated text
    # without changing path coordinates, font outlines, or scientific values.
    svg_path.write_text("\n".join(line.rstrip() for line in svg_path.read_text().splitlines()) + "\n")
    f.savefig(OUT / f"{stem}.png", dpi=140, metadata={"Software": "Matplotlib"})
    plt.close(f)
    with Image.open(OUT / f"{stem}.png") as im:
        return {"stem": stem, "width": im.width, "height": im.height}


def verify(results):
    """Check path identity/cost and A* against independent Bellman relaxation."""
    nodes = [(x, y) for y, row in enumerate(MAP) for x, c in enumerate(row) if c != "#"]
    d = {p: float("inf") for p in nodes}
    d[START] = 0
    passes = 0
    for _ in range(len(nodes)-1):
        passes += 1
        changed = False
        for p in nodes:
            for q in neighbors(p):
                if d[p] + cost_at(q) < d[q]:
                    d[q] = d[p] + cost_at(q)
                    changed = True
        if not changed:
            break
    for r in results:
        path = list(map(tuple, r["path"]))
        assert path[0] == START and path[-1] == GOAL
        assert all(b in list(neighbors(a)) for a, b in zip(path, path[1:]))
        assert sum(cost_at(p) for p in path[1:]) == r["cost"]
    assert search("astar")["cost"] == d[GOAL] == search("dijkstra")["cost"] == 16
    assert all(heuristic(p) <= cost_at(q)+heuristic(q) for p in nodes for q in neighbors(p))
    return {"legal_path_and_cost_checks": "PASS", "bellman_optimal_cost": d[GOAL],
            "bellman_passes": passes, "heuristic_consistency_every_edge": "PASS"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    makers = [fig01, fig02, fig03, fig04, fig05, fig06, fig07, fig08]
    names = ["search-problem", "dfs-bfs", "weighted-detour", "priority-functions",
             "grid-heuristics", "reopening", "search-comparison", "weighted-astar"]
    assets = []
    for mobile in (False, True):
        style(mobile)
        for j, (make, name) in enumerate(zip(makers, names), 1):
            assets.append(save(make(mobile), f"fig-{j:02}-{name}" + ("-mobile" if mobile else "")))
    assets.append(save(cover(), "cover-astar"))
    results = {m: search(m) for m in ("bfs", "dfs", "dijkstra", "greedy", "astar")}
    record = {"grid": MAP, "start": START, "goal": GOAL,
              "coordinates": "(x,y), x rightwards, y downwards, zero-based",
              "movement": "east, south, west, north; no diagonals",
              "cost": "entering target cell; .=1, S=1, G=1, 5=5; start not charged",
              "priority_ties": "(priority, h, FIFO insertion sequence)",
              "expansion_definition": "non-stale non-goal pop whose neighbors are examined",
              "results": results,
              "weighted_astar": [search("astar", w) for w in (1, 1.25, 1.5, 2, 3, 5)]}
    record["verification"] = verify(list(results.values()) + record["weighted_astar"])
    record["assets"] = assets
    (OUT / "figure-data.json").write_text(json.dumps(record, indent=2) + "\n")
    for m, r in results.items():
        print(m, {k: r[k] for k in ("cost", "steps", "expanded")})
    print("weighted", [(r["weight"], r["cost"], r["expanded"]) for r in record["weighted_astar"]])


if __name__ == "__main__":
    main()

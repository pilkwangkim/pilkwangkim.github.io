# %% [markdown]
# # From A* to Chip Routing
# ### Can you give up four steps to save a connection?
#
# A and B each need a route. If A takes the shortest one, B is stranded.
# To find out why, draw the edges that exist before choosing a search algorithm.
#
# **Run all** with Python 3.10+ and Matplotlib in a Jupyter notebook. No network,
# files, or EDA tools are needed. The final challenge has a place for your own
# solver, a test suite and a separate reference implementation.
#
# ## 1. The map is a contract
#
# Treat each line segment as an undirected resource of capacity one. Sharing a
# vertex is allowed. This is a coarse routing graph, not a drawing of final metal:
# the same vertex can represent a whole region. Only listed edges are available.
# In particular, B1 and B2 are one grid step apart **without** a direct edge.

# %%
from collections import Counter
from heapq import heappop, heappush
from itertools import count, product, pairwise
from math import inf
import matplotlib.pyplot as plt


def edge(u, v):
    """Both directions consume the same physical resource."""
    return frozenset((u, v))


def connect(graph, u, v, cost=1):
    assert cost > 0 and u != v
    graph.setdefault(u, {})[v] = cost
    graph.setdefault(v, {})[u] = cost


def used(path):
    return {edge(u, v) for u, v in pairwise(path)}


def cost(graph, path):
    return sum(graph[u][v] for u, v in pairwise(path))


def resources(graph):
    # Emit each undirected edge once, in insertion order.
    seen = set()
    for u in graph:
        for v in graph[u]:
            if edge(u, v) not in seen:
                seen.add(edge(u, v))
                yield u, v


A, B = ("A1", "A2"), ("B1", "B2")
graph, xy = {}, {}
chains = [
    ("A1 X U V Y A2", [(x, 2) for x in range(6)]),
    ("X L P Q R S T Y", [(1, 2), (1, 3), (1, 4), (2, 4),
                         (3, 4), (4, 4), (4, 3), (4, 2)]),
    ("B1 a U", [(2, 0), (2, 1), (2, 2)]),
    ("B2 b V", [(3, 0), (3, 1), (3, 2)]),
]
for names, positions in chains:
    nodes = names.split()
    xy.update(zip(nodes, positions, strict=True))
    for u, v in pairwise(nodes):
        connect(graph, u, v)


def manhattan(u, v):
    return sum(abs(a - b) for a, b in zip(xy[u], xy[v]))


assert len(graph) == len(list(resources(graph))) == 16
assert all(manhattan(u, v) == 1 for u, v in resources(graph))

# %%
BLUE, ORANGE, RED, GRAY = "#174F92", "#AC5400", "#A01748", "#A7B4C0"


def segment(ax, p, q, color, width, style="-", **kw):
    ax.plot(*zip(p, q), style, color=color, lw=width, solid_capstyle="round", **kw)


def draw(ax, title, route_a=(), route_b=(), netlist=graph):
    for u, v in resources(netlist):
        segment(ax, xy[u], xy[v], GRAY, 1.5)
    for path, color, style in [(route_a, BLUE, "-"), (route_b, ORANGE, "--")]:
        for u, v in pairwise(path):
            segment(ax, xy[u], xy[v], color, 3, style)
    # A clash belongs to both routes, so don't hide it under the last line.
    for u, v in used(route_a) & used(route_b):
        segment(ax, xy[u], xy[v], RED, 7)
        midpoint = [(i+j)/2 for i, j in zip(xy[u], xy[v])]
        ax.plot(*midpoint, "x", color="white", ms=5, mew=1.6)
    for name, (x, y) in xy.items():
        pin = name in A + B
        color = BLUE if name in A else ORANGE if name in B else "#34475A"
        ax.plot(x, y, "s" if pin else "o", color=color, ms=7 if pin else 4)
        if pin or name in ("X", "U", "V", "Y"):
            shift = {"X": -.29, "Y": .29}.get(name, 0)
            ax.text(x + shift, y - .37 if pin else y + .22, name, ha="center",
                    color=color, fontweight="bold", fontsize=10)
    ax.set(xlim=(-.45, 5.45), ylim=(-.5, 4.18), aspect="equal", title=title)
    ax.axis("off")


fig, ax = plt.subplots(figsize=(4.1, 3.5))
draw(ax, "16 vertices, 16 unit edges")
plt.show()

# %% [markdown]
# ## 2. Search one net at a time
#
# The priority queue stores the estimated cost of a complete route, then a
# unique ticket so equal priorities don't require comparing vertex names. A
# cheaper arrival can reopen a state. Discard outdated entries **before**
# accepting the goal. The optional prices are nonnegative and stay fixed for
# the entire search.
#
# With `h=0` this is Dijkstra's algorithm. On this map, one step changes the
# Manhattan distance by at most one and costs at least one. The distance
# therefore never overestimates the remaining cost, even without a B1-B2 edge.

# %%
def astar(graph, start, goal, *, blocked=(), prices=None, h=lambda u, v: 0):
    prices = {} if prices is None else prices
    tickets = count()
    best, parent = {start: 0}, {}
    queue = [(h(start, goal), next(tickets), 0, start)]
    while queue:
        _, _, g, u = heappop(queue)
        if g != best[u]:
            continue
        if u == goal:
            path = [u]
            while u != start:
                u = parent[u]
                path.append(u)
            return path[::-1]
        for v, base in graph[u].items():
            e = edge(u, v)
            if e in blocked:
                continue
            candidate = g + base + prices.get(e, 0)
            if candidate < best.get(v, inf):
                best[v], parent[v] = candidate, u
                heappush(queue, (candidate + h(v, goal), next(tickets), candidate, v))
    return None


a0, b0 = [astar(graph, *pair, h=manhattan) for pair in (A, B)]
b_after_a = astar(graph, *B, blocked=used(a0), h=manhattan)
a_after_b = astar(graph, *A, blocked=used(b0), h=manhattan)
assert b_after_a is None
assert (cost(graph, a0), cost(graph, b0), cost(graph, a_after_b)) == (5, 5, 9)

fig, axs = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
draw(axs[0], "Independent: clash at U-V", a0, b0)
draw(axs[1], "A first: B cannot finish", a0)
draw(axs[2], "B first: A takes 9 steps", a_after_b, b0)
plt.show()
print("A after B:", " -> ".join(a_after_b))

# %% [markdown]
# The middle panel has **zero clashes** but only one connected net. A report
# that counts overflow and ignores missing connections can rank a broken
# design first. In the last panel both nets are connected.
#
# ## 3. Check every candidate on a small instance
#
# A simple path never repeats a vertex. Removing a cycle would save cost
# and could only release resources, so an optimum with positive edge weights
# needs no cycles. Enumerating all such paths is practical on this tiny map.
# It can grow exponentially or worse on larger graphs.

# %%
def simple_paths(graph, start, goal):
    stack = [[start]]
    while stack:
        path = stack.pop()
        if path[-1] == goal:
            yield path
            continue
        for v in graph[path[-1]]:
            if v not in path:
                stack.append(path + [v])


def table(g, pair_a, pair_b):
    for a, b in product(simple_paths(g, *pair_a), simple_paths(g, *pair_b)):
        la, lb = cost(g, a), cost(g, b)
        yield la, lb, la + lb, len(used(a) & used(b))


rows = sorted(table(graph, A, B))
print(" A   B    sum    clashes")
for la, lb, total, n in rows:
    print(f"{la:2}  {lb:2}   {total:4}    {n:4}")
assert rows == [(5, 5, 10, 1), (5, 13, 18, 2), (9, 5, 14, 0), (9, 13, 22, 7)]

# %% [markdown]
# ### Can a single A* route both nets?
#
# Build A first, then B. **Keep the other ways of building A in the queue**
# even after reaching A2. A search state is now `(i, v, occupied)`: the
# active net, its tip and the set of undirected edges already used. Only
# the last net reaching its destination completes a solution.
#
# Every step consumes one fresh edge, so $g$ is the size of that set.
# Two arrivals with exactly the same state must have equal cost and the
# same choices left. We can discard the second one. A repeated **vertex**
# is fine: only reusing an edge is forbidden. A cycle cannot improve the
# optimum because deleting it would free edges and save steps.
#
# For $h$, run BFS from each target on the empty map. Add the active
# tip's distance to its target and the full distances of the waiting nets.
# Ignoring occupied edges can only make those trips cheaper. One move
# reduces this estimate by at most one, even when the next net takes over:
# its full trip was already in the sum.

# %%
from collections import deque


def empty_distances(graph, target):
    distance = {target: 0}
    queue = deque([target])
    while queue:
        v = queue.popleft()
        for w in graph[v]:
            if w not in distance:
                distance[w] = distance[v] + 1
                queue.append(w)
    return distance


def joint_astar(graph, nets):
    """Tiny undirected unit-cost maps, distinct endpoints within each net."""
    assert all(weight == 1 for neighbors in graph.values() for weight in neighbors.values())
    assert nets and all(s != t for s, t in nets)
    distances = [empty_distances(graph, t) for s, t in nets]

    def estimate(i, v):
        if i == len(nets):
            return 0
        waiting = sum(distances[j].get(nets[j][0], inf) for j in range(i + 1, len(nets)))
        return distances[i].get(v, inf) + waiting

    start = (0, nets[0][0], frozenset())
    tickets, trace = count(), []
    parent = {start: None}
    queue = [(estimate(0, nets[0][0]), next(tickets), start)]
    while queue:
        f, _, state = heappop(queue)
        i, v, occupied = state
        g = len(occupied)
        trace.append((i, v, occupied, g, f - g))
        if i == len(nets):
            # Each saved move belongs to the net active BEFORE that move.
            moves = []
            while state != start:
                state, w = parent[state]
                moves.append((state[0], w))
            routes = tuple([s] for s, t in nets)
            for j, w in reversed(moves):
                routes[j].append(w)
            return routes, trace

        for w in graph[v]:
            e = edge(v, w)
            if e in occupied:
                continue
            j, tip = i, w
            if w == nets[i][1]:
                j += 1
                if j < len(nets):
                    tip = nets[j][0]  # Start the next net without adding a wire.
            child = (j, tip, occupied | {e})
            if child not in parent:
                parent[child] = (state, w)
                heappush(queue, (g + 1 + estimate(j, tip), next(tickets), child))
    return None, trace


routes, trace = joint_astar(graph, [A, B])
at_u = [(g, h, edge("U", "V") in occupied)
        for i, v, occupied, g, h in trace if i == 1 and v == "U"]
for g, h, taken in at_u:
    print(f"B at U: g={g}, h={h}, f={g+h}. U-V is", "taken" if taken else "free")
assert at_u == [(7, 3, True), (11, 3, False)]
assert routes == (a_after_b, b0)
assert sum(cost(graph, p) for p in routes) == min(total for _, _, total, n in rows if not n)
assert joint_astar(graph, [B, A])[0] == routes[::-1]
print("States popped, including start and goal:", len(trace))
print("Optimal lengths:", [cost(graph, p) for p in routes])

# %% [markdown]
# Both times B reaches U, the empty map says three steps remain. On the
# first visit A has used both exits, so the cheaper arrival goes nowhere.
# On the second visit B can finish. A table keyed only by net and tip
# would lose alternatives like this one.
#
# A map with $m$ edges has $2^m$ subsets of edges. Most need not occur
# in the queue. Even so, remembering which edges are taken can be costly.
# Can two much smaller searches agree on who gets U-V instead?
#
# ### Make U-V expensive, not forbidden
#
# Let $p$ be the extra price of traversing U-V. The independent search costs
# are $\min(5+p,9)$ and $\min(5+p,13)$, so only A detours for $4<p<8$.
# At 4 or 8 one net is indifferent. Which path wins a tie depends on the queue.
#
# A feasible pair uses U-V at most once. Its priced cost is at most its
# original length plus $p$. The **minimum** priced cost of two independent
# searches is no larger. Subtract $p$ to get a lower bound on the original
# feasible length. At $p=5$ the bound is $9+10-5=14$. A feasible pair
# of that length proves optimality here. Such equality is not guaranteed
# for a general integer routing problem.

# %%
central = edge("U", "V")


def priced_pair(p):
    assert p >= 0
    paths = [astar(graph, *pair, prices={central: p}, h=manhattan) for pair in (A, B)]
    lengths = [cost(graph, path) for path in paths]
    price_paid = p * sum(central in used(path) for path in paths)
    lower_bound = sum(lengths) + price_paid - p
    return paths, lengths, lower_bound


fig, axs = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
for ax, p in zip(axs, [0, 5, 9]):
    (a, b), lengths, bound = priced_pair(p)
    draw(ax, f"p = {p}: {len(used(a) & used(b))} shared", a, b)
    print(f"p={p}: length={sum(lengths)}, lower bound={bound}")
plt.show()

for p in range(15):
    _, lengths, bound = priced_pair(p)
    assert bound == min(5+p, 9) + min(5+p, 13) - p <= 14
    if 4 < p < 8:
        assert lengths == [9, 5] and bound == 14

# %% [markdown]
# ### Remove just one edge
#
# Cut between columns 2 and 3. Both nets must cross from the left to
# the right. After removing the top link, U-V is the only crossing. No
# heuristic can squeeze two nets through one unit of capacity.

# %%
from copy import deepcopy

cut_graph = deepcopy(graph)
del cut_graph["Q"]["R"], cut_graph["R"]["Q"]
crossings = [edge(u, v) for u, v in resources(cut_graph)
             if (xy[u][0] < 2.5) != (xy[v][0] < 2.5)]
assert crossings == [central]
assert all(n > 0 for _, _, _, n in table(cut_graph, A, B))
assert joint_astar(cut_graph, [A, B])[0] is None
fig, ax = plt.subplots(figsize=(4, 3.5))
draw(ax, "Two crossings needed, one available", netlist=cut_graph)
ax.axvline(2.5, color=RED, ls="--", lw=1.5)
plt.show()

# %% [markdown]
# ## 4. When a point is not a state
#
# At junction J the final edge runs horizontally. Every change between
# horizontal and vertical costs 3. Starting with a vertical step costs one
# extra unit in this example. Can you discard the more expensive arrival at J?
#
# - Right, right, up, up costs $4+3=7$. The last turn and step add 4.
# - Up, up, right, right costs $4+1+3=8$. The last step adds only 1.
#
# The extra unit saves two overall. For this rule the incoming *axis*
# suffices. A cost that distinguishes a reversal from going straight would
# require the signed direction instead.

# %%
start, junction, finish = (0, 0), (2, 2), (3, 2)
roads = {}
for sequence in [
    [start, (1, 0), (2, 0), (2, 1), junction, finish],
    [start, (0, 1), (0, 2), (1, 2), junction],
]:
    for u, v in pairwise(sequence):
        connect(roads, u, v, 2 if v == (0, 1) else 1)


def turn_states(g, penalty):
    states = {}
    for u in g:
        for incoming in (None, "H", "V"):
            moves = {}
            for v, base in g[u].items():
                axis = "H" if u[1] == v[1] else "V"
                extra = penalty if incoming not in (None, axis) else 0
                moves[v, axis] = base + extra
            # State transitions are directed even though physical edges aren't.
            states[u, incoming] = moves
    return states


states = turn_states(roads, penalty=3)
source = (start, None)
for axis in ("V", "H"):
    partial = astar(states, source, (junction, axis))
    whole = partial + [(finish, "H")]
    print(f"Arrive from axis {axis}: at J {cost(states, partial)}, total {cost(states, whole)}")
# Finish has only a horizontal incoming edge here.
winner = astar(states, source, (finish, "H"))
assert cost(states, winner) == 9
print("Cheapest route:", [point for point, _ in winner])

# %% [markdown]
# ## 5. Release the old route before charging the new one
#
# Each net has two terminals and counts once per resource. Start by routing
# every net independently. After each complete pass, store a snapshot:
# the paths, missing nets, demand and overflow. In the next pass:
#
# 1. Add the previous overflow on each edge to its history.
# 2. Reconsider nets touching those edges, one at a time, in insertion order.
# 3. Remove the old path. An edge would have demand $D_e+1$ *if* selected.
#    Add a present price of $\alpha\max(0,D_e+1-C)$ and a history price
#    of $\beta H_e$. Both are fixed during this call to A*.
# 4. Install the new path before the next net plans its route.
#
# The capacity here is a soft constraint during search, so a disconnected
# net means there is no topological path even without other nets. A feasible
# result still requires both **zero missing** and **zero overflow**.
# This is a teaching heuristic, not an exact solver.

# %%
def snapshot(g, paths, capacity):
    demand = Counter(e for path in paths.values() if path for e in used(path))
    excess = {e: d - capacity for e, d in demand.items() if d > capacity}
    return dict(paths=paths.copy(), demand=demand, excess=excess,
                missing=sum(path is None for path in paths.values()),
                overflow=sum(excess.values()),
                base_cost=sum(cost(g, path) for path in paths.values() if path))


def negotiate(g, nets, *, capacity=1, max_iterations=30,
              present_weight=1, history_weight=1, h=lambda u, v: 0):
    assert capacity >= 1 and max_iterations >= 0
    assert min(present_weight, history_weight) >= 0
    paths = {name: astar(g, *pair, h=h) for name, pair in nets.items()}
    trace = [snapshot(g, paths, capacity)]
    history = Counter()
    for _ in range(max_iterations):
        last = trace[-1]
        if last["missing"] or not last["overflow"]:
            break
        history.update(last["excess"])
        demand = last["demand"].copy()
        for name, pair in nets.items():
            old = used(paths[name])
            if old.isdisjoint(last["excess"]):
                continue
            demand.subtract(old)
            prices = {
                e: present_weight * max(0, demand[e] + 1 - capacity)
                + history_weight * history[e]
                for e in demand.keys() | history.keys()
            }
            paths[name] = astar(g, *pair, prices=prices, h=h)
            demand.update(used(paths[name]))
        trace.append(snapshot(g, paths, capacity))
    return trace


nets = {"A": A, "B": B}
for beta in (0, 1):
    history = negotiate(graph, nets, h=manhattan, history_weight=beta, max_iterations=6)
    print(f"History weight {beta}: overflow {[s['overflow'] for s in history]}")
    if beta == 0:
        assert history[-1]["overflow"] == 1
    else:
        assert history[-1]["overflow"] == 0 and history[-1]["base_cost"] == 14

# %% [markdown]
# The present penalty alone was too small to move either net. With history,
# the price keeps growing until A takes the bypass. On the graph with the
# top link missing, no price can help. A failed run by itself does not prove
# that a feasible solution is impossible; the cut certificate does.

# %%
impossible = negotiate(cut_graph, nets, max_iterations=8)
assert all(s["overflow"] == 1 for s in impossible)
assert negotiate(graph, nets, capacity=2)[0]["overflow"] == 0

# %% [markdown]
# ## 6. Build a multilayer grid
#
# In-plane motion has unit cost in either direction on every layer. Via
# edges join neighboring layers at a fixed $(x,y)$. They have the same
# capacity as other edges, but their cost can differ. Removing a vertex
# deletes every edge incident to it, including any via there. The heuristic
# counts unavoidable changes of layer separately from planar travel.
#
# The result of `route` is the last snapshot, even if the iteration limit
# leaves overflow. The full trace remains available for diagnosis.

# %%
class GridRouter:
    def __init__(self, width, height, layers=1, capacity=1, via_cost=2):
        assert min(width, height, layers, capacity) >= 1 and via_cost > 0
        self.width, self.height, self.layers = width, height, layers
        self.capacity, self.via_cost = capacity, via_cost
        self.nets, self.obstacles, self.trace = {}, set(), []
        self.graph = {p: {} for p in product(range(width), range(height), range(layers))}
        for u in self.graph:
            x, y, z = u
            for v in [(x+1, y, z), (x, y+1, z), (x, y, z+1)]:
                if v in self.graph:
                    connect(self.graph, u, v, via_cost if z != v[2] else 1)

    def add_blockage(self, x, y, layer):
        u = (x, y, layer)
        assert u in self.graph and all(u not in net for net in self.nets.values())
        for v in self.graph.pop(u):
            del self.graph[v][u]
        self.obstacles.add(u)
        self.trace.clear()

    def add_net(self, name, start, finish):
        assert start in self.graph and finish in self.graph and start != finish
        self.nets[name] = (start, finish)
        self.trace.clear()

    def route(self, max_iterations=30, present_weight=1, history_weight=1):
        def estimate(u, v):
            dx, dy, dz = [abs(a-b) for a, b in zip(u, v)]
            return dx + dy + self.via_cost * dz

        self.trace = negotiate(self.graph, self.nets, capacity=self.capacity,
                               max_iterations=max_iterations, h=estimate,
                               present_weight=present_weight, history_weight=history_weight)
        return self.trace[-1]

    def plot_routes(self, step=-1):
        plot_grid(self, step, congestion=False)

    def plot_congestion(self, step=-1):
        plot_grid(self, step, congestion=True)

    def plot_history(self):
        fig, axes = plt.subplots(1, 2, figsize=(8, 2.6), layout="constrained")
        for ax, metric, label in zip(axes, ["overflow", "base_cost"],
                                     ["Total overflow", "Base cost of routed nets"]):
            ax.plot([s[metric] for s in self.trace], "o-", color=BLUE)
            ax.set(xlabel="Completed pass (0 = independent)", ylabel=label)
            ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
            ax.grid(axis="y", alpha=.25)
        plt.show()

# %% [markdown]
# ### Read a routing snapshot
#
# Each panel is a separate layer with the same coordinate system. A square
# marks a terminal; a ring at the same coordinate on adjacent layers marks a
# via. Crosses show unavailable vertices. In the demand view the number on
# an overused edge is its **demand**, not its excess over capacity.

# %%
def plot_grid(router, step, congestion):
    snap = router.trace[step]
    fig, axes = plt.subplots(1, router.layers, squeeze=False,
                             figsize=(4.6 * router.layers, 3.9))
    fig.subplots_adjust(left=.02, right=.98, wspace=.10)
    colors = [BLUE, ORANGE, "#356844"]
    styles = ["-", "--", ":"]
    nets = sorted(router.nets)
    for layer, ax in enumerate(axes[0]):
        for u, v in resources(router.graph):
            if u[2] == v[2] == layer:
                segment(ax, u[:2], v[:2], "#DCE1E7", 1, zorder=0)
        for x, y, z in router.obstacles:
            if z == layer:
                ax.plot(x, y, "x", ms=10, mew=2.2, color="#404951")
        for i, name in enumerate(nets):
            color = colors[i % len(colors)]
            for x, y, z in router.nets[name]:
                if z == layer:
                    ax.plot(x, y, "s", color=color, ms=7, zorder=3)
                    dx = -.48 if x == 0 else .48
                    ax.text(x+dx, y, name, ha="center", va="center",
                            color=color, fontweight="bold")
            if not congestion:
                path = snap["paths"][name] or []
                for u, v in pairwise(path):
                    if u[2] == v[2] == layer:
                        segment(ax, u[:2], v[:2], color, .8)
                        segment(ax, u[:2], v[:2], color, 3, styles[i % len(styles)])
                    elif u[2] != v[2] and layer in (u[2], v[2]):
                        ax.plot(*u[:2], "o", ms=12, mec=color, mfc="none", mew=2, zorder=4)
        if congestion:
            for e, d in snap["demand"].items():
                u, v = e
                if not d or layer not in (u[2], v[2]):
                    continue
                hot = d > router.capacity
                tint = RED if hot else BLUE
                if u[2] == v[2]:
                    segment(ax, u[:2], v[:2], tint, 6 if hot else 2)
                else:
                    ax.plot(*u[:2], "o", ms=12, mec=tint, mfc="none", mew=2)
                if hot:
                    x, y = [(a+b)/2 for a, b in zip(u[:2], v[:2])]
                    ax.text(x, y, str(d), ha="center", va="center", zorder=5, color="white",
                            bbox=dict(boxstyle="circle,pad=.1", fc=RED, ec=RED))
        label = "Demand" if congestion else "Routes"
        ax.set(xlim=(-.9, router.width-.1), ylim=(-.5, router.height-.5),
               aspect="equal", title=f"{label} on layer {layer}")
        ax.axis("off")
    plt.show()


def three_nets(order="ABC", via_cost=3):
    grid = GridRouter(width=9, height=7, layers=2, capacity=1, via_cost=via_cost)
    for y in (1, 2, 4, 5):
        grid.add_blockage(4, y, 0)
    for name in order:
        y = {"A": 3, "B": 2, "C": 4}[name]
        grid.add_net(name, (0, y, 0), (8, y, 0))
    return grid


router = three_nets()
result = router.route(max_iterations=30, present_weight=1, history_weight=1)
router.plot_congestion(step=0)
router.plot_routes()
router.plot_history()
assert [s["overflow"] for s in router.trace] == [7, 0]
assert result["missing"] == 0 and result["base_cost"] == 38

# %% [markdown]
# ### Feasible is not the same as optimal
#
# In the first pass two edges carry three nets each, contributing four units
# of overflow. Three more edges carry two nets each, adding another three.
# After rerouting, A pays for two vias while B and C use the outer openings.
# Every net connects, but do we really need those vias?
#
# Keep all terminals in place. Change the order to B, C, A, then vary the
# history and present weights one at a time. A smaller base cost matters
# only if the result is also feasible.

# %%
def metrics(summary):
    return summary["missing"], summary["overflow"], summary["base_cost"]


print("order  present  history   missing  overflow  cost")
for order, alpha, beta in [("ABC", 1, 1), ("BCA", 1, 1), ("BCA", 1, 0), ("BCA", 2, 0)]:
    trial = three_nets(order)
    summary = trial.route(present_weight=alpha, history_weight=beta)
    missing, overflow, value = metrics(summary)
    print(f"{order:5} {alpha:8} {beta:8} {missing:9} {overflow:9} {value:5}")
assert metrics(summary) == (0, 0, 32)
trial.plot_routes()

# %% [markdown]
# The cost of 32 can be certified without enumerating all grid paths.
# Each net must move at least eight steps horizontally. Any net not using
# the central layer-0 edge from $(3,3)$ to $(4,3)$ must either visit row
# 0 or 6 on layer 0 (at least four vertical steps out and back), or change
# layer at least twice (cost six). At least two nets must avoid that edge.
# The total is therefore at least $3(8)+2(4)=32$. The final drawing attains it.
#
# **Try it.** Change the via cost from 3 to 1 for the same geometry. How
# much does the new lower bound decrease? Check whether a feasible set of
# shortest paths exists, even if the negotiated result does not find it.

# %%
cheap = three_nets(via_cost=1)
cheap_result = cheap.route()
print("Cheap vias: missing, overflow, base cost =", metrics(cheap_result))
# B and C can each take two vias and eight horizontal steps on layer 1.
# Their independent minima are now 10 each; A still needs at least 8.
fast_paths = {
    "A": [(x, 3, 0) for x in range(9)],
    "B": [(0, 2, 0)] + [(x, 2, 1) for x in range(9)] + [(8, 2, 0)],
    "C": [(0, 4, 0)] + [(x, 4, 1) for x in range(9)] + [(8, 4, 0)],
}
assert metrics(snapshot(cheap.graph, fast_paths, 1)) == (0, 0, 28)
print("Constructive optimum: 28")

# %% [markdown]
# ## 7. Coding challenge: route two nets exactly
#
# **Input:** a simple undirected graph stored as `graph[u][v] = positive integer`
# in both directions. Two ordered pairs of distinct terminals `net_a` and
# `net_b` give the required endpoints. Four terminals are distinct. No
# parallel edges. Vertices are hashable. The tests use sparse graphs with at
# most 16 vertices.
#
# **Return** a tuple of two simple vertex lists, in the given order and
# direction, with minimum total edge cost. The paths may share vertices but
# may not share an undirected edge, even in opposite directions. Any optimal
# solution is accepted. Return `None` if no pair exists. Do not mutate the input.
#
# Replace the stub or implement your own function. Run the checker below
# **before** scrolling to the reference answer. It uses tiny cases only.

# %%
def my_solution(graph, net_a, net_b):
    # Hint: what remains of the problem once you fix the entire path of A?
    raise NotImplementedError("Replace this line with your code.")


# %% [markdown]
# The oracle checks all pairs of simple paths. That method is deliberately
# slower than the reference solution but also independent of its shortest
# path subroutine. The first four cases catch missing detours, a genuine
# capacity shortage, opposite uses of an edge, and charging by hop count
# instead of weight. The fifth case requires two paths to share a vertex.

# %%
from random import Random
from itertools import combinations


def test_cases():
    yield "bypass", graph, A, B
    yield "cut", cut_graph, A, B
    yield "reversed cut", cut_graph, A, B[::-1]

    weighted = {}
    for u, v, w in [(0, 1, 9), (0, 4, 2), (4, 1, 3), (2, 3, 1)]:
        connect(weighted, u, v, w)
    yield "weighted", weighted, (0, 1), (2, 3)

    star = {}
    for i in range(4):
        connect(star, i, 4)
    yield "shared vertex", star, (0, 1), (2, 3)

    rng = Random(17)
    for i in range(40):
        size = rng.randint(4, 7)
        g = {v: {} for v in range(size)}
        for u, v in combinations(g, 2):
            if rng.random() < .43:
                connect(g, u, v, rng.randint(1, 9))
        yield f"random {i}", g, (0, 1), (2, 3)


def check(solver):
    passed = 0
    for label, g, net_a, net_b in test_cases():
        expected = min((value for _, _, value, n in table(g, net_a, net_b)
                        if n == 0), default=None)
        trial = deepcopy(g)
        answer = solver(trial, net_a, net_b)
        assert trial == g, (label, "mutated input")
        if expected is None:
            assert answer is None, (label, "impossible instance")
        else:
            assert isinstance(answer, tuple) and len(answer) == 2, (label, "need path pair")
            a, b = answer
            for path, pair in [(a, net_a), (b, net_b)]:
                assert isinstance(path, list) and path, (label, "need nonempty lists")
                assert (path[0], path[-1]) == pair, (label, "wrong endpoints")
                assert len(set(path)) == len(path), (label, "repeated vertex")
                assert all(v in g.get(u, {}) for u, v in pairwise(path)), (label, "bad edge")
            assert used(a).isdisjoint(used(b)), (label, "shared edge")
            actual = cost(g, a) + cost(g, b)
            assert actual == expected, (label, f"got {actual}, expected {expected}")
        passed += 1
    print(f"{passed} cases passed.")


try:
    check(my_solution)
except NotImplementedError:
    print("Edit my_solution, then rerun its cell and this checker.")

# %% [markdown]
# ## 8. Reference solution
#
# Fix A's path and remove its resources in **both directions**. The cheapest
# valid completion is now a shortest path for B. Repeat for every simple
# path for A and keep the cheapest feasible pair. Congestion prices are
# unnecessary here: a hard ban is exactly the right constraint once A is
# fixed. Use the default zero heuristic because the weighted input need not
# come with coordinates.
#
# **Why this is exact.** Consider an optimal pair. When its path for A is
# visited, its path for B is still available. The shortest completion cannot
# cost more. Since every candidate returned is feasible, it cannot beat the
# optimum either. Positive costs also let us skip any path for A that already
# costs at least as much as our best complete pair.

# %%
def route_two_nets(graph, net_a, net_b):
    best_pair, best_cost = None, inf
    for a in simple_paths(graph, *net_a):
        first_cost = cost(graph, a)
        if first_cost >= best_cost:
            continue
        b = astar(graph, *net_b, blocked=used(a))
        if b is None:
            continue
        total = first_cost + cost(graph, b)
        if total < best_cost:
            best_pair, best_cost = (a, b), total
    return best_pair


check(route_two_nets)
solution = route_two_nets(graph, A, B)
print("A:", " -> ".join(solution[0]))
print("B:", " -> ".join(solution[1]))
assert sum(cost(graph, p) for p in solution) == 14

# %% [markdown]
# ### How quickly does enumeration become impractical?
#
# A square grid needs no obstacles to generate many simple paths. Compare
# the number of paths we would have to consider for A with the one path
# needed by an independent search. The path count is deterministic. The
# timing column measures **only** this Python enumeration on the current
# kernel and will change on each run. Keep the grids small.

# %%
from time import perf_counter

print("side   vertices   simple paths   enumeration (ms)")
for side in (2, 3, 4, 5):
    square = GridRouter(side, side)
    t0 = perf_counter()
    count_a = sum(1 for _ in simple_paths(square.graph, (0, 0, 0), (side-1, side-1, 0)))
    ms = (perf_counter() - t0) * 1000
    print(f"{side:4} {side**2:10} {count_a:14} {ms:18.2f}")
assert count_a == 8512

# %% [markdown]
# Every monotone sequence of right and up steps already gives a distinct
# simple path on an $n$ by $n$ vertex grid. There are
# $\binom{2n-2}{n-1}$ such shortest paths alone. The exact solver is a
# useful test oracle on a small graph. The negotiated router trades that
# guarantee for fewer searches; inspect both its overflow and its missing
# connections before comparing costs.
#
# For the engineering counterparts, compare [PathFinder's resource negotiation](https://janders.eecg.utoronto.ca/1387_2015/readings/pathfinder.pdf)
# for FPGAs with OpenROAD's [global routing](https://openroad.readthedocs.io/en/latest/main/openroad/grt/README.html)
# and [detailed routing](https://openroad.readthedocs.io/en/latest/main/openroad/drt/README.html).
# An edge-disjoint solution in this notebook does not check metal width,
# spacing, via enclosure or pin access.

---
title: "From A* to Chip Routing: When the Shortest Path Gets in the Way"
description: "Two routes cost five steps each. Why does connecting both pairs take fourteen? Try a congestion price, prove the optimum, then follow a wire from a gate to a timing report."
date: 2026-12-26 06:00:00 +0900
published: true
categories: [Engineering, VLSI]
tags: [dtco, physical-design, a-star, algorithms, chip-routing, eda, interconnect, openroad, optimization, python]
topic: dtco
lang: en
translation_key: from-a-star-to-chip-routing
math: true
interactive: chip-routing
pin: false
image:
  path: /assets/img/posts/chip-routing/cover.webp
  alt: "Both shortest paths use the same central link. Sending A around the top leaves the link free for B."
  width: 2160
  height: 1215
  fit: contain
  hide_caption: true
---

You're wiring two pairs of terminals on a chip. The first pair sits at opposite ends of a perfectly straight, empty corridor. It's five steps across. If the only goal were to use as little wire as possible for that pair, we could stop looking: any detour would add length.

The engineer who has to connect the second pair would very much like you to take nine. Both shortest paths cross the same gap, and there's only room for one wire through it. The important question is what each pair can do if it has to go around.

## I. Two shortest paths, one missing connection

### 1. Which wire would you draw first?

Connect the two A terminals and the two B terminals. Each pair makes up a **net**, a set of terminals that must be electrically connected. A and B must remain electrically separate.

Read the map below as a **graph**. Each dot is a vertex, each link between neighbors is an **edge**, and a path is a chain of edges. Each edge is one step long, works in either direction and has room for just one net.

Think of a dot as a small region of the chip, not a drop of metal. Two routes may visit the same region. For this puzzle we check only whether they compete for the same link. Later we'll look inside a region and see what it takes to keep those wires apart.

![A crosses X, U, V and Y. A seven-step upper path joins X to Y. The two B arms end at U and V.](/assets/img/posts/chip-routing/01.svg)
_Only drawn edges exist. The B terminals look close together, but there is no connection across the bottom._

Draw A straight across and keep it there. Starting from the left B terminal, go up to U. You can't go right to V. What about going left and taking the long way around? You can't even reach X: A took that edge too.

Try the other order, then let both nets choose without seeing one another. Watch which edges are still reachable, not just the length of the first path.

<div class="cr-lab tex2jax_ignore" data-local-editor-skip data-cr="1" lang="en"></div>

Routing B first leaves a surprising amount of room for A. It can leave the straight corridor at X, go up two steps, across three, down two, and rejoin at Y. Count the two end segments as well: $1+7+1=9$. B takes $2+1+2=5$.

Could we do better? With positive lengths there is no reason to go around a loop and return to the same dot. The map contains just one loop, so each net has two simple paths. Here are **all** the pairs.

| A | B | Length | Shared edges |
|:--|:--|--:|--:|
| U-V (5) | U-V (5) | 10 | 1 |
| U-V (5) | Around (13) | 18 | 2 |
| Around (9) | U-V (5) | 14 | 0 |
| Around (9) | Around (13) | 22 | 7 |

B's long route has two vertical arms, a step from U to X, the upper path and a step from Y to V: $2+1+7+1+2=13$. Just one row of the table works. That makes $14$ the optimum, not merely the length we happened to find.

A **router** is a program that finds paths for wires. What should it report after trying A first? “B has no path **with A fixed**” is true. “This chip cannot be wired” is false. Did the search make a mistake when it chose that first path?

[Download the Python notebook](/assets/notebooks/chip-routing.ipynb) to enumerate the paths, run the router and try the coding challenge. The examples use the same terminal names as the map.

### 2. What exactly did A\* minimize?

A search starts at $s$ and stops at a target $t$. A path $P$ is one way to get there. If the price of using edge $e$ is $c_e$, we want

$$
P^*=\arg\min_{P:s\to t}\sum_{e\in P}c_e.
$$

The sum is the bill for one path. The minimum is the smallest bill. The **arg** in arg min asks which path gives us that bill. With unit prices the bill is simply the number of steps.

[A\*](/posts/A-Star-From-Scratch/) keeps the candidates in a **priority queue**. Instead of taking the first one to arrive, it takes the one with the lowest score:

$$
f(n)=g(n)+h(n).
$$

Here $g(n)$ is the cost of the best route to $n$ found so far. The **heuristic** $h(n)$ estimates what remains. On a four-neighbor unit grid, even an empty map costs at least $\lvert x-x_t\rvert+\lvert y-y_t\rvert$ steps. This Manhattan distance is a useful lower bound even when some links are missing.

Start at A1 and take one step to X. Call the point just above X **L**. Reaching either U or L takes two steps from A1. From U, A2 is three steps to the right. From L it's four to the right and one down. Both candidates have the same $g$, so the smaller $h$ puts U first.

![A1 to X costs one step. Continuing to U gives 2 + 3 = 5; turning up to L gives 2 + 5 = 7.](/assets/img/posts/chip-routing/priority.svg)
_Only the corridors relevant to A are shown. The score at L is $7$, not the cost of the whole upper route. Following that route takes $9$ steps from A1._

Keep L in the queue. If B has already reserved U-V, U becomes a dead end for A. The search can still come back to L. Taking U out of the queue was never a commitment to put metal there.

Now remove the reservation and give A a perfect heuristic, one that knows the exact remaining distance at every dot. Would it leave the middle free? No. With the original prices the straight route really is cheaper. **Better information about A's trip cannot tell the search how much trouble it causes B.** That information isn't in A's bill.

<details markdown="1">
<summary>When is it safe to stop, and what changes if we add a toll?</summary>

Take a finite graph with nonnegative costs fixed for one search. Set $h(t)=0$ and never overestimate the true remaining cost. Store the best known $g$, push a fresh entry whenever it improves, allow reopening and ignore stale entries. Stop when a current target entry is **removed** from the priority queue, not when it is first inserted.

If the target cost were too high, somewhere on a cheaper optimal path there would still be a queued vertex reached at its optimal prefix cost. Start at the source and follow that path to the first such prefix not yet expanded at that cost. Its predecessor's expansion supplied the entry. Its $g+h$ cannot exceed the cheaper total. The queue would have selected it first.

For a consistent heuristic, $h(u)\le c_{uv}+h(v)$ on every move. A unit grid move reduces Manhattan distance by at most one. Adding a nonnegative toll to that move preserves this inequality. Changing a price **during** a search, however, can invalidate stored prefix costs. We'll change prices between searches and start each queue fresh. [Hart, Nilsson and Raphael, 1968](https://doi.org/10.1109/TSSC.1968.300136)

</details>

### 3. Can a different search rescue B?

#### Try a simpler queue first

At X, the estimate of the remaining distance favored U over L. Perhaps a search that takes no account of the target direction will explore the upper detour first. Would seeing that detour earlier make the search choose it? We can test the difference between visiting a square and committing to a route on a grid with equal step costs.

Write 0 on the start square and 1 on its open neighbors. From each square labeled 1, write 2 on its unmarked neighbors. Continue one wave at a time. The first time a square gets a number, it records the fewest steps needed to reach it. Every shorter walk would have arrived in an earlier wave.

This is breadth-first search (BFS) on a unit grid. A classic application was finding wire paths. [Lee's 1961 paper](https://janders.eecg.utoronto.ca/1387/readings/lee.pdf) describes wave propagation and tracing a connection back through the labels. From a square marked $12$, walk to a neighbor marked $11$, then $10$, all the way to zero.

For BFS a plain queue suffices: the first entry in is the first out (**FIFO**). On the next map, imagine taking a square off that queue and then adding its unvisited neighbors at the back. Compare this with using the score above. Both searches stop when they take the target out.

![A wall blocks the horizontal shortcut. Both searches reach the top gap; A* removes fewer squares from the queue.](/assets/img/posts/chip-routing/02.svg)
_The numbers are distances from the start. Including both endpoints, the FIFO queue pops 36 squares and A\* pops 20. Both paths take 12 steps._

Why twelve? Eight horizontal steps are unavoidable. To cross the wall, climb two rows and descend two. The drawing attains that lower bound. The count of queue removals depends on the search order: right, up, down, left here, breaking A\* ties by smaller $h$ and then insertion order.

```python
from collections import deque

def wave(neighbors, start, target):
    distance = {start: 0}
    queue = deque([start])
    while queue:
        u = queue.popleft()
        if u == target:
            break
        for v in neighbors(u):
            if v not in distance:
                distance[v] = distance[u] + 1
                queue.append(v)
    return distance  # target absent means unreachable
```

A\* saved work here. Switching to BFS would give us the same length, and neither search would save a place for B. We've changed the order in which we look at squares. We haven't changed what counts as a solution.

<details markdown="1">
<summary>Python: replace the FIFO queue with a priority queue</summary>

In `graph[u]` each neighbor maps to its step cost. A link in `blocked` cannot be used; a link in `prices` costs extra. Keep `parent` to retrace the route.

```python
from heapq import heappop, heappush
from itertools import count
from math import inf

def edge(u, v):
    return frozenset((u, v))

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
                score = candidate + h(v, goal)
                heappush(queue, (score, next(tickets), candidate, v))
    return None
```

Omit `h` to get Dijkstra’s algorithm with an estimate of 0. Here `tickets` breaks equal scores in insertion order. The drawing above breaks ties by remaining distance first, so a run can match its shortest distance without matching the number of pops.

</details>

#### Could one A\* search route both wires?

Go back to X. We kept the turn toward L in the queue until we found A's goal. What if we **kept the queue even after reaching A2**? We could try to finish B, and if B got stuck we could still try that turn.

The trick is to change what an entry means. Instead of “I'm at U,” it now describes a **partial wiring plan**. A search **state** is the information we need to decide what we can do next and what it will cost. For this puzzle three things suffice:

$$
s=(i,v,E_{\rm used}).
$$

Here $i$ is the net we're extending, $v$ is the tip of its wire, and $E_{\rm used}$ is the set of undirected edges already taken **in this candidate**, including the unfinished wire. An edge used in one candidate stays available in the others. [Berkeley CS188: choosing a search state](https://inst.eecs.berkeley.edu/~cs188/textbook/search/state.html)

Grow A one unused edge at a time. When it reaches A2, keep its edges and start B at B1 for free. Stop when a plan with **both** wires finished comes out of the queue. We always draw A first, but never commit to its first route. Any legal pair can be drawn in that order because the two paths share no edges.

Now compare these two arrivals at U. Which entry would you throw away if you kept only the cheapest arrival?

![Both plans end A at A2 and bring B to U. In the top map A occupies both exits. In the lower map U-V is free.](/assets/img/posts/chip-routing/joint.svg)
_Solid lines are already in the plan. The dashed orange line shows the three remaining steps, possible only in the lower map._

Here $g$ counts **all** the steps drawn so far. To estimate $h$, erase the wires but keep the roads. Run BFS from each destination on that empty map. Add the distance left on the current net and the full distance of each net we haven't started. Ignoring occupied edges can only make the job easier.

At the start $h=5+5=10$. At U both plans have $h=3$: one step right, two down. The cheaper plan has $g=5+2=7$ and $f=10$, yet B can't leave U. The other has $g=9+2=11$ and $f=14$. It can finish in exactly $14$ steps. **A low score earns a look, not a promise that the plan will work.**

Press **Next** at the dead end. Why does the orange wire disappear? Then jump to **Second visit to U** and follow B to its goal.

<div class="cr-lab tex2jax_ignore" data-local-editor-skip data-cr="9" lang="en"></div>

The queue didn't undo a wire. It picked a different plan, the one that turned at X before B had even started. Ties go to the earlier entry. Including the start and the goal, this run removes $27$ entries.

Switch to **Merge by tip (bug)**. This version still refuses to reuse an edge, but it compares costs by net and position alone. Look at S on the upper right. Both ways of getting A there cost $6$. The first came through U-V; the other left U-V free. Discard the tie and the search runs out of candidates **before B gets a second chance at U**.

Now choose **Cut Q-R, keep edges**. Again the queue empties. This time the gap at the top makes U-V the only crossing for both wires. Same result on screen, two very different diagnoses.

<details markdown="1">
<summary>Python: what goes in the queue, and why is this search exact?</summary>

In the [notebook](/assets/notebooks/chip-routing.ipynb), `joint_astar` uses the same map and neighbor order. A `frozenset` is a set you can use as part of a dictionary key. Adding an edge creates a new set and leaves the parent intact.

```python
routes, trace = joint_astar(graph, [A, B])
for i, v, occupied, g, h in trace:
    if i == 1 and v == "U":       # net B is active
        print(g, h, edge("U", "V") in occupied)
# 7  3 True
# 11 3 False
```

One move uses one new edge, so $g=\lvert E_{\rm used}\rvert$. Two copies of the same full state have identical costs and legal continuations; one copy suffices. We can revisit a vertex, but a loop only wastes positive length. Removing it frees edges, so an optimum never needs one.

A step can reduce the empty-map estimate by at most one. Switching nets doesn't lose a term: the completed net has $0$ steps left and the next one was already in the sum. Thus $h$ is a lower bound and is $0$ at the goal. The stopping argument from the single-wire search applies to this graph of plans too.

</details>

#### How big is the new map?

Join three copies of the middle of our puzzle. A runs all the way across. Each pair below needs its own connection. Before drawing B, C or D, how many different ways can we have finished A?

![One long A wire crosses three loops. In the top plan only the middle stretch is straight, blocking C. In the bottom plan A takes all three detours.](/assets/img/posts/chip-routing/choices.svg)
_Compare the middle loop. Both plans put the tip at the same place to start B, yet only the lower one leaves a way through for C._

Each loop doubles the choices. That's $2^3=8$ different sets of occupied edges at the same handoff. With $20$ loops there are $2^{20}=1{,}048{,}576$. Counting only the locations of the wire tips would miss the explosion.

<details markdown="1">
<summary>Must A* actually examine all those handoffs on this map?</summary>

For this order and this estimate, yes. Each lower pair needs its own middle crossing. A straight stretch occupies that crossing and both approaches to the bypass. So A must take every detour. Once it does, all the lower pairs can finish along their shortest paths.

At the handoff the empty-map estimate for those pairs is the same in every plan. Every shortcut saves A four steps, so even one shortcut gives a score **strictly below** the optimum. Every prefix on the way to that handoff has a score no larger, since a step costs one and lowers $h$ by at most one. The search therefore processes every cheaper handoff before it can accept the goal. It must also process the all-detour handoff to reach that goal.

This is a property of this solver on a deliberately awkward family of maps. A check for stranded pairs, a different order or a better estimate could save work. The lab runs only the original puzzle.

</details>

So one A\* search can solve the puzzle. But what if we want to keep the small searches and still let A know that B needs U-V? First we need to know **what a wire actually reserves**. On a chip that depends on where its terminals are, which layer it uses and whether another branch belongs to the same net.

## II. Turning a chip into a graph

### 4. Where are the endpoints of a wire?

Where did the dots A1 and A2 come from? Imagine having to find the two ends of a wire from a description of what the chip should do.

Consider a simple alarm. It sounds when both sensors a and b trigger, or whenever the manual switch c is on. Each input takes just two values: high (active) and low (inactive). An AND gate outputs high only if both inputs are high. An OR gate outputs high if either or both are high. Here's that rule in Verilog, a language for describing circuits. The operators `&` and `|` mean AND and OR.

```verilog
module alarm(input a, b, c, output y);
  wire n1;
  assign n1 = a & b;
  assign y  = n1 | c;
endmodule
```

Set c to zero and b to one. When a rises, the AND output rises, then the OR output rises. In this implementation `n1` names the connection from the AND output to one input of the OR gate. The other OR input is c. If c is already high, changing n1 won't change y.

![Inputs a and b feed AND. Its output n1 and c feed OR. Below, the same n1 joins two physical pin shapes.](/assets/img/posts/chip-routing/03.svg)
_Follow n1, not the outline of the gate. In the schematic its length means nothing. In the layout we pay for every bit of it._

A **standard cell** is a predesigned piece of circuit, such as an AND gate, with a physical outline and metal regions called **pins** that other wires can touch. Here is a possible **netlist**, the list of cell instances and the nets on their pins. Read `.Z(n1)` as “connect pin Z to net n1.” These are illustrative cell and pin names.

```verilog
AND2 u1 (.A(a),  .B(b), .Z(n1));
OR2  u2 (.A(n1), .B(c), .Z(y));
```

Choosing cells to implement a logic function is part of **logic synthesis**. The same function can be built from different combinations of cells. Hold these two cell choices fixed. **Placement** chooses their positions and orientations. Their pin shapes now have coordinates. **Routing** must join the right shapes with conductors without connecting unrelated nets. Moving u2 changes the geometry of n1 even if the two Verilog lines stay exactly the same.

The endpoints in the opening puzzle were dots only by convention. A real pin might offer several places to land a wire, or none reachable from a particular direction. [Cell layouts and pin geometry](/posts/DTCO-04-Cell-Layout-and-Interconnect/)

### 5. Two wires cross. Are they connected?

Another net crosses the route we want for n1. Should we delete that crossing from our map?

Call the lower metal layer M1 and the one just above it M2. In a top view, a horizontal wire and a vertical wire can appear to cross. On one continuous sheet of metal that overlap would join them. On separate metal layers with insulating material between them, it doesn't. A **via** makes a conducting connection through the insulating layer.

![Cross sections through M1 and M2 show an insulator on the left and a conducting via on the right.](/assets/img/posts/chip-routing/layer-cut.svg)
_Look along M1 in the sections below the dashed lines. M2 runs across the page in depth, so only its cross section appears. The black square in plan is the via between the two layers._

Replace a point $(x,y)$ by $(x,y,\ell)$, where $\ell$ identifies the layer. An in-plane move changes a coordinate. A via changes the layer at a permitted site. A blockage is an unavailable part of the map; one on M1 need not stop a wire on M2.

To compare routes, give each in-plane edge a length $L_e$ and a cost per unit length $w_{\ell(e)}$. Charge $\lambda_v$ per via and $\lambda_b$ per turn. One possible score is

$$
C(P)=\sum_{e\in P_{\rm planar}}w_{\ell(e)}L_e
+\lambda_v N_{\rm via}+\lambda_b N_{\rm bend}.
$$

The sum runs over the steps on a single layer at a time. The other two terms count vias and bends. The coefficients convert them to the same cost units. For pure planar length, use a weight of 1 on every layer and set both extra charges to 0. A forbidden move is different: remove it from the graph.

In this experiment turns are free. Both pins are on M1. Use the default three-row obstacle.

Try the central M1 blockage with unit costs in both directions. Staying on M1 takes $12$ steps. Crossing on M2 takes $8$ steps plus two vias, one to leave M1 and one to get back. At $\lambda_v=2$ the alternatives tie. Try prices on either side of that value. Then penalize moves against the preferred direction. Does the same threshold still work?

<div class="cr-lab tex2jax_ignore" data-local-editor-skip data-cr="2" lang="en"></div>

Choose M1 ↕, M2 ↔. A step along a layer's **preferred direction** costs 1 and a step across it costs 2. Staying on M1 now costs $8\times2+4=20$. Go up at the start, cross on M2, then come down at the goal: $8+2\lambda_v$. The tie moves to $\lambda_v=6$. The obstacle hasn't moved. What changed was the price of those eight horizontal steps.

A strict direction rule would require removing edges, not just charging double. Now suppose that going straight is cheap but turning a corner is expensive. Can we still keep just one best cost at each location?

#### The cost of forgetting how we arrived

![Two four-step paths reach J with different headings. Only the eastbound arrival can continue straight to T.](/assets/img/posts/chip-routing/05.svg)
_Both prefixes cost four moves and one bend. The next two steps go east. Which prefix would you keep?_

Write E for east and N for north. Both EENN and NNEE end at J. If the search records only the cheapest cost at J, it can discard NNEE as a tie. Append EE: EENNEE bends twice, NNEEEE only once. With a bend charge of $3$ the totals are $12$ and $9$.

The missing information is the incoming direction $d$. Use $(x,y,\ell,d)$ as the state. Two entries at the same place now have different possible futures. At U we had to remember which edges were occupied to know what was **possible**. At J we need the heading to know what the next move will **cost**.

<details markdown="1">
<summary>How to charge for a bend in the search loop</summary>

```python
def planar_step(state, dx, dy, cost, bend):
    x, y, layer, incoming = state
    outgoing = (dx, dy)
    turn = incoming is not None and incoming != outgoing
    return (x + dx, y + dy, layer, outgoing), cost + bend * turn
```

Call this only for legal unit moves. Start with `incoming=None`. In a model counting only in-plane changes of direction we also reset the heading on a via. Keep the best distance and predecessor keyed by the **whole** returned state. Accept any final heading at the correct pin. An algorithm that stores headings in the queue but drops them from its distance table still has the bug.

The notebook changes two details to make the trap harder to spot. The first northward edge out of the start costs one extra, and T is only one step east of J. EENN reaches J for $7$ but finishes at $7+3+1=11$. NNEE reaches J for $8$ and finishes at $8+1=9$. Even a **more expensive** arrival can win.

</details>

### 6. The third pin changes the problem

In the puzzle, using an edge twice was a conflict. Could it ever be a saving?

Connect the alarm circuit's n1 to a second OR gate as well. There is still one driver, the AND output, but now two receivers. It is fine for their paths to share metal: this time they carry **the same signal**. Rather than pay for two complete wires, pay for a common trunk once and branch where it makes sense.

![The output Z of u1 connects to the A inputs of both u2 and u3. Only net n1 is shown.](/assets/img/posts/chip-routing/fanout.svg)
_In the next grid, A, B and C name these three terminals, not three nets. For example, B is the input named A on cell u2, written `u2.A`._

Place the three pins at $(0,0)$, $(4,0)$ and $(2,3)$. With only horizontal and vertical travel, the three pair distances are $4,5,5$. A **minimum spanning tree** (MST) connects the three original vertices without a loop, minimizing the sum of the chosen pair distances. Any two pairs connect these three points. Pick the cheapest two: $4+5=9$.

![Two terminal-to-terminal links cost 9. Branching at the middle of the base gives a trunk of 4 and a branch of 3.](/assets/img/posts/chip-routing/06.svg)
_The new branch point $(2,0)$ isn't a pin. It is a Steiner point. No extra logic gate goes there._

How do we know 7 is best? Draw the smallest axis-aligned box enclosing all pins. To connect the leftmost pin to the rightmost one takes at least the width in horizontal wire. Connecting bottom to top also requires at least the height in vertical wire. These count different segments. The **half-perimeter wirelength** is therefore a lower bound:

$$
\mathrm{HPWL}=(x_{\max}-x_{\min})+(y_{\max}-y_{\min}).
$$

Our branch meets that bound: $4+3=7$. This is a shortest tree made of horizontal and vertical segments, a **rectilinear Steiner minimum tree**.

Move the third pin along the top of the box. The vertical branch can slide along the bottom wire to follow it. Now keep the box the same but put pins at all four corners. Can one vertical branch still do the job without any extra horizontal wire? Compare the sum of pair distances with the length of the actual union of segments.

<div class="cr-lab tex2jax_ignore" data-local-editor-skip data-cr="3" lang="en"></div>

With a pin at each corner the box is still $4$ by $3$, but the shortest tree now needs $10$ units. Run a wire across the bottom, then up both sides. The box didn't change; the single branch up the middle no longer reaches both top corners.

![Two ways to connect the four corners: a U with length 10 and a C with length 11.](/assets/img/posts/chip-routing/corners.svg)
_The dashed lines fall between columns. Each time a wire crosses one, count a horizontal step._

<details markdown="1">
<summary>How do we know there is no tree of length 8 or 9?</summary>

Consider the four gaps between successive columns. A connected tree must cross each gap at least once. If it crosses every gap at least twice, it needs at least $8$ horizontal steps and $3$ vertical ones, as on the right.

Otherwise some gap has just one crossing. Remove it. The two left pins must still be connected on the left: going across and back would require a second crossing. The same holds on the right. Each side therefore needs at least $3$ vertical steps. Add the $4$ horizontal steps and we get $3+4+3=10$, attained on the left.

</details>

Reset to the three pins and choose Manhattan MST. Change the bend order from vertical first to horizontal first. The pair sum stays at $9$, but two steps of the second link now lie on the base. Counting those steps only once gives $7$ units of metal. That's why the lab shows both a pair sum and a union.

<details markdown="1">
<summary>How the small tree solver works, and why routers use faster methods</summary>

For any subset $S$ of pins and grid point $v$, let $F(S,v)$ be the least wire needed to connect that subset and reach $v$. For one pin it is just the distance to that pin. For a larger set, try splitting the pins into two nonempty groups that join at $u$:

For example, take $S=\{A,B,C\}$ and $u=(2,0)$. Split off $T=\{C\}$. The remaining set $S\setminus T$ contains A and B. Connecting C to $u$ costs $3$, and connecting A and B through $u$ costs $4$. Call the sum $B(T)$. The minimum over all splits is $M(S,u)$.

$$
\begin{aligned}
M(S,u)&=\min_{\emptyset\ne T\subsetneq S}B(T),\\
B(T)&=F(T,u)+F(S\setminus T,u).
\end{aligned}
$$

Extend the joined tree to $v$ by adding the grid distance $d(u,v)$:

$$
F(S,v)=\min_u[M(S,u)+d(u,v)].
$$

Why does this work? Follow an optimal tree from $v$ to the first fork or terminal. The remaining branches there can be divided into two smaller trees; a terminal itself can be a branch of length 0. Conversely, joining two solutions and extending them produces a connection, with any duplicated edges or cycles removable. Solve small subsets before larger ones. Six pins already have $63$ nonempty subsets. One more pin nearly doubles that count.

The lab solves a small discrete grid exactly. Large designs repeatedly need trees for many nets. [Chu and Wong's FLUTE](https://ieeexplore.ieee.org/document/4358497/) uses precomputed information for low pin counts and breaks larger problems into smaller ones. A tree built without obstacles is a starting point, not permission to lay metal through a blocked region.

</details>

## III. Who should take the detour?

### 7. Counting wires before drawing them

The two branches of n1 can share a trunk. An unrelated signal can't use that same piece of metal. But can it travel beside it? In the first puzzle we allowed one wire per link. How would we know whether the corridor at U-V actually has room for one, two or more?

Before deciding exactly where to draw each wire, a router can plan which regions each net should pass through and check how much room is left. This is **global routing**.

Imagine laying a coarse grid over the placement. Each rectangle is a **global routing cell** (GCell), a region that might contain parts of many standard cells. The two meanings of “cell” are different: one is a region on a map, the other implements logic. A graph edge now means crossing the boundary between neighboring regions.

Within a layer a **track** marks a candidate centerline for a wire. Look at tracks crossing one boundary. Suppose there are six positions, but two are unavailable. If each remaining track can carry one ordinary wire, the boundary has capacity for four. In this simplified count, a wider wire requiring two track slots would consume two units.

![Six requests compete for four usable track positions at a boundary between routing regions.](/assets/img/posts/chip-routing/07.svg)
_Four wires would fit. The other two requests have nowhere to go on this boundary. An empty corridor two regions away does not solve that local problem._

Call the available amount **capacity** $C_e$ and the requested amount **demand** $D_e$. Excess demand is **overflow**. Unused space on a different edge cannot cancel it:

$$
\begin{aligned}
O_e&=\max(0,D_e-C_e),\\
O_{\rm total}&=\sum_e O_e.
\end{aligned}
$$

With $D_e=6$ and $C_e=4$, overflow is $2$. On the first map both shortest paths use U-V. Demand is two, capacity one, so the total overflow there is one. A congestion map colors **where** this happens. A single total tells us how much trouble remains but not which wire to move.

```python
from collections import Counter
from itertools import pairwise

def usage(paths, capacity):
    # A path may be traversed in either direction.
    demand = Counter(frozenset((u, v))
                     for path in paths if path is not None
                     for u, v in pairwise(path))
    excess = {e: max(0, d - capacity[e]) for e, d in demand.items()}
    return sum(path is None for path in paths), sum(excess.values())
```

Here `paths` is a list with one entry per two-pin net. If B is missing, we get zero overflow and one missing connection. **Always check both numbers.** For a multi-pin tree we would count the shared trunk once per net.

### 8. A path is a bundle of choices

In the [assignment problem](/posts/Hungarian-Algorithm/), the best person for one job might also be the best person for another. A planner can't promise that person to both teams. On the chip, U-V is much like that person. The complication is that A's short route also needs X-U and V-Y. We must reserve the whole bundle together.

![Two jobs compete for one column of an assignment matrix. Two paths compete for one edge while consuming several others.](/assets/img/posts/chip-routing/08.svg)
_An assignment picks a row-column pair. A route claims a sequence of resources. Assigning only the middle link leaves the rest of the connection undecided._

Give each net a list of complete candidate paths. Mark one candidate per net. Reject a plan if more marks use any edge than that edge can carry. Among the remaining plans choose the smallest total length. That's exactly what we did with the four rows in the first table.

The joint search kept these alternatives one edge at a time. A list of complete paths changes when we make the choices, but the number of combinations can still double with every new net. Could we go back to a separate search for each wire and give it just one hint about the others?

<details markdown="1">
<summary>From the table to an integer program and a flow problem</summary>

Let $\mathcal P_i$ be the candidates for net $i$ and $L_{i,p}$ the length of candidate $p$. A binary variable $x_{i,p}$ is 1 when we select it, 0 otherwise. With one unit of demand per net on each edge it uses, the model is

$$
\begin{aligned}
\min_x\quad &\sum_i\sum_{p\in\mathcal P_i} L_{i,p}x_{i,p}\\
&\sum_{p\in\mathcal P_i} x_{i,p}=1\quad(\forall i),\\
&\sum_i\sum_{p\in\mathcal P_i:e\in p}x_{i,p}\le C_e\quad(\forall e),\\
&x_{i,p}\in\{0,1\}.
\end{aligned}
$$

For U-V the capacity row says $x_{A,\rm short}+x_{B,\rm short}\le1$. The row for X-U says $x_{A,\rm short}+x_{B,\rm around}\le1$. Taken together they rule out A's short route because B must choose one. If a candidate list omits the upper path for A, the restricted model has no solution even though the map does.

Each terminal pair is a separate **commodity**: delivering A's signal to B's destination is useless. In a fractional flow model one could send half a unit on each of two paths. That does not specify a single physical route for a two-pin wire. Our choices are indivisible. With just two candidates per net, $m$ nets already give $2^m$ combinations before any pruning. A shortest-path solver can help us avoid writing down the whole list. [Multicommodity flow and Lagrangian relaxation, Stanford CS369](https://web.stanford.edu/class/cs369/files/cs369-notes#page=41)

</details>

### 9. What is the middle link worth?

Both shortest paths cost five. That tie tells us nothing about who would miss U-V more. On an otherwise empty map A can avoid it for four extra steps. B would have to spend eight. Can one price make them choose different routes?

A will take the detour if the toll costs more than the extra steps around the top. B still prefers the middle if the toll costs less than the extra steps on its own detour. A price between the two makes both decisions work.

Charge a toll $p$ to anyone using U-V. Freeze that same price for both searches. Do **not** remove edges after the first search. Compare the bills:

| Net | Through U-V | Around the top |
|:--|--:|--:|
| A | $5+p$ | $9$ |
| B | $5+p$ | $13$ |

At $p=5$, A compares 10 with 9 and goes around. B compares 10 with 13 and stays. B's wire isn't 10 steps long. Its length is still 5. The extra 5 is a signal to the search, not extra metal.

![The line 5+p crosses the two horizontal detour costs at 4 and 8.](/assets/img/posts/chip-routing/09.svg)
_Above the first crossing only A prefers the detour, until we reach the second crossing. At either crossing one search has a tie._

Set the price to $3$, then $5$, then $9$. At the last setting, count the links that **both** wires use. Try the two tie rules at $p=4$ and $p=8$.

<div class="cr-lab tex2jax_ignore" data-local-editor-skip data-cr="4" lang="en"></div>

Only $4<p<8$ makes the desired choices strict. At $9$ both nets avoid the middle and now share seven edges. Punishing the original conflict more severely made the new one worse.

In the notebook, the only change to each search is a price lookup. `edge` returns an unordered pair so that V to U costs the same as U to V.

```python
def bid(p):
    toll = {edge("U", "V"): p}
    return [astar(graph, *pair, prices=toll, h=manhattan)
            for pair in (A, B)]
```

A toll changes the cost $g$ the search is minimizing. It doesn't change how much we trust the estimate $h$. At $p=5$ the very same toll also lets us **prove** the best possible wire length.

Even with permission to overlap, the cheapest bills add to $9+10=19$. Any legal pair must pay at least that much. How much of its bill could be tolls? U-V fits just one net, so at most $5$. The rest, at least $19-5=14$, has to be wire.

![The two bills total 19. A and B use lengths 9 and 5 and B pays a toll of 5.](/assets/img/posts/chip-routing/toll.svg)
_A takes the detour and B uses U-V. Their wires actually fit and have total length $14$. We have both a lower bound and a way to attain it._

<details markdown="1">
<summary>From a single toll to a toll on every edge: Lagrangian relaxation</summary>

The limit to subtract comes from capacity, not from the number of nets that happen to choose an edge. This distinction matters when both nets detour.

More generally, charge a nonnegative price $\lambda_e$ per use of each edge. For a plan $P$ of one path per net, add the following adjustment to the true length:

$$
\begin{aligned}
\mathcal L(P,\lambda)={}&\sum_i L(P_i)\\
&+\sum_e\lambda_e(D_e-C_e).
\end{aligned}
$$

For any feasible plan each difference in parentheses is at most 0. So the adjusted length cannot exceed its true length. Now allow even conflicting paths and minimize the adjusted length. Enlarging the set of choices can only lower the minimum or leave it unchanged. We have a **lower bound** on the best feasible length.

Because each use contributes once, the minimum separates:

$$
\begin{aligned}
q(\lambda)={}&\sum_i\min_{P_i}
\left[L(P_i)+\sum_{e\in P_i}\lambda_e\right]\\
&-\sum_e\lambda_e C_e.
\end{aligned}
$$

The first line is one shortest-path call per net. The second subtracts an upper bound on the tolls, as if every edge were full, whether or not the independent paths respected them. At price 9 our two detours give $9+13-9=13$, a valid lower bound, even though the chosen routes collide.

This is **Lagrangian relaxation**. It keeps the one-path rule and moves the shared capacity constraints into the objective. The best such bound can still fall short of the integer optimum. A price vector is not a wiring plan. [MIT, multicommodity flows](https://ocw.mit.edu/courses/15-082j-network-optimization-fall-2010/672666a612a42d5d828c9ff3b56130e2_MIT15_082JF10_lec21.pdf)

</details>

### 10. Who sets the prices?

On a large map we don't know which corridor will be popular until we try routing. Allow provisional conflicts, measure the excess, then **rip up** an old route and **reroute** it using the updated map. Remove both the old path and its contribution to the usage counts.

![Both paths use U-V. Removing A leaves B intact. Rerouting A along the upper corridor removes the conflict.](/assets/img/posts/chip-routing/10.svg)
_Removing A must also release its old demand. Otherwise it competes with a copy of itself._

For each candidate edge, count the other nets still there. If our new wire were added, by how much would capacity be exceeded? Charge for that **present** excess. In addition, remember how badly each edge was overused after earlier passes. Price a step as

$$
\begin{aligned}
P_e&=\max(0,D_e^{\rm other}+1-C_e),\\
c_e&=b_e+\alpha P_e+\beta H_e.
\end{aligned}
$$

Here $b_e$ is the base cost. Start the history $H_e$ at 0. After the initial independent routing and each full pass, add the observed $O_e$ to $H_e$. A pass replaces one net at a time, so later nets see earlier changes. The weights $\alpha,\beta$ choose how much to charge. The two extra terms answer different questions: would I overfill it **now**, and have we been fighting over it **repeatedly**?

Replay just A's decision with B fixed on its short path. After the initial overlap, U-V has $H_e=1$. Remove A. Putting it back on U-V would give $P_e=1$. With $\alpha=1$ and $\beta=0$, the short path costs $5+1=6$ every time. A will never pay $9$ to go around.

Now set $\beta=1$. The first retry costs $5+1+1=7$ through U-V. If we keep the short path on ties, the successive costs are $7,8,9,10$. At $10$, A switches. The graph is unchanged; its costs remember how many times this link was overbooked.

In the next experiment no net stays fixed. The search inside each turn is Dijkstra's algorithm, the $h=0$ case above. It sees fixed edge costs until it returns a path. Only then do we update which edges are in use.

Try four nets around the central obstacle. Compare independent choices, hard capacity, present cost alone and present plus history. Reset to the starting geometry between comparisons. Then reverse the order. Watch which wire actually moves when the overflow rises.

These lines show claims on corridors, not pieces of metal. Two colors meeting at a grid point do not mean an electrical connection. Switch **Show** between Net A and Net C. Look for the difference between sharing a segment and just meeting at a point.

<div class="cr-lab tex2jax_ignore" data-local-editor-skip data-cr="5" lang="en"></div>

With the default four nets and both weights set to 1, the overflow trace is $22\to8\to4\to8\to0$. A rule that quit at the first increase would miss the final solution. Hard capacity gives zero overflow immediately but leaves a net disconnected. Neither “least overflow seen” nor “least wire used” is a complete success criterion.

<details markdown="1">
<summary>Run a different, two-layer example in Python</summary>

```python
router = GridRouter(width=9, height=7, layers=2, capacity=1, via_cost=3)
for y in (1, 2, 4, 5):
    router.add_blockage(4, y, 0)
for name, y in [("A", 3), ("B", 2), ("C", 4)]:
    router.add_net(name, (0, y, 0), (8, y, 0))
result = router.route(max_iterations=30, present_weight=1, history_weight=1)
router.plot_congestion(step=0)
router.plot_routes()
router.plot_history()
```

Both layers allow horizontal and vertical moves. The blockage affects only layer zero. In the notebook the initial overflow is $7$; the first replacement pass brings it to $0$ at base cost $38$. Add the nets in B, C, A order and the feasible cost becomes $34$. Neither order proves optimality. Cost includes vias, so do not read these as lengths.

</details>

This teaching rule borrows the idea of **negotiated congestion**. [PathFinder](https://janders.eecg.utoronto.ca/1387_2015/readings/pathfinder.pdf) negotiates over pre-existing programmable FPGA resources. A custom chip's metal is drawn for the design. [FastRoute](https://openroad.readthedocs.io/en/latest/main/openroad/grt/src/fastroute/README.html) combines tree construction, pattern and maze routing, and repeated repairs. Our additive history rule is a heuristic, not either tool's exact update or a proof of convergence.

### 11. When no amount of rerouting can work

Break one link at the top of the first map. Draw a line between U and V all the way through the map. The two ends of A are now on opposite sides. So are the two ends of B. Each needs at least one crossing. There is only one left.

![The upper path is broken. A cut separating X and U from V and Y has one usable link for two terminal pairs.](/assets/img/posts/chip-routing/11.svg)
_The line divides vertices into two sets. Count the intact edges it crosses, not the dots along the line._

This partition is a **cut**. Call one side $S$ and the set of crossing edges $\delta(S)$. Each separated unit-demand net must leave its starting side at least once. Call the number of such nets $D_{\rm cut}$. If

$$
D_{\rm cut}>\sum_{e\in\delta(S)} C_e,
$$

the graph cannot carry all the nets. We can prove it without searching a single path.

Move the vertical cut. Start with three required crossings and three available ones. Block one more. Which change helps: making distant links cheaper, restoring a crossing, or moving a terminal to the other side?

<div class="cr-lab tex2jax_ignore" data-local-editor-skip data-cr="6" lang="en"></div>

<details markdown="1">
<summary>Does passing every cut test prove that a solution exists?</summary>

Take a square with only its four sides and capacity one on each. Label the corners clockwise A, B, a, b. Connect opposite corners A to a and B to b. Every nontrivial cut has at least two edges and at most two demands. Yet any two-edge path for A uses both edges incident to either B or b. That endpoint is isolated. No solution exists.

![On the square, routing A through B leaves no free edge at B. Routing A through b leaves none at b.](/assets/img/posts/chip-routing/square.svg)
_Blue edges are occupied. Starting at the circled terminal, can you take even one step along a gray edge?_

This counterexample concerns indivisible paths. Splitting each request equally between the two ways around the square would satisfy all edge capacities, but would not give us the two required paths.

</details>

When a cut fails, change the available crossings or change what must cross. Placement, usable layers and obstacles matter. When a particular router fails, the cause is less certain. And when the coarse router succeeds, there is still a third question: can we actually draw those wires?

## IV. From graph edges to metal

### 12. Zero overflow, nowhere to land

The first map let A and B visit the same vertex. We assumed there would be room inside the region to keep the two wires apart. Now we have to draw them.

Follow n1 from the AND output to the OR input. Here's a case in which we can reach both pins.

![A guide passes around an M2 blockage. Below it, track-aligned metal on two layers with vias at the turns connects the pins.](/assets/img/posts/chip-routing/12.svg)
_The guide indicates regions to use. Only the lower view specifies which metal shapes touch the pins. Follow the conductor through each layer change._

**Global routing** chooses passages through regions and can produce layer-specific **routing guides**. **Detailed routing** chooses actual tracks, metal shapes and vias. The distinction is about information: “room for one wire somewhere across this boundary” does not imply “a continuous legal wire from this pin to that pin.”

Now put another net beside the only place where a via could land on the OR input. There may still be tracks available at the boundary, but can a via fit at the pin with enough clearance?

A **short** joins different nets. An **open** leaves part of one net disconnected. Even with the right connectivity a pair of wires may run closer together than fabrication rules allow. A **design rule check** (DRC) tests geometry against such rules. Correct connectivity and clean geometry are separate requirements.

In OpenROAD, [global routing](https://openroad.readthedocs.io/en/latest/main/openroad/grt/README.html) and [TritonRoute detailed routing](https://openroad.readthedocs.io/en/latest/main/openroad/drt/README.html) have distinct responsibilities. Pin access analysis finds possible ways into a pin; track assignment puts segments on specific lines; search and repair revisits conflicts. A flow can check access early, before committing to the guides.

### 13. How wide can this wire be?

A track is a centerline. **Pitch** is the separation between neighboring centerlines. A wire has width. With two equal widths $w$, center separation $q$ leaves a gap of $q-w$, not $q$. To keep at least spacing $s$, we need $q\ge w+s$.

![Two wires and one internal gap, two additional outer gaps beside existing metal, and the enclosure beyond a via cut.](/assets/img/posts/chip-routing/13.svg)
_The arrows measure space between edges. The via enclosure is the metal extending past the edge of the cut._

Two parallel wires occupy at least $2w+s$ from outer edge to outer edge. If existing wires belonging to other nets flank the passage, we need two more gaps. The opening must then be at least $2w+3s$. These are geometric bounds for straight strips. A fixed track grid can still miss the required positions.

A via introduces a competing requirement. Its **cut** is the opening through the insulator. Unlike a graph cut, this is a physical feature with a width and a location. Both metal layers must overlap it with enough extra metal on each required side, called **enclosure**. Widening the new wire helps enclosure but hurts spacing.

<div class="cr-lab tex2jax_ignore" data-local-editor-skip data-cr="7" lang="en"></div>

Try holding everything except M2 width fixed. At width $4$ the via lacks metal around it. At $6$ it fits. At $10$ the neighboring wire is too close. Now move the M1 pin by two units. Can any M2 width fix that?

Moving the pin moves only M1. The via stays put. Once the cut is too close to the edge of M1, adding more metal on M2 cannot fix that side of the contact.

<details markdown="1">
<summary>Compute the complete legal interval before moving the slider</summary>

Use one length unit throughout. The square cut has side $2$, the square M1 pin side $8$. Let $o$ be the pin's vertical offset from the centered cut. Let $d$ be the distance from the M2 centerline to the nearest edge of the upper wire. For minimum enclosure $e$ and spacing $s$:

$$
\begin{aligned}
3-\lvert o\rvert&\ge e &&\text{(M1)},\\
w/2-1&\ge e &&\text{(M2)},\\
d-w/2&\ge s &&\text{(gap)}.
\end{aligned}
$$

The first line is half the pin width minus half the cut width minus the offset magnitude. The other two give $2(1+e)\le w\le2(d-s)$. With $e=2$, $d=7$ and $s=3$, the interval is $6\le w\le8$ provided $\lvert o\rvert\le1$. At offset two even a perfect M2 cannot supply missing M1 metal. This test uses only the three displayed rules, not a foundry rule deck.

</details>

## V. The signal still has to arrive on time

### 14. Can the longer wire win?

Suppose two routes for the alarm's n1 pass every geometry check. For the same layer, width and receiver, shortening a uniform wire reduces both its resistance and the charge needed to raise its voltage. That gives us a reason to prefer a short route. What if the long route uses a different layer?

Lengths and tolls were easy to add: the cost of crossing an edge was fixed even before we chose the rest of the route. Can we similarly write a delay in picoseconds beside each edge and let A\* pick the faster path? From here on A and B name **alternatives for the same signal**. Only one gets built.

On a chip, moving a voltage from low to high means supplying charge. The driver's transistors have finite current, and both the wire and the receiving input have capacitance. Current flowing through resistance produces a voltage drop. The far end therefore takes time to rise even when the source voltage steps instantly.

Start with one resistor $R$ and one uncharged capacitor $C$. At time 0 the input jumps to $V_0$ and stays there. At first the full $V_0$ appears across the resistor. As the capacitor charges, the voltage across the resistor falls, so the current falls too. That's why the blue curve flattens out.

![A 500 Ω resistor charges a 20 fF capacitor. The output reaches half the input at 6.93 ps. At 10 ps it reaches 63.2%.](/assets/img/posts/chip-routing/rc-step.svg)
*The time constant $\tau=RC$ is $10$ ps. The time to reach half the final voltage, $t_{50}$, is only $6.93$ ps. Both describe the same waveform.*

<details markdown="1">
<summary>Why does half the voltage take less than one time constant?</summary>

The current through the resistor charges the capacitor. Write the output as $V(t)$:

$$
C\frac{dV}{dt}=\frac{V_0-V}{R},\qquad V(0)=0.
$$

The difference $V_0-V$ decays exponentially. Divide the solution by the input voltage and set the result to one half:

$$
\frac{V(t)}{V_0}=1-e^{-t/(RC)},\qquad
t_{50}=RC\ln 2.
$$

At $t=RC$ the ratio is $1-e^{-1}\approx0.632$. These exact ratios apply to this single RC pair. A long wire stores charge at many different points.

</details>

Use a uniform rectangular wire of length $L$, width $w$, thickness $t$ and resistivity $\rho$. Write $r$ for resistance per unit length and $c$ for capacitance per unit length to a fixed reference. Holding its cross-section and surroundings fixed,

$$
R=\rho\frac{L}{wt}=rL,\qquad C=cL.
$$

Start with a driver modeled by an ideal voltage step and series resistance $R_d$. End with a load capacitor $C_L$ at the receiving pin. The wire capacitance isn't all at that pin. Spread it out by dividing the line into short sections.

![Route A has a driver resistor, three wire resistors in series, a capacitor after each, and the receiver load at the end.](/assets/img/posts/chip-routing/14.svg)
_Each resistor charges all capacitors downstream of it. The driver sees the full load; the last wire section sees much less._

The resistors form a tree: there is only one path from the driver to each capacitor. In this **RC tree** the **Elmore delay** to a receiver is a sum. Follow the path to that receiver. For each resistor on it, multiply the resistance by **all the capacitance downstream** of that resistor, including loads on side branches. Add those products. [Berkeley EECS 151: Elmore delay in an RC tree](https://hkn.eecs.berkeley.edu/examfiles/eecs151_fa20_mt2_sol.pdf#page=9)

#### Can one edge have a fixed delay?

Take the two receivers on n1. Keep one at the far end and change where the other taps into the wire. To isolate that change, replace the wire by a single resistor and ignore the capacitance of the wire and the resistance of the taps. Each input adds $20$ fF.

![The same 100 ohm driver and 200 ohm wire feed a far input. The second input taps the near end in (a) and the far end in (b).](/assets/img/posts/chip-routing/downstream.svg)
_Trace the current charging the orange load. Only in (b) does it have to pass through the blue resistor. The path to the original receiver has not moved._

In both circuits the $100$ Ω driver charges $40$ fF, contributing $4$ ps. The wire carries the charging current for $20$ fF in (a) and $40$ fF in (b). Since $1$ Ω times $1$ fF is $1$ fs, divide the products by $1000$ to get ps:

$$
\begin{aligned}
\tau_{\rm near}&=4+200(20)/1000=8\ \mathrm{ps},\\
\tau_{\rm far}&=4+200(40)/1000=12\ \mathrm{ps}.
\end{aligned}
$$

Those are delays **to the same far input**. The very same wire contributes $4$ ps or $8$ ps depending on a branch elsewhere in the tree. Once we know the tree and the loads, we can add up the contributions. While choosing the tree, a single fixed price for this piece of metal can't represent both possibilities. A router can still search with estimated costs and check timing again on the resulting wires.

#### How much does the wire itself add?

Return to route A with one receiver. Restore the wire capacitance and divide the uniform line into ever shorter sections. The sum approaches

$$
\begin{aligned}
\tau_A={}&R_d(C_L+cL)\\
&+rL C_L+\tfrac12 rcL^2.
\end{aligned}
$$

The first term charges everything through the driver. The second charges the receiver through the entire wire. The third charges the wire through itself. Doubling length quadruples **that third term**, not the whole expression. [Stanford EE371 wire models](https://web.stanford.edu/class/archive/ee/ee371/ee371.1066/lectures/lect_09_2up.pdf)

<details markdown="1">
<summary>Why one half? The three capacitors in the drawing give a different number.</summary>

Write $R=rL$ and $C=cL$. Place a capacitor $C/N$ at the far end of each of $N$ resistors $R/N$. The first resistor sees all the wire capacitance. The last sees only $C/N$. Their contribution from the wire capacitance alone is

$$
\begin{aligned}
\tau_{\rm self}
&=\frac{RC}{N^2}(N+(N-1)+\cdots+1)\\
&=RC\,\frac{N+1}{2N}
\longrightarrow \frac{RC}{2}.
\end{aligned}
$$

For exactly three downstream capacitors it is $2RC/3$. The drawing explains the sum; the closed form uses the limit. Splitting each section's capacitance equally between its ends instead gives a symmetric π section, the discretization used for the transient calculation below.

Why call this a delay? For a unit step with final voltage one, the area under $1-v_{\rm out}(t)$ is the integral of the series voltage drops. Through each resistor, the time integral of current is the charge ultimately delivered to the downstream capacitors. Each charges by one volt. Hence the area equals the sum of resistance times downstream capacitance. It has units of time. It isn't the moment the waveform crosses half its final value. Even a single RC has $t_{50}=RC\ln 2$, while its Elmore delay is $RC$.

</details>

Now take a longer route on a layer with less resistance per unit length. Include a via of resistance $R_v$ at each end, ignoring via capacitance. Both routes see the same step, driver and receiver.

![B goes up through a via, along a different wire, and back down. The input and output via resistors sit on opposite sides of the ladder.](/assets/img/posts/chip-routing/14b.svg)
_The entrance via charges the wire and the receiver. The exit via charges only the receiver. They are identical resistors in different places._

With $R=rL$ and $C=cL$ for the wire of B,

$$
\begin{aligned}
\tau_B={}&(R_d+R_v)(C_L+C)\\
&+R(C_L+C/2)+R_vC_L.
\end{aligned}
$$

Try $R_d=100\,\Omega$, $C_L=20\,\mathrm{fF}$ and $c=0.2\,\mathrm{fF}/\mu\mathrm m$. The following are chosen circuit parameters, not a process specification.

| Quantity | A | B |
|:--|--:|--:|
| Length (µm) | 100 | 140 |
| Resistance per µm (Ω) | 2 | 0.5 |
| Wire alone (Ω) | 200 | 70 |
| Each via (Ω) | none | 10 |
| Wire alone (fF) | 20 | 28 |

One ohm times one femtofarad is one femtosecond. Divide by a thousand for picoseconds. A takes $(100\times40+200\times30)/1000=10$ ps. B takes $(110\times48+70\times34+10\times20)/1000=7.86$ ps. B buys more capacitance but saves enough resistance to win.

Increase the via resistance without changing either wire. At what value does A win again? Does the crossing of the two delay estimates coincide exactly with the reversal of the two waveform markers?

<div class="cr-lab tex2jax_ignore" data-local-editor-skip data-cr="8" lang="en"></div>

Reset, then press **Match Elmore delays**. At the displayed precision both delays read $10.00$ ps. The difference between the two half-voltage times is only about $0.013$ ps in this calculation. Look at the difference below the plot: the markers nearly coincide. The point is that matching a single number doesn't force two entire waveforms to match.

<details markdown="1">
<summary>Check the crossover and calculate a voltage waveform</summary>

With only the via resistance changing, B costs $7.18+0.068 R_v$ ps for $R_v$ in ohms. Its Elmore delay ties A at about $41.47\,\Omega$ per via. To obtain the actual step response of the discretized network, apply current conservation to every node:

$$
C_i\frac{dV_i}{dt}=
\sum_{j\sim i}\frac{V_j-V_i}{R_{ij}}.
$$

The left side is the rate of charge storage. The right side adds currents **into** node $i$. Starting at zero, replace the derivative by a voltage difference over one time step and evaluate the currents at the new time. This gives simultaneous linear equations (backward Euler). The lab uses $20$ π sections, a $1$ V step and $0.02$ ps time steps, interpolating the half-voltage crossing. This is a linear RC calculation. Real drivers, input slew and neighboring signals need additional models.

</details>

### 15. Route the same circuit three times

Even if we could pick the faster wire for every pair in isolation, the chip still has to finish a calculation on time. Which wires actually matter for that deadline?

What if we moved the gates closer together instead of searching for better paths around them? The wires might get shorter. There would also be fewer places to put them. Here's what happened when I tried it on OpenROAD's public **gcd** design, a circuit for computing the greatest common divisor, with the Nangate45 library.

In the alarm circuit we cared about the time from a sensor change to the alarm. The gcd circuit stores intermediate results to use in later steps. Here a result has to be ready **when the circuit samples it**. That gives us a deadline.

The **clock** is a repeating signal that tells storage elements called **registers** when to sample their inputs. Its period is the time between successive rising edges. A branching network of wires and signal drivers, the **clock tree**, carries it to many registers. Unlike the nets carrying data, these branches distribute a common timing signal.

I kept the input netlist and target clock period fixed. I reduced the width and height of both the die (the chip outline) and the core (the region inside it used for cells). Each run repeated placement, clock tree construction and routing. The tools can insert buffers, gates that drive the same logic value onto another wire, and make timing repairs. The final cell counts need not be identical.

![Three routed gcd designs at one scale, with blue signal and orange clock centerlines projected through all layers.](/assets/img/posts/chip-routing/15.svg)
_The layouts share a scale. A crossing in this projection need not be a connection. Utilization is measured after detailed placement, before filling empty sites._

**Utilization** is the fraction of core area occupied by cells here. Read the last two rows of numbers across the three designs. HPWL is measured before routing, summed over nets. The detailed router counts the wires it actually drew.

| Measurement | Large | Medium | Small |
|:--|--:|--:|--:|
| Utilization (%) | 9.3 | 17.5 | 27.7 |
| HPWL (µm) | 4183.62 | 3578.42 | 3148.96 |
| Routed (µm) | 4851 | 4138 | 4131 |

From medium to small, HPWL falls by $429.46$ µm. The detailed routing total falls by just $7$ µm at report precision. Did every wire get a little shorter? In the DEF files, which record the routed geometry, **signal wire grew** from $3818.985$ to $3826.440$ µm. Clock wire fell from $319.680$ to $304.870$ µm. The two changes almost cancel. Endpoint boxes neither predict the exact detours nor tell us which nets benefited.

#### How late is late?

The RC lab timed a single connection. A register waits for the result of a whole calculation. Follow one bit from the left register to the right one in the diagram. Its trip includes the time from the first clock edge to the change at output Q, then the delays of the gates and wires all the way to input D. In this example there's just one buffer between the registers.

Suppose both registers see each clock edge at the same instant (**zero skew**). Launch at $0$ ps and capture on the next rising edge at $485$ ps. If the receiving register needs its input stable for $25$ ps before capture (**setup time**), D must be ready by $485-25=460$ ps.

![Two registers share a clock. D changes at 475 ps, before capture at 485 ps but after the 460 ps deadline.](/assets/img/posts/chip-routing/timing.svg)
_An illustrative path, not a measured path in gcd. The broken axis skips the middle of the cycle. Being earlier than the clock edge is not enough._

**Setup slack** is the deadline minus the actual arrival time. Here it's $460-475=-15$ ps. The input is late by $15$ ps. We can't count on the register storing the intended value.

The end of a path being checked is its **endpoint**. This can be a register input or even a port where data leaves the design. For each endpoint, take the worst setup slack. The smallest of these is the design's worst setup slack. **Total negative slack** (TNS) adds only the negative endpoint values. For example, with $-15,+8,-5$ ps, the worst slack is $-15$ ps and TNS is $-20$ ps. Spare time at one register doesn't help another.

Here are the actual tool reports. The timing analysis uses the clock and data paths of each design, not the zero-skew assumption above. DRT counts violations reported by the detailed router.

| Router report | Large | Medium | Small |
|:--|--:|--:|--:|
| Global overflow | 0 | 0 | 0 |
| Detailed vias | 2164 | 2204 | 2201 |
| DRT violations | 0 | 0 | 0 |
| Worst setup slack (ps) | −25.97 | −24.14 | −24.93 |
| Setup TNS (ps) | −245.53 | −215.16 | −227.32 |
| Flow time (s) | 6.413 | 6.712 | 7.491 |

All three cases passed the flow's connectivity check and had zero reported detailed routing violations. All three still missed the $485$ ps target. In Medium, even the best of the three worst slacks is negative: the tightest endpoint is $24.14$ ps late.

**Where did that number come from?** In all three runs the worst reported path actually ends at an output port. For Medium it runs from register `_678_` to `resp_msg[11]`. The interface constraint reserves $97$ ps for what happens outside the block. It replaces the receiving register's setup requirement in this calculation. The output must be ready by $485-97=388$ ps.

![The clock reaches the register at 52 ps and Q changes at 159 ps. The port changes at 412 ps, after the 388 ps deadline.](/assets/img/posts/chip-routing/output-budget.svg)
_Read the top bar from the clock source to the register clock pin (CK), then to Q and on to the port. These are cumulative times. The red end of the bar is late._

The path report rounds times to whole picoseconds here. Subtracting the displayed values gives $388-412=-24$ ps. The higher-precision summary gives $-24.14$ ps. The table measures how late the **whole path** is, not how long a wire takes to charge.

The smallest layout has the least total wire but does not have the best worst slack. To speed up one late path we need to know **which** driver, branch, load and clock arrival matter. Saving length on a different net may buy nothing there. A timing-driven router can give scarce resources preferentially to critical nets. A design team can also change placement, insert buffers or resize gates, then recheck setup and **hold**. Hold asks whether the old value stays stable long enough after the sampling edge. [From a routed path to a timing check](/posts/DTCO-05-From-Cell-Timing-to-a-Routed-Path/) and [ISPD 2027 buffering and sizing](/posts/ISPD-2027-Post-CTS-Buffering-and-Sizing/)

<details markdown="1">
<summary>Reproduce the experiment and read the measurements</summary>

Use the [OpenROAD test flow](https://github.com/The-OpenROAD-Project/OpenROAD/tree/8443f6ff398e3c4e06cb65a05a0abf22734ad345/test) at the recorded revision, with its Nangate45 files, `gcd_nangate45.v` and `gcd_nangate45.sdc`. Download [the Tcl driver](/assets/code/chip-routing/gcd.tcl) and [the measurement CSV](/assets/code/chip-routing/measured.csv). Run from the checkout's `test` directory with the matching binary on your path and the driver copied there:

```bash
out=$(mktemp -d)
for size in large medium small; do
  CASE="$size" RESULTS_DIR="$out/$size" openroad -no_init -threads 2 \
    -exit -log "$out/$size.log" -metrics "$out/$size.json" gcd.tcl
done
```

I used OpenROAD `26Q3-2904-g8443f6ff39`, Linux amd64 under Docker on Apple silicon, two flow threads and one static timing thread. The placement **density target** was $0.62$ in every run. That setting is not measured utilization. The three core sizes in µm were $80.18\times79.8$, $58.14\times58.8$ and $46.17\times46.2$. The clock constraint is $0.485$ ns.

Use the last `dpl__route__wirelength__estimated` before global routing, the final global congestion table, `route__wirelength` and `route__vias` after detailed routing, and maximum-delay slack and TNS after parasitic extraction. Extraction converts geometry to electrical loading, which is read back for timing. The [DEF measurement script](https://github.com/pilkwangkim/pilkwangkim.github.io/blob/HEAD/tools/chip-routing/measured.cjs) sums planar segment lengths, separating clock and signal nets. The flow time covers one run of `flow.tcl` per case, not container startup or a speed benchmark. These are tool reports for one small design, not a utilization limit or a fabrication signoff.

</details>

At X, going right saved A four steps. At U it left B with no exit. At the OR gate a free track could still leave no place for a via. And on the gcd design, even a connected layout with no reported routing violations missed its deadline.

Which of these problems would a more accurate estimate of the distance to A2 have solved? **None of them.** To rescue B we changed what a state remembers. To draw metal we had to decide which moves were legal. To compare arrival times we needed to know what the wire would drive.

## Five short experiments and a coding challenge

**1. Who goes first?** Use the opening map. Compare three cases: the original, the same graph with capacity two on U-V alone, and the broken upper link with all capacities one. In which cases can the routing order rescue a greedy procedure that reserves every chosen link immediately?

<details markdown="1">
<summary>Answer: look beyond the first connection</summary>

Only the original is order-sensitive. B first leaves the top free for A. At capacity two both shortest paths fit in either order. That means two track slots in the coarse graph, not two signals sharing a conductor. With the broken link the cut proves neither order can work.

</details>

**2. Set a price.** Change A's lengths via U-V and around the top to $6,11$ and B's to $4,12$. Only U-V has a toll. What open price interval sends only A around?

<details markdown="1">
<summary>Answer: compare the two extra distances</summary>

A needs $6+p>11$, B needs $4+p<12$. Thus $5<p<8$. Test both endpoints separately: only one net at a time is indifferent.

</details>

**3. Debug the bend.** Return to the two arrivals at J. A programmer stores `best[x, y, layer]` and refuses a second entry of equal cost. With EENN inserted first, what error can the program make at turn cost $3$?

<details markdown="1">
<summary>Answer: trace the next move</summary>

NNEE has the same prefix cost $7$ but is thrown away. The surviving path must turn east again and finishes at $12$ instead of $9$. Index both `best` and `parent` by heading as well. The notebook has a state-expanded example.

</details>

**4. Prove failure without running a router.** In the cut lab, arrange three separated pairs but leave two crossings, each with one slot. Would adding a track parallel to the cut help?

<details markdown="1">
<summary>Answer: which side does it reach?</summary>

The shortage is $3-2=1$. A parallel track staying on one side adds no crossing. One new crossing eliminates this particular proof of impossibility. It does not prove access to that crossing.

</details>

**5. Change only the receiver.** In the RC lab keep the default wires but change $C_L$ from $20$ to $40$ fF. Before running it, which Elmore delay increases more?

<details markdown="1">
<summary>Answer: trace the paths to the new capacitance</summary>

The extra load is downstream of every series resistor. A adds $(100+200)\times20/1000=6$ ps. B adds $(100+10+70+10)\times20/1000=3.8$ ps. The new delays are $16$ and $11.66$ ps. No routing choice changed.

</details>

### Coding challenge: route two nets exactly

The [notebook's test cell](/assets/notebooks/chip-routing.ipynb) accepts a Python function. Input: a small undirected graph `graph[u][v]` with positive integer weights, no parallel edges, four distinct terminals and at most $16$ vertices in the challenge. Each net is an ordered pair of endpoints. Sharing a vertex is allowed. Sharing an edge in **either direction** is not. Return two vertex lists as a tuple in net order, with minimum total weight, or `None` if impossible. Don't mutate the graph.

```python
def route_two_nets(graph, net_a, net_b):
    # Return (path_a, path_b) or None.
    raise NotImplementedError

# Run after the notebook's test helpers:
# check(route_two_nets)
```

On the opening graph the answer must cost $14$. The checker accepts tied optimal paths. It also checks the endpoints, missing edges, reversed reuse and instances with no solution.

<details markdown="1">
<summary>Hint: enumerate paths for only one net</summary>

A positive-cost cycle never helps. Enumerate simple paths for A by depth-first search, skipping vertices already on the current path. For each candidate, temporarily forbid its undirected edges and solve one ordinary shortest-path problem for B. The default heuristic in `astar` is 0, safe even for a weighted graph without coordinates.

</details>

<details markdown="1">
<summary>Reference solution and why it cannot miss a better pair</summary>

```python
def route_two_nets(graph, net_a, net_b):
    best, answer = float("inf"), None
    for a in simple_paths(graph, *net_a):
        b = astar(graph, *net_b, blocked=used(a))
        if b is None:
            continue
        total = cost(graph, a) + cost(graph, b)
        if total < best:
            best, answer = total, (a, b)
    return answer
```

Take an optimal pair. The loop eventually tries its A path. Its B path is then available, so the search can only match or improve its cost. Every returned pair is feasible, so it cannot beat the optimum. If nothing is returned, every possible simple A path ruled out B. The catch is the number of simple paths: even a modest grid can have thousands. Keep this solver as an independent check on small cases.

Try both exact solvers on the original map. The loop above finishes A before it asks for B's cheapest route. The joint search can switch between partial plans. Both must return a total of $14$, because neither discards an alternative simply because another route got A to its goal sooner.

</details>

Change just one rule on the first map. Give U-V room for two wires. The dots and lines are the same. So are the distances. This time both nets should take their five-step routes through U-V.

**In a shortest-path exercise, someone hands you the map. In chip routing, building the right map is part of the problem.**

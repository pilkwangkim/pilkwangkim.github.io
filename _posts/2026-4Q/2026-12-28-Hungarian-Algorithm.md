---
title: "The Hungarian Algorithm: Who Should Get the New Project?"
description: "Every two-person swap raises the cost from 9 to 13. A three-way exchange cuts it to 3. How do we find that assignment and prove that no other one costs less?"
date: 2026-12-20 09:00:00 +0900
published: true
categories: ["Data Structure & Algorithm"]
tags: [search-algorithms, algorithms, assignment-problem, cell-tracking, hungarian-algorithm, optimization, python]
topic: search-algorithms
lang: en
translation_key: hungarian-algorithm
math: true
interactive_labs: [assignment]
pin: false
image:
  path: /assets/img/posts/2026-12-28-assignment/cover.png
  alt: "Three jobs, three candidates. The selected matches cost 1, 2 and 2."
  width: 1600
  height: 1000
  fit: contain
  hide_caption: true
---

I have two jobs to fill. Ask me who would do a better job leading the new project, and I'd say B. Ask me whom I'd put in charge of it, and I'd say A.

Suppose the project starts Monday. Someone still has to maintain the existing system. In [an earlier essay](/posts/Organization-Dynamics-and-The-Assignment-Problem-Paradox/) I used these scores for two people and two jobs. Call maintenance α and the new project β. Each needs one person, neither person can do both, and the team gets the sum of the two scores.

| Job | A | B |
|:--|--:|--:|
| Maintenance, α | 0.2 | 0.8 |
| New project, β | 1.0 | 1.4 |

The largest number in the table is $1.4$. Give B the project and there's only one choice left: A does maintenance. That's $0.2+1.4=1.6$. Give the project to A instead and B can do maintenance. Now we get $0.8+1.0=1.8$.

B scores higher on **both** jobs. So why give A the project? Putting B on the project instead of A gains $1.4-1.0=0.4$ there, but costs us $0.8-0.2=0.6$ on maintenance. We need to know where we'd miss B more.

Switch the owner of β and watch α. **The scores stay put; the two selected squares change together.** Now change just B's project score. How high must it be to make the two plans tie?

{% include interactive/article-lab.html id="assignment-board" %}

At $1.6$, B's lead is the same on both jobs and either plan scores $1.8$. At $1.7$, B should get the project. Nobody has overtaken anyone in the rankings. What changed was the size of the lead.

## 1. What if every swap makes things worse?

Imagine drawing a line from each job to the person you chose. A row with two selected squares would mean two people doing the same job. A column with two would mean one person doing both jobs. The rule is the same in either picture: **pick one square in each row and column, or one line at each endpoint.**

![The highest individual score gives a team total of 1.6. Switching both people gives 1.8.](/assets/img/posts/2026-12-28-assignment/trade.svg)
_The left plan picks the biggest score first. On the right, changing both links makes the total bigger._

The drawing is a **bipartite graph**: the points fall into two groups, jobs and people, and lines only connect different groups. A set of lines with no common endpoints is a **matching**. If it covers every point it's a **perfect matching**. Finding the one with the best total is the **assignment problem**.

Picking the biggest available score and crossing out its row and column is a **greedy** strategy. It failed even with two people. But we fixed it with one swap. Here's a tempting algorithm: start with any assignment, swap two people whenever that helps, and stop when no swap helps.

Suppose three contractors now quote a fixed fee for each job. Instead of maximizing a score, we want the **smallest total bill**. The rule for picking squares hasn't changed.

<details markdown="1">
<summary>Can the same solver maximize our original scores?</summary>

Turn each score $s$ into a cost $M-s$ using the same constant $M$ everywhere. With $n$ jobs, the total becomes $nM$ minus the score. The smallest cost wins. In the original example, $M=1.4$ makes the winning cost $2(1.4)-1.8=1.0$. The other plan costs $2(1.4)-1.6=1.2$. This works because every plan selects the same number of entries.

</details>

Here are three new jobs A, B and C. From now on the **letters name jobs** and the **numbers name people**. Start on the diagonal: A-1, B-2, C-3. Each job costs $3$. Try swapping any two people before looking at the last panel.

![Three assignments for the same jobs: diagonal cost 9, a two-person swap costs 13, a three-person cycle costs 3.](/assets/img/posts/2026-12-28-assignment/cycle.svg)
_A swap replaces two threes with a one and a nine. Rotating all three assignments avoids the nine entirely._

Every swap takes us from $9$ to $13$. Yet A-2, B-3, C-1 costs just $3$. We are at a **local minimum**: nothing in our menu of single swaps helps. The menu is too short. If we now allow three-way moves, how do we know we won't need four?

We could try everything. There are $n$ choices for the first row, $n-1$ for the next, and so on: $10!=3{,}628{,}800$ assignments for ten jobs. One more job and one more person multiply that number by eleven.

### Would sorting all the offers work?

In the three-way exchange, the cheapest quotes happened to come from different people for different jobs. Sorting the quotes and accepting those three would have solved the problem at once. Now put two of the cheapest offers in the same column.

Here’s a second set of quotes. Person 2 made the lowest offer for both A and B. Which job should person 2 take?

| Job | 1 | 2 | 3 |
|:--|--:|--:|--:|
| A | 4 | 1 | 3 |
| B | 2 | 0 | 5 |
| C | 3 | 2 | 2 |

In a [sorting problem](/posts/Sorting-From-Scratch/), ordering the offers from cheapest to most expensive would be the answer. Here it's only a possible first step. Go down that list, accepting each offer if the job and person are both still free.

```python
C = [[4, 1, 3], [2, 0, 5], [3, 2, 2]]

def greedy(cost):
    offers = sorted((price, i, j)
                    for i, row in enumerate(cost)
                    for j, price in enumerate(row))
    used, pick = set(), {}
    for price, i, j in offers:
        if i not in pick and j not in used:
            pick[i] = j
            used.add(j)
    return sum(cost[i][j] for i, j in pick.items())

assert greedy(C) == 6
```

B-2 costs zero. Taking it rules out A-2 at $1$. Next comes C-3 at $2$, leaving A-1 at $4$. We sorted correctly. It was the decision to **never reconsider** B-2 that cost us: paying $2$ more for B-1 would save $3$ on A.

Write $\pi(i)$ for the column chosen in row $i$. Using every column once makes this list a **permutation**. The cost we want to minimize is

$$
L(\pi)=\sum_{i=1}^{n} C_{i,\pi(i)}.
$$

```python
from itertools import permutations

def exhaustive(cost):
    rows = range(len(cost))
    return min((sum(cost[i][p[i]] for i in rows), p)
               for p in permutations(rows))

assert exhaustive(C) == (5, (1, 0, 2))
```

The code tries all six permutations. In general it does $\Theta(n\cdot n!)$ work: $n!$ permutations and $n$ entries to add for each. Keep it as a judge for small tests. Python starts at zero, so the returned tuple means A-2, B-1, C-3 in the table.

So $1+2+2=5$ beats the greedy total of $6$. But suppose someone handed you just those three pairs, without the exhaustive search. **How could you prove that no arrangement costs four?**

## 2. Can we rule out every cheaper plan at once?

Even if everyone could hire the same person, A would still cost at least $1$, B at least $0$, C at least $2$. The sum $3$ is a **lower bound**: no valid plan can cost less. Subtract these minimum costs from their rows to see what each choice costs *extra*.

![Row minima of 1, 0 and 2 leave zeros in column 2 for both A and B.](/assets/img/posts/2026-12-28-assignment/prices.svg)
_A zero means “nothing extra.” A-2 still costs one in the original table._

A and B can both avoid extra cost only by using column 2. They can't share it. One of them must pay at least $2$ extra: look at A-3 and B-1. So every plan costs at least $3+2=5$. Our three pairs cost exactly that. We've proved they're optimal without generating another plan.

This little argument has two very different halves. A valid plan says **we can do it for this much**. A lower bound says **nobody can do it for less than this much**. We can stop when the two numbers meet. But how would a program get the second number without us spotting the conflict for it?

### Turn a fact about a whole plan into a test on one square

Subtract the same number from every entry of a row. Every complete plan gets exactly that discount, so their ranking stays the same. A column works too. Let $u_i$ be the amount we subtract from row $i$ and $v_j$ the amount we subtract from column $j$. These numbers are called **potentials**. A negative discount just adds a charge. A complete plan selects exactly one square in each row and each column, so it gets every discount exactly once. If the cost left in each square is nonnegative, so is the sum left in any plan. Its original cost must therefore be at least the sum of the potentials. To establish this lower bound, we need only check each square:

$$
u_i+v_j\le C_{ij}.
$$

Start with our row minima, $u=(1,0,2)$, and no column adjustments, $v=(0,0,0)$. At B-1 we have counted zero of the two units. At A-2 we've already counted the full one.

The part of a cell's cost we have not counted yet is the **reduced cost**, also called **slack**:

$$
r_{ij}=C_{ij}-u_i-v_j\ge 0.
$$

For instance, choosing A-2, B-1, C-3 leaves $0+2+0$ uncounted. Put the bill back together. The first part is identical for every complete plan because each row and column appears exactly once:

$$
\begin{aligned}
D &= \sum_i u_i+\sum_j v_j,\\
L(\pi)&=D+\sum_i r_{i,\pi(i)}\ge D.
\end{aligned}
$$

When a cell has zero slack, call its edge **tight**. If we can pick one tight choice per row and column, the last sum vanishes. Our plan then hits the lower bound. A matching and a set of potentials that pass this test are an **optimality certificate**.

Our plan costs $5$, but these potentials certify only $3$. We already know why two more units are unavoidable: both rows need column 2. How do we put that conflict into the numbers $u$ and $v$?

<details markdown="1">
<summary>Where linear programming and duality enter</summary>

Let $x_{ij}$ be one when a pair is selected and zero otherwise. Relax the rule to allow fractional shares, with every row and column still summing to one. The resulting **linear program** minimizes a weighted sum subject to linear constraints:

$$
\begin{aligned}
\min\ &\sum_{ij}C_{ij}x_{ij}\\
\sum_j x_{ij}&=1,\quad \sum_i x_{ij}=1,\\
x_{ij}&\ge0.
\end{aligned}
$$

Multiply each inequality by $x_{ij}$ and sum. Each potential again gets total weight one, so even a fractional plan costs at least $D$. Maximizing $D$ over feasible potentials is the **dual** problem. Once a whole matching reaches that bound, splitting the jobs cannot improve it. The argument needs no general theorem about linear programs.

</details>

## 3. When two jobs compete for one person

Start over with the row minima. This time we'll build the matching from scratch, using **only zeros in the slack table**. That's how we'll know the answer is optimal when the last job is filled. Give A to 2. The only zero in row B is also in column 2.

Instead of crossing out column 2, ask who could give it up. From B follow an unused zero to 2, then follow the existing assignment **backward** to A. If A had another zero, we could move A and give B to 2. But A has none. The search stops at $B\to2\to A$.

Keep the rows we reached in a set $S=\lbrace B,A\rbrace$ and the occupied columns we reached in $T=\lbrace 2\rbrace$. The paths by which we first reach these points form a **search tree**. A new zero in either row, in column 1 or 3, would let us continue.

The unassigned job is B. If we could reduce the slack of its next cheapest offer to zero, person 1 could take B while person 2 kept A. Raising B's row potential would do the subtraction we want.

Why not increase just B's potential? B-2 already has zero slack. Subtracting anything more would make it negative. We can compensate by decreasing the potential of column 2 by the same amount. But now A-2 has positive slack. Increase A's potential as well and **both zeros survive**.

Two row increases, one column decrease. If each change has size $d$, their sum rises by $d$. The check marks below keep the complete plan from our exhaustive search fixed for comparison. Try $d=1$ and then $d=3$. Can the sum of the potentials ever exceed the cost of that plan and still be a valid bound?

{% include interactive/article-lab.html id="assignment-proof" %}

At $d=1$ the bill is still $5=4+1$. At $d=3$ the alleged bound is six, above a plan we can already afford for five. Look at the negative entries A-3 and B-1: the bookkeeping rule failed there. The four relevant entries before any change were:

| Row | To 1 | To 3 |
|:--|--:|--:|
| A: slack | 3 | 2 |
| B: slack | 2 | 5 |

Only these four slacks shrink. The largest safe step is the smallest of them:

$$
\Delta=\min_{i\in S,\ j\notin T}r_{ij}=2.
$$

For each $i\in S$ add $\Delta$ to $u_i$; for each $j\in T$ subtract $\Delta$ from $v_j$. At the safe limit we obtain $u=(3,2,2)$ and $v=(0,-2,0)$. Their sum is $5$. The slack table becomes

$$
R=\begin{pmatrix}
1&0&0\\
0&0&3\\
1&2&0
\end{pmatrix}.
$$

Two exits opened. B can take 1 immediately. Or B can take 2 if A moves to 3.

![Two ways to add B: take 1 directly, or let A move to 3 and give 2 to B.](/assets/img/posts/2026-12-28-assignment/path.svg)
_Only A and B are being assigned here. The second option replaces one old pair with two new pairs._

Both routes are **augmenting paths**. They start at an unassigned job, alternate between new and existing links, and end at a free person. On $B\to2\to A\to3$, remove A-2, then add B-2 and A-3. Every interior point trades one partner for another. Both endpoints gain a partner. That's why a path of any length adds exactly one pair.

Our tie rule visits the lowest numbered column first, so B takes 1. C can take 3 for no extra cost. All three selected entries are now zero **in the slack table**. Their original costs add to $1+2+2=5$, exactly the bound.

Now change just C-1 from $3$ to $1$ below. The first two jobs still go to the same people. But C's only zero is now in column 1. Follow the search from C: who has to give up a job, and who can take it instead?

{% include interactive/article-lab.html id="assignment-trace" %}

The new row minimum of $1$ gives C an initial slack row of $[0,1,1]$. As before, the potential update lowers $v_2$ from $0$ to $-2$. The slack at C-2 becomes $2-1-(-2)=3$, so the row is now $[0,3,1]$. The search follows $C\to1\to B\to2\to A\to3$. Read it backward: A can move to 3, freeing 2 for B, which frees 1 for C. The new cost is $1+0+3=4$. Freezing either earlier choice would hide that answer.

### Is this just a shortest-path search?

Think of the [grid in A*](/posts/A-Star-From-Scratch/). Here the “map” consists of row and column labels. A path is a set of instructions for changing assignments. The backward step from 1 to B means **undo B-1**, so its old cost comes off the bill. In the example we add links costing $1+0+3$ and remove links costing $2+1$. We filled one more job for a net increase of just $1$.

On a fixed map of tight edges, [breadth-first search (BFS)](https://cp-algorithms.com/graph/breadth-first-search.html) finds a route to a free column with the fewest edges. That answers “how few links must change?” It doesn't tell us how to make progress when **no** such route exists.

<details markdown="1">
<summary>Python: run BFS on the two stalled rows and on the five-edge path</summary>

The queue holds paths ending at a job. Inspect the oldest path first. A free column ends the search. An occupied column has only one way back, to its current job. Each column needs visiting only once.

```python
from collections import deque

def tight_path(start, tight, owner):
    queue = deque([(start,)])
    seen = set()
    while queue:
        path = queue.popleft()
        for col in tight[path[-1]]:
            if col in seen:
                continue
            seen.add(col)
            step = path + (col,)
            if col not in owner:
                return step
            queue.append(step + (owner[col],))
    return None

# Labels match the printed table, not Python indices.
before = {"A": [2], "B": [2]}
assert tight_path("B", before, {2: "A"}) is None

after = {"A": [2, 3], "B": [1, 2], "C": [1]}
assert tight_path("C", after, {1: "B", 2: "A"}) == (
    "C", 1, "B", 2, "A", 3)
```

</details>

The first search fails at B-2-A. Hungarian keeps those reached rows and columns. They tell us **which potentials can move together**. The next step makes at least one new tight edge available without breaking any of the old matches. That's what the failed search was good for.

## 4. Why it always finishes with an optimum

With more rows, reaching another occupied column need not end the search. Keep the same two sets: $S$ contains the rows we can reach this time, and $T$ the occupied columns we have already visited. The rule is short:

1. Start at one unmatched row. Follow a tight edge to an unvisited column if one exists from **any** reached row.
2. If the column is occupied, include its owner and continue. If it's free, flip the path and start the next search.
3. If there is no such edge, make the potential update from Section 3 on the whole tree and continue the **same** search.

For a complete square table of finite costs, we must show the potential update is safe and that we cannot get stuck.

**Safety.** Look at the changes to slack, not the original costs. A raised row potential subtracts $\Delta$ from slack. A lowered column potential adds it back.

| Row | In $T$ | Outside $T$ |
|:--|:--:|:--:|
| In $S$ | $0$ | $-\Delta$ |
| Outside $S$ | $+\Delta$ | $0$ |

The only entries that decrease were used to choose $\Delta$, so none becomes negative. The search includes the matched partner of every reached column. Conversely, every reached row except the free starting row arrived via its matched column. Thus each matched pair is wholly inside the tree or wholly outside. Its slack stays zero. The search paths already built stay tight too.

**Progress.** If no tight edge leaves the reached rows for a new column, the update makes at least one such edge tight. Follow it. Either the column is free, or we add it and its partner to the tree. Never discard the tree during this search. Write the number of members of a set between vertical bars. Since $\lvert S\rvert=\lvert T\rvert+1$, there is always an unvisited column left to try, and at most $n$ new columns to visit. An already available tight edge means $\Delta=0$ in code; visiting a new column still counts as progress.

Each successful search adds one pair. After $n$ searches we have a tight perfect matching. Section 2 then proves optimality. That's the principle behind the [Hungarian method](https://doi.org/10.1002/nav.3800020109). The [cubic implementation](https://cp-algorithms.com/graph/hungarian-algorithm.html) below maintains the search incrementally.

<details markdown="1">
<summary>Why “Hungarian”? And why do other descriptions draw lines through zeros?</summary>

[Harold Kuhn drew on work by Dénes Kőnig and Jenő Egerváry](https://egres.elte.hu/www/tr-04-14.html). You can see the connection to the line-drawing version in the first stalled search. Draw a line through every row **outside** $S$ and every column **in** $T$: here, row C and column 2. Every zero is covered, because a zero from a reached row to an unvisited column would have let us keep searching.

The uncovered cells lose $\Delta$ and the double-covered cell C-2 gains $\Delta$. Singly covered cells stay put. Read those three cases against the safety table. This is the same arithmetic. The search starts here from one free row, so these particular lines need not be a *minimum* cover in general.

</details>

<details markdown="1">
<summary>Why did the lower bound rise by exactly the step size?</summary>

Each reached row adds $\Delta$ to the bound, each reached column takes $\Delta$ away. The unmatched starting row accounts for the difference:

$$
\Delta D=(\lvert S\rvert-\lvert T\rvert)\Delta=\Delta.
$$

A potential update can improve the bound without adding a pair. An augmenting path adds a pair without changing the bound.

</details>

## 5. How to avoid scanning the whole table again

When A joins B, there are more ways to reach each unused column. We could scan both rows for the cheapest way in. If another row joins, we would scan those same rows yet again. Once we know the smallest slack in a column, adding another row means comparing just its slack against that minimum. For each unreached column $j$, keep just the smallest slack seen so far and the row that supplied it:

$$
b_j=\min_{i\in S}r_{ij}.
$$

When A joins B in the search, the best slack to column 3 changes from $5$ to $\min(5,2)=2$. We only read A's row. When potentials change, **all** these minima fall by the same $\Delta$, so their source rows remain valid. In the code, `best` stores these minima and `via` stores the source rows.

For this search, `best` for columns 1 and 3 evolves as follows. Both reach zero together, but they have different predecessors:

| Reached | 1 | 3 |
|:--|:--|:--|
| B | 2 via B | 5 via B |
| B, A | 2 via B | 2 via A |
| Updated | 0 via B | 0 via A |

What decides which column to visit next? BFS takes the oldest entry in its queue. This implementation picks the unvisited column with the smallest `best`. Like [Dijkstra's algorithm](/posts/A-Star-From-Scratch/), it remembers the best route found to each candidate and improves it when another route turns up. Here `best[j]` measures how much **further** we must adjust the potentials for that column to become reachable. It's not the original cost of hiring person `j`. In particular, a zero means we can continue immediately.

The other two lists answer opposite questions: `owner[j]` is the row using column `j`; `pick[i]` is the column used by row `i`. A value of `-1` means free. A column leads back to its source row via `via`, and that row leads back to its old column via `pick`. That's all we need to retrace a path.

<details markdown="1">
<summary>Python: the complete search and path update</summary>

```python
def hungarian(cost):
    """Nonempty square table of finite integer costs."""
    n = len(cost)
    if not n or any(len(row) != n for row in cost):
        raise ValueError("expected a nonempty square table")
    u, v = list(map(min, cost)), [0] * n
    pick, owner = [-1] * n, [-1] * n

    for root in range(n):
        reached, used = [], [False] * n
        best, via = [float("inf")] * n, [-1] * n
        i = root
        while True:
            reached.append(i)
            # Only the newly reached row can improve best[j].
            for j in range(n):
                if not used[j]:
                    gap = cost[i][j] - u[i] - v[j]
                    if gap < best[j]:
                        best[j], via[j] = gap, i

            # The first index wins a tie.
            fresh = (j for j in range(n) if not used[j])
            j = min(fresh, key=best.__getitem__)
            delta = best[j]
            for r in reached:
                u[r] += delta
            for col in range(n):
                if used[col]:
                    v[col] -= delta
                else:
                    best[col] -= delta

            used[j] = True
            if owner[j] == -1:
                break
            i = owner[j]

        # Walk backward from the free column to the root.
        while j != -1:
            i = via[j]
            old = pick[i]
            pick[i], owner[j] = j, i
            j = old

    return pick, u, v
```

</details>

Each new column costs $O(n)$ work: scan one row, find the minimum, update the lists. At most $n$ columns per search and $n$ searches give **$O(n^3)$ time**. Retracing at most $n$ links once per search fits inside that budget. Apart from the input, the lists use $O(n)$ space.

The check below doesn't need to trust how we found the potentials. It independently checks every inequality and the cost of the answer. [Download the runnable Python file](/assets/code/hungarian.py).

```python
def check(cost):
    p, u, v = hungarian(cost)
    ids = range(len(cost))
    assert sorted(p) == list(ids)
    assert all(u[i] + v[j] <= cost[i][j]
               for i in ids for j in ids)
    total = sum(cost[i][p[i]] for i in ids)
    assert total == sum(u) + sum(v)
    return total

assert check(C) == 5
assert check(C[:2] + [[1, 2, 2]]) == 4
```

## 6. Which dot in the next frame is the same cell?

A team assignment starts with a table. Where do the numbers come from when nobody hands us one?

In **cell tracking**, a microscope takes pictures at regular intervals. Finding the cells in each picture gives us a list of positions, called **detections**. We can number the dots in any one picture from left to right. But if two cells pass each other between pictures, that numbering swaps their names. **Tracking** means keeping the same name attached to the same cell over time.

Take one step of that problem. Assume two cells stay in view, neither divides, and we detect each exactly once in both frames. Each current cell needs one next position and each position can be used once. Those are our jobs and people again: **current cells are rows, new detections are columns.**

Put A at $0$ and B at $10$ along a line. The next picture shows dots at $4$ and $6$. If moving a shorter distance is more plausible, use distance as cost. For A the two costs are $4$ and $6$; for B they are $6$ and $4$. The diagonal wins, $8$ to $12$.

Now look one frame further back. A was at $-6$ and B at $16$. They just moved six units each, toward one another. If they keep moving at that velocity, A will be at $6$ and B at $4$. The same dots now suggest the opposite pairing.

How much of that previous motion should we count on? Multiply it by $\lambda$. Our predictions are $6\lambda$ and $10-6\lambda$. Charge each link the absolute difference between the prediction and the observed position. Start at $\lambda=0$ (predict no movement) and move toward $\lambda=1$ (repeat the last movement). Watch which dot inherits A's name.

{% include interactive/article-lab.html id="assignment-tracks" %}

At $\lambda=5/6$, both predictions are at $5$. Either matching costs $2$. Nothing in this cost table can tell us which cell is which. Past that point the preferred links switch. The optimizer is working correctly on both sides of the switch.

Compare the two endpoints. The columns are still the dots at 4 and 6. Only our predictions changed:

$$
\begin{aligned}
 C(0)&=\begin{pmatrix}4&6\\6&4\end{pmatrix},\\
 C(1)&=\begin{pmatrix}2&0\\0&2\end{pmatrix}.
\end{aligned}
$$

At $\lambda=1$ the off-diagonal choice costs zero. All-zero potentials certify it. They can't certify that A really passed B.

<details markdown="1">
<summary>Wait, couldn't we just sort the positions here?</summary>

Yes. With absolute distance on a line, sort the **predictions** and the detections separately, then pair them in order. In this example the order of the predictions flips at the tie.

Suppose predictions $a\le b$ have been paired out of order with detections $d\ge c$. On the line,

$$
\begin{aligned}
&\lvert a-c\rvert+\lvert b-d\rvert\\
&\quad\le \lvert a-d\rvert+\lvert b-c\rvert.
\end{aligned}
$$

To see why, move a point $x$ from left to right. The difference $\lvert x-c\rvert-\lvert x-d\rvert$ holds steady to the left of $c$, increases between $c$ and $d$, then holds steady again. Its value at $a$ cannot exceed its value at $b$. Rearranging gives the inequality. Swapping adjacent out-of-order partners never increases cost, so sorted order is optimal. There's no such guarantee for an arbitrary table of quotes.

</details>

### What went into the BioHub cost?

In [BioHub Working Note 1](/posts/BioHub-Cell-Tracking-Working-Note-1-Learned-Lineage-Graphs/), a separate optimization first selected a graph of likely cell histories. The later one-to-one linking step could use a cell's previous position from that graph. It also used a model's estimate $q_{ij}$ of the probability that two detections belonged together. Two equally distant candidates could now have different costs.

Write $p_i$ for the current location, $p_i^-$ for its predecessor and $p^{\prime}_j$ for the next detection. For a cell with a predecessor the rule was

$$
\begin{aligned}
\hat p_i &= p_i+\lambda(p_i-p_i^-),\\
C_{ij}&=\lVert p^{\prime}_j-\hat p_i\rVert_2\\
&\quad+0.05\lVert p^{\prime}_j-p_i\rVert_2-\beta q_{ij}.
\end{aligned}
$$

The double bars mean straight-line distance in space. The first term penalizes missing the prediction, the second mildly penalizes long jumps even if predicted, and the last rewards convincing image evidence. The note used $\lambda=0.5$ and $\beta=0.75\,\mu\mathrm{m}$. Since $q_{ij}$ has no units, $\beta$ converts it to a distance. A probability advantage of $0.4$ buys $0.30\,\mu\mathrm{m}$ on that edge. It doesn't automatically win the assignment: the other links may have to change too.

The code uses [SciPy's `linear_sum_assignment`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html), a modified Jonker-Volgenant solver for the same optimization problem. It is not the Python routine above. The note gave implausibly distant pairs a large cost and filtered them afterward. A finite penalty alone cannot forbid a link if a complete assignment would otherwise be impossible.

<details markdown="1">
<summary>What if a cell leaves and another appears?</summary>

Even equal counts don't guarantee continuity. With one old cell and one new detection, a square one-to-one solver has no choice. Add an artificial row for an arrival and an artificial column for an exit.

| | Detection | Exit |
|:--|--:|--:|
| Old cell | 9 | 3 |
| Arrival | 4 | 0 |

Now the solver can link for $9+0$ or end one track and start another for $3+4$. The latter wins. The zero pairs the unused placeholders if a real link is taken. These penalties are modeling choices. For multiple cells, allow enough placeholders for simultaneous arrivals and exits. A rectangular assignment alone still matches the entire smaller side when all costs are finite.

A division is different. One mother has two daughters. A matching that forbids two outgoing links cannot describe that event. The BioHub lineage reconstruction needs additional decisions beyond one-to-one linking.

</details>

## 7. Three small tests of the idea

**A.** A colleague subtracts the minimum of each column as well as each row. Can that change the best complete assignments? What if there is only one job and two people?

<details markdown="1">
<summary>Answer: count how many times each discount is used</summary>

In a square perfect matching, every column discount is used exactly once. The ranking, ties included, survives. For a single row $[2,7]$, subtracting each column minimum gives $[0,0]$. Leaving one column unused means the total discount is no longer fixed.

</details>

**B.** The potentials prove a cost of $5$. Do they prove that the winning plan is unique?

<details markdown="1">
<summary>Answer: inspect the zeros again</summary>

The bound alone says nothing about uniqueness. In the final slack table C must use 3, then A must use 2 and B must use 1. Here the matching is unique. A table of all zeros would admit every permutation.

</details>

**C. Coding challenge.** Complete the test: generate small tables with ties and negative costs. What should you compare if two solvers return different pairs?

<details markdown="1">
<summary>Solution: compare costs and verify the certificate</summary>

```python
from random import Random

rng = Random(17)
for n in range(1, 7):
    for _ in range(20):
        c = [[rng.randint(-3, 5) for j in range(n)]
             for i in range(n)]
        assert check(c) == exhaustive(c)[0]
```

Negative row minima are legal prices. Compare objective values, not permutations.

</details>

## Back to the team

The first table pays B to stay on maintenance. Now suppose the same decision gets made every quarter. Who gets to practice leading a project? Who will look qualified next year?

The sum $1.8$ answers a question about this quarter. It contains no term for what either person learns. In the microscope, a wrong link can be the cheapest link. In the office, the highest-scoring assignment can keep someone from growing. **The certificate proves that we solved the table. We still have to decide what belongs in it.**

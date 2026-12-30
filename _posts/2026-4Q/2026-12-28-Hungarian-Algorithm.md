---
title: "The Hungarian Algorithm: Who Should Get the New Project?"
description: "Every two-person swap raises the cost from 9 to 13. A three-way exchange cuts it to 3. How do we find that assignment and prove that no other one costs less?"
date: 2026-12-28 09:00:00 +0900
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

In [an earlier essay on team assignments](/posts/Organization-Dynamics-and-The-Assignment-Problem-Paradox/), I gave the team two jobs and these scores. Higher is better. Both jobs must be done, each person can take just one, and for now the team's score is the sum.

| Job | A | B |
|:--|--:|--:|
| Maintenance, α | 0.2 | 0.8 |
| New project, β | 1.0 | 1.4 |

B is better at **both** jobs. But moving B from maintenance to the project gains $1.4-1.0=0.4$ on the project and loses $0.8-0.2=0.6$ on maintenance. We need to know where the team would miss B more.

![The highest individual score gives a team total of 1.6. Switching both people gives 1.8.](/assets/img/posts/2026-12-28-assignment/trade.svg)
_The two lines in each assignment have to change together. A alone cannot switch jobs._

Give B the project. How high would B's project score have to be to justify that choice? Try to predict the tie before moving the slider.

{% include interactive/article-lab.html id="assignment-board" %}

At $1.6$ both plans score $1.8$. Above that, B should take the new project. At both $1.4$ and $1.7$, B scores higher on both jobs. What determines the assignment is **which job gives B the larger advantage over A**.

## 1. What if every swap makes things worse?

Draw the jobs on the left, the people on the right, and a line for each possible pairing. This is a **bipartite graph**: its vertices come in two sets, and each edge crosses from one set to the other. A **matching** is a selection of edges with no shared endpoint. A **perfect matching** uses everybody and covers every job.

Picking the biggest available score and crossing out its row and column is a **greedy** strategy. It failed even with two people. But we fixed it with one swap. Here's a tempting algorithm: start with any assignment, swap two people whenever that helps, and stop when no swap helps.

Before testing it, let's put the table in a form we'll also need for cell tracking. Later we'll want short distances, not high scores. Both are **assignment problems**: choose one entry in each row and each column to optimize their sum.

Turn each score $s$ into a cost $M-s$ using the same constant $M$ everywhere. With $n$ jobs, the total becomes $nM$ minus the score. The smallest cost wins. In the original example, $M=1.4$ makes the winning cost $2(1.4)-1.8=1.0$.

Here are three new jobs A, B and C. From now on the **letters name jobs** and the **numbers name people**. Start on the diagonal: A–1, B–2, C–3. Each job costs $3$. Try swapping any two people before looking at the last panel.

![Three assignments for the same jobs: diagonal cost 9, a two-person swap costs 13, a three-person cycle costs 3.](/assets/img/posts/2026-12-28-assignment/cycle.svg)
_A swap replaces two threes with a one and a nine. Rotating all three assignments avoids the nine entirely._

Every swap takes us from $9$ to $13$. Yet A–2, B–3, C–1 costs just $3$. We are at a **local minimum**: nothing in our menu of single swaps helps. The menu is too short. If we now allow three-way moves, how do we know we won't need four?

We could try everything. There are $n$ choices for the first row, $n-1$ for the next, and so on: $10!=3{,}628{,}800$ assignments for ten jobs. One more job and one more person multiply that number by eleven.

### A small problem we can check by hand

For the rest of the algorithm we'll use a table with a different difficulty. Each row has a cheap choice, but two jobs want the same person.

| Job | 1 | 2 | 3 |
|:--|--:|--:|--:|
| A | 4 | 1 | 3 |
| B | 2 | 0 | 5 |
| C | 3 | 2 | 2 |

Write $\pi(i)$ for the column chosen in row $i$. Using every column once makes this list a **permutation**. The cost we want to minimize is

$$
L(\pi)=\sum_{i=1}^{n} C_{i,\pi(i)}.
$$

```python
from itertools import permutations

C = [[4, 1, 3], [2, 0, 5], [3, 2, 2]]

def exhaustive(cost):
    rows = range(len(cost))
    return min((sum(cost[i][p[i]] for i in rows), p)
               for p in permutations(rows))

assert exhaustive(C) == (5, (1, 0, 2))
```

The code tries all six permutations. In general it does $\Theta(n\cdot n!)$ work: $n!$ permutations and $n$ entries to add for each. Keep it as a judge for small tests. Python starts at zero, so the returned tuple means A–2, B–1, C–3 in the table.

Imagine being handed just those three pairs. The bill is $1+2+2=5$. A cheaper pair here or there proves nothing, and we have just seen that trying swaps can fool us. **What would convince you that even a completely different plan cannot cost four?**

## 2. Can we rule out every cheaper plan at once?

Even if everyone could hire the same person, A would still cost at least $1$, B at least $0$, C at least $2$. The sum $3$ is a **lower bound**: no valid plan can cost less. Subtract these minimum costs from their rows to see what each choice costs *extra*.

![Row minima of 1, 0 and 2 leave zeros in column 2 for both A and B.](/assets/img/posts/2026-12-28-assignment/prices.svg)
_A zero means “nothing extra.” A–2 still costs one in the original table._

A and B can both avoid extra cost only by using column 2. They can't share it. One of them must pay at least $2$ extra: look at A–3 and B–1. So every plan costs at least $3+2=5$. Our three pairs cost exactly that. We've proved they're optimal without generating another plan.

This little argument has two very different halves. A valid plan says **we can do it for this much**. A lower bound says **nobody can do it for less than this much**. We can stop when the two numbers meet. But how would a program get the second number without us spotting the conflict for it?

### Turn a fact about a whole plan into a test on one square

Subtracting the same number from *every* entry of one row is useful because every plan pays for that row once. The same trick works for a **column**. Give row $i$ an allowance $u_i$ and column $j$ an allowance $v_j$. These bookkeeping numbers are called **potentials**. They can be negative. To count their sum as an unavoidable part of the bill, impose a test at every square:

$$
u_i+v_j\le C_{ij}.
$$

Start with our row minima, $u=(1,0,2)$, and no column adjustments, $v=(0,0,0)$. At B–1 we have counted zero of the two units. At A–2 we've already counted the full one.

The part of a cell's cost we have not counted yet is the **reduced cost**, also called **slack**:

$$
r_{ij}=C_{ij}-u_i-v_j\ge 0.
$$

For instance, choosing A–2, B–1, C–3 leaves $0+2+0$ uncounted. Put the bill back together. The first part is identical for every complete plan because each row and column appears exactly once:

$$
\begin{aligned}
D &= \sum_i u_i+\sum_j v_j,\\
L(\pi)&=D+\sum_i r_{i,\pi(i)}\ge D.
\end{aligned}
$$

When a cell has zero slack, call its edge **tight**. If we can pick one tight choice per row and column, the last sum vanishes. Our plan then hits the lower bound. A matching and a set of potentials that pass this test are an **optimality certificate**.

For now the plan costs $5$, but the bound is only $3$. We need to account for two more units **without changing a single original cost**.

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

Multiply each price inequality by $x_{ij}$ and sum. Each tag again gets total weight one, so even a fractional plan costs at least $D$. Maximizing $D$ over allowed tags is the **dual** problem. Once a whole matching reaches that bound, splitting the jobs cannot improve it. The argument needs no general theorem about linear programs.

</details>

## 3. When two jobs compete for one person

Forget the answer from the exhaustive search. We'll construct the matching and its certificate together. Start with the same row minima and an empty matching. Allow only tight edges. Assign A to 2. B's only tight edge also goes to 2.

It would be a mistake to cross out 2 forever. Could A move? Start from B, follow tight edges to columns and, from each occupied column, follow its current match **back** to its row. These alternating steps make a search tree. So far we have reached rows $S=\lbrace B,A\rbrace$ and columns $T=\lbrace 2\rbrace$. C has nothing to do with the conflict yet.

Why adjust two rows instead of one? Raising B's allowance alone would immediately overcharge B–2, which costs zero. We could offset that by lowering column 2's allowance. But then our existing choice A–2 would no longer be tight. Raising A's allowance too keeps **both** cells exactly balanced.

Two increases, one decrease. If each change has size $d$, the bound rises by $d$. Which cell will stop us from raising it indefinitely? Try $d=1$ and then $d=3$. Watch the original bill and the remaining slack separately.

{% include interactive/article-lab.html id="assignment-proof" %}

At $d=1$ the bill is still $5=4+1$. At $d=3$ the alleged bound is six, above a plan we can already afford for five. Look at the negative entries A–3 and B–1: the bookkeeping rule failed there. The four relevant entries before any change were:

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

The longer route $B\to2\to A\to3$ is an **augmenting path**. It starts at a free row and ends at a free column. Remove the old matched edges on the path, then install the other edges. Every interior vertex loses one partner and gains one. Both endpoints gain a partner. The matching grows by exactly one, and every new pair is tight.

Our tie rule visits the lowest numbered column first, so B takes 1. C can take 3 for no extra cost. All three selected entries are now zero **in the slack table**. Their original costs add to $1+2+2=5$, exactly the bound.

Try changing C–1 from $3$ to $1$ below. Now the last row wants the column B took. Predict who has to move before stepping through the last search.

{% include interactive/article-lab.html id="assignment-trace" %}

With the change, follow $C\to1\to B\to2\to A\to3$. Two earlier decisions are undone in one search. The result is C–1, B–2, A–3, costing $1+0+3=4$. Freezing either earlier assignment would have hidden that solution.

Here is the difference from the failed swap strategy. We do **not** require each isolated reassignment to improve a complete plan. We build one path to a vacancy, then change all its links together. And if there is no path yet, the failed search itself tells us exactly which prices we can change.

## 4. Why it always finishes with an optimum

With more rows, reaching another occupied column need not end the search. Keep the same two sets: $S$ contains the rows we can reach this time, and $T$ the occupied columns we have already visited. The rule is short:

1. Start at one unmatched row. Follow a tight edge to an unvisited column if one exists from **any** reached row.
2. If the column is occupied, include its owner and continue. If it's free, flip the path and start the next search.
3. If there is no such edge, make the price update from Section 3 on the whole tree and continue the **same** search.

For a complete square table of finite costs, we must show the price update is safe and that we cannot get stuck.

**Safety.** Look at the changes to slack, not the original costs. A raised row tag subtracts $\Delta$ from slack. A lowered column tag adds it back.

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

The uncovered cells lose $\Delta$ and the double-covered cell C–2 gains $\Delta$. Singly covered cells stay put. Read those three cases against the safety table. This is the same arithmetic. The search starts here from one free row, so these particular lines need not be a *minimum* cover in general.

</details>

<details markdown="1">
<summary>Why did the lower bound rise by exactly the step size?</summary>

Each reached row adds $\Delta$ to the bound, each reached column takes $\Delta$ away. The unmatched starting row accounts for the difference:

$$
\Delta D=(\lvert S\rvert-\lvert T\rvert)\Delta=\Delta.
$$

A price update can improve the bound without adding a pair. An augmenting path adds a pair without changing the bound.

</details>

## 5. How to avoid scanning the whole table again

Scanning the entire table after each step would waste work. For each unreached column $j$, keep just the smallest slack seen so far and the row that supplied it:

$$
b_j=\min_{i\in S}r_{ij}.
$$

When A joins B in the search, the best slack to column 3 changes from $5$ to $\min(5,2)=2$. We only read A's row. When prices change, **all** these minima fall by the same $\Delta$, so their source rows remain valid. In the code, `best` stores these minima and `via` stores the source rows.

For this search, `best` for columns 1 and 3 evolves as follows. Both reach zero together, but they have different predecessors:

| Reached | 1 | 3 |
|:--|:--|:--|
| B | 2 via B | 5 via B |
| B, A | 2 via B | 2 via A |
| Updated | 0 via B | 0 via A |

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

The check below doesn't need to trust how we found the prices. It independently checks every inequality and the cost of the answer. [Download the runnable Python file](/assets/code/hungarian.py).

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

## 6. Can the cheapest link belong to the wrong cell?

A microscope gives us two frames, not name tags. Suppose we detected two cells at positions $0$ and $10$ on a line. In the next frame we detect cells at $4$ and $6$. Assume, just for this pair of frames, that nobody divided, arrived, disappeared or went undetected.

The shortest total distance pairs $0\to4$ and $10\to6$ for a cost of $8$ rather than $12$. But what if the cells just moved toward each other by six units each in the preceding interval? Keeping that velocity predicts positions $6$ and $4$. Now the opposite pairing costs zero **in prediction error**.

Use a fraction $\lambda$ of the previous displacement. Predictions are $6\lambda$ and $10-6\lambda$. The cost of a link is the absolute difference between prediction and detection. Watch the identities, not just the total.

{% include interactive/article-lab.html id="assignment-tracks" %}

At $\lambda=5/6$, both predictions are at $5$. Either matching costs $2$. Nothing in this cost table can tell us which cell is which. Past that point the preferred links switch. The optimizer is working correctly on both sides of the switch.

Replace the job names with current cells and the people with detections. At $\lambda=1$, the two rows predict 6 and 4 respectively. With columns ordered 4, 6 the table is now

$$
C=\begin{pmatrix}2&0\\0&2\end{pmatrix}.
$$

The off-diagonal choice costs zero. We can certify it with all potentials equal to zero. But that certificate says **nothing** about whether the cells really passed each other.

In [BioHub Working Note 1](/posts/BioHub-Cell-Tracking-Working-Note-1-Learned-Lineage-Graphs/), the linking step also had a learned estimate $q_{ij}$ of how likely a link was. Write $p_i$ for the current location, $p_i^-$ for its predecessor and $p^{\prime}_j$ for the next detection. For a track with a predecessor, the rule was

$$
\begin{aligned}
\hat p_i &= p_i+\lambda(p_i-p_i^-),\\
C_{ij}&=\lVert p^{\prime}_j-\hat p_i\rVert_2\\
&\quad+0.05\lVert p^{\prime}_j-p_i\rVert_2-\beta q_{ij}.
\end{aligned}
$$

The double bars mean straight-line distance in space. The first term penalizes missing the prediction, the second mildly penalizes long jumps even if predicted, and the last rewards convincing image evidence. The note used $\lambda=0.5$ and $\beta=0.75\,\mu\mathrm{m}$. Since $q_{ij}$ has no units, $\beta$ converts it to a distance. A probability advantage of $0.4$ buys $0.30\,\mu\mathrm{m}$ on that edge. It doesn't automatically win the assignment: the other links may have to change too.

The code uses [SciPy's `linear_sum_assignment`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html), a modified Jonker–Volgenant solver for the same optimization problem. It is not the Python routine above. The note gave implausibly distant pairs a large cost and filtered them afterward. A finite penalty alone cannot forbid a link if a complete assignment would otherwise be impossible.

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

**B.** The price tags prove a cost of $5$. Do they prove that the winning plan is unique?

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

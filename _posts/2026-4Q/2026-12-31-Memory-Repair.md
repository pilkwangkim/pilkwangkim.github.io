---
title: "Memory Repair: How Chips Survive Defective Bits"
description: "Two memories each have four bad bits. One spare row and one spare column can repair only one of the memories. Can ECC save the other?"
date: 2026-12-29 09:00:00 +0900
published: true
categories: [Engineering, VLSI]
tags: [dtco, sram, algorithms, ecc, graph-theory, memory-repair, redundancy, reliability, yield]
topic: dtco
lang: en
translation_key: memory-repair
math: true
interactive: memory-repair
pin: false
image:
  path: /assets/img/posts/memory-repair/cover.webp
  alt: "Replacing the same row and column bypasses every failed cell on the left but misses one on the right."
  width: 2160
  height: 1215
  fit: contain
  hide_caption: true
---

One way to sharpen horizontal edges in a camera image is to amplify the brightness difference between each pixel and the one just above it. By the time the new pixel arrives, the camera has already read the previous line. So it keeps a copy of that line in a small memory called a **line buffer**.

At the factory, a test writes 0 to one bit of the buffer and reads back 1. Run the test again and the very same bit fails.

The same bit stores part of a different pixel on every new line. A test pattern that happens to agree with the faulty bit will read back correctly. The next pixel may need the opposite value. As long as the camera relies on that bit, we cannot promise to store every pixel correctly.

Would you throw away the camera chip?

Picture the memory as a grid of **cells**, each holding one bit. A horizontal line of cells is a **row**; a vertical one is a **column**. If the designer included a spare row and a way to select it, the chip can use it in place of the faulty row. The camera keeps using the same addresses. The defective cell stays on the chip but no longer stores any part of a pixel.

Now suppose **four** cells fail. The chip has **one spare row and one spare column**. Look at the two arrays on the cover. The same blue row and orange column cover all four crosses on the left but miss one on the right. Could a different choice save the second array too?

## I. How many memories need repair?

### 1. One bad bit per million

How often will the factory face this decision? Take the [camera's SRAM](/posts/DTCO-07-Yield-SRAM-and-Design-Search/#unit-22). SRAM holds its data while powered, without periodic rewrites. Suppose this one has **1 Mibit**, or $N=2^{20}=1{,}048{,}576$ usable bits.

Assume each cell independently fails a specified manufacturing test with probability $p=10^{-6}$. All other circuits work. One per million is an **average**, not one failure in every memory.

One cell passes with probability $1-p$. Without repair or error correction, the whole grid (the **array**) passes only if every cell passes. Independence lets us multiply those probabilities:

$$
Y_0=(1-p)^N \approx 0.350436.
$$

The **array yield** is about **35%**: that's the share of manufactured arrays we expect to pass. It doesn't mean the camera gets the right answer on 35% of reads. One camera might read the same bad cell on every frame.

What about the other 65%? An array with one bad bit and an array with a thousand both fail. To decide how many spares to include, we need to tell them apart.

### 2. Open the reject bin

Let $K$ count failing cells in one array. Pick a particular cell. The probability that it alone fails is $p(1-p)^{N-1}$: one failure, all other cells good. Any of the $N$ cells could be that one, so the probability of exactly one failure is $Np(1-p)^{N-1}$, about 36.75%. **More arrays have exactly one failure than none.**

![Distribution of the number of failing cells in a 1 Mibit array, split into zero, one, two and at least three.](/assets/img/posts/memory-repair/01.svg)
_Among 1,000 arrays we'd expect about 350 with no failures, 367 with one, 193 with two and 89 with more. Each count is rounded independently._

<div class="mr-lab tex2jax_ignore" data-local-editor-skip data-mr="1" lang="en"></div>

Each square is a whole array, not a cell. Keep the failure probability at 1 ppm (one part per million) and double the capacity. Both halves must pass independently, so the clean fraction falls from about 35% to $0.35^2\approx12\%$. Draw another sample. The counts fluctuate even though the probabilities haven't changed.

<details markdown="1">
<summary>Why an average of one failure doesn't mean one in every array</summary>

There are $\binom Nk$ ways to choose $k$ faulty cells from $N$. For each choice the same product appears: one factor $p$ per failure, one factor $1-p$ per good cell. The choices are mutually exclusive, so their probabilities add. This is the binomial distribution:

$$
P(K=k)=\binom Nk p^k(1-p)^{N-k}.
$$

Each bit contributes one to the count with probability $p$, so the mean is $Np=1.048576$. For small $p$, $\ln(1-p)\approx-p$, giving $Y_0\approx e^{-Np}$. More generally, when $N$ grows and $p$ decreases with $\lambda=Np$ fixed, the binomial probabilities approach $e^{-\lambda}\lambda^k/k!$ (the Poisson distribution).

```python
from math import exp, log1p

N, p = 2**20, 1e-6
p0 = exp(N * log1p(-p))         # log1p(x) evaluates log(1+x)
p1 = p0 * N * p / (1 - p)
p2 = p1 * (N - 1) * p / (2 * (1 - p))
print(p0, p1, p2, 1 - p0 - p1 - p2)
```

</details>

Assume the spares work, including the cell where they cross, and that each spare can replace any line of its own kind in this array. A spare row can bypass a single failure anywhere. With a spare column as well, **any two** failures are repairable: take the row of the first and the column of the second. If they share a line, one spare even goes unused.

Add the first three bars. $P(K\le2)\approx91.06\%$ is a **lower bound** on yield with those spares. It leaves out every larger pattern, even four failures on a single row.

If just one cell fails, replacing an entire row also retires many perfectly good cells. A single spare cell would seem more economical. But how would we select it on just the right reads and writes?

## II. What the chip actually replaces

### 3. One cell stores a bit. What selects a whole row?

A cell has two jobs: remember a bit when left alone, and exchange it with the rest of the circuit when selected. Start with storage. An **inverter** outputs a low voltage for a high input and a high voltage for a low input.

Connect two inverters in a loop. If node $Q$ is high, the other node $\overline Q$ is low. That low voltage feeds back to keep $Q$ high. The reverse state, low on the first node and high on the second, is stable too. Those two states store one bit.

In a **6T SRAM cell**, four transistors form the two inverters. The other two are **access transistors**. Their gates share a control wire called the **wordline** (WL). A high WL selects the cell; a low WL isolates its two **storage nodes** from the vertical **bitlines**, BL and BLB.

We label $\overline Q$ as QB. The left bitline, BL, connects to Q. The right one, BLB, connects to QB. The final B means “bar.” To write, drive one bitline high and the other low. To read, first charge both bitlines high. This preparation is called **precharge**.

Start with Q high. Try **Write 0**, then **Read**. Now try **Write 1** and read again. Which bitline starts to fall? Each command runs a complete cycle. The buttons below the traces replay its stages without changing the stored bit. The triangles with a circle at the tip are inverters.

![Two inverters drive each other's inputs. The same WL drives the gates of the two access transistors between the storage nodes and the bitlines.](/assets/img/posts/memory-repair/02.svg)
_Each triangle with a small circle is an inverter. To read $Q=1$, first charge both bitlines high. When WL goes high, the line on the right starts to discharge through the low side of the cell. The left line stays high._

<div class="mr-lab tex2jax_ignore" data-local-editor-skip id="repair-sram" lang="en" hidden></div>

Here the supply voltage is $V_{\rm DD}=1.0\,\mathrm{V}$ and ground is $0\,\mathrm{V}$. The traces for Q and QB show **logic values**, not their exact voltages.

**Read.** After precharge, the circuit that charged the bitlines releases them. Suppose Q is low. Raising WL gives BL a path to ground through the access transistor and the pull-down transistor that holds Q low. BL drops slightly while BLB stays high. With Q high, **BLB** drops instead. A **sense amplifier** compares the two voltages to recover the bit.

Why doesn’t the charged bitline overwrite the low node? The voltage at the low node can rise briefly during a read. In a stable cell, the pull-down is strong enough relative to the access transistor to keep the feedback loop from switching states.

**Write.** The **write driver** sets BL to the intended level and BLB to its opposite before WL rises. Suppose Q is high and we want it low. When WL rises, current flows from Q through the access transistor to BL. The inverter’s pull-up transistor still supplies current to Q. For the voltage at Q to fall, more current must leave the node than enters it. Once Q falls far enough, feedback completes the change. Lowering WL isolates the cell, which now holds the new value. [SRAM read and write circuits](https://pages.hmc.edu/harris/class/e158/01/lect11.pdf)

Along a row, one wordline selects all the cells together. Each cell has its own bitline pair within that row. Down a column, cells share a bitline pair. If two selected cells tried to put opposite values on that same pair, which one would we read? This array selects just one row at a time.

![Address 01 selects R2 across eight columns. The fifth lane connects the cell in R2 to data bit D5.](/assets/img/posts/memory-repair/03.svg)
_On this $4\times8$ array the addresses `00`, `01`, `10` and `11` select R1 through R4 in order. Each vertical pair carries one bit._

A **row decoder** turns the two address bits into one active wordline. At address `01` all eight bits on R2 travel together as one **word**. Its fifth bit, D5, comes from (R2, C5).

Suppose the cell at (R2, C5) fails. C5 carries D5 for every row, and selecting R2 connects all eight cells in that row to their respective wire pairs. Redirecting just that cell would require making an exception for a specific combination of row and column. The circuit here redirects one of the two shared connections instead.

### 4. Same address, different transistors

**Row repair.** Store `01` as the address to replace. On every access compare the requested address with the stored one. On a match, suppress R2 and enable a **spare row** instead. The other addresses still select their original rows.

![A comparison with 01 disables the normal R2 wordline and activates the spare wordline on the same columns.](/assets/img/posts/memory-repair/04.svg)
_The bitlines stay put. All eight bits at `01` now use different cells, including the seven that worked._

**Column repair.** Keep the row decoder. Add a spare bitline pair with a good cell on each row. A selector, or **multiplexer** (mux), can source D5 from that spare lane. Writes to D5 must reach it too. Changing only the read path would fetch data that was never written there.

![The D5 read path and write path both use the spare column in place of C5.](/assets/img/posts/memory-repair/05.svg)
_The same wordline still selects the row, including the cell on C5. The change is at the column I/O. At every address, D5 now uses the spare column SC. The symbol combines the read mux and write steering. Only the nearby lanes are shown; SC is drawn beside C5 here and at the far right in the lab._

<div class="mr-lab tex2jax_ignore" data-local-editor-skip data-mr="2" lang="en"></div>

At the default address, the lab writes `01100110` to `01` and reads a 1 at the fifth position. Set that bit to 1 yourself. Now the read matches without any repair. Set it back to 0, try each repair separately, and change the address to `00`. Which spare is still in use?

With row repair, only `01` uses the spare. With column repair, every address uses the spare column. Select both at `01` and look at the bottom-right cell. That's where bit five goes when **both** coordinates change.

Each change starts a **new write and read**. A remap doesn't copy existing data into a spare. Repairing a running system could also require saving or reconstructing the old data.

Our small array has one word per row, working spare cells including the intersection of the two spares, and selectors that can bypass any one row and any one column. Larger memories can select just part of a row per access. An implementation may replace a group of columns or an entire I/O lane, and a spare may reach only one local array. [An example of I/O redundancy](https://blogs.sw.siemens.com/eda-support/2026/08/04/abracadabra-using-tessent-magic-to-repair-non-repairable-memories/)

### 5. How does the factory find the failing address?

The lab just showed a trap: a bad cell can pass a test. A **stuck-at-1** cell reads 1 even if we tried to store 0. At the factory, before any customer data needs preserving, we can try both values. Write 0 (`w0`), read expecting 0 (`r0`), then repeat with 1 (`w1`, `r1`).

![A stuck-at-1 cell fails the read after writing 0. The failing coordinate is used to select a replacement, followed by another test.](/assets/img/posts/memory-repair/06.svg)
_The fail map shows just the area around R2, C5. The first test identifies the failing position. After remapping, repeat both write/read pairs on the replacement._

The **memory built-in self-test** (MBIST) circuit writes known patterns to successive addresses and compares each read with the value it wrote. Mark every mismatch in a grid and you have a **fail map**. A single bad shared line can create many marks. The map tells us where reads failed, not how many physical defects caused them.

**Redundancy analysis** answers the next question: which lines should we replace? On-chip logic that makes this choice is called BIRA (built-in redundancy analysis). The built-in self-repair (BISR) system can then apply the mapping. One design stores the choices in programmable fuses so they survive power loss. The chip loads them at power-up. Production test checks the remapped memory again. [Tessent MemoryBIST](https://static.sw.cdn.siemens.com/siemens-disw-assets/public/81225/en-US/Siemens-SW-Embedded-memory-self-test-repair-and-debug-Tessent-MemoryBIST-FS-81225-C1)

<details markdown="1">
<summary>Why test more than a word filled with 0 and another filled with 1?</summary>

A **transition fault** can stop a cell from switching in one direction. A **coupling fault** can make a write to one address disturb another. If we overwrite the victim before checking it, the evidence can disappear.

A March test visits addresses in a specified order and performs a sequence at each address. For example, initialize all bits to 0, then visit addresses in increasing order, reading 0 before writing 1 at each address. If writing the first address flips the next one, that next read catches it. To test for the same disturbance in the opposite direction, initialize the array again and run that pass in descending address order. A full test needs more passes and, for words, patterns that exercise bits within a word. [March C-minus and its fault models](https://onlinedocs.microchip.com/oxy/GUID-D1946615-13DB-429F-8835-9FD61AEECC58-en-US-1/GUID-58171B11-CBE8-45BA-9D76-C57C942F4352.html)

Repeat under the required voltage, temperature and timing conditions. A marginal cell may fail only at low supply voltage. Calling every mark a permanently stuck cell would miss that distinction.

</details>

## III. Four faults, two spares

### 6. Can you save both arrays?

Here are the two memories from the cover. Both have one spare of each kind. The test found faults at (R1, C1), (R1, C5) and (R2, C1) on both. Only the fourth mark moves: from (R1, C6) on A to (R2, C5) on B.

![Map A has three marks on R1 and two on C1. Map B has all four corners of a rectangle.](/assets/img/posts/memory-repair/07.svg)
_Replace R1 and C1 on both arrays. Only B still uses a defective cell, at (R2, C5)._

On A, replacing R1 bypasses three faults. C1 bypasses the remaining one. The bad cell at their intersection is gone from the addressable array too, but we don't count it twice.

Keep **Spares only** selected for now. The other setting allows the read circuit to correct a wrong bit. On **Map A**, tap R1 and C1. Now switch to **Map B**. The selected lines stay put. Where did the uncovered cross appear? Try a different pair, then use **Solve** to see the fewest faults that can remain. You can also tap individual cells to draw your own map.

<div class="mr-lab tex2jax_ignore" data-local-editor-skip data-mr="3" lang="en"></div>

On B, whichever row we replace, at least one of the two faulty rows remains. It still has marks in **two different columns**. One spare column can't cover both.

Try two spare rows and no spare columns. Both rows can go. Two columns alone would work too. We had enough spares in total, just not the right kinds.

### 7. The busiest row can be the wrong one

For B, any first move leaves a problem. How do we tell that from a **bad first move** on an array we could have saved?

Consider a separate case: seven faults in a smaller array, one spare row and three spare columns. A spare can bypass several faults at once. If we spend it on the busiest line, we leave the fewest marks for the other spares. That is the appeal of a **greedy** rule that always takes the line with the most remaining faults. No tie here: R1 has three faults; every other line has at most two.

![Removing R1 leaves faults in all four columns. Removing R2 instead leaves faults only in columns C1, C2 and C3.](/assets/img/posts/memory-repair/08.svg)
_Left: Replacing R1 bypasses three faults immediately. Right: R2 eliminates the only fault in C4._

After choosing R1 there are no spare rows left. R2 needs C1 and C4; R3 needs C2 and C3. Four columns, three spares. Pick R2 instead and all the faults on R3 share columns with the ones on R1. C1, C2 and C3 finish the job.

One shortcut **is** safe. Go back to map A: R1 has three marks and there's only one spare column. If we skip R1, we'd need three columns. So R1 is compulsory.

A **must-repair row** has more distinct faulty columns left than there are spare columns left. Swap rows and columns to find compulsory columns. Recount after every choice. [The must-repair rule and its use after each move](https://www.iti.uni-stuttgart.de/fileadmin/rami/files/publications/2007/ETS_OehleHW2007.pdf#page=2)

Back on the seven-fault map, R1 has three marks and there are **three** spare columns. Equality doesn't force a move. In fact, we've just seen why taking R1 fails. But look down C1 instead. Can we leave it in service?

In Sudoku you can rule out a digit by asking what would have to go in the other squares. Here, suppose we **don't** replace C1. To bypass (R1, C1) and (R2, C1), we'd have to replace both R1 and R2. We have only one row spare. So every solution must include C1. It isn't the busiest line. It's a line we cannot afford to keep.

### 8. From a fail map to a vertex cover

A busy fail map can hide a simple fact: **each mark lies on two lines, and we must replace at least one of them**. For (R1, C5) we can replace R1, C5 or both. Draw a line joining these two names. Repeat for every mark.

Each name is a **vertex**, each line an **edge**. The graph is **bipartite** because every edge connects a row to a column, never two rows or two columns. Here's the translation for the four faults on A. We omit healthy lines and reorder the columns without changing their names.

![The four marked cells of A become four edges. Every edge touches either R1 or C1.](/assets/img/posts/memory-repair/09.svg)
_The circled cross at (R1, C5) becomes the purple edge. Circles are rows, squares are columns. Every edge touches a filled vertex, R1 or C1._

Choose vertices so that every edge has at least one chosen end. That's a **vertex cover**. Our repair must also respect the two spare limits.

Lab 04 returns to the seven faults in Section 7, with one spare row and three spare columns. Advance **Greedy** to the last step. Switch to **Exact** without changing the step. Both plans spend the same number of spares. Which edge does the first plan miss?

Now try **Deduction**. Select R1 to inspect it, then C1. The highlighted edges show which other lines would be needed if you kept that line. You can replace a line only when the count proves it's necessary. Can you finish without guessing?

<div class="mr-lab tex2jax_ignore" data-local-editor-skip id="repair-deduction" data-mr="4" lang="en"></div>

<details markdown="1">
<summary>One deduction at a time: what forces the last move?</summary>

C1 needs two rows if kept. So do C2 and C3: each has a mark on R1 and another on R3. Replace those three columns. Now only (R2, C4) remains. Either endpoint could cover it, but all three column spares are in use. That forces R2.

This is one valid order, not the only one. A line may become compulsory halfway through. Recount after each move. If no line is forced, that alone doesn't prove failure. With just one fault and one spare of each kind, neither line is forced and either would work.

</details>

<details markdown="1">
<summary>The entire repair rule as three constraints</summary>

For row $i$ and column $j$, set $x_i$ and $y_j$ to 1 if the corresponding line is replaced, 0 otherwise. Write $F$ for the set of failing coordinates, and $s_R,s_C$ for the available spare counts.

$$
x_i+y_j\ge 1\qquad ((i,j)\in F)
$$

$$
\sum_i x_i\le s_R,\qquad \sum_j y_j\le s_C.
$$

The first condition is an inclusive “or”. Replacing both is allowed. The last two conditions forbid turning an unused column into a row. If a spare replaces a group, vertices must represent the actual replaceable units.

</details>

### 9. What a matching can prove

A cover tells us what to replace. Can we also tell when **no** replacement plan can work? Look for faults with no row or column in common. Each one needs a different spare.

In a graph, a set of edges with no common endpoints is a **matching**. In the [Hungarian algorithm](/posts/Hungarian-Algorithm/) we match workers to jobs without reusing either. Here we match rows to columns to prove how many spare lines we need, not to choose the replacements themselves.

Three such faults would rule out a repair with two spares immediately. Now look at A and B from the cover. Both contain (R1, C5) and (R2, C1). They share neither a row nor a column. Can we find a third?

![Both A and B admit the disjoint edges R1 to C5 and R2 to C1. A has a mixed cover; B has a two-row cover.](/assets/img/posts/memory-repair/10.svg)
_The two thick green edges form a matching. The filled vertices show a cover. No third edge can join the matching because both faulty rows are already paired._

Two disjoint edges prove that we need at least two lines. The two filled vertices prove that two can suffice. **Kőnig's theorem** makes this true for every bipartite graph: the maximum matching size equals the minimum vertex cover size.

The theorem counts lines **in total**. It doesn't promise one of each. A can use R1 and C1. B can use R1 and R2, but it cannot use one row and one column.

<details markdown="1">
<summary>Why the matching bound is exact when spare types are unrestricted</summary>

Start with a maximum matching. From every unmatched row, trace edges not in the matching to columns, then matched edges back to rows. Keep going as long as new vertices are reachable.

A reached column cannot be unmatched. Otherwise the path to it alternates unmatched and matched edges, starting and ending unmatched. Exchange the two kinds along the path. Each internal vertex still has one partner and both ends gain one, contradicting the assumption that we started with a maximum matching.

Select all **unreached rows** and **reached columns**. Any edge out of a reached row ends at a reached column: either we can traverse it, or it's the matching edge by which we arrived. Every edge therefore touches a selection.

Each matched pair has either both endpoints reached or neither, so exactly one endpoint is selected. No unmatched vertex is selected. This cover is as small as the lower bound. [MIT matching notes](https://math.mit.edu/~goemans/18433S07/matching-notes.pdf)

</details>

### 10. Try the rows. The columns follow.

We still need a way to check the row and column limits separately. Here's a shortcut: once we decide which rows to replace, **every column with a remaining fault is compulsory**. Count those columns, not the marks.

For A and B we have one spare of each kind. Only R1 and R2 have faults. That leaves three useful choices: take no row, take R1, or take R2. We include “no row” because a column alone can sometimes do the job.

![Trying no row, R1 and R2 leaves two required columns on B every time. On A, replacing R1 leaves only C1.](/assets/img/posts/memory-repair/row-choices.svg)
_Read downward. Blue is the row we take. Each orange column still contains a red mark. A stops as soon as just one column is needed. B never gets below two._

In the Python code, `take` holds the selected rows. The set `need` counts a column only once even if several faults share it. The limits are `sr` and `sc`. The function returns the first pair of sets that fits, or `None` if no pair works.

```python
from itertools import combinations

def repair(faults, sr, sc):
    faults = set(faults)
    rows = sorted({r for r, c in faults})
    for k in range(min(sr, len(rows)) + 1):
        for choice in combinations(rows, k):
            take = set(choice)
            need = {c for r, c in faults if r not in take}
            if len(need) <= sc:
                return take, need
    return None

A = {(1, 1), (1, 5), (1, 6), (2, 1)}
B = A - {(1, 6)} | {(2, 5)}
assert repair(A, 1, 1) == ({1}, {1})
assert repair(B, 1, 1) is None
```

Why trust a failure report? Removing a healthy row never helps in this model. Every useful choice of rows occurs in the loop. For each, `need` is both necessary and sufficient: every remaining mark forces its column, and those columns remove all remaining marks.

<details markdown="1">
<summary>When to branch instead of enumerating</summary>

For $m$ faulty rows the loop tries at most $\sum_{k=0}^{\min(m,s_R)}\binom{m}{k}$ subsets. Each scan costs $O(1+\lvert F\rvert)$ on average with hash sets. For one spare row that's just $m+1$ scans, even with a million healthy cells elsewhere.

For a different search, pick an uncovered edge. Try its row in one branch and its column in the other, spending one spare and deleting all incident edges. Skip a branch only if it needs a spare of a type already exhausted. At depth at most $s_R+s_C$ this gives at most $2^{s_R+s_C}$ leaves. Force must-repair lines first, reject if a matching exceeds the remaining total, and cache repeated sets of remaining faults and budgets.

![Both branches fail: replacing R1 forces two columns and replacing C1 forces two rows.](/assets/img/posts/memory-repair/11.svg)
_Every solution must bypass (R1, C1) in at least one of these two ways. Both exceed a budget, so B cannot be repaired with one spare of each type._

The general decision problem with separate, variable budgets is [NP-complete](https://web.eecs.umich.edu/~mazum/PAPERS-MAZUM/BISR-mem-layout.pdf). Checking a proposed repair is easy. No algorithm is known that always decides feasibility in time polynomial in the size of this general input. Small spare budgets are a very different matter. An on-chip analyzer also has limits on how many failing addresses it can store and how long test can run. An early stop without a solution is not a proof of impossibility.

</details>

[Download the Python notebook](/assets/notebooks/memory-repair.ipynb) to compare both searches with brute force on all 512 fail maps of a $3\times3$ array, each with 16 pairs of spare limits.

So B fails the factory's original requirement: **every address must read back exactly what was written, before correction**. What if the camera only needs the right pixel at the output?

## IV. Can we use the cell we couldn't replace?

### 11. A bad cell need not give a bad read

For B, take R1 and C1. That leaves just (R2, C5) in use despite its fault. Suppose it always reads 1. Put the factory test pattern aside for a moment. **When the camera reads R2, it no longer has a copy of what it wrote.**

![Two writes to the same row. A fifth bit of 1 reads correctly. A fifth bit of 0 reads as 1.](/assets/img/posts/memory-repair/12.svg)
_The location of the defect is fixed. Whether the value is wrong depends on the data._

Suppose we wrote `01100110` and got `01101110` back. Can we tell from the read alone that anything went wrong?

No. Writing `01101110` would give **exactly the same read**. Even knowing which cell is stuck doesn't tell us which value we meant to store there.

So far every eight-bit string has been legal. What if we deliberately leave some strings unused, so that a read can contradict itself?

### 12. How three checks can point to one bit

Try one rule: reserve a **parity bit** so that the total number of bits set to 1 is even. Flipping any one bit makes the count odd. That tells us **something changed**, but the count becomes odd whichever bit flipped. It can't tell us **which one**.

Now check several **overlapping groups** instead. Give each position a different combination of groups. A single error will then leave a different pattern of failed checks at each position. This is the idea behind the [Hamming code](/posts/Error-Correcting-Codes-From-Scratch/).

Keep eight cells, but store only **four data bits**. The other four bits check the data. This is an **error-correcting code** (ECC). The data and check bits together form a **codeword**. Our camera can now store only half as many data bits in this array. To keep the same number of pixels at the same precision, we'd have to provide twice the storage with this particular code.

Number the positions from the left. Write `1011` into positions 3, 5, 6 and 7. For the first seven positions, use the binary digits of the position number to decide which checks include it. For example, $5=101_2$, so position 5 belongs to groups 1 and 4 but not 2.

**Why reserve positions 1, 2 and 4?** Their binary labels are `001`, `010` and `100`. Each belongs to just one group. We can set bit 1 to make its group even without changing the counts in groups 2 and 4, and do the same for the other two. Set bit 8 last to make the entire word even.

Look down each column of dots below. Every column has its own pattern. Ignore the bottom row for now.

![The group matrix shows which positions each check includes. Position 5 has dots in rows 1 and 4 and in the overall check.](/assets/img/posts/memory-repair/13.svg)
_Each dot means “include this bit.” Read across to check a group, down to find which checks a bit can change. The overall check includes every bit._

**Before writing**, make each group even. Group 1 covers positions 1, 3, 5 and 7. The last three contain `101`, already two bits set to 1, so position 1 gets 0. In groups 2 and 4 the data are `111` and `011`, so their check bits are 1 and 0. The whole pattern is already even, so the last bit is 0. We store `01100110`.

**On a read**, the ECC decoder gets only the eight bits, not the factory's fail map or the original data. For `01101110`, checks 1 and 4 fail. Add the labels of the failed group checks: $1+4=5$. This number is the **syndrome**. The overall check is separate.

A single flip at position 5 would make groups 1 and 4 odd and change the overall parity as well. Before reversing it we need to know whether a single flip is the only explanation. This decoder guarantees **correction of one wrong bit and detection of two** per codeword. That's a limit on the guarantee, not a law of the hardware. Suppose at most two bits are wrong. Zero or two flips preserve even parity. The eight bits we read have odd parity, so exactly one bit is wrong. The syndrome now tells us which one. Correcting that bit in the output recovers `1011`. The cell still reads 1.

_In the array drawing D5 meant the fifth wire. The ECC lab labels the four **message** bits D1 through D4. Its D2 is stored in the fifth position, on C5._

<details markdown="1">
<summary>How can three overlapping checks identify seven positions?</summary>

Write the position numbers from one through seven in binary. Group 1 contains positions whose lowest binary digit is 1; groups 2 and 4 use the other two digits. A single wrong bit toggles exactly the checks marked by a 1 in its own binary label. The eighth position participates only in overall parity.

```python
def syndrome(bits):
    s = 0
    for i, b in enumerate(bits[:7], 1):
        if b == "1":
            s ^= i  # XOR adds binary digits without a carry
    return s, bits.count("1") % 2

assert syndrome("01100110") == (0, 0)
assert syndrome("01101110") == (5, 1)
assert syndrome("01001110") == (6, 0)
```

A group with an odd number of bits set to 1 yields a 1 in that digit of the XOR. Two distinct flipped positions have different labels, so their XOR cannot equal 0. Use 0 as the label for position eight. Overall parity then distinguishes a pair from a single error.

</details>

### 13. What happens on the next error?

Keep the fault at position 5. Suppose a disturbance also flips position 3 before we read. We get `01001110`. Both errors affect the first group, so that group passes again. The other two groups fail. The syndrome is $5\mathbin{\oplus}3=6$. The circled plus is XOR: each check changes only if exactly one of the two flipped bits participates.

**Do not flip position 6.** Overall parity is even, but the syndrome is not 0, so the word contains errors. Under our two-error bound, two bits are wrong. The decoder sees only `01001110`. Undo flips at positions 3 and 5 and we get `01100110`. Undo flips at positions 2 and 4 instead and we get `00011110`. Both are valid codewords, with different messages. Without the fail map the decoder cannot decide between them.

What would the same flip at position 3 do in a working row? We've already spent our only spare row on R1. For this comparison, give the chip **a second spare row** for R2, leaving the replacements for R1 and C1 in place. Write the same data to the new row before flipping bit 3.

![With R1 and C1 already replaced, the same flip at position 3 gives two errors on the original R2 but only one on a second spare row.](/assets/img/posts/memory-repair/14.svg)
_The top read has errors at positions 3 and 5. On the new row position 5 reads correctly, so the decoder can correct position 3. Output shows the corrected codeword; its four data bits give the camera the message `1011`._

This is **SECDED**: single-error correction, double-error detection. If a single error changes only the overall check, it must be in the last position. Here are all four decisions, assuming at most two errors in one codeword at the time of the read.

| Syndrome | Overall parity | Decision |
|:--|:--|:--|
| 0 | Even | Accept |
| Not 0 | Odd | Flip the indicated position |
| 0 | Odd | Flip position 8 |
| Not 0 | Even | Report a double error |

Start with `1011` on the original R2. Turn the decoder off to see the raw bits, then back on. The same eight positions are stored either way. With correction enabled, flip position 3 and watch which group checks change.

<div class="mr-lab tex2jax_ignore" data-local-editor-skip data-mr="5" lang="en"></div>

Keep the extra flip on. Change just the second data bit to 1, so the message becomes `1111`. Position 5 now agrees with the stuck cell. Only position 3 needs correcting. Restore `1011` and the double error returns.

Finally, select **Second spare row**. The lab writes the same message again. The extra flip is still there, yet the camera gets the right data. **Now we can correct that flip for every message.** If we were assigning two spare rows from scratch, replacing R1 and R2 would be sufficient. We kept C1 replaced here so that only the choice of R2 changed.

<details markdown="1">
<summary>What if the decoder knew that position 5 was unreliable?</summary>

The factory knows where the fault is. Our decoder does not. If we supplied that location, a different decoder could ignore position 5 completely. This is called an **erasure**: the bit value is unknown, but its position is known.

If we ignore position 5, `01001110` differs from `01100110` only at position 3. The alternative `00011110` still differs at both 2 and 4. In fact, any two valid codewords here differ in at least four places. One or three differences would violate overall parity, and two different positions cannot cancel in all three group checks. Ignoring one position leaves at least three differences. If two candidates were each off by at most one bit, they would differ from each other in at most two places. So if at most one of the other seven bits is wrong, there is only one possible message. The [notebook](/assets/notebooks/memory-repair.ipynb) checks all possible messages.

That is a different decoding rule. With the **ordinary decoder** in the lab, three errors can look like one. Suppose only positions 1, 2 and 3 of a valid codeword flip: the syndrome is 0 and overall parity is odd. The decoder flips position 8, thinking it corrected a single error, and delivers the wrong data. A controller’s [single-error flag](https://onlinedocs.microchip.com/oxy/GUID-8EEC42D5-8494-4492-9C61-54942C8844FE-en-US-1/GUID-CC19C7AB-09BD-40CD-A522-FDB43CCCCA4B.html) reports the decoder’s decision, not an independent count of the bits that flipped. Four flips can even turn one valid codeword into another.

Some designs use error reports to identify recurring failures and allocate remaining spares later. [Su, Yeh and Wu](https://researchoutput.ncku.edu.tw/en/publications/an-integrated-ecc-and-redundancy-repair-scheme-for-memory-reliabi/) describe such a design. Correcting one read and restoring the memory's ability to tolerate the next error are different operations.

</details>

#### Which spare would you use if you could use only one?

Back to **Map B with the original budget**: one spare row and one spare column. Suppose we use just one of them. Replacing R1 removes two marks. Replacing C1 also removes two. Would the camera notice a difference?

Keep one eight-bit codeword per row. Treat each mark as an independent stuck cell, including marks on check bits. We want the ordinary decoder to recover **every possible message, with no additional errors**. A stuck cell might read correctly for today's pixel, but it has to work for the next pixel too.

![Map B with R1 replaced leaves two faults on R2. With C1 replaced, one fault remains on each of R1 and R2.](/assets/img/posts/memory-repair/map-ecc.svg)
_Only the two affected rows are shown. The red circles mark the faulty cells still in use. Only the bottom arrangement leaves one potential error in each word._

With R1 replaced, R2 still has bad cells at C1 and C5. Suppose both are stuck at 1. Our codeword `01100110` needs **both** of those positions to hold 0. It reads back as `11101110`, a double error. Of the 16 possible messages, the decoder recovers only 12 on R2. Replace C1 instead and only C5 can be wrong in each row. Now **all 16 messages** work on either row. The notebook tries every one.

<details markdown="1">
<summary>Which four messages fail on R2?</summary>

A double error occurs exactly when the codeword we intend to write has 0 at both C1 and C5. C5 stores D2, so D2 must be 0. C1 stores the check bit for D1, D2 and D4. With D2 set to 0, that check bit is 0 exactly when D1 and D4 are equal. They can both be 0 or both be 1, and D3 is free. That gives four messages: `0000`, `0010`, `1001` and `1011`.

</details>

<div class="mr-lab tex2jax_ignore" data-local-editor-skip id="repair-ecc" data-mr="3" data-ecc="true" lang="en"></div>

Start with **Spares + ECC** and no extra errors. Release R1, then select C1. The number of faults left stays at two. The difference is where they land. Now release C1 and select C5. In both cases, R1 and R2 have one faulty position each.

**C1 and C5 are equally good minimum repairs.** Replacing C1 leaves a data bit at risk in each word. Replacing C5 leaves a check bit at risk instead. SECDED corrects a single error in either position. **Solve** returns the first minimum it finds, C1. It doesn't give check bits special treatment.

#### Could the camera tolerate another error?

With C1 replaced, even a message that disagrees with the remaining stuck position is read correctly after decoding. But on that read the decoder has already used its one correction for the word. Now require the same word to survive a new error at a different position.

Leave C1 selected after **Solve** and switch from **Stuck cells only** to **Allow one more error**. Don't move the faults. A plus sign now extends the bar past the line on R1 and R2. Each bar gives an upper bound on errors in one word. It counts every remaining stuck position, even if some happen to hold the intended value. Imagine the extra error in **one word at a time**. A single vulnerable word is enough to fail the requirement.

In word $i$, let $f_i$ count the stuck positions still in use. Allow up to $e$ additional errors at other positions in that word. A sufficient condition for the ordinary SECDED decoder to recover every message is

$$
\max_i f_i + e \le 1.
$$

On a custom map, the bars stop at eight: the display uses $\min(8,f_i+e)$ because an extra flip must occur at a different position. If every cell is stuck, there is no healthy position left to flip. Capping the bar does not change the one-bit test.

With $e=0$, C1 leaves at most one bad position per word: **PASS**. With $e=1$, a stuck cell can already be wrong when another bit flips in the same word. That makes two errors: **FAIL**. The decoder can report that pair, but it can't reconstruct the pixel. Failure here means we can't guarantee every read, not that every read is wrong.

Keep $e=1$ and try **Solve**. Every stuck position must now be bypassed, just as in **Spares only**. Not even the best choice of one row and one column can do that on B. Set **Spare rows** to 2 and solve again. With both faulty rows bypassed, the entire correction capability is available for a new error. Try **Load Lab 03** to run the same comparison on your own fail map. [Manufacturing yield and soft error protection](https://www.cs.cmu.edu/~nikos.hardavellas/papers/2007_2DCoding_MICRO.pdf#page=3)

<details markdown="1">
<summary>How does ECC change the search?</summary>

For this layout, try the columns first. Once the replacement columns are fixed, count the marks left in each row. Without ECC, every row with a mark needs a spare. With ECC and no additional errors, only rows with at least two marks need one. For $e=1$, the number of faulty positions allowed falls back to 0. Replacing a different row cannot help them.

`faults` is the set of failing coordinates and `cols` is a candidate set of columns within budget. Set `allowed` to 0 or 1. For B from Section 10, compare the rows required after taking C1. The number of rows returned must fit the row budget.

```python
from collections import Counter

def required_rows(faults, cols, allowed):
    counts = Counter(r for r, c in faults if c not in cols)
    return {r for r, n in counts.items() if n > allowed}

B = {(1, 1), (1, 5), (2, 1), (2, 5)}
assert required_rows(B, {1}, 0) == {1, 2}
assert required_rows(B, {1}, 1) == set()
```

This shortcut depends on a row being exactly one codeword. What if neighboring cells belonged to different words?

</details>

## V. When neighbors matter

### 14. Why can a temporary event leave a lasting error?

Where might that extra error come from? The stuck-at-1 cell is one example of a **permanent fault**. Writing 0 again doesn't remove the fault. Another permanent fault might cause a write to one cell to disturb another every time.

A healthy cell can also return the wrong value. A **particle strike** can create electron-hole pairs in silicon. Some of the resulting charge can reach a storage node. This brief **charge collection** can change the node voltage. The two inverters may restore the original state or settle into the opposite state. In the latter case the same feedback that stored our bit now holds the wrong value, even after the particle has gone. That’s a **soft error**: the data changed without permanent damage. [TI on SRAM errors](https://www.ti.com/lit/an/spracc0a/spracc0a.pdf)

![The stuck cell and the upset cell both give the wrong bit on the first read. Rewriting the intended value restores only the healthy cell.](/assets/img/posts/memory-repair/15.svg)
_We track one data bit; the rest of its codeword is correct. ECC checks the whole word and returns the right bit in both cases. A separate write restores the stored bit only in the healthy cell._

**Scrubbing** means checking stored words and writing corrected data back when possible. This reduces the time in which a second upset can accumulate in the same word. It cannot make a stuck cell store a value it cannot hold. Whether a read automatically writes back depends on the controller. [An example with correction write-back](https://onlinedocs.microchip.com/oxy/GUID-8EEC42D5-8494-4492-9C61-54942C8844FE-en-US-1/GUID-CC19C7AB-09BD-40CD-A522-FDB43CCCCA4B.html)

A failure that comes and goes with voltage or temperature can recur without a new particle strike. Aging can also erode a cell's margin over time. One corrected read alone doesn't identify the underlying cause.

### 15. Put neighboring cells in different codewords

Set the defective arrays aside. Take two initially correct codewords, A and B, in a working memory. A3 means the third bit of word A. Imagine a single event flips two neighboring cells. That's a **multiple-cell upset** (MCU). If both flips land in the same word, that word has a **multiple-bit upset** (MBU). Does physical adjacency imply the same codeword?

![Two rows of eight cells store A and B either by row or in alternating columns. A fixed hit covers the third and fourth cells of the top row.](/assets/img/posts/memory-repair/16.svg)
_At the same physical locations the hit affects A3 and A4 in the first layout, A2 and B2 in the second._

Each codeword has its own parity bits. When both errors land in A, SECDED flags a double error. With **bit interleaving**, neighboring cells can belong to different words. After the read circuitry groups the bits by word, each decoder sees just one error and both words are recoverable.

<div class="mr-lab tex2jax_ignore" data-local-editor-skip data-mr="6" lang="en"></div>

Keep the horizontal pair fixed and alternate A and B. Now flip a vertical pair at C3. A2 and A6 flip together. With one word per row those same two cells belong to different words. For a square of four flipped cells, both layouts in this lab give two errors per word.

#### Can we still read a word in one access?

Look at A in the alternating layout. A1 through A4 are on the first row, A5 through A8 on the second. On the array from Section 3, which activates one row at a time, **collecting A takes two reads**. A camera expecting a pixel every cycle might not be able to wait.

Instead, put both eight-bit words on **one wider row**. A column mux picks one bit from each adjacent pair. All eight muxes share one select signal, so the eight chosen bits belong to the same word.

![A 16-cell row feeds eight read muxes. The pairs for positions 1, 2 and 8 are shown. A common S selects every odd column or every even column.](/assets/img/posts/memory-repair/column-mux.svg)
_With `S=0` the muxes take A from the odd columns. With `S=1` they take B from the even columns. Each line into a mux represents one column's read path. The wordline stays the same._

Now one row activation suffices, but the wordline is longer and the mux adds delay. Which cells tend to flip together matters just as much as the cost of collecting their bits. [Physical interleaving in SRAM caches, Section 2.2](https://www.cs.cmu.edu/~nikos.hardavellas/papers/2007_2DCoding_MICRO.pdf)

A spare row can bypass several manufacturing faults together. SECDED can correct several wrong bits if they land in different codewords, one per word. The two operations group cells differently.

The particle strike just changed data in healthy cells. A factory fail map records **which positions fail a manufacturing test**. The frequency and location of upsets during use cannot be inferred from that map. To size the spares, return to the factory: how many arrays pass after repair?

## VI. How many spares are worth buying?

### 16. Back to a million bits

Return to our 1 Mibit production example. Count arrays repaired by spares alone, with no help from ECC. Keep the original independent failure model and assume the spares work. Arrange the data in $R=C=1024$ rows and columns. If we buy only row spares, four failures on one row cost one spare. Four failures on four rows cost four. The quantity we need to count has changed.

A row is clean if all $C$ cells pass, with probability $q=(1-p)^C$. Thus $1-q$ is the chance that a row needs replacement. If we have $s$ spare rows and no spare columns, the subscript in $Y_{s,0}$ records exactly that budget.

For exactly $k$ bad rows, choose them in $\binom Rk$ ways, require those rows to fail and the others to pass. The rows use disjoint sets of independent cells, so we can multiply the probabilities. Sum over the counts we can repair:

$$
Y_{s,0}=\sum_{k=0}^{s}\binom Rk (1-q)^k q^{R-k}.
$$

For example, one spare row adds $R(1-q)q^{R-1}$ to the yield. Pick the bad row, require it to fail somewhere, and require every other row to pass. Even a dozen failures in that one row qualify.

![The yield as more spare rows are added, and a comparison with a mixed pair of spares.](/assets/img/posts/memory-repair/17.svg)
_At one ppm, the first spare row adds about 37 percentage points and the second adds 19. The bottom scale magnifies the tiny difference between two rows and a mixed pair._

| Spares | Extra cells | Array yield |
|:--|--:|--:|
| None | 0 | 35.04% |
| One row | 1,024 | 71.81% |
| Two rows | 2,048 | 91.07% |
| One row, one column | 2,049 | 91.09% |
| Three rows | 3,072 | 97.80% |

<div class="mr-lab tex2jax_ignore" data-local-editor-skip data-mr="7" lang="en"></div>

Why did the earlier estimate of **91.06%** become **91.09%** with a row and a column? We first counted only arrays with at most two failures. Now we also count arrays like A, where more failures fit on the same two lines.

Try switching between two rows and a mixed pair. At one ppm the difference is only about **0.02 percentage points**. Both designs fix any two faults. To tell the designs apart we need at least three, and in this large array even three scattered marks rarely share a row or column. The lower plot shows the difference as the failure probability changes.

<details markdown="1">
<summary>How to count every pattern that fits one row and one column</summary>

In a square of side $n$, the selected row and column form a cross. We want the probability that some cross contains every mark. Divide by the clean probability $Y_0$ to simplify the count. Changing a clean cell to a bad one replaces a factor of $1-p$ by $p$, so a particular pattern of $k$ marks has relative weight $t^k$ with $t=p/(1-p)$. Each unconstrained cell contributes $1+t$ when we add the two possibilities.

Start with the empty map and singletons. For two or more faults entirely on a line, choose the line and exclude its empty and single cases. The total so far is

$$
L=1+n^2t+2n\big[(1+t)^n-1-nt\big].
$$

For all other maps choose a cross center. Exclude the center for a moment. The chosen row and the chosen column must each contain at least one mark elsewhere. The center itself may pass or fail. With $u=(1+t)^{n-1}-1$, the weight of these choices is

$$
D=n^2(1+t)u^2.
$$

There is one overcount. Two marks in distinct rows and columns fit two crosses, centered at the other two corners. Two different crosses with distinct rows and columns intersect in just those two cells. Crosses sharing a line intersect only on that line, already handled in $L$. Thus no larger map in $D$ is counted twice.

![Two diagonal faults lie in the intersection of two different crosses. A third mark at one center selects one of those crosses.](/assets/img/posts/memory-repair/18.svg)
_Choose two rows, two columns and one of two diagonals. Subtract one duplicate per diagonal._

$$
Y_{1,1}=Y_0\left[L+D-2\binom n2^2 t^2\right].
$$

For a $3\times3$ grid at $p=1/2$ all 512 maps are equally likely. The formula gives 178 passing maps. The notebook checks this by actually solving every map.

</details>

### 17. Can the spare reach the fault?

That calculation let a spare reach any row. Now split the memory into two **banks**, blocks that can be accessed independently. Give each bank a spare row that works only inside it. Four cells fail on two rows in bank A. Bank B passes. We have two spare rows and need two, yet one sits idle and the memory fails.

![Two faulty rows in bank A compete for its only spare. With a shared pool both can be replaced.](/assets/img/posts/memory-repair/19.svg)
_A ✓ marks a bypassed fault. An × still needs repair. The second spare helps only if the hardware can serve an address in A with that spare._

<div class="mr-lab tex2jax_ignore" data-local-editor-skip data-mr="8" lang="en"></div>

Keep the fault count fixed. Move one affected row to the other bank, then cluster the marks along a row or a column. Putting faults close together can **help** row repair when they share a wordline and **hurt** when they occupy several rows in a single bank. Sharing spares requires the selection and data paths to reach both banks.

#### How much does that idle spare cost in yield?

Split our $1024\times1024$ array into two banks of $512\times1024$ cells. Either design adds **2,048 cells** in two good spare rows. The only difference in the calculation is which bank can use each spare. Keep $p=10^{-6}$, independent cell failures and no ECC.

Let $(a,b)$ count the faulty **rows** in banks A and B. With local spares we need $a\le1$ and $b\le1$. With shared spares we need only $a+b\le2$. Which cases do we gain?

![Bank A's faulty row count runs down the grid and bank B's across it. Sharing adds exactly two outcomes, (2, 0) and (0, 2).](/assets/img/posts/memory-repair/bank-yield.svg)
_Blue: both designs pass. Hatched: only the shared design passes. Each percentage is a share of all arrays, rounded separately. If either bank needs more than two replacements, both designs fail. Those outcomes lie outside the grid._

What's the probability of exactly $k$ faulty rows in **one bank**? Call it $P_k$. One bank passes with its own spare if it has zero or one. The two banks use disjoint sets of independent cells, so the chance that both pass is

$$
Y_{\rm local}=(P_0+P_1)^2\approx81.45\%.
$$

Sharing also saves a bank with two faulty rows **if the other bank has none**. Either bank can be the unlucky one. Each hatched square contributes $P_2P_0$, about 4.81% of all arrays.

$$
Y_{\rm shared}=Y_{\rm local}+2P_2P_0
$$

That's **91.07%**, the same yield as two unrestricted row spares in Section 16. The gain is **9.62 percentage points**. In a batch of 1,000 arrays, we expect about 96 more to pass. Sharing needs no more cells than the local design, but we still have to pay for the connections.

<details markdown="1">
<summary>Calculate the two probabilities and check the difference</summary>

The whole row is unchanged, so its chance of being good is still $q=(1-p)^{1024}$. Each bank has $m=512$ such rows. Choose the faulty rows just as before:

$$
P_k=\binom{m}{k}(1-q)^k q^{m-k}.
$$

Substitute $k=0,1,2$. The two extra cases have a simple form: pick the bank, pick two rows in it, require both to be faulty and all other rows in both banks to be clean.

$$
2P_2P_0=2\binom{m}{2}(1-q)^2 q^{2m-2}.
$$

```python
from math import comb, log1p, exp, expm1

m, p = 512, 1e-6
log_q = 1024 * log1p(-p)
bad = -expm1(log_q)  # 1 - q, even for small p
P0, P1, P2 = [comb(m, k) * bad**k * exp((m-k)*log_q)
              for k in range(3)]
local = (P0 + P1)**2
shared = local + 2 * P2 * P0
print(f"{local:.2%}, {shared:.2%}")
```

</details>

<div class="mr-lab tex2jax_ignore" data-local-editor-skip data-mr="9" lang="en"></div>

Sharing helps when the need for spares is uneven. As failures become more frequent, a bank will more often need a second spare. Should the advantage keep growing? Watch the cases where the other bank still needs **none** as you raise the probability from 0 ppm to 1 ppm and on to 5 ppm. At first almost no bank needs a second spare. Later, it becomes common to need two in one bank while the other needs none. At still higher rates, more arrays need **more than two** in total, so even sharing can't save them.

At 1 ppm, switching from two row spares to a mixed pair changed the yield by only **0.02 percentage points**. Here, which bank can use each spare matters much more. That ranking depends on how failures occur.

This is where measured fail maps earn their keep. Preserve the coordinates, bank boundaries and actual replacement groups. Exclude defective spares where necessary. A failed sense amplifier might be bypassed by replacing its whole I/O path, but another row on that very same path won't fix it. A failure in shared control logic may defeat every spare. Replaying the analyzer on such maps answers a different question from drawing independent bits at one ppm.

### 18. What do we pay for the last few good chips?

Count the extra cells for a rectangular array. Start with $R$ rows and $C$ columns. Add $s_R$ spare rows and $s_C$ spare columns, including the cells where they cross. Subtract the original cell count:

$$
\Delta N=(R+s_R)(C+s_C)-RC
$$

$$
=s_R C+s_C R+s_Rs_C.
$$

![A four by eight array gains one row of eight cells, one column of four and a corner shared by the spares.](/assets/img/posts/memory-repair/20.svg)
_Eight plus four plus one. The corner is used when both coordinates of a logical bit are redirected._

On the large square, one spare row adds 0.0977% to the **cell count**. Two rows add 0.1953%; a row and a column add 0.1954%. Those are not percentages of total memory area. We still need address comparators, selectors, configuration storage, test logic and wiring. Additional loading and selection delay matter if the camera must accept a new pixel every cycle.

#### Is the shortest repair plan the cheapest?

A designer pays for every spare built into the chip, even if it sits idle. On a rectangular array, a spare row adds $C$ cells and a spare column adds $R$ before we count their intersections. The two also need different selection circuits. Once a chip is built, assigning a spare doesn't change its area.

We can still put a price on **using** each kind of spare. Suppose we want to save scarce row spares for later. In Puzzle 3, charge 3 points per row and 2 per column. A plan using three rows costs 9 points. A plan using four columns costs 8. If both bypass every fault, the longer plan is cheaper. Could mixing the two cost even less?

<details markdown="1">
<summary>How to find the cheapest complete repair</summary>

As in Section 8, set the binary variables $x_i,y_j$ to 1 only for the lines we replace. All faults must be covered within the spare limits. With positive prices $c_R,c_C$, minimize

$$
\min_{x,y} \left(c_R\sum_i x_i+c_C\sum_j y_j\right).
$$

When both prices equal 1, this just counts lines. In Section 10, instead of returning the first feasible plan, keep the least costly one. For each choice of rows, the remaining marked columns are compulsory. An extra column would only add cost. The [notebook](/assets/notebooks/memory-repair.ipynb) checks the mixed plans too.

</details>

ECC buys a different service. The tiny example needs four extra bits for four data bits. A conventional extended Hamming code for 64 data bits can use seven location checks and one overall bit, an extra 12.5% in storage. Include the check cells in the fault model and budget time and energy for encoding and decoding. Comparing equal physical arrays would silently give the protected camera fewer pixels.

<details markdown="1">
<summary>Why seven Hamming checks for 64 data bits?</summary>

With $b$ data bits and $h$ Hamming checks we need a syndrome for each of the $b+h$ positions and one for no error: $2^h\ge b+h+1$. For 64 data bits, $2^6=64$ falls short, while $2^7=128$ covers the required 72 cases. The extra overall bit brings the stored length to 72.

</details>

<details markdown="1">

<summary>When does a larger chip cost less per working die?</summary>

Each silicon wafer holds many individual chips, called dies. For designs meeting the same capacity, speed and reliability requirements, divide the cost of processing one wafer by the expected number of working dies:

$$
C_{\rm good}\approx\frac{C_{\rm wafer}}{D\,Y_{\rm die}}.
$$

Here $D$ is the number of candidate dies per wafer and $Y_{\rm die}$ the fraction passing **all** chip tests. If a larger design fits 980 dies instead of 1,000 and the old die yield was 80%, the new yield must exceed $800/980\approx81.63\%$ to reduce that cost at equal wafer price. Test time and packaging can change the comparison. The array probabilities above cannot be substituted for the two die yields.

</details>

So what became of the 65% we might have discarded? Out of **1,000 arrays**, about 350 pass without repair. A spare row and a spare column bring **another 561** back into use. About 89 still fail the original requirement.

For the camera with one faulty cell, use a spare row, verify the new path and keep the chip if it passes the other tests. What about B? If we only need to recover the stored message, C1 alone and SECDED suffice under our stuck-cell assumptions. If the camera must also tolerate another arbitrary flip, the ordinary decoder that sees **only the read word** needs its correction available. With one spare of each kind, B cannot meet that requirement. The decision depends on what the camera must do on the next frame, not just on whether this one looks right.

## Five repair puzzles: from forced moves to trade-offs
{: #repair-puzzles }

In Sudoku, a useful first question is “What else could go in this square?” Here you can ask a similar question: **what would it cost to leave this row in service?**

Try the first board without selecting anything. You have **one spare row and two spare columns**. Imagine keeping R1. How many different columns would you have to replace? Now try keeping R3 instead. One of those choices already exceeds the budget.

Select a row or column label to replace that line. Tap it again to release it. A ✓ marks a bypassed fault; a × is still in use. **Hint** first asks a question about your choices. Ask again for a deduction.

Try the rule from [Lab 04](#repair-deduction) on the first two boards. On the third, compare your best complete repair with a different plan. On the fourth, solve the board first, then change the error requirement without touching the map. On the last board, watch what a single column setting does to **both** banks.

<div class="mr-lab tex2jax_ignore" data-local-editor-skip data-repair-puzzle lang="en"></div>

<details markdown="1">
<summary>Why do the last two puzzles need a different strategy?</summary>

On the first board, leaving R1 in service forces a replacement for every column with a fault on that row. On the fourth board, the decoder can handle a single bad position in each word. Replacing a column that runs through several otherwise good words may remove more marks without helping the words that actually need a repair.

Section 17 let either bank use a spare row from a common pool. Here the **setting**, not the spare, is shared. Imagine a register, a small circuit storing one column number. Its output drives both column selectors. Choosing C2 redirects C2 in A to A's own spare and C2 in B to B's own spare. No data crosses between banks. A and B can still select their replacement rows independently.
</details>

## Exercises

<details markdown="1">
<summary>1. Among the original rejects, what fraction have exactly one bad bit?</summary>

Divide the probability of one failure by the probability of any failure: $P(K=1)/(1-Y_0)\approx56.57\%$. The denominator is the reject bin, not the full production run.

</details>

<details markdown="1">
<summary>2. At address 00, which spare is active if R2 and C5 have both been replaced?</summary>

The original R1 wordline is active. D5 uses the spare column. At `01` the fifth bit would use the intersection of both spares.

</details>

<details markdown="1">
<summary>3. Remove any one corner from B. Does one row and one column now suffice?</summary>

Yes. Take the row containing two remaining marks and the column of the isolated mark in the other row. That column also contains one of the first two marks.

</details>

<details markdown="1">
<summary>4. Can you replace R3 first on both the Section 7 map and Puzzle 2?</summary>

No on the Section 7 map. Spending the only row spare on R3 leaves marks in all four columns, but only three column spares. Yes in Puzzle 2. After R3, take R1, R2 and C3. You have three row spares and one column spare.

Ignore the empty C1 in Puzzle 2. The remaining map is the transpose of the Section 7 map: the old rows are now C2, C3 and C4. The spare limits have traded places too. The tempting first move corresponding to the old R1 is now **C2**, not R3.

</details>

<details markdown="1">
<summary>5. A read has syndrome 0 and odd overall parity. Is it safe to change the last bit?</summary>

Only under the assumed bound of at most two errors. A lone flip of the overall bit explains the result, but so do flips at positions 1, 2 and 3.

</details>

<details markdown="1">
<summary>6. On the two-row array in Lab 06, will alternating columns save a square of four upset cells?</summary>

No. Each affected row contributes one hit to each word. Both words have two wrong bits. Each decoder reports a double error.

</details>

<details markdown="1">
<summary>7. If either design fits, would you choose two spare rows or a row and a column?</summary>

If four failures share a column but occupy four rows, the mixed pair wins. If the pattern is B, two rows win. For a production choice, compare the frequency of those patterns, the physical cost of each replacement path and the post-repair timing at the same usable capacity.

</details>

<details markdown="1">
<summary>8. In Section 17, A has two bad cells and B has none. Does sharing the two spare rows help?</summary>

Only if the bad cells occupy different rows. On one row they cost one spare, so either design works. On different rows they give the extra case $(2,0)$, which only the shared pair can cover.

</details>

**Coding challenges.** In the [notebook](/assets/notebooks/memory-repair.ipynb), first return a feasible mapping or prove there is none. Then give each row a cost of 3 and each column a cost of 2, with two of each available. Find the least expensive cover of A. Finally, implement the ECC rule from the lab and verify that B passes with just a spare column but not with just a spare row. Check your solutions against the reference searches before increasing the array size.

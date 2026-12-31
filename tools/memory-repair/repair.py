# %% [markdown]
# # Memory repair: where are the bad bits?
#
# Two SRAMs each have four failing cells. Can one spare row and one spare
# column rescue both memories? Move just one failure and watch the decision change.
#
# **Run all** in Python 3.9 or later. All examples use the standard library.
# There are three optional coding challenges. Replace each `NotImplemented`
# with your own answer and rerun that cell. Reference implementations and
# separate checks follow each exercise.
#
# ## 1. A fail map you can edit
#
# A pair $(i,j)$ means row $i$, column $j$, both numbered from 1.
# Replacing a row bypasses *all* the failed cells in that row; replacing a
# column does the same for that column. Spares and their intersections work.
# Any line of the right kind can be replaced, and row and column budgets
# are separate. Both reads and writes use the new path.

# %%
from collections import Counter
from itertools import combinations, product
from math import comb, exp, expm1, fsum, isclose, log1p

A = {(1, 1), (1, 5), (1, 6), (2, 1)}
B = (A - {(1, 6)}) | {(2, 5)}
G = {(1, 1), (1, 2), (1, 3), (2, 1), (2, 4), (3, 2), (3, 3)}


def residual(faults, rows, cols):
    return {(i, j) for i, j in faults if i not in rows and j not in cols}


def show(faults, rows, cols, height=4, width=8):
    left = residual(faults, rows, cols)
    print("    " + " ".join(str(j) for j in range(1, width + 1)))
    for i in range(1, height + 1):
        row = []
        for j in range(1, width + 1):
            if (i, j) in left:
                row.append("×")
            elif (i, j) in faults:
                row.append("✓")
            else:
                row.append(".")
        print(f"R{i}  " + " ".join(row))
    print("Still in use:", sorted(left))


print("✓ = bypassed failure, × = unbypassed failure, . = good cell")
for name, faults in [("A", A), ("B", B)]:
    print(f"\nMap {name}, replacing R1 and C1")
    show(faults, {1}, {1})

# %% [markdown]
# Map B leaves R2, C5 uncovered. Could a different choice work? A failure
# at each corner of a rectangle means that either of the two affected rows
# left in service still needs **both** columns. A spare row cannot serve as
# a second spare column.
#
# ## 2. Coding challenge: find a feasible repair
#
# Return a pair of sets `(rows, cols)` or `None` if no full repair fits.
# `sr` and `sc` are nonnegative integer limits. The input is a set of
# coordinates. A valid solution need not use all its spares.
#
# Hint: fix the rows first. Every failure outside them tells you the name
# of a column that **must** be replaced. Does it matter which order you
# encounter these failures in?

# %%
def check_plan(faults, sr, sc, plan, allowed=0):
    assert plan is not None
    rows, cols = plan
    assert isinstance(rows, set) and isinstance(cols, set)
    assert len(rows) <= sr and len(cols) <= sc
    assert rows <= {i for i, j in faults} and cols <= {j for i, j in faults}
    counts = Counter(i for i, j in residual(faults, rows, cols))
    assert max(counts.values(), default=0) <= allowed


def check_feasible(solve):
    for faults, sr, sc in [(set(), 0, 0), (A, 1, 1), (B, 2, 0), (B, 0, 2), (G, 1, 3)]:
        check_plan(faults, sr, sc, solve(faults, sr, sc))
    assert solve(B, 1, 1) is None
    assert solve({(1, 1)}, 0, 0) is None
    print("Feasibility examples passed.")


def my_repair(faults, sr, sc):
    # Return only lines that have at least one failure.
    return NotImplemented


if my_repair(A, 1, 1) is not NotImplemented:
    check_feasible(my_repair)

# %% [markdown]
# ### Reference solution: enumerate the row choices
#
# Try all subsets of faulty rows of size at most `sr`, including the empty
# set. With these rows removed, replacing precisely the remaining faulty
# columns is necessary and sufficient. A clean row never helps, so this
# search cannot miss a feasible solution. It stops at the first one.

# %%
def subsets(items, budget):
    items = sorted(set(items))
    for k in range(min(budget, len(items)) + 1):
        for chosen in combinations(items, k):
            yield set(chosen)


def repair(faults, sr, sc):
    for rows in subsets((i for i, j in faults), sr):
        cols = {j for i, j in faults if i not in rows}
        if len(cols) <= sc:
            return rows, cols
    return None


check_feasible(repair)
print("A:", repair(A, 1, 1))
print("B:", repair(B, 1, 1))

# %% [markdown]
# ### Why the busiest line can be the wrong one
#
# Map G gives us one spare row and three spare columns. R1 has three
# failures, more than any other line. Replacing it leaves four failures
# in **four distinct columns**. Choosing R2 instead leaves five failures,
# but only three columns to replace.

# %%
for row in (1, 2):
    left = residual(G, {row}, set())
    print(f"R{row}: {len(left)} failures, columns {sorted({j for i, j in left})}")
assert repair(G, 1, 3) == ({2}, {1, 2, 3})
show(G, *repair(G, 1, 3), height=3, width=4)

# %% [markdown]
# ### Which moves are forced? Lab 04 and Puzzle 2
#
# On G, keeping C1 would require replacing **both R1 and R2**. We have
# one spare row. So we must replace C1. Test the other lines the same
# way. The comparison is strict: three faults on R1 do not force us to
# replace it if three spare columns are still available.
#
# Puzzle 2 swaps rows and columns, including the spare limits, and adds
# an empty column on the left. The original C3 becomes R3. Will spending
# a spare on R3 first work on both boards?

# %%
P2 = {(j, i + 1) for i, j in G}


def forced_lines(faults, sr, sc):
    per_row = Counter(i for i, j in faults)
    per_col = Counter(j for i, j in faults)
    return ({i for i, n in per_row.items() if n > sc},
            {j for j, n in per_col.items() if n > sr})


for name, faults, sr, sc in [("G", G, 1, 3), ("Puzzle 2", P2, 3, 1)]:
    rows, cols = forced_lines(faults, sr, sc)
    left = residual(faults, rows, cols)
    more_r, more_c = forced_lines(left, sr - len(rows), sc - len(cols))
    print(name, "after the first deductions:")
    show(faults, rows, cols, height=3 if name == "G" else 4, width=4)
    print("Next (rows, columns):", (more_r, more_c))
    check_plan(faults, sr, sc, (rows | more_r, cols | more_c))
    # Commit to R3 first and search with one fewer spare row.
    rest = repair(residual(faults, {3}, set()), sr - 1, sc)
    print("After choosing R3:", "impossible" if rest is None else rest)

assert repair(residual(G, {3}, set()), 0, 3) is None
assert repair(residual(P2, {3}, set()), 2, 1) == ({1, 2}, {3})

# %% [markdown]
# These two boards need only two rounds of deductions. That need not
# happen: even a single fault with one spare of each kind leaves a choice.
# If marks remain and the rule finds nothing, try both alternatives.
#
# ### A different exact search
#
# A failure is an edge between two vertices: its row and its column.
# Every full repair takes at least one endpoint. Branch on those choices,
# remove every edge that choice covers and reduce the corresponding budget.
# Each recursive call spends one spare. A complete search may take exponential
# time, but the depth here is at most the sum of the two budgets.

# %%
def branch_repair(faults, sr, sc):
    if not faults:
        return set(), set()
    i, j = min(faults)  # Make the example reproducible.
    if sr:
        plan = branch_repair(residual(faults, {i}, set()), sr - 1, sc)
        if plan is not None:
            rows, cols = plan
            return rows | {i}, cols
    if sc:
        plan = branch_repair(residual(faults, set(), {j}), sr, sc - 1)
        if plan is not None:
            rows, cols = plan
            return rows, cols | {j}
    return None


check_feasible(branch_repair)

# %% [markdown]
# ### Cross-check both solvers against complete enumeration
#
# On a $3\times3$ array, nine cells can each pass or fail. For every
# one of the $2^9$ maps, try all 16 budget pairs from 0 to 3 per axis.
# Our independent check tries *both* sets of lines. Different valid plans
# may exist, so compare feasibility, then check every returned plan.

# %%
def maps(n):
    cells = list(product(range(1, n + 1), repeat=2))
    for k in range(n * n + 1):
        for failures in combinations(cells, k):
            yield set(failures)


def brute(faults, n, sr, sc):
    for rows in subsets(range(1, n + 1), sr):
        for cols in subsets(range(1, n + 1), sc):
            if all(i in rows or j in cols for i, j in faults):
                return True
    return False


cases = 0
for faults in maps(3):
    for sr, sc in product(range(4), repeat=2):
        possible = brute(faults, 3, sr, sc)
        for solver in [repair, branch_repair]:
            plan = solver(faults, sr, sc)
            assert (plan is not None) == possible
            if possible:
                check_plan(faults, sr, sc, plan)
        cases += 1
assert cases == 8192
print(f"Both solvers agree with brute force on {cases:,} map and budget pairs.")

# %% [markdown]
# ## 3. Coding challenge: find the cheapest repair
#
# Suppose a row costs 3 units and a column costs 2. These are illustrative
# prices for assigning existing spares, not a change in chip area.
# Map A can use two rows, or a row and a column. Both choices use two
# lines. Do they cost the same?
#
# Keep the same return type, but minimize the total price among full
# repairs within the budgets. For B, two spare columns are cheaper than
# two spare rows.

# %%
P3 = {(1, 1), (1, 2), (2, 2), (2, 3), (3, 3), (3, 4)}


def cost(plan):
    rows, cols = plan
    return 3 * len(rows) + 2 * len(cols)


def check_cost(solve):
    for faults, sr, sc, expected in [(A, 2, 2, 5), (A, 2, 3, 5), (B, 2, 2, 4),
                                     (A, 2, 0, 6), (G, 1, 3, 9), (P3, 3, 4, 8),
                                     (set(), 0, 0, 0)]:
        plan = solve(faults, sr, sc)
        check_plan(faults, sr, sc, plan)
        assert cost(plan) == expected
    assert solve(B, 1, 1) is None
    print("Minimum cost examples passed.")


def my_cheapest(faults, sr, sc):
    return NotImplemented


if my_cheapest(A, 2, 2) is not NotImplemented:
    check_cost(my_cheapest)

# %% [markdown]
# ### Reference solution: keep the best candidate
#
# Positive prices mean that for a fixed row choice, adding any column
# beyond the forced ones only increases cost.

# %%
def cheapest_repair(faults, sr, sc):
    best = None
    for rows in subsets((i for i, j in faults), sr):
        cols = {j for i, j in faults if i not in rows}
        plan = rows, cols
        if len(cols) <= sc and (best is None or cost(plan) < cost(best)):
            best = plan
    return best


check_cost(cheapest_repair)
for name, faults in [("A", A), ("B", B)]:
    plan = cheapest_repair(faults, 2, 2)
    print(name, plan, "cost:", cost(plan))

# Puzzle 3: replacing four columns costs less than replacing three rows.
for plan in [({1, 2, 3}, set()), cheapest_repair(P3, 3, 4)]:
    check_plan(P3, 3, 4, plan)
    print("Puzzle 3:", plan, "cost:", cost(plan))

# %% [markdown]
# ## 4. What does a stuck cell cost the decoder?
#
# Now store one eight-bit **codeword** per row. Four bits carry the data;
# four check bits support single-error correction and double-error
# detection (SECDED). Number the positions 1 to 8 from left to right.
#
# - Data positions: 3, 5, 6, 7.
# - Check 1 covers 1, 3, 5, 7. Check 2 covers 2, 3, 6, 7.
# - Check 4 covers 4, 5, 6, 7. Position 8 gives even parity over all bits.
#
# A check fails if its group contains an odd number of ones. With just one
# error in positions 1 through 7, adding the failed check numbers gives
# the bad position: the check groups encode the three binary digits of its
# address. The sum is the **syndrome**. We also test the overall parity to
# distinguish a single error from a pair. Three or more errors are outside
# the guarantee.

# %%
DATA = (3, 5, 6, 7)
CHECKS = {1: (1, 3, 5, 7), 2: (2, 3, 6, 7), 4: (4, 5, 6, 7)}


def encode(message):
    assert len(message) == 4 and set(message) <= {"0", "1"}
    bits = [0] * 9  # Leave position zero unused.
    for i, digit in zip(DATA, message):
        bits[i] = int(digit)
    for i, group in CHECKS.items():
        bits[i] = sum(bits[j] for j in group) % 2
    bits[8] = sum(bits[1:8]) % 2
    return "".join(map(str, bits[1:]))


def decode(received):
    """Return (data or None, syndrome, overall parity before correction)."""
    assert len(received) == 8 and set(received) <= {"0", "1"}
    bits = [0] + list(map(int, received))
    syndrome = sum(i for i, group in CHECKS.items()
                   if sum(bits[j] for j in group) % 2)
    odd = sum(bits[1:]) % 2
    if odd:
        # The eighth position belongs to none of the three check groups.
        bits[syndrome or 8] ^= 1
    elif syndrome:
        return None, syndrome, odd
    return "".join(str(bits[i]) for i in DATA), syndrome, odd


def flip(word, positions):
    return "".join(str(int(digit) ^ (i in positions))
                   for i, digit in enumerate(word, start=1))


word = encode("1011")
stuck = word[:4] + "1" + word[5:]  # Only R2, C5 remains after R1 + C1 on B.
upset = flip(stuck, {3})
assert (word, stuck, upset) == ("01100110", "01101110", "01001110")
assert decode(stuck) == ("1011", 5, 1)
assert decode(upset) == (None, 6, 0)
for received in [word, stuck, upset, flip(word, {3})]:
    print(received, "=>", decode(received))

# %% [markdown]
# With a permanent stuck-at-1 cell, writing a 1 costs nothing on that read.
# Writing a 0 to it consumes the single correction. A second, distinct bit
# flip then produces a detected, uncorrectable pair. After a full physical
# repair only the new flip remains. To replace R2 while keeping R1 and C1
# replaced, the lab adds a second spare row. If two rows are available
# from the start, replacing R1 and R2 alone covers B.
# Correcting data at the output alone never repairs the underlying cell.

# %%
counts = Counter()
for digits in product("01", repeat=4):
    message = "".join(digits)
    original = encode(message)
    for k in range(3):
        for positions in combinations(range(1, 9), k):
            data, syndrome, odd = decode(flip(original, positions))
            assert odd == k % 2
            if k == 0:
                assert data == message and syndrome == 0
            elif k == 1:
                assert data == message and syndrome == positions[0] % 8
            else:
                assert data is None and syndrome != 0
            counts[k] += 1
assert counts == {0: 16, 1: 128, 2: 448}
print("Checked reads by number of flipped bits:", dict(counts))

# %% [markdown]
# ### What if the decoder gets the bad position too?
#
# Two different valid writes can lead to the same read after two flips.
# If position 5 is known to be unreliable, ignore it (an **erasure**)
# and allow at most one additional error in the remaining seven positions.
# This decoder uses information not available to the one in the lab.

# %%
book = {encode("".join(d)): "".join(d) for d in product("01", repeat=4)}
assert flip("01100110", {3, 5}) == flip("00011110", {2, 4}) == upset
assert book["01100110"] != book["00011110"]
assert decode(flip(word, {1, 2, 3})) == ("0011", 0, 1)  # Miscorrection.


def with_erasure(received, ignore):
    candidates = []
    for candidate, data in book.items():
        wrong = sum(a != b for i, (a, b) in enumerate(zip(received, candidate), 1)
                    if i != ignore)
        if wrong <= 1:
            candidates.append(data)
    return candidates


assert with_erasure(upset, 5) == ["1011"]
for clean, message in book.items():
    for ignore in range(1, 9):
        for extra in [None] + [j for j in range(1, 9) if j != ignore]:
            for value in "01":
                read = clean[:ignore-1] + value + clean[ignore:]
                if extra is not None:
                    read = flip(read, {extra})
                assert with_erasure(read, ignore) == [message]
print("Read:", upset, "without location:", decode(upset)[0],
      "ignoring position 5:", with_erasure(upset, 5))

# %% [markdown]
# ### One physical event, how many errors in each word?
#
# Place two independent codewords A and B on a 2 by 8 patch. With row-wise
# storage, a horizontal pair hits the same word twice. Instead, alternate
# word ownership across each row. Now the same pair hits each word once,
# but a vertical pair still hits one word twice. Start with clean words and
# assume both affected cells flip. The alternating layout spans both rows:
# gathering a word takes two reads on a one-row-at-a-time array. A different
# layout puts both words on one wider row and selects odd or even columns.

# %%
contiguous = ["AAAAAAAA", "BBBBBBBB"]
interleaved = ["ABABABAB", "ABABABAB"]


def errors_per_word(layout, event):
    return Counter(layout[i - 1][j - 1] for i, j in event)


for event in [{(1, 1), (1, 2)}, {(1, 1), (2, 1)}]:
    print("Event:", sorted(event))
    for layout in [contiguous, interleaved]:
        print(*layout, "=>", dict(sorted(errors_per_word(layout, event).items())))

assert errors_per_word(interleaved, {(1, 1), (1, 2)}) == {"A": 1, "B": 1}
assert errors_per_word(interleaved, {(1, 1), (2, 1)}) == {"A": 2}
wide = [w + str(i) for i in range(1, 9) for w in "AB"]
for select, w in enumerate("AB"):
    assert wide[select::2] == [w + str(i) for i in range(1, 9)]

# %% [markdown]
# ## 5. Coding challenge: let ECC tolerate one residual fault
#
# Return to **one codeword per row**, without interleaving. Permit one
# unbypassed failed cell in each word, even when it is a check bit. This
# conservatively counts every stuck cell as a potential error for some
# input. It leaves no guarantee against a second, independent error in
# that word. A product that reserves ECC for field errors may require a
# full repair instead.
#
# Can B pass with no spare rows and only one spare column? Two faults
# may remain, provided they belong to different words.

# %%
def check_ecc(solve):
    for faults, sr, sc in [(A, 1, 0), (B, 0, 1), ({(1, 2), (2, 3)}, 0, 0)]:
        check_plan(faults, sr, sc, solve(faults, sr, sc), allowed=1)
    assert solve(B, 0, 0) is None
    assert solve(B, 1, 0) is None
    assert solve(A, 0, 1) is None
    print("ECC-aware examples passed.")


def my_ecc_repair(faults, sr, sc):
    return NotImplemented


if my_ecc_repair(B, 0, 1) is not NotImplemented:
    check_ecc(my_ecc_repair)

# %% [markdown]
# ### Reference solution: fix the columns first
#
# Once the column choice is fixed, a row with **two or more** residual
# failures needs a spare. If the decoder must also correct one new error
# in the same word, even a single residual fault is too many.
# Each row is precisely one codeword. With interleaving, count by codeword ID
# instead and reconsider which row selections will remove the excess.

# %%
def ecc_repair(faults, sr, sc, extra=0):
    assert extra in (0, 1)
    for cols in subsets((j for i, j in faults), sc):
        count = Counter(i for i, j in faults if j not in cols)
        rows = {i for i, num in count.items() if num + extra > 1}
        if len(rows) <= sr:
            return rows, cols
    return None


check_ecc(ecc_repair)
assert repair(B, 0, 1) is None
print("ECC-aware plan for B:", ecc_repair(B, 0, 1))
show(B, *ecc_repair(B, 0, 1))

# %% [markdown]
# The search returns C1 first, but C5 works too. Replacing C1 leaves a
# bad **data bit** in each affected word. Replacing C5 leaves a bad
# **check bit** in each. Replacing R1 leaves both faults in the same
# word. Set every failed position to stuck-at-1 and try every four-bit
# message on each affected row. A potential error need not be a wrong bit
# on a particular read.

# %%
for label, rows, cols in [("R1", {1}, set()), ("C1", set(), {1}), ("C5", set(), {5})]:
    left = residual(B, rows, cols)
    assert len(left) == 2
    for r in (1, 2):
        stuck_cols = {j for i, j in left if i == r}
        correct = 0
        for clean, data in book.items():
            read = "".join("1" if j in stuck_cols else bit
                           for j, bit in enumerate(clean, 1))
            correct += decode(read)[0] == data
        assert correct == (12 if len(stuck_cols) == 2 else 16)
        print(label, f"only, R{r}: {len(stuck_cols)} stuck,",
              f"{correct}/16 messages recovered")

# %% [markdown]
# ### Keep the repair fixed. Change the guarantee.
#
# Let $f_i$ count the stuck positions still in use in word $i$. The decoder
# does not get their locations. With up to $e$ additional errors at other
# positions per word, require $\max_i f_i + e \le 1$. A FAIL means we
# cannot guarantee every read, not that every read is wrong.
#
# In Puzzle 4, C1 bypasses three faults but leaves two each in R4 and R5.
# C5 bypasses only two. Why is it the better choice?

# %%
P4 = {(1, 1), (2, 1), (3, 1), (4, 2), (4, 5), (5, 3), (5, 5)}
assert ecc_repair(P4, 0, 1) == (set(), {5})
for name, faults, height, c in [("B", B, 4, 1), ("B", B, 4, 5),
                                ("Puzzle 4", P4, 5, 1), ("Puzzle 4", P4, 5, 5)]:
    count = Counter(i for i, j in residual(faults, set(), {c}))
    f = [count[i] for i in range(1, height + 1)]
    print(f"{name}, C{c} replaced: {f}")
    for e in (0, 1):
        print(f"  e={e}:", "PASS" if max(f) + e <= 1 else "FAIL")

# Could another choice within the original spare limits meet the stricter rule?
assert ecc_repair(B, 1, 1, extra=1) is None
assert ecc_repair(P4, 0, 1, extra=1) is None
assert ecc_repair(B, 2, 0, extra=1) == ({1, 2}, set())

# %% [markdown]
# ## 6. What fraction of manufactured arrays can we use?
#
# Each of the $n^2$ original positions fails independently with probability
# $p$. A row is clean with probability $q=(1-p)^n$. Because different
# rows are independent, the count of bad rows is binomial. With $s$
# spare rows, sum the probabilities for 0 through $s$ bad rows.
# This model gives the **array** pass fraction, not the yield of a die
# with other circuitry and memories.
#
# For one spare row and one spare column, think of the set of cells on
# a cross. A working repair means all failures fit on **some** cross.
# Adding the probabilities for every cross would count some maps more
# than once. Partition the maps as follows:
#
# 1. No failure or a single failure.
# 2. At least two failures, all on one line. There are $2n$ such lines.
# 3. A horizontal and a vertical arm each have a failure outside the
#    intersection. The center itself may pass or fail. The $(n-1)^2$
#    positions outside the cross must pass.
#
# If two distinct crosses with distinct rows and columns cover the same
# map, their intersection consists of just two off-diagonal corners of
# a rectangle. Both must fail in case 3. Each such pair was counted twice.
# Subtract one copy for each diagonal: $2\binom{n}{2}^2$ maps. Crosses
# sharing a line can only double-count maps already in cases 1 and 2.
#
# For $p<1$, divide every term by the no-failure probability
# $P_0=(1-p)^{n^2}$. Each failure now contributes a factor
# $t=p/(1-p)$. A set of $m$ cells unrestricted by a repair contributes
# $(1+t)^m$ in total, by the binomial theorem. Thus
#
# $$
# \begin{aligned}
# Y_{1,1}/P_0
# &= 1+n^2t \\
# &\quad+ 2n[(1+t)^n-1-nt] \\
# &\quad+ n^2(1+t)[(1+t)^{n-1}-1]^2 \\
# &\quad- 2\binom{n}{2}^2 t^2.
# \end{aligned}
# $$
#
# Below we multiply $P_0$ back into each term rather than form large
# powers of $1+t$. For instance, the third line is the contribution
# $n^2 (1-p)^{(n-1)^2} [1-(1-p)^{n-1}]^2$ before subtracting duplicates.
#
# Use `log1p(-p)` for $\log(1-p)$ and `-expm1(m * log1p(-p))`
# for the probability that at least one of $m$ cells fails. This avoids
# subtracting two nearly equal numbers when $p$ is small.

# %%
def yield_rows(n, p, s):
    assert n >= 1 and 0 <= p <= 1 and s >= 0
    if p == 1:
        return float(s >= n)
    log_q = n * log1p(-p)
    bad = -expm1(log_q)
    return fsum(comb(n, k) * bad**k * exp((n-k) * log_q)
                for k in range(min(s, n) + 1))


def yield_cross(n, p):
    assert n >= 1 and 0 <= p <= 1
    if n == 1:
        return 1.0
    if p == 1:
        return 0.0
    log_good = log1p(-p)

    def clean(m):
        return exp(m * log_good)

    def hit(m):
        return -expm1(m * log_good)

    empty = clean(n*n)
    single = n*n * p * clean(n*n - 1)
    # Everything outside the selected line passes; at least two fail on it.
    line = 2*n * clean(n*n - n) * (hit(n) - n*p * clean(n-1))
    # No factor for the intersection: either state is allowed.
    crosses = n*n * clean((n-1)**2) * hit(n-1)**2
    duplicates = 2 * comb(n, 2)**2 * p**2 * clean(n*n - 2)
    return fsum([empty, single, line, crosses, -duplicates])


n, p = 1024, 1e-6
for s in (0, 1, 2):
    print(f"{s} spare rows: {yield_rows(n, p, s):.5%}")
print(f"One of each:  {yield_cross(n, p):.5%}")
assert isclose(yield_cross(n, p), 0.9109439438756992, abs_tol=1e-12, rel_tol=0)

# %% [markdown]
# ### Verify the formula without assuming it
#
# At $p=1/2$ every fail map is equally likely. Enumerate every map on
# two small arrays, ask the row-subset solver whether it passes, and
# divide by the total. Then weight those same maps by their failure counts
# to check the formula at other probabilities as well.

# %%
for size, expected in [(3, 178), (4, 1601)]:
    by_count = Counter(len(faults) for faults in maps(size)
                       if repair(faults, 1, 1) is not None)
    total = sum(by_count.values())
    assert total == expected
    print(f"{size} x {size}: {total} of {2**(size**2)} maps repairable")
    for rate in (0, 1e-6, 0.05, 0.5, 0.9, 1):
        exact = fsum(count * rate**k * (1-rate)**(size**2-k)
                     for k, count in by_count.items())
        assert isclose(exact, yield_cross(size, rate), abs_tol=1e-14, rel_tol=1e-12)

# %% [markdown]
# The two-spare yields are close for sparse independent faults, yet
# maps A and B have different answers under the same budget. To see what
# clustering changes, put four failures in a single column, then in a
# single row, then at the corners of a rectangle. Which design would you
# choose if failures mostly followed a bitline?

# %%
for label, faults in [("Column", {(i, 1) for i in range(1, 5)}),
                      ("Row", {(1, j) for j in range(1, 5)}),
                      ("Rectangle", B)]:
    print(label, "| two rows:", repair(faults, 2, 0),
          "| one of each:", repair(faults, 1, 1))

# %% [markdown]
# ## 7. Where can the two spare rows be used?
#
# Two banks each contain $m=512$ rows of 1,024 cells. Assume independent
# failures in the original cells, good spares and no ECC. Let $P_k$ be
# the probability of exactly $k$ faulty rows in one bank. Dedicated spares
# cover at most one faulty row per bank. A pair of shared spares also
# covers (2, 0) and (0, 2). The difference is $2P_2P_0$.

# %%
def bank_yields(p, m=512):
    log_q = 2 * m * log1p(-p)  # Each row has 2*m columns, for 0 <= p < 1.
    bad = -expm1(log_q)
    prob = [comb(m, k) * bad**k * exp((m-k)*log_q) for k in range(3)]
    local = (prob[0] + prob[1])**2
    shared = local + 2 * prob[2] * prob[0]
    return local, shared


for step in range(101):
    rate = step / 20 * 1e-6
    local, shared = bank_yields(rate)
    assert local <= shared
    assert isclose(shared, yield_rows(1024, rate, 2), rel_tol=1e-12)
    if step in (0, 20, 38, 100):
        print(f"{step/20:.2f} ppm: local {local:.2%}, shared {shared:.2%}, "
              f"gain {100*(shared-local):.2f} percentage points")

# Check the two policies directly on a 4 x 4 array split after row 2.
passed = Counter()
for faults in maps(4):
    rows = {i for i, j in faults}
    a = len(rows & {1, 2})
    b = len(rows & {3, 4})
    passed["local"] += max(a, b) <= 1
    passed["shared"] += a + b <= 2
observed = tuple(passed[key] / 2**16 for key in ("local", "shared"))
assert all(isclose(x, y) for x, y in zip(observed, bank_yields(0.5, m=2)))
print("4 x 4 array, passing maps at p = 1/2:", dict(passed))

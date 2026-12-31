# %% [markdown]
# # Cache memory: find the missing 240 hits
#
# A camera filter takes the absolute difference between two adjacent rows,
# pixel by pixel. Each row has 128 one-byte pixels. With two reads per
# column, that is 256 input reads in all.
# Why can a little unused space between rows turn **256 misses into 16**?
#
# **Run all** with Python 3.9 or newer. No downloads or external packages are
# needed. Try the predictions before running the next cell. Chapter 10 has
# three short programming problems, executable graders and reference answers.
#
# These are **address traces**, not timings of Python objects. A trace is
# simply a sequence of requests. A cache keeps copies of recently fetched
# data. If a read finds its data, it **hits**. Otherwise it **misses** and
# fetches a block of bytes from the next level of memory. Start each run
# empty, serve one request at a time and fetch nothing ahead of a request.
# The last chapter compares the model with a separate, timed C++ experiment.
#
# ## 1. One byte, one aligned block
#
# Number blocks from 0. With 16 bytes per block, the first three blocks
# begin at addresses 0, 16 and 32. Byte 37 is in block 2,
# five bytes past its start. Eight cache slots can hold eight different
# blocks. Suppose the only possible slot for a block is its remainder on
# division by eight. For a 16-bit address, the offset within the block
# takes four bits. The slot index takes three more. The remaining nine
# bits, the tag, distinguish the blocks that share this slot.
# Python's divmod returns the quotient and remainder together. For
# example, divmod(37, 16) returns (2, 5): block 2, offset 5.
# **Which field changes from byte 37 to 38? From 37 to 165?**

# %%
from collections import Counter
from functools import lru_cache
from itertools import permutations, product
from math import gcd


def geometry(capacity, line_size, ways):
    if min(capacity, line_size, ways) < 1 or capacity % (line_size * ways):
        raise ValueError("need a positive, whole number of sets")
    return capacity // (line_size * ways)


def split(address, line_size, sets):
    if address < 0:
        raise ValueError("expected a nonnegative byte address")
    block, offset = divmod(address, line_size)
    tag, index = divmod(block, sets)
    return tag, index, offset


print("byte   tag      set     offset")
for address in (37, 38, 165):
    tag, index, offset = split(address, 16, 8)
    print(f"{address:3}  {tag:09b}  {index:03b}     {offset:04b}")
    assert (tag * 8 + index) * 16 + offset == address


# %% [markdown]
# ## 2. Keep the block, not just the byte
#
# A set is the group of slots a block can use. In a direct-mapped cache
# each set has just one slot, called a line. An empty line cannot hit, even
# if the requested tag is zero. We use None for an invalid entry. Storing the
# full block number instead of only the tag makes evictions easy to read.
# Within a given set, comparing block numbers is equivalent to comparing tags.
# The keyword yield gives us one row of the trace at a time. The next
# iteration resumes the function with the same cache contents.

# %%
def direct(addresses, capacity=128, line_size=16):
    slots = [None] * geometry(capacity, line_size, 1)
    for address in addresses:
        tag, index, offset = split(address, line_size, len(slots))
        block = address // line_size
        old = slots[index]
        slots[index] = block
        yield address, index, tag, offset, old, block, old == block


def inspect_direct(addresses):
    print("byte  set  tag  offset   old  new")
    for a, s, t, off, old, new, hit in direct(addresses):
        print(f"{a:4} {s:4} {t:4} {off:6} {str(old):>5} {new:4}  "
              f"{'hit' if hit else 'miss'}")


inspect_direct([14, 15, 16, 17, 18, 31, 32])
print()
inspect_direct([0, 128, 1, 129, 2, 130])
print()
inspect_direct([37, 38, 165, 37])


# %% [markdown]
# The first trace touches three blocks and misses three times. The second
# touches **two** blocks but misses six times. Every request after the first
# evicts the block just used. Seven other slots sit idle. In the third
# trace the final 37 misses: bytes 37 and 165 have the same offset in
# their blocks, but slot 2 now holds tag 1, not tag 0.
#
# ## 3. Give each block a choice
#
# A way is one slot within a set. With two ways, each set holds two
# blocks. At fixed capacity we now have four sets, not eight. With
# eight ways we have just one set: any block can go in any slot.
# This last organization is called **fully associative**.
# Inside each set, order blocks from least recently
# used (LRU) to most recently used. A hit moves its block to the end.
# On a miss, evict from the front only when the set is full.
#
# The following lists keep the replacement order visible. Searching a list
# takes at most as many comparisons as there are ways. This is a software
# model, not a claim that hardware compares the tags one at a time.

# %%
def events(addresses, capacity, line_size, ways):
    sets = geometry(capacity, line_size, ways)
    cache = [[] for _ in range(sets)]
    for address in addresses:
        if address < 0:
            raise ValueError("expected a nonnegative byte address")
        block = address // line_size
        group = cache[block % sets]
        hit = block in group
        victim = None
        if hit:
            group.remove(block)
        elif len(group) == ways:
            victim = group.pop(0)
        group.append(block)
        yield block, hit, victim


def simulate_cache(addresses, capacity, line_size, ways):
    hits = misses = 0
    for _, hit, _ in events(addresses, capacity, line_size, ways):
        if hit:
            hits += 1
        else:
            misses += 1
    return hits, misses


pair = [0, 128, 1, 129, 2, 130]
for ways in [1, 2, 4, 8]:
    print(f"{ways} way(s):", simulate_cache(pair, 128, 16, ways), "(hits, misses)")
assert simulate_cache(pair, 128, 16, 1) == (0, 6)
assert simulate_cache(pair, 128, 16, 2) == (4, 2)


# %% [markdown]
# ## 4. Which block should go?
#
# Now each **letter is a whole block**, not a byte address. Use one set of
# three slots. When D first arrives in A B C A D, which block does FIFO
# sacrifice? How does the second A change the LRU choice?
#
# First in, first out (FIFO) compares installation times. LRU compares
# last-use times. OPT (also called MIN) discards the block whose next use
# is farthest away; a block never used again is ideal. OPT knows the
# future; it is a benchmark, not a policy this hardware could implement.
# Random uses the same deterministic seed and slot order as the browser game.

# %%
def play(trace, policy, slots=3):
    contents = [None] * slots
    born, used = {}, {}
    state = 17
    log = []
    for t, key in enumerate(trace):
        hit = key in contents
        if hit:
            pos = contents.index(key)
        elif None in contents:
            pos = contents.index(None)
        elif policy == "FIFO":
            pos = min(range(slots), key=lambda j: born[j])
        elif policy == "LRU":
            pos = min(range(slots), key=lambda j: used[j])
        elif policy == "Random":
            state = (1664525 * state + 1013904223) % 2**32
            pos = state * slots // 2**32
        elif policy == "OPT":
            def next_use(j):
                return next((k for k in range(t + 1, len(trace))
                             if trace[k] == contents[j]), len(trace))
            pos = max(range(slots), key=next_use)
        else:
            raise ValueError(policy)
        if not hit:
            born[pos] = t
        used[pos] = t
        contents[pos] = key
        log.append((hit, "".join(c or "." for c in contents)))
    return log


game = "ABCADBACD"
print("Request  ", "   ".join(game))
for policy, expected in [("FIFO", 5), ("LRU", 7), ("Random", 6), ("OPT", 5)]:
    result = play(game, policy)
    misses = sum(not hit for hit, _ in result)
    print(f"{policy:8}", " ".join(c for _, c in result), misses, "misses")
    assert misses == expected


# %% [markdown]
# **Is five really optimal?** We miss once on the first visit to each of
# A, B, C and D. To bring in D, we must evict one of A, B or C. All three
# appear in the next three requests, so at least one more miss is inevitable.
#
# We can check that bound by trying every possible eviction. At the same
# position in the trace, two histories with the same residents have the
# same remaining requests and choices. Caching the best answer for that
# state avoids repeated work. The search does not use OPT's rule.

# %%
def optimum(trace, slots):
    @lru_cache(None)
    def future(i, resident):
        if i == len(trace):
            return 0
        k = trace[i]
        if k in resident:
            return future(i + 1, resident)
        if len(resident) < slots:
            return 1 + future(i + 1, resident | {k})
        return 1 + min(future(i + 1, (resident - {v}) | {k}) for v in resident)
    return future(0, frozenset())


assert optimum(game, 3) == 5
anomaly = "123412512345"
for slots in [3, 4]:
    print(slots, "slots:", {
        p: sum(not h for h, _ in play(anomaly, p, slots))
        for p in ["FIFO", "LRU", "OPT"]
    })


# %% [markdown]
# FIFO can miss more often with more slots, even with only one set.
# This is Bélády's anomaly. Do not conclude that LRU must have the same
# behavior: in a fully associative LRU cache, the most recent three distinct
# blocks are always a subset of the most recent four.
#
# ## 5. A second cache explains the misses
#
# Feed the same requests to a fully associative LRU cache with the same
# number of lines. This reference cache also updates on hits. If the target
# misses, ask whether this is the block's first visit (compulsory). Otherwise
# a reference hit indicates conflict, and a reference miss indicates capacity
# under this classification. We classify only the target's misses.

# %%
def classify(addresses, capacity=128, line_size=16, ways=1):
    trace = list(addresses)
    target = events(trace, capacity, line_size, ways)
    full = events(trace, capacity, line_size, capacity // line_size)
    seen = set()
    for (block, hit, _), (_, ref_hit, _) in zip(target, full):
        if hit:
            kind = "hit"
        elif block not in seen:
            kind = "compulsory"
        elif ref_hit:
            kind = "conflict"
        else:
            kind = "capacity"
        seen.add(block)
        yield kind


# The article lists blocks. Pass the first byte address of each one.
case = [0, 2, 0, 1, 2]
addresses = [16 * block for block in case]
kinds = list(classify(addresses, capacity=32))
assert kinds == ["compulsory", "compulsory", "conflict", "compulsory", "capacity"]
for block, a, kind in zip(case, addresses, kinds):
    print(f"block {block}, address {a:2} : {kind}")


# %% [markdown]
# The reference can keep both 0 and 2, so it hits on the third request.
# That hit makes 0 the more recent block. When 1 arrives, the reference
# discards 2. Neither cache can supply 2 on the last request.
#
# ## 6. Back to the camera
#
# Pixel x of row y sits at byte y × (width + padding) + x. Read down the
# small stack of rows before moving right one pixel. There are no output
# stores or instruction fetches in this experiment. The base address is
# zero. The first and last block need not be fully used if a row is misaligned.
#
# **Predict:** will changing the gap from 16 to 17 bytes cost another miss?

# %%
def camera(width=128, rows=2, padding=0):
    return (y * (width + padding) + x for x in range(width) for y in range(rows))


print("gap   hits  misses   first visits   conflict   capacity")
for pad, expected in [(0, 256), (1, 256), (4, 208), (8, 144),
                      (12, 80), (16, 16), (17, 17), (128, 256)]:
    tally = Counter(classify(camera(padding=pad)))
    hits, misses = simulate_cache(camera(padding=pad), 128, 16, 1)
    assert misses == expected == 256 - tally["hit"]
    print(f"{pad:3} {hits:6} {misses:7} {tally['compulsory']:14}"
          f" {tally['conflict']:10} {tally['capacity']:10}")


# %% [markdown]
# At a 16-byte gap, the second row begins at block 9 rather than 8.
# At 17 bytes, the row begins **one byte into** block 9. Its last pixel
# occupies a ninth block. This extra miss is compulsory, not a conflict.
#
# For a stride of d **whole lines**, two visits v rows apart repeat the
# same set precisely when vd is a multiple of the number of sets S.
# Divide by gcd(S, d): the smallest positive v is S / gcd(S, d).
# This argument applies at a fixed column. Nonintegral line strides
# need the full byte-address calculation.

# %%
for d in [8, 9, 10, 12, 16]:
    indices = [(i * d) % 8 for i in range(8)]
    assert len(set(indices)) == 8 // gcd(8, d)
    print("stride", d, "lines:", indices)
for rows in [2, 3]:
    counts = [simulate_cache(camera(rows=rows), 128, 16, w)[1] for w in (1, 2, 4)]
    print(f"{rows} rows; misses with 1, 2, 4 ways:", counts)
    assert counts == ([256, 16, 16] if rows == 2 else [384, 384, 24])


# %% [markdown]
# ### Fixed layout, different read order (Lab 08)
#
# In a group of four columns, read A[0] through A[3] before asking for
# B[0] through B[3]. Hold A's four pixels outside the cache, as if in
# registers. As each B pixel arrives, subtract it from its partner.
# We still count only input reads, not stores to an output image.
#
# **Predict:** what happens to A's first 16-byte block when B[0]
# arrives? Will A[4] hit? Try grouping 1, 2, 4, 8 and 16 columns.

# %%
def grouped_reads(group):
    # Two aligned rows of 128 pixels, no padding.
    for start in range(0, 128, group):
        for base in [0, 128]:
            for x in range(start, min(start + group, 128)):
                yield base + x


pixels = [(x * 13 + x // 5) % 256 for x in range(256)]
expected = [abs(pixels[x] - pixels[128 + x]) for x in range(128)]
print("Group   Hits   Misses   Bytes fetched")
for group in [1, 2, 4, 8, 16]:
    trace = list(grouped_reads(group))
    assert sorted(trace) == list(range(256))   # Every input exactly once
    held = {}
    output = []
    for a in trace:
        if a < 128:
            held[a] = pixels[a]
        else:
            output.append(abs(held.pop(a - 128) - pixels[a]))
        assert len(held) <= group
    assert not held and output == expected
    hits, misses = simulate_cache(trace, 128, 16, 1)
    assert misses == 2 * (128 // group)
    print(f"{group:5} {hits:6} {misses:8} {16 * misses:15}")

print("First 16 requests, group of 4:", list(grouped_reads(4))[:16])
assert list(grouped_reads(1)) == list(camera())


# %% [markdown]
# B[0] evicts A's block. At group size 4, A[4] must fetch it again.
# Each group starts with one miss for A and another for B. The other
# reads in each run hit because the group fits **within one aligned
# block per row**. For these five sizes, 128 divided by the group
# size counts the groups, so the misses are 256, 128, 64, 32 and 16.
# The formula does not extend to arbitrary sizes: a group can straddle
# two lines. A group of 32 would still have to fetch all 16 distinct
# input blocks. The Python dictionary above checks which pixels we must
# retain. Its own memory accesses do not enter the trace.
#
# Now compare four ways to reach the same minimum. Reset to the original
# camera and cache each time; change just one property.

# %%
for name, trace, capacity, ways in [
    ("original", camera(), 128, 1),
    ("16 B padding", camera(padding=16), 128, 1),
    ("two ways", camera(), 128, 2),
    ("double capacity", camera(), 256, 1),
    ("group 16", grouped_reads(16), 128, 1),
]:
    counts = Counter(classify(trace, capacity, 16, ways))
    assert counts["compulsory"] == 16 and counts["capacity"] == 0
    assert counts["conflict"] == (240 if name == "original" else 0)
    print(f"{name:16} {256 - counts['hit']:3} misses, {counts['conflict']:3} conflicts")

assert simulate_cache(grouped_reads(32), 128, 16, 1) == (240, 16)
assert simulate_cache(camera(padding=128), 256, 16, 1) == (0, 256)


# %% [markdown]
# With 16 direct-mapped slots, blocks 0 and 8 have separate homes.
# But a 128-byte gap would place B at block 16, back in slot 0.
# More capacity helps here only if it changes the collision.
#
# ## 7. Which copy is current?
#
# A tiny value-level model makes write policy visible. There is only one
# slot. A, B and C are byte addresses 0, 16 and 32. Each write touches one
# byte; a fill or dirty eviction transfers 16 bytes. Count payload bytes
# only, without headers or write combining.
#
# Write-through (WT) sends each store down immediately. Write-back (WB)
# records a dirty line. Separately, on a store miss, allocate means fetch
# the line before updating it; bypass means write around the cache.

# %%
def write_demo(policy, allocate):
    memory = bytearray(48)
    line = bytearray(16)
    base = None
    dirty = False
    incoming = outgoing = 0
    trace = [(0, 10), (0, 20), (0, 30), (16, None), (32, None), (0, None)]
    for a, value in trace:
        start = a - a % 16
        store = value is not None
        if base != start and store and not allocate:
            memory[a] = value
            outgoing += 1
        else:
            if base != start:
                if dirty:
                    memory[base:base+16] = line
                    outgoing += 16
                    dirty = False
                base = start
                line[:] = memory[base:base+16]
                incoming += 16
            if store:
                line[a - base] = value
                if policy == "WT":
                    memory[a] = value
                    outgoing += 1
                else:
                    dirty = True
            else:
                assert line[a - base] == (30 if a == 0 else 0)
        op = f"W {a}={value}" if store else f"R {a}"
        yield op, line[0] if base == 0 else None, memory[0], dirty, incoming, outgoing


for policy in ["WB", "WT"]:
    for allocate in [True, False]:
        log = list(write_demo(policy, allocate))
        totals = log[-1][-2:]
        expected = (64, 16 if policy == "WB" else 3) if allocate else (48, 3)
        assert totals == expected
        print(policy, "allocate" if allocate else "bypass", "read/write bytes:", totals)

print("Request   cached A   lower A   dirty   bytes in/out")
for op, cached, lower, dirty, read, sent in write_demo("WB", True):
    print(f"{op:8} {str(cached):>8} {lower:9} {str(dirty):>7} {read:7} / {sent}")


# %% [markdown]
# With bypass, all three stores miss and never install A. That is why WT
# and WB happen to agree here. A previous read of A would change the story.
# A write-back eviction transfers a whole line even if only one byte changed.
# Whether this costs more time depends on the next level and how transactions
# overlap; a byte count alone cannot tell us.
#
# ### Try a serial cycle model
#
# Suppose every request spends one cycle at level 1. Each miss costs
# another five cycles to check level 2. If level 2 also misses, charge
# another 100 cycles for memory. There are no overlapping requests,
# stores, evictions of dirty lines or prefetches in this read-only model.
# Of 1,000 loads, 100 reach level 2 and 20 reach memory. The second
# miss rate is 20% **of the 100 lookups there**. Only 2% of all loads
# reach memory. How much does the average change if we halve the number
# of memory trips but add one cycle to every level-1 lookup?

# %%
def cycles_per_load(loads, l1_misses, l2_misses, t1=1, t2=5, extra=100):
    assert loads > 0 and loads >= l1_misses >= l2_misses >= 0
    return (loads * t1 + l1_misses * t2 + l2_misses * extra) / loads


before = cycles_per_load(1000, 100, 20)
same_lookup = cycles_per_load(1000, 100, 10)
after = cycles_per_load(1000, 100, 10, t1=2)
print("Original cycles per load:", before)
print("Halve memory trips only:", same_lookup)
print("Also charge an extra cycle at level 1:", after)
assert same_lookup == 2.5
assert before == after == 3.5


# %% [markdown]
# Ten avoided trips save 1,000 cycles. A one-cycle surcharge paid 1,000
# times uses the entire saving. Try charging 150 cycles per trip instead.

# ## 8. Separate storage order from traversal order
#
# Storage order tells us where a value lives. In a row-major array of
# side N, the first i rows take up i × N elements. Entry (i, j) sits
# another j elements beyond that, counting from zero. In column-major
# storage, the same entry is at position j × N + i instead. Traversal
# order tells us **which entry we request next**, independent of storage.
#
# Each four-byte element starts at a multiple of four, so it never spans
# two 16-byte lines. One request for its first byte gives the right line
# lookup. Start with N = 4. One aligned row fits exactly in one block.


# %%
def scan(n, storage, traversal):
    if storage not in ("row", "column") or traversal not in ("row", "column"):
        raise ValueError("choose row or column for each order")
    for outer in range(n):
        for inner in range(n):
            i, j = (outer, inner) if traversal == "row" else (inner, outer)
            index = i * n + j if storage == "row" else j * n + i
            yield 4 * index


for traversal in ["row", "column"]:
    trace = list(scan(4, "row", traversal))
    print(traversal, "scan, blocks:", [a // 16 for a in trace])
    for slots in [4, 2]:
        _, misses = simulate_cache(trace, 16 * slots, 16, slots)
        assert misses == (16 if traversal == "column" and slots == 2 else 4)
        print(f"  {slots} fully associative slots: {misses} misses")


# %% [markdown]
# A column walk visits three other blocks before coming back to block 0.
# Four slots can keep all four, but with two slots block 0 is already
# gone by the time we reach block 2. Now enlarge the matrix to 16 × 16.
# Use 256 bytes, 16-byte lines and two ways. Hold storage fixed and try
# both walks, then switch storage and do it again.

# %%
for storage, traversal in product(["row", "column"], repeat=2):
    addresses = list(scan(16, storage, traversal))
    hits, misses = simulate_cache(addresses, 256, 16, 2)
    print(f"{storage:6} storage, {traversal:6} scan: {misses:3} misses",
          "byte addresses:", addresses[:5])
    assert misses == (64 if storage == traversal else 256)


# %% [markdown]
# A column scan of a row-major array visits one 4-byte element of each
# row before returning to the next element of the first row. Why do all
# accesses miss if this cache has room for exactly 16 lines and there are
# 16 rows? Compare a fully associative reference.
#
# **Prediction:** halving the array dimensions should help. Is that because
# a column becomes contiguous or for a different reason?

# %%
for n in (16, 8):
    trace = list(scan(n, "row", "column"))
    print(f"N = {n}; span {4*n*n} bytes; step {4*n} bytes")
    print(" First column, 2-way set indices:", [(a // 16) % 8 for a in trace[:n]])
    for ways in (2, 16):
        counts = Counter(classify(trace, 256, 16, ways))
        misses = n*n - counts["hit"]
        assert misses == (256 if n == 16 and ways == 2 else n*n // 4)
        print(f" {ways:2} ways: {misses:3} misses", dict(counts))


# %% [markdown]
# For N = 16, a step of 64 bytes advances four lines, so all the first
# column's blocks map to just two of the eight sets. Give all 16 slots
# to a single set instead. The first column misses 16 times, then the
# next three columns hit. Four groups of four columns need 64 fills.
# For N = 8, the entire array fits in this cache. Even with two ways,
# each set needs only two slots. A column step is still not contiguous.
#
# ## 9. How much data moves during a matrix product?
#
# To compute C[i,j], multiply row i of A by column j of B, one pair of
# values at a time, and sum the products. The index k selects a pair.
# As in the article, C[0,1] pairs [2, 3] with [5, 7]: 2 × 5 + 3 × 7 = 31.
# A schedule is just a list of triples (i, j, k) saying which product
# to add where. In ijk order, k changes fastest: we finish one output
# before moving on. In ikj order, j changes fastest: we contribute to
# several outputs before returning to the first one.
#
# A transpose swaps rows and columns. Reading BT[j,k] instead of B[k,j]
# gives the same value at a different position in the array. Compare the
# first four updates below. At which step does C[0,1] reach 10? At
# which step does it reach 31? Notice what else changes in between.

# %%
def schedule(n, order="ijk"):
    assert sorted(order) == list("ijk")
    # product(..., repeat=3) acts like three nested loops, last index fastest.
    for indices in product(range(n), repeat=3):
        loc = dict(zip(order, indices))
        yield loc["i"], loc["j"], loc["k"]


a = [[2, 3], [1, 4]]
b = [[6, 5], [8, 7]]
bt = [[b[k][j] for k in range(2)] for j in range(2)]
for order in ["ijk", "ikj"]:
    c = [[0, 0], [0, 0]]
    print(order, "first four updates:")
    for step, (i, j, k) in enumerate(schedule(2, order)):
        assert b[k][j] == bt[j][k]
        c[i][j] += a[i][k] * b[k][j]
        if step < 4:
            print(f"  C[{i},{j}] += {a[i][k]} × {b[k][j]}   =>   {c}")
    print("  Final:", c)
    assert c == [[36, 31], [38, 33]]


# %% [markdown]
# ### Count requests rather than arithmetic operations
#
# Fix three contiguous row-major matrices A, B and C in that order, starting
# at byte zero. Each element occupies four bytes. For N = 16 each matrix
# occupies 1,024 bytes. The first update reads addresses 0, 1024 and 2048
# and writes address 2048. The cache starts empty;
# memory already holds the inputs and a zero-filled C. Each update
# issues **read A, read B, read C, write C**. With N = 16 this means
# 16 × 16 outputs, 16 products per output and 4 requests per product:
# 16,384 requests. Writing C must hit because we just read it.
# No registers retain elements between updates, even when that would help.
# For BT we start with the transposed copy in place of B: building it
# is **not** counted. On a miss a whole block comes in. A dirty eviction
# sends out another whole block. Thus bytes moved = line size × (misses
# + dirty evictions). Do not flush resident data at the end.
#
# A tile is a square of neighboring entries. Instead of sweeping whole
# rows, the blocked loop works on small tiles of A, B and C at a time.
# The outer loops choose their starting indices; the inner loops visit
# entries. For example, a tile starting at 4 with side 4 covers indices
# 4 through 7, or just 4 and 5 if the matrix has side 6.

# %%
def tiled(n, tile):
    # Tiles in ii, kk, jj order. Include partial tiles at the edges.
    for ii, kk, jj in product(range(0, n, tile), repeat=3):
        for i in range(ii, min(ii + tile, n)):
            for k in range(kk, min(kk + tile, n)):
                for j in range(jj, min(jj + tile, n)):
                    yield i, j, k


def matrix_trace(n, updates, transpose=False):
    size = n * n
    for i, j, k in updates:
        b = j * n + k if transpose else k * n + j
        yield 4 * (i * n + k)              # read A
        yield 4 * (size + b)               # read B or BT
        yield 4 * (2 * size + i * n + j)   # read C
        yield 4 * (2 * size + i * n + j)   # write C


def traffic(n, updates, transpose=False, capacity=256, line_size=16, ways=2):
    assert line_size % 4 == 0
    trace = matrix_trace(n, updates, transpose)
    dirty = set()
    fills = writebacks = 0
    for pos, (block, hit, victim) in enumerate(events(trace, capacity, line_size, ways)):
        fills += not hit
        if victim in dirty:
            dirty.remove(victim)
            writebacks += 1
        if pos % 4 == 3:   # The fourth request writes the C just read.
            assert hit
            dirty.add(block)
    payload = (fills + writebacks) * line_size
    return fills, writebacks, payload


n = 16
assert list(matrix_trace(n, [(0, 0, 0)])) == [0, 1024, 2048, 2048]
assert sorted(tiled(6, 4)) == list(schedule(6))
print("Case      Misses   Dirty evictions   Total bytes")
for name, updates, bt, expected in [
    ("ijk", schedule(n), False, (5400, 564, 95424)),
    ("ikj", schedule(n, "ikj"), False, (2568, 588, 50496)),
    ("ijk/BT", schedule(n), True, (2568, 567, 50160)),
    ("tile 4", tiled(n, 4), False, (2724, 732, 55296)),
]:
    misses, evictions, payload = traffic(n, updates, bt)
    assert (misses, evictions, payload) == expected
    print(f"{name:8} {misses:7} {evictions:17} {payload:13}")


# %% [markdown]
# The ikj and BT runs happen to have identical miss counts. But ikj writes
# 21 more dirty lines to the next level: 336 extra bytes. Would a transpose
# still be worth doing if you used B only once? The answer requires counting
# the cost of preparing the extra copy.
#
# Try several tile sizes. Three 4 × 4 tiles require only 192 bytes of data
# in a 256-byte cache. That does **not** imply they fit in the available
# ways of each set. All three matrix bases map to set zero in this model.

# %%
for tile in [1, 2, 3, 4, 8, 16]:
    misses, evictions, payload = traffic(16, tiled(16, tile))
    print(f"tile {tile:2}: {misses:5} misses, {evictions:4} dirty evictions, "
          f"{payload:6} bytes")
assert traffic(16, tiled(16, 16)) == traffic(16, schedule(16, "ikj"))


# %% [markdown]
# A tile of side 16 covers the whole matrix, so the inner loops simply
# run in ikj order. Side 1 also gives ikj, this time in the outer loops.
# What about side 4? Keep the same 16 slots and try a different mapping.
# Do the top-left tiles of A, B and C compete for the same slots?

# %%
for ways in (2, 16):
    sets = geometry(256, 16, ways)
    print(f"Ways per set: {ways}; sets: {sets}")
    for name, base in [("A", 0), ("B", 1024), ("C", 2048)]:
        # Four rows, each beginning with four elements in one aligned line.
        indices = [((base + 64 * row) // 16) % sets for row in range(4)]
        print(f"  {name} tile uses sets {indices}")
    plain = traffic(16, schedule(16, "ikj"), ways=ways)[0]
    blocked = traffic(16, tiled(16, 4), ways=ways)[0]
    assert (plain, blocked) == ((2568, 2724) if ways == 2 else (1152, 576))
    print(f"  Misses: ikj {plain}, blocked {blocked}")


# %% [markdown]
# At two ways, six lines want set 0 and another six want set 4. Each
# set can hold just two. At 16 ways the single set can accommodate all
# twelve lines. The blocked loop now wins on misses, even though we
# changed neither the data capacity nor the calculation.
#
# ## 10. Three programming challenges
#
# Replace the bodies of the three functions starting with **my_**.
# Run each grader by uncommenting its final line. All tests work offline.
# The reference answers follow the last challenge.
#
# ### A. Rebuild the read simulator
#
# Recreate the behavior of simulate_cache without calling it or events. Return
# **(hits, misses)**. Each address is a nonnegative integer requesting one
# byte. Assume valid geometry. The trace may be a generator: read it once.
# Evict the least recently used block of the selected set only when full.
#
# The grader checks the answer a different way. A previously requested
# block survives exactly when fewer than **ways** distinct competing blocks
# in its set have appeared since its last use.

# %%
def my_cache(addresses, capacity, line_size, ways):
    raise NotImplementedError("Keep a separate history for each set.")


def by_history(trace, capacity, line_size, ways):
    sets = geometry(capacity, line_size, ways)
    blocks = [a // line_size for a in trace]
    last = {}
    hits = 0
    for t, b in enumerate(blocks):
        if b in last:
            since = blocks[last[b] + 1:t]
            competitors = {x for x in since if x % sets == b % sets}
            hits += len(competitors) < ways
        last[b] = t
    return hits, len(blocks) - hits


def grade_cache(fn):
    count = 0
    for size in range(6):
        for trace in product([0, 1, 16, 32], repeat=size):
            for ways in (1, 2):
                got = fn(iter(trace), 32, 16, ways)
                wanted = by_history(trace, 32, 16, ways)
                assert got == wanted, (trace, ways, got, wanted)
                count += 1
    for args in [(128, 16, 1), (128, 16, 2), (128, 16, 8), (32, 4, 4)]:
        trace = [0, 128, 1, 129, 2, 130, 16, 31, 8, 256, 128, 0, 8]
        assert fn(iter(trace), *args) == by_history(trace, *args), args
        count += 1
    print(f"Read simulator: {count} checks passed")


# grade_cache(my_cache)


# %% [markdown]
# ### B. Spend the fewest bytes on padding
#
# Use the camera trace of Chapter 6. For every integer gap in bytes from
# **0 through max_padding**, start cold and count misses. Return the gap
# with the fewest misses; break ties with the **smallest gap**. Return just
# the padding, not the stride, miss count or total extra space.
#
# For example, if gaps of 16 and 32 bytes both reach 16 misses, and no
# smaller gap works as well, the answer is 16. Include gaps smaller than
# a line, and do not assume a whole-line stride. One test has a best gap
# of six bytes for four-byte lines.

# %%
def my_padding(width, rows, capacity, line_size, ways, max_padding):
    raise NotImplementedError("Try camera and simulate_cache.")


def grade_padding(fn):
    cases = [
        # width, rows, capacity, line size, ways, budget; expected gap
        ((128, 2, 128, 16, 1, 128), 16),
        ((128, 2, 128, 16, 1, 8), 8),
        ((128, 2, 128, 16, 2, 128), 0),
        ((128, 3, 128, 16, 2, 32), 16),
        ((14, 3, 16, 4, 1, 12), 6),
        ((12, 2, 32, 4, 1, 0), 0),
    ]
    for args, wanted in cases:
        got = fn(*args)
        assert got == wanted, (args, got, wanted)
    print(f"Padding: {len(cases)} checks passed")


# grade_padding(my_padding)


# %% [markdown]
# ### C. Change the order, keep the product
#
# Return an iterable of triples (i, j, k). Include every valid triple exactly
# once. You can reorder the loops or use tiles, but cannot change how A,
# B and C are stored. The grader performs the updates on small integer
# matrices, then checks the result against independently computed dot
# products. Integer arithmetic avoids floating-point rounding differences.
#
# The performance goal is **fewer than 95,424 bytes** for N = 16 under
# Chapter 9's write-back model. No transpose or final flush. Your function
# also needs to work for N = 3 and N = 5, including any partial tiles.

# %%
def my_schedule(n):
    raise NotImplementedError("What becomes contiguous if j varies fastest?")


def grade_schedule(fn):
    for n in [3, 5, 16]:
        # Accept lists and other iterable triples as well as tuples.
        updates = [tuple(triple) for triple in fn(n)]
        assert len(updates) == n**3, (n, len(updates))
        assert set(updates) == set(product(range(n), repeat=3)), n
        a = [[i - 2*k for k in range(n)] for i in range(n)]
        b = [[3*k + j + 1 for j in range(n)] for k in range(n)]
        c = [[0] * n for _ in range(n)]
        for i, j, k in updates:
            c[i][j] += a[i][k] * b[k][j]
        for i, j in product(range(n), repeat=2):
            assert c[i][j] == sum(a[i][k] * b[k][j] for k in range(n))
        if n == 16:
            baseline = traffic(n, schedule(n))[2]
            payload = traffic(n, updates)[2]
            assert payload < baseline, f"{payload} bytes, need < {baseline}"
            print(f"Correct products; {baseline} -> {payload} bytes for N = {n}")


# grade_schedule(my_schedule)


# %% [markdown]
# ### Reference answers
#
# For A, an ordered dictionary stores the blocks of each set, oldest
# use first. On a hit, move the block to the end. On a full-set miss,
# remove the first entry. Only the keys matter, so all values are None.
# For B, comparing pairs in Python implements the tie break: compare
# misses first, then padding.
# For C, compare the six simple loop orders. Which one makes B and C
# contiguous while keeping the same A element during each inner loop?

# %%
from collections import OrderedDict


def ordered_lru(addresses, capacity, line_size, ways):
    sets = geometry(capacity, line_size, ways)
    cache = [OrderedDict() for _ in range(sets)]
    hits = misses = 0
    for address in addresses:
        block = address // line_size
        group = cache[block % sets]
        if block in group:
            hits += 1
            group.move_to_end(block)
        else:
            misses += 1
            if len(group) == ways:
                group.popitem(last=False)
            group[block] = None
    return hits, misses


def best_padding(width, rows, capacity, line_size, ways, max_padding):
    def score(p):
        addresses = camera(width, rows, p)
        _, misses = simulate_cache(addresses, capacity, line_size, ways)
        return misses, p

    return min(range(max_padding + 1), key=score)


def matmul_order(n):
    for i in range(n):
        for k in range(n):
            for j in range(n):
                yield i, j, k


for order in permutations("ijk"):
    payload = traffic(16, schedule(16, order))[2]
    print("".join(order), f"{payload:6} bytes")

grade_cache(ordered_lru)
grade_padding(best_padding)
grade_schedule(matmul_order)


# %% [markdown]
# ## 11. A stopwatch, not a miss counter
#
# Keep the logical matrix fixed at 2048 × 2048, stored by rows. Increase
# the row stride from 8192 to 8256 bytes without changing any input value.
# In the **column** loop this changes the distance between each pair of
# consecutive loads inside the inner loop. In the **row** loop it changes
# the step only when crossing from one row to the next.
#
# For a row stride of s elements, entry (i, j) sits at element i × s + j.
# Use s = 2064 instead of 2048: the inner column walk now steps by
# 4 × 2064 bytes. It still does only 2048 loads per column. This is a
# sum over every entry, not alternating reads from the camera or a
# matrix multiplication.
#
# This separate [C++ experiment](https://pilkwangkim.github.io/assets/notebooks/cache-memory.cpp)
# sums unsigned 32-bit integers into a 64-bit accumulator. The array
# starts at a 128-byte-aligned address. The program initializes the data
# before timing, checks each result and prints the measurements afterward.
# It uses one thread without binding it to a particular core, and measures
# elapsed time with a clock that cannot run backward. There is no deliberate
# cache flush between scans. One pair means one row scan and one column
# scan. After two warm-up pairs, each configuration gets ten timed pairs,
# alternating which scan comes first. The [raw CSV](https://pilkwangkim.github.io/assets/notebooks/cache-memory-timings.csv)
# includes the order and checksums. Run with Clang:
#
# ```sh
# c++ -O3 -std=c++17 -fno-vectorize -fno-slp-vectorize cache-memory.cpp -o scan
# ./scan
# ```
#
# Below: recorded nanoseconds on Apple M4 Pro, macOS 27.2.1, Apple clang
# 21.0.0. The stride in the data is in **elements**. Padding is 16 elements
# (64 bytes), not the 16 bytes of the earlier camera example.
# Sort the ten measured times and average the fifth and sixth to get the
# median. Divide by a million to convert nanoseconds to milliseconds.
# Compute the ratio of the two medians, not the median of paired ratios.

# %%
from statistics import median

# (dimension, stride in elements, scan) -> nanoseconds, in order of pair number
timings = {
    (256, 256, "row"): [
        37542, 37500, 37541, 37542, 37583,
        37416, 37458, 37416, 37375, 37333,
    ],
    (256, 256, "column"): [
        84750, 75375, 76084, 75667, 81417,
        81208, 78167, 77750, 78583, 78333,
    ],
    (1024, 1024, "row"): [
        621958, 527750, 518750, 518875, 525791,
        462625, 469750, 462166, 453500, 423375,
    ],
    (1024, 1024, "column"): [
        1938875, 1927708, 1661042, 1671875, 1618000,
        1489125, 1476292, 1500292, 1332292, 1320833,
    ],
    (2048, 2048, "row"): [
        1421792, 1189584, 1151875, 1114459, 1102750,
        1105084, 1094834, 1021166, 1079375, 1115084,
    ],
    (2048, 2048, "column"): [
        7465041, 5558333, 6132708, 6598292, 5087708,
        5979333, 4924500, 5118208, 5567417, 4994375,
    ],
    (2048, 2064, "row"): [
        1117000, 1091375, 1072750, 1054084, 1057916,
        1077792, 1084167, 1085541, 1097125, 1081250,
    ],
    (2048, 2064, "column"): [
        1999458, 2019208, 1978625, 1939583, 2031042,
        2074416, 2053708, 1509917, 1621875, 1897708,
    ],
}
print("   N   stride(B)    row(ms)   column(ms)   column / row")
for n, stride in [(256, 256), (1024, 1024), (2048, 2048), (2048, 2064)]:
    row = median(timings[n, stride, "row"]) / 1e6
    col = median(timings[n, stride, "column"]) / 1e6
    print(f"{n:4} {stride*4:11} {row:10.4f} {col:12.4f} {col/row:13.2f}")

plain = median(timings[2048, 2048, "column"])
padded = median(timings[2048, 2064, "column"])
print(f"Column times only, no padding / padded: {plain/padded:.2f}")


# %% [markdown]
# The larger stride reduced median column time from 5.563 to 1.989 ms
# in this run. The ratio 2.80 compares **the two column scans**. In the
# table, 5.01 and 1.84 compare **column to row at the same stride**.
# Both loops still visited 4,194,304 elements. This does
# not establish how many cache misses occurred. Changing stride can also
# change address translation behavior and hardware prefetching. Background
# activity and core assignment can affect timings. Try another padding
# value on your own machine and compare the full spread of samples.
#
# **Where to experiment next**
#
# - [MIT, Caches](https://computationstructures.org/exercises/caches/lab.html):
#   change the placement of instructions and data in a simulated machine.
# - [Cornell, Cache Blocking](https://www.cs.cornell.edu/courses/cs3410/2024fa/assignments/cacheblock/instructions.html):
#   explore loop interchange and tiling in C.
# - [Bélády, Nelson and Shedler](https://research.ibm.com/publications/an-anomaly-in-space-time-characteristics-of-certain-programs-running-in-a-paging-machine):
#   the original anomaly in page replacement.

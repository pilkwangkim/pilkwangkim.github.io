---
title: "Sorting Algorithms: Principles, Implementations, and Time Complexity Analysis"
description: "Why can binary search make insertion sort do more comparisons? Count comparisons and writes on the same eight records, then try to sort three hidden keys with just two questions."
date: 2026-10-10 09:00:00 +0900
categories: ["Data Structure & Algorithm"]
tags: [search-algorithms, algorithms, data-structures, python, sorting]
math: true
interactive_labs: [sorting]
pin: false
topic: search-algorithms
lang: en
translation_key: sorting-from-scratch
image:
  path: /assets/img/posts/2026-10-24-sorting-from-scratch/cover-sorting.png
  alt: "Paths connect six input records to their ascending positions; the record with key 4 is highlighted."
  width: 1600
  height: 900
  fit: contain
  hide_caption: true
---

[Read in Korean]({{ site.baseurl }}/posts/Sorting-From-Scratch-KR/) / [Executable Python notebook]({{ site.baseurl }}/assets/notebooks/sorting-from-scratch-en.ipynb) / [Python reference implementations]({{ site.baseurl }}/assets/code/sorting-reference.py)

Start with `[4, 1, 3, 2]` and compare neighbors from left to right. Swap `4` with `1`, then with `3`. The array now reads `[1, 3, 4, 2]`. The first three numbers are in order, but `2` still has to pass both `4` and `3`.

Now imagine the first thousand numbers are in order and the next number belongs near the front. You could find its place with about ten yes/no questions by repeatedly checking the middle of the remaining range. **What happens to the thousand numbers already in the array?** Finding the gap and making room are two different jobs.

The distinction matters even with eight numbers. On one input, switching to binary search cuts the number of comparisons from 28 to 17 without saving a single array write. On another, it increases the count from 7 to 13. What changed in the input, and what did the algorithm actually save?

## 1. Sorting correctness and stability <span class="sorting-section-anchor" id="1-what-does-a-sorting-algorithm-promise"></span>

For an input sequence $A$ of length $n$, an ascending sort returns a sequence $B$ satisfying two conditions:

$$
\begin{gathered}
B:\ \text{same records as }A,\\
k(B_i)\le k(B_{i+1}),\\
0\le i<n-1.
\end{gathered}
\tag{1}
$$

A **record** is one item to move. The function $k$ extracts its **key**, the value we sort by. For a number, the key can be the number itself. For a student, it might be a test score. Even when two students have the same score, neither name may disappear. This is the **permutation condition**: keep every input record exactly as many times as it appeared. For example, `[1, 2, 3, 4]` is increasing, but it is not a valid answer for `[4, 1, 1, 2]`.

Use a deterministic, side-effect-free `key` function: a record must keep the same comparison key throughout the sort. The educational implementations can call `key` repeatedly. Python's built-in sort instead evaluates it once per input record; that API distinction matters when computing a key is expensive.

For finite numeric examples, the second condition can be checked with adjacent pairs:

```python
def is_sorted(a, key=lambda x: x):
    """Check adjacent keys without changing the input."""
    return all(key(a[i]) <= key(a[i + 1])
               for i in range(len(a) - 1))

assert is_sorted([1, 2, 2, 7])
assert not is_sorted([1, 7, 2])
assert is_sorted([])
```

Why are adjacent comparisons enough? If $B_0\le B_1$ and $B_1\le B_2$, transitivity implies $B_0\le B_2$. Applying that argument repeatedly covers every pair. This requires a coherent ordering. Values such as floating-point NaN do not obey the ordinary total-order rules and need an explicit policy before sorting.

A **stable** sort also preserves the original relative order of records with equal keys. With letters labeling record identities,

$$
[2_a,1_a,2_b]\ \longrightarrow\ [1_a,2_a,2_b]
\tag{2}
$$

is stable; `[1a, 2b, 2a]` is sorted by number but not stable. The letters are labels, not additional sorting keys. Stability matters when the input order carries meaning, such as timestamp order within the same priority.

**In-place** concerns storage, not stability. An algorithm can overwrite the input yet still use a temporary buffer of size $n$. Here, “constant auxiliary space” means $O(1)$ extra record slots, excluding the given input and a fixed number of indices. Recursion stacks count as extra space.

Select **insertion**, enter `4, 1, 3, 2`, and choose **Apply array**. Use **Step** to see where the next number waits while larger ones move. Now select **bubble** with the same input. Do the two methods make the same number of writes?

{% include interactive/article-lab.html id="sorting-playground" %}

Count **key comparisons** and **record-slot writes** separately. A swap between two different slots writes twice. Putting a saved item back into the same slot writes once. Copying into an auxiliary array also counts. Index checks and the work of drawing the animation do not. The speed slider changes playback, not the work the algorithm performs.

## 2. Cost models and asymptotic bounds <span class="sorting-section-anchor" id="2-what-big-o-doesand-does-notsay"></span>

An input has more properties than its length. A useful complexity statement must identify which are being held fixed.

| Symbol | Meaning |
| --- | --- |
| $n$ | Number of records. |
| $I$ | Number of inversions: out-of-order index pairs. |
| $K$ | Size of an allowed integer-key range. |
| $b$ | Radix: number of possible values of one digit. |
| $d$ | Number of digit passes. |
| $r$ | Number of runs, contiguous stretches that are already in order. |
{: .sorting-compact-table }

Under the **unit-cost comparison model**, comparing two keys, reading or writing one record reference, and doing bounded-size index arithmetic each cost $O(1)$. This is a model, not a claim that these operations take identical CPU time. Comparing two long strings can inspect many characters. Comparing enormous integers is not constant-time in their bit length.

Suppose we always process the same input the same way. Such an algorithm is **deterministic**. For an input $A$, call its work $T(A)$. Compare only inputs of the same length: the cheapest gives the best case, and the most expensive gives the worst case.

$$
\begin{aligned}
T_{\mathrm{best}}(n)&=\min_{\operatorname{len}(A)=n}T(A),\\
T_{\mathrm{worst}}(n)&=\max_{\operatorname{len}(A)=n}T(A).
\end{aligned}
\tag{3}
$$

An average-case bound requires a distribution of inputs. “Average” cannot silently mean whatever data happens to arrive. For example, a uniformly random permutation of $n$ distinct keys is a precise distribution. An **expected** bound for a randomized algorithm can instead hold for each fixed input, with the expectation taken over the algorithm's random choices.

The asymptotic notation describes growth:

$$
\begin{array}{ccl}
O(g(n))&:&\text{upper bound},\\
\Omega(g(n))&:&\text{lower bound},\\
\Theta(g(n))&:&\text{tight bound}.
\end{array}
\tag{4}
$$

Big O does **not** itself mean worst case. “Insertion sort has best-case $\Theta(n)$ and worst-case $\Theta(n^2)$” contains two separate statements; $O$ could describe either one. A function that is $\Theta(n)$ is also $O(n^2)$, but that looser upper bound hides useful information.

For intuition, at $n=1024$, $n^2=1{,}048{,}576$, whereas $n\log_2n=10{,}240$. These are growth terms, not measured comparison counts. For small arrays, constants, branches, memory access, and function-call overhead can outweigh the difference.

## 3. Families of sorting algorithms <span class="sorting-section-anchor" id="3-different-families-remove-different-work"></span>

Sorting methods can be grouped by the structure they use:

- **Local updates:** select a minimum, swap neighboring inversions, or insert into an ordered prefix.
- **Merge:** combine sorted runs by repeatedly taking the smaller front record.
- **Partition:** separate keys around a pivot, then sort the outer regions.
- **Heap order:** maintain a tree structure that exposes the next maximum at its root.
- **Key distribution:** use integer ranges or digits to select output positions.
- **Fixed comparator schedule:** arrange comparisons in stages that permit parallel execution.

These mechanisms can be combined. Run-based sorting reuses existing order before merging; introsort switches from partitioning to a heap when its depth budget is exhausted.

<div class="sorting-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-01-families.svg" alt="Six worked diagrams: an adjacent swap, merging two colored runs, grouping around pivot 3, a max-heap, scattering keys into destinations, and a four-wire sorting network." width="1536" height="1632"></div>
<div class="sorting-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-01-families-mobile.svg" alt="Six worked sorting-mechanism diagrams stacked vertically, with values, arrows, heap edges, and comparator wires." width="768" height="3072"></div>

*Figure 1. (a) Bubble sort swaps an inverted adjacent pair; the array is not yet sorted. (b) Merge combines two sorted runs; colors identify the source run. (c) Partition groups keys below, equal to, and above 3; the left group remains unsorted. (d) A max-heap orders each parent against its children, not the siblings against one another. (e) Key values select destinations. (f) A bitonic network sorts [3, 1, 4, 2] with six fixed comparators: time runs left to right, and each arrowhead receives the smaller value. Each panel uses its own example.*

The phrase “binary sort” needs care. **Binary insertion sort** uses binary search to locate an insertion point. **Binary heapsort** uses a binary heap. **Bitonic sort** uses a comparison network. These are different algorithms; the word “binary” does not establish a time bound.

## 4. Brute force and random search <span class="sorting-section-anchor" id="4-random-guesses-and-exhaustive-brute-force"></span>

### 4.1 Bogosort: random trials and expected cost <span class="sorting-section-anchor" id="41-bogosort-recognize-the-answer-then-guess-again"></span>

A deliberately inefficient strategy is to shuffle the array until it is sorted. The test is easy; finding the answer by blind guessing is not.

For `[3, 1, 2]`, the six candidates are `[1,2,3]`, `[1,3,2]`, `[2,1,3]`, `[2,3,1]`, `[3,1,2]`, and `[3,2,1]`. Only the first is sorted. A fresh random guess can revisit any failed candidate; it does not cross that candidate off a list.

When all $n$ **keys** are distinct, the first position can hold any of $n$ records, the next any of the remaining $n-1$, and so on. Multiplying gives $n!$ permutations. Only one is in ascending order. If every shuffle is uniform and independent, its success probability is

$$
p=\frac{1}{n!}.
\tag{5}
$$

Start from an unsorted input and count shuffles up to and including the first success. Call that count $X$. To need more than $m$ shuffles, the first $m$ must all fail. Each fails with probability $1-p$, independently. This is the **geometric distribution**:

$$
\begin{aligned}
\Pr(X>m)&=(1-p)^m,\\
\mathbb E[X]&=\frac{1}{p}=n!.
\end{aligned}
\tag{6}
$$

Why is the mean $1/p$? Spend one shuffle. On failure, which has probability $1-p$, the expected number still needed is exactly what it was at the start. Thus $\mathbb E[X]=1+(1-p)\mathbb E[X]$. Solving gives Equation (6).

One Fisher-Yates shuffle takes $\Theta(n)$ work. A sortedness scan takes at most $O(n)$; even if an unsuccessful scan stops early, the shuffle already costs linear work. The expected total is therefore $\Theta(n\,n!)$ for initially unsorted distinct-key inputs. If the initial array is already sorted, the first scan finishes in $\Theta(n)$ without shuffling.

The worst case is **unbounded**, not “$n!$ shuffles.” For every finite $m$, $(1-p)^m>0$ on these unsorted inputs. Ideal independent shuffling eventually succeeds with probability one, but there is no finite deadline by which success is guaranteed.

**What if only the labels differ?** Shuffle `[2a, 1, 2b]`. Both `[1, 2a, 2b]` and `[1, 2b, 2a]` are sorted by key. Two of six permutations now work, so the chance is $2/6=1/3$. Requiring stability would rule out the second answer.

The following bounded demonstration stops instead of hanging:

```python
# Requires is_sorted from Section 1.
import random

def bogo_sort_bounded(a, max_shuffles=2000, seed=0):
    """Return (sorted copy or None, shuffles used); never change a."""
    if max_shuffles < 0:
        raise ValueError("max_shuffles must be nonnegative")
    a = list(a)  # Keep the caller's input intact.
    rng = random.Random(seed)
    for attempts in range(max_shuffles + 1):
        if is_sorted(a):
            return a, attempts
        if attempts < max_shuffles:
            rng.shuffle(a)
    return None, max_shuffles

result, attempts = bogo_sort_bounded([3, 1, 2])
assert result is None or result == [1, 2, 3]
```

The seed makes the experiment reproducible. A finite pseudorandom trace illustrates the probability model; it is not a proof that shuffles in the implementation are ideal independent random variables.

{% include interactive/article-lab.html id="sorting-random" %}

Increase $n$ by one. The expected number of shuffles grows by a factor of $n+1$. The activity stops at the first success or after 2,000 shuffles, whichever comes first. The final shuffle can still succeed: try six keys with seed `6625` and select **Finish**.

### 4.2 Permutation sort: exhaustive enumeration <span class="sorting-section-anchor" id="42-enumerate-every-permutation-instead"></span>

Exhaustive brute force avoids repeated guesses:

```python
# Requires is_sorted from Section 1.
from itertools import permutations

def permutation_sort(a):
    # Only use tiny inputs: every candidate is a complete ordering.
    for candidate in permutations(a):
        if is_sorted(candidate):
            return list(candidate)

assert permutation_sort([3, 1, 2]) == [1, 2, 3]
```

For distinct keys, the correct permutation is somewhere in a list of $n!$ candidates. In the worst case it is last. Generating each length-$n$ candidate requires $\Theta(n)$ work in this implementation, giving worst-case $\Theta(n\,n!)$. Enumeration guarantees reaching the answer; it still discards almost every useful relationship learned from earlier candidates.

“Brute force” is a description of a strategy, not a formal algorithm name. Selection sort is also sometimes called a brute-force method, but its quadratic work is vastly smaller than enumerating permutations.

## 5. Selection sort: repeated minimum selection <span class="sorting-section-anchor" id="5-selection-sort-settle-one-position-at-a-time"></span>

Selection sort finds the smallest remaining record and places it at the front of the unsorted suffix.

On `[4, 1, 3, 2]`, the first scan starts by treating index `0` as the best candidate. Comparing `1` with `4` changes `smallest` to index `1`. Comparing `3` and then `2` with that candidate leaves it unchanged. Nothing moves during the scan; only the remembered index changes. The final swap places `1` at index `0`.

The vertical bar separates finalized positions from the remaining search area:

```text
       fixed | remaining
start        | 4 1 3 2
left=0     1 | 4 3 2
left=1   1 2 | 3 4
left=2 1 2 3 | 4
```

The remaining area can change dramatically, but the finalized prefix never needs revisiting.

```python
def selection_sort(a, key=lambda x: x):
    """Sort a in place and return the same list; not stable."""
    for left in range(len(a) - 1):
        smallest = left
        for j in range(left + 1, len(a)):
            if key(a[j]) < key(a[smallest]):
                smallest = j
        # Everything before left is already final.
        if smallest != left:
            a[left], a[smallest] = a[smallest], a[left]
    return a

values = [4, 1, 3, 2]
result = selection_sort(values)
assert values == [1, 2, 3, 4]
assert result is values  # The caller sees the same modified list.
```

Selection, bubble, and insertion sort below modify the supplied list itself. Their `return a` returns that same list, not a separate sorted copy. `range(len(a) - 1)` visits `left = 0` through `n - 2`; the final slot needs no search.

An **invariant** is a statement that holds at each iteration boundary. Here it is precise: before iteration `left`, the prefix contains the `left` smallest keys in sorted order. Initially the prefix is empty, so the statement holds without doing anything. The scan finds a minimum of everything else, so putting it next extends that prefix. When one element remains, it must belong in the last position.

The scans compare $n-1,n-2,\ldots,1$ pairs:

$$
\begin{aligned}
C(n)&=\sum_{j=1}^{n-1}j\\
&=\frac{n(n-1)}{2}\\
&=\Theta(n^2).
\end{aligned}
\tag{7}
$$

This count is unchanged by an already sorted input. Best, average, and worst comparison counts are all quadratic. There are at most $n-1$ swaps, so selection sort can make fewer record writes than insertion sort on a reversed array. “Same Big O” does not mean “same kind of work.”

The swap implementation is not stable. On `[2a, 2b, 1]`, swapping the final `1` with `2a` produces `[1, 2b, 2a]`. Choosing the first minimum with `<` does not prevent the distant swap from reversing equal records.

## 6. Bubble sort: adjacent comparisons and swaps <span class="sorting-section-anchor" id="6-bubble-sort-remove-neighboring-inversions"></span>

A left-to-right pass compares neighbors and swaps them when necessary. After one full pass, a largest remaining value is at the right end: it keeps moving right whenever it meets a smaller neighbor.

Use the same input, `[4, 1, 3, 2]`. Unlike selection sort, bubble sort changes the array immediately after a successful comparison:

```text
pass 1:
4 1 3 2
1 4 3 2   swap 4,1
1 3 4 2   swap 4,3
1 3 2 | 4 swap 4,2
pass 2:
1 2 | 3 4
pass 3:
1 2 3 4   no swap; stop
```

After comparing positions `j` and `j + 1`, a maximum of the records encountered so far is at `j + 1`. The next comparison carries that maximum one step farther. This explains why the last position is final even though most earlier positions might still be wrong. The next pass excludes that position by decreasing `end`.

```python
def bubble_sort(a, key=lambda x: x):
    """Stably sort a in place and return the same list."""
    for end in range(len(a) - 1, 0, -1):
        changed = False
        for j in range(end):
            if key(a[j]) > key(a[j + 1]):
                a[j], a[j + 1] = a[j + 1], a[j]
                changed = True
        # A pass with no swaps proves all remaining neighbors are ordered.
        if not changed:
            break
    return a

assert bubble_sort([4, 1, 3, 2]) == [1, 2, 3, 4]
```

The rightmost finalized suffix grows by one after each pass. The early-exit flag matters: on sorted input, one pass makes $n-1$ comparisons and no swaps, so best-case time is $\Theta(n)$. Reversed distinct values require all passes and $\Theta(n^2)$ work. Uniformly random distinct permutations also have quadratic expected work.

A no-swap pass is a proof, not a guess that the input looks almost sorted. Every neighboring pair in the remaining prefix was tested and found ordered. That prefix is therefore sorted; the finalized suffix already contains the largest records in order, so the entire array is sorted.

Only strict out-of-order pairs are swapped. Equal-key records never cross each other, so this implementation is stable.

The extra passes explain a practical weakness. If one very small record starts at the far right, a left-to-right pass moves it left by only one position. A nearly sorted-looking array can still require many passes. Insertion sort handles that particular situation much more directly.

## 7. Insertion sort: insertion into a sorted prefix <span class="sorting-section-anchor" id="7-insertion-sort-pay-for-the-disorder-that-is-present"></span>

Insertion sort keeps a sorted prefix. It removes the next record, shifts larger records right, and fills the resulting gap.

For `[4, 1, 3, 2]`, the three insertions are:

```text
sorted  | unprocessed
4       | 1 3 2
1 4     | 3 2   (shift 4)
1 3 4   | 2     (shift 4)
1 2 3 4 |       (shift 4,3)
```

“Remove” is logical here: `item = a[i]` saves the record in a temporary variable; Python does not shorten the list. During the first insertion, shifting `4` right makes the raw array `[4, 4, 3, 2]`, while `item` still holds `1`. Treat index `0` as the current **hole**: its old contents no longer count as a live record. Writing `item` into that hole gives `[1, 4, 3, 2]`. The temporary duplicate is not a lost `1` or an extra record in the final answer; the current records are represented by the array excluding the hole, plus the held item.

Now save `3` and shift `4` again. The raw array reads `[1, 4, 4, 2]`, but the live records are `[1, _, 4, 2]` plus the saved `3`. The next comparison is **1 against 3**, not 1 against 4. Since `1` stays on the left, `3` goes into the gap.

```python
def insertion_sort(a, key=lambda x: x):
    """Stably sort a in place and return the same list."""
    for i in range(1, len(a)):
        item = a[i]
        item_key = key(item)
        j = i - 1
        while j >= 0 and key(a[j]) > item_key:
            a[j + 1] = a[j]  # Shift right; the hole moves left.
            j -= 1
        a[j + 1] = item
    return a

assert insertion_sort([4, 1, 3, 2]) == [1, 2, 3, 4]
```

Before iteration $i$, positions $0$ through $i-1$ are sorted. The shifted records are exactly the trailing records in that prefix whose keys exceed the new key. Inserting after all the others produces a sorted prefix of length $i+1$. Equal records are not shifted, which preserves stability.

### 7.1 Inversions and input disorder <span class="sorting-section-anchor" id="71-count-inversions-not-just-nested-loops"></span>

An **inversion** is an index pair in the wrong order:

$$
\begin{gathered}
I(A)=\#\{(i,j):\\
i<j,\ k(A_i)>k(A_j)\}.
\end{gathered}
\tag{8}
$$

For `[3, 1, 2]`, the inversions are `(3,1)` and `(3,2)`, so $I=2$. The sorted array has $I=0$. A reversed array of distinct keys has every pair inverted:

$$
I_{\max}=\binom n2=\frac{n(n-1)}2.
\tag{9}
$$

Swapping an inverted **adjacent** pair removes exactly one inversion. Their relation to every other record is unchanged: the two positions were adjacent. Thus an adjacent-swap algorithm needs at least $I$ such swaps to sort. Bubble sort makes exactly $I$ swaps, though it may spend additional comparisons looking for them.

The shared example has four inversions: `(4,1)`, `(4,3)`, `(4,2)`, and `(3,2)`. Its insertion trace makes $1+1+2=4$ shifts. Selection sort still makes six key comparisons; insertion sort's shift work instead tracks the actual disorder.

Insertion sort makes exactly $I$ shifts of larger records. Each shift moves one earlier, larger record past the inserted record and resolves their inversion. It also performs $O(n)$ loop and final-placement work. Therefore its running time is

$$
T(A)=\Theta(n+I(A)).
\tag{10}
$$

<div class="sorting-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-02-inversions.svg" alt="An inverted adjacent pair is swapped, reducing the inversion count by exactly one." width="1536" height="976"></div>
<div class="sorting-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-02-inversions-mobile.svg" alt="Adjacent swaps remove one inversion at a time, arranged vertically." width="768" height="1256"></div>

*Figure 2. Swapping an inverted adjacent pair removes exactly one inversion. Insertion sort resolves the same pairwise disorder by shifting larger records past the record being inserted.*

For a uniformly random permutation of distinct keys, each pair is inverted with probability $1/2$. Linearity of expectation gives

$$
\mathbb E[I]
=\frac12\binom n2
=\frac{n(n-1)}4.
\tag{11}
$$

No independence between different pairs is needed for this expectation. This yields quadratic average-case time, while inputs with $I=O(n)$ take linear time. That is the mathematical reason insertion sort is useful for small or lightly disordered pieces inside more sophisticated algorithms.

{% include interactive/article-lab.html id="sorting-inversions" %}

Choose **Duplicate keys** and swap indices 1 and 2. Now swap 0 and 1. The labels `2a` and `2b` change places, but the inversion count stays the same on that second swap. Why? An inversion needs a strictly larger key on the left; the letters only tell the records apart.

Run the insertion trace on the current array to the end. For a nonempty input of length $n$, the trace counts $I+(n-1)$ writes. Subtract the $n-1$ writes that place the saved record at the end of each insertion. The remaining writes are shifts. Their count equals the inversion count $I$ of the array you gave the trace.

## 8. Binary insertion sort: search versus relocation <span class="sorting-section-anchor" id="8-binary-insertion-fewer-comparisons-not-fewer-shifts"></span>

Binary search can locate an insertion point in the sorted prefix. It halves the interval of possible positions after each comparison, so finding a position among $i+1$ gaps takes $O(\log(i+1))$ comparisons.

To remain stable, the new record must go **after** existing equal-key records. The required search is an **upper bound**: the first position whose key is strictly greater than the new key, or the end if none exists. This is a binary-search position, not the asymptotic upper bound used in Big O.

For the sorted prefix `[1, 2a, 2b, 4]`, inserting a new `2c` must return index `3`, not index `1` or `2`. The labels distinguish equal-key records:

```text
lo hi mid test      update
 0  4   2 2b <= 2c  lo=3
 3  4   3 4 > 2c    hi=3
 3  3     stop: insert at 3
```

The comparisons use only numeric keys. In `[lo, hi)`, `hi` is an excluded **record index**, but inserting at `hi` remains a possible answer. Indices before `lo` have keys at most the new key; indices from `hi` to the prefix's end have greater keys. Each update removes `mid` from the unresolved records: `lo = mid + 1` or `hi = mid`. The interval strictly shrinks, so it reaches `lo == hi`. Then only `4` shifts right, producing `[1, 2a, 2b, 2c, 4]`. Binary search located the gap; shifting made room for it.

```python
def binary_insertion_sort(a, key=lambda x: x):
    """Stably sort a in place using upper-bound insertion positions."""
    for i in range(1, len(a)):
        item = a[i]
        item_key = key(item)
        lo, hi = 0, i  # Search the half-open prefix [0, i).
        while lo < hi:
            mid = (lo + hi) // 2
            if key(a[mid]) <= item_key:
                lo = mid + 1  # Equal records stay before the new record.
            else:
                hi = mid
        # Finding lo did not create an empty slot: records must move.
        for j in range(i, lo, -1):
            a[j] = a[j - 1]
        a[lo] = item
    return a

records = [(2, "a"), (1, "a"), (2, "b")]
assert binary_insertion_sort(records, key=lambda x: x[0]) == [
    (1, "a"), (2, "a"), (2, "b")
]
```

Summing the binary-search costs gives $O(n\log n)$ key comparisons. That looks like a shortcut to a faster sort: the old loop inspected records one by one, while this one skips over whole blocks. Now suppose the answer is position zero. The search can skip half the prefix, but making room at the front still means moving every record in it. On reversed input, the total shifts remain

$$
\begin{gathered}
1+2+\cdots+(n-1)\\
=\frac{n(n-1)}2\\
=\Theta(n^2).
\end{gathered}
\tag{12}
$$

For the code above, total time is $\Theta(n\log n+I)$. Even when the next key is greater than the entire prefix, this code completes a binary search. A separate check against the last key could restore the linear best case; this implementation has no such check.

**Which search makes fewer comparisons?** To insert `8` into `[1, 2, 3, 4, 5, 6, 7]`, ordinary insertion sort scans from right to left. This **linear search** stops after comparing `8` with `7`. **Binary search** compares `8` with `4`, `6`, then `7`. Neither method shifts a record. Both write the saved `8` back to its original slot once.

That was just the last insertion. The table counts all seven insertions needed to sort eight keys. Each shift writes one slot, and each insertion ends with one write of the saved record.

| Input | Search | Key comparisons | Shifts | Writes |
| --- | --- | ---: | ---: | ---: |
| 1 to 8 | Linear | 7 | 0 | 7 |
| 1 to 8 | Binary | 13 | 0 | 7 |
| 8 to 1 | Linear | 28 | 28 | 35 |
| 8 to 1 | Binary | 17 | 28 | 35 |
{: .article-example-table }

On reversed input, each new key goes to the front. Binary search saves 11 comparisons, but **both versions shift records 28 times and write the saved key into the first slot 7 times**. That is why replacing the search alone does not give an $O(n\log n)$ array sort. It can still help if comparing keys is expensive and moving references is cheap.

<details markdown="1">
<summary>Where do 13 and 17 come from? Trace the search separately from the moves.</summary>

For prefix lengths 1 through 7, adding a new maximum costs `1, 1, 2, 2, 2, 2, 3` binary comparisons. Adding a new minimum costs `1, 2, 2, 3, 3, 3, 3`. The two sides need not be symmetric: with an even number of records, `mid` picks the right of the two middle records.

Take the sorted prefix `[2, 4, 6, 8, 10, 12, 14, 16]` of length 8. Trace the keys at `mid` separately from the records shifted by the loop above.

| New key | Keys compared | Shifts |
|---:|---|---:|
| 1 | 10 → 6 → 4 → 2 | 8 |
| 9 | 10 → 6 → 8 | 4 |
| 17 | 10 → 14 → 16 | 0 |
{: .article-example-table }

Inserting 9 and inserting 17 take the same number of comparisons. Only the former has to move the four records from 10 through 16.

</details>

Can we avoid shifting the same records over and over? Instead of adding one record to a sorted array, try reading **two** sorted arrays and writing a fresh output from left to right.

## 9. Merge sort: divide, sort, and stable merge <span class="sorting-section-anchor" id="9-merge-sort-linear-work-at-each-of-logarithmically-many-levels"></span>

Two sorted lists can be merged without repeatedly searching either one. Their smallest remaining records are at their fronts. Compare those two, output the smaller, and advance only the side that supplied it.

For `[1, 4, 8]` and `[2, 3, 9]`, the successive choices are `1, 2, 3, 4, 8`, then the remaining `9`. Each record is copied once into the output. At most $p+q-1$ key comparisons merge nonempty lists of lengths $p$ and $q$.

Why is looking only at the fronts enough? Suppose those fronts are `4` and `2`. Every remaining record in the first list is at least `4`; every remaining record in the second is at least `2`. Therefore `2` is a smallest remaining record overall. No search through the tails could find a smaller one. Sorted inputs let one comparison settle the next output position permanently.

In Section 1, select **Merge example** to jump to step **19/24** of the sort on `3, 4, 1, 2`. The two sorted runs `[3, 4]` and `[1, 2]` have already been copied into a temporary array, the **buffer**. In the final merge, `1` won the comparison with `3` and replaced it in the first slot. The main array now reads `[1, 4, 1, 2]`. Where did `3` go?

<div class="sorting-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-03-merge-buffer.svg" alt="The first two writes replace 3 and 4 with 1 and 2. The buffer still holds 3 and 4 for the last two slots." width="1536" height="656"></div>
<div class="sorting-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-03-merge-buffer-mobile.svg" alt="Three stages: copy 1, compare the saved 3 against 2, then copy 3 and 4 from the buffer." width="768" height="1392"></div>

*Figure 3a. Each arrow connects a buffer slot to the array slot it fills. Dashed slots are no longer read. After the first write, the buffer still holds `3`. The next comparison is between `3` and `2`, the first unused keys in the two runs.*

Choose **Step** once. The second write gives `[1, 2, 1, 2]`. The right run is now empty. Copy `3, 4` from the left run without another comparison. The Python version below keeps two lists and appends to a new output instead of writing back. Both versions read from the unconsumed parts of the two runs.

The recursive calls create those sorted inputs; splitting alone does not sort anything. For four records, the complete dependency is:

```text
split:  [7, 2a, 5, 2b]
        [7, 2a]       [5, 2b]
        [7] [2a]      [5] [2b]
merge:  [2a, 7]       [2b, 5]
        [2a, 2b, 5, 7]
```

The letters distinguish records with equal key `2`; they are not part of the comparison. Calls descend until `len(a) <= 1`, then return their results to their waiting callers. In the final merge, `left = [2a, 7]` and `right = [2b, 5]`. Starting at `i = j = 0`, the comparisons choose `2a` (advance `i`), `2b` (advance `j`), and `5` (advance `j` again). Now `right` is exhausted, so `out.extend(left[i:])` appends `7`. The other `extend` appends nothing. This is why the code needs two read positions but never moves either backward.

```python
def merge_sort(a, key=lambda x: x):
    """Return a stable sorted copy; leave a unchanged."""
    if len(a) <= 1:
        return list(a)
    mid = len(a) // 2
    left = merge_sort(a[:mid], key)
    right = merge_sort(a[mid:], key)
    out = []
    i = j = 0
    while i < len(left) and j < len(right):
        if key(left[i]) <= key(right[j]):
            out.append(left[i])  # Left wins ties: preserve stability.
            i += 1
        else:
            out.append(right[j])
            j += 1
    # Only one tail can be nonempty; its records are already sorted.
    out.extend(left[i:])
    out.extend(right[j:])
    return out

records = [(7, "a"), (2, "a"), (5, "a"), (2, "b")]
ordered = merge_sort(records, key=lambda record: record[0])
assert ordered == [(2, "a"), (2, "b"), (5, "a"), (7, "a")]
assert records == [(7, "a"), (2, "a"), (5, "a"), (2, "b")]
assert ordered is not records  # A new list; the input is unchanged.
```

The merge invariant says `out` is sorted and contains the smallest already consumed records from the two inputs. Neither unconsumed list can contain a smaller record behind its front. Once one side is exhausted, the other side is already sorted and can be appended.

The recursive proof follows by induction on length. Lists of length zero or one are sorted. If both smaller recursive results are correct, merging them returns a sorted permutation of the original list. Choosing the left record on ties keeps equal records from the earlier half ahead of equal records from the later half; recursion preserves their internal order.

### 9.1 Recurrence and the n log n bound <span class="sorting-section-anchor" id="91-where-does-the-logarithm-come-from"></span>

For $n=2^m$, splitting in half reaches single records after $m=\log_2n$ levels. A level contains many subproblems, but their lengths add up to $n$.

Eight records form four pairs, then two groups of four, then one group of eight. Each of the three levels fills eight output slots, for 24 output writes altogether. Doubling the input to sixteen adds just one level. That is where the logarithm comes from. Reading the levels in reverse, from the final merge down to the pairs, gives:

$$
\begin{aligned}
1\times\Theta(n)&=\Theta(n),\\
2\times\Theta(n/2)&=\Theta(n),\\
4\times\Theta(n/4)&=\Theta(n).
\end{aligned}
\tag{13}
$$

Each line is $\Theta(n)$. There are $\log_2n$ lines, hence $\Theta(n\log n)$ total work. Equivalently,

$$
\begin{gathered}
T(n)=2T(n/2)+\Theta(n),\\
T(n)=\Theta(n\log n).
\end{gathered}
\tag{14}
$$

For lengths that are not powers of two, the halves differ by at most one; the depth is bounded by $\lceil\log_2n\rceil$ and the same asymptotic result holds.

The equation for $T(n)$ is a **recurrence**: it expresses the cost of one call using the costs of its smaller calls. The `2` counts those calls, not two complete sorts of the original array. The added linear term pays for the splitting and merging done by the current call. Counting the recursion tree by levels is one way to solve that recurrence without a separate theorem.

<div class="sorting-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-03-merge-levels.svg" alt="Eight one-element runs merge into four pairs, two sorted groups of four, then one run of eight." width="1536" height="992"></div>
<div class="sorting-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-03-merge-levels-mobile.svg" alt="The number of sorted runs halves while the length of each run doubles at every merge level." width="768" height="1184"></div>

*Figure 3b. Each box contains a sorted run. The blue and orange runs under each bracket feed the next merge. At level 2, the left half is exactly the merge from Figure 3a. Each level fills eight output slots. The browser counts eight more writes per level into the buffer, for 48 writes in the entire sort.*

The Python slices also copy records. They add $\Theta(n)$ work per level, not an extra multiplicative logarithm: the full recurrence already has a linear term at each level. This implementation takes $\Theta(n\log n)$ time even on sorted input, since it still splits, copies, and merges.

Peak auxiliary storage is $\Theta(n)$, including output lists and temporary slices; the recursion stack is $O(\log n)$. The **total volume allocated over the entire run** is $\Theta(n\log n)$, but those allocations are not all alive simultaneously. Peak memory and cumulative allocation are different quantities. These are the standard stable array-merge tradeoffs described in Princeton's [merge-sort reference](https://algs4.cs.princeton.edu/code/javadoc/edu/princeton/cs/algs4/Merge.html).

A **run** is a contiguous sequence that is already sorted. The activity starts with two runs and asks you to choose their next output record.

{% include interactive/article-lab.html id="sorting-merge" %}

Take `2b` from the right before `2a` from the left. Can you still finish in ascending order? Yes: take `2a` next. Can you preserve the original order of equal keys? No: nothing you append can put `2a` before the `2b` already in the output. The two indicators tell you what is still possible without undoing a pick. Try **Undo pick**, take `2a` first and compare the result.

## 10. Quicksort: random pivots and three-way partitioning <span class="sorting-section-anchor" id="10-quicksort-partition-first-recurse-afterward"></span>

Merge sort divides by position, then combines the answers. Quicksort divides by **key value**: choose a pivot and separate records smaller than, equal to, and larger than it. The equal group needs no further sorting by that key.

### 10.1 Partition invariants and pointer updates <span class="sorting-section-anchor" id="101-three-regions-and-one-unknown-interval"></span>

A three-way partition records which keys are already classified and which remain to be checked.

For a concrete partition, choose pivot key `3` in `[4, 2, 3, 1, 5, 3]`. This is a chosen-pivot example, not a trace promised for the function's default random seed. The pointers start at `lt = i = 0`, `gt = 5`. Each row below records the state **after** the indicated action:

```text
test   array          lt i gt
start  [4,2,3,1,5,3]   0 0 5
4 > 3  [3,2,3,1,5,4]   0 0 4
3 = 3  [3,2,3,1,5,4]   0 1 4
2 < 3  [2,3,3,1,5,4]   1 2 4
3 = 3  [2,3,3,1,5,4]   1 3 4
1 < 3  [2,1,3,3,5,4]   2 4 4
5 > 3  [2,1,3,3,5,4]   2 4 3
```

After the first swap, index `0` contains a newly arrived `3`. Keeping `i = 0` makes the next iteration classify it. Advancing `i` at that point would wrongly treat an unexamined record as known. By contrast, when `1` swaps with `lt`, the displaced `3` was already in the equal region, so advancing both pointers is safe. The last swap exchanges a slot with itself and still removes it from the unknown region.

At the end, `[2, 1]` is smaller than the pivot, `[3, 3]` equals it, and `[5, 4]` is larger. The side groups are **not yet sorted**. The calls `sort(0, 1)` and `sort(4, 5)` finish them. No later operation needs to move a record across the equal group.

The following interval notation states exactly what has become known at every step. A half-open interval such as `[lo, lt)` includes `lo` but excludes `lt`; it is empty when the endpoints coincide.

$$
\begin{array}{ccl}
[\mathrm{lo},\mathrm{lt})&:&k(x)<p,\\
[\mathrm{lt},i)&:&k(x)=p,\\
[i,\mathrm{gt}]&:&\text{unknown},\\
(\mathrm{gt},\mathrm{hi}]&:&k(x)>p.
\end{array}
\tag{15}
$$

For the current record there are three actions. A smaller record is swapped into the left region; both `lt` and `i` advance. An equal record simply extends the middle region. A larger record is swapped into the right region; `gt` decreases, but `i` does **not** advance, because the record brought in from the unknown end has not been examined.

```python
import random


def quick_sort_3way(a, key=lambda x: x, seed=0):
    """Sort a in place with random-pivot partitioning; return a."""
    rng = random.Random(seed)

    def sort(lo, hi):
        if lo >= hi:
            return
        # Choose a pivot from the inclusive interval [lo, hi].
        pivot = key(a[rng.randrange(lo, hi + 1)])
        lt, i, gt = lo, lo, hi
        while i <= gt:
            current = key(a[i])
            if current < pivot:
                a[lt], a[i] = a[i], a[lt]
                lt += 1
                i += 1
            elif current > pivot:
                a[i], a[gt] = a[gt], a[i]
                gt -= 1  # Recheck the incoming record at i.
            else:
                i += 1
        # The equal region is final. Only the two sides need sorting.
        sort(lo, lt - 1)
        sort(gt + 1, hi)

    sort(0, len(a) - 1)
    return a

assert quick_sort_3way([4, 2, 4, 1, 4, 3]) == [1, 2, 3, 4, 4, 4]
```

Every iteration shortens the unknown interval by one, so a partition of $m$ records takes $\Theta(m)$ time. The recursive calls handle only the smaller and larger groups. When those are sorted, concatenating the three regions is sorted without a merge. This is the same three-way invariant used in [Princeton's quicksort treatment](https://algs4.cs.princeton.edu/23quicksort/index.php).

<div class="sorting-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-04-partition.svg" alt="Three-way partition boundaries show smaller, equal, unknown, and greater regions." width="1536" height="1296"></div>
<div class="sorting-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-04-partition-mobile.svg" alt="Three-way partition grouping and invariant boundaries for the smaller, equal, unknown, and greater regions, arranged vertically." width="768" height="1648"></div>

*Figure 4. (a) This example uses pivot 4 rather than 3. The left group `[2, 1, 3]` still needs sorting. The right group contains only `5`. (b) The Dutch-flag specialization for keys 0/1/2 and pivot 1. The unknown interval runs from `mid` through `high`, inclusive. The region of finished 2s starts at `high+1`. Here `low`, `mid` and `high` correspond to `lt`, `i` and `gt` in Equation (15).*

### 10.2 Partition balance and expected time <span class="sorting-section-anchor" id="102-balanced-unbalanced-and-random-pivots"></span>

Suppose all keys are distinct and each pivot divides its range roughly in half. The first partition examines $n$ records. The two that follow examine a total of $n-1$, because the pivot is already in place. At any depth the ranges do not overlap, so the total work there is at most $O(n)$. After $\Theta(\log n)$ such splits along a branch, the remaining ranges have at most one record. This gives an $O(n\log n)$ upper bound.

Why is it also a lower bound here? If every split leaves a fixed positive fraction on each side for sufficiently large ranges, even the shortest branches need $\Theta(\log n)$ levels to finish. For the first half of those levels, almost all records still take part in partitioning. That is $\Theta(n)$ work per level for $\Theta(\log n)$ levels, or $\Theta(n\log n)$ in total.

If the pivot is repeatedly the smallest remaining key, one side is empty and the other has size $n-1$:

$$
\begin{aligned}
T(n)&=T(n-1)+\Theta(n),\\
T(n)&=\Theta\left(\sum_{m=1}^n m\right)\\
&=\Theta(n^2).
\end{aligned}
\tag{16}
$$

Uniform random pivot selection avoids tying this behavior to a particular input pattern, but it does not eliminate the worst possible random sequence. For **every fixed distinct-key input**, expected time is $\Theta(n\log n)$ under independent uniform pivot choices; the worst realization still takes $\Theta(n^2)$.

For eight distinct records, a repeatedly extreme pivot leaves sizes `8, 7, 6, ...`: the same surviving records get scanned many times. A roughly central pivot instead leaves two groups of about half the size; both groups can shrink again at the next level. Random selection does not promise a central pivot on every call. Its benefit is that extreme pivots do not keep occurring predictably on a fixed input.

Assume all keys are distinct and each partition compares the pivot once with every other key. A pair can meet at most once: once a key becomes a pivot, it is excluded from further recursive calls. To find the expected comparison count, add up the probabilities of these meetings. Consider two keys with sorted ranks $i<j$. They meet only if the first pivot selected from ranks $i,\ldots,j$ is an endpoint. A pivot outside that interval sends both keys to the same side. A pivot strictly between them separates them for good, so they never meet. If either endpoint is chosen first, it is compared with the other key in that partition. All ranks in the interval are equally likely to be chosen first. The endpoint event has probability $2/(j-i+1)$. Summing over pairs yields

$$
\begin{aligned}
\mathbb E[C_n]
&=\sum_{1\le i<j\le n}\frac{2}{j-i+1}\\
&=2(n+1)H_n-4n\\
&=\Theta(n\log n),
\end{aligned}
\tag{17}
$$

where $H_n=\sum_{j=1}^n1/j=\Theta(\log n)$. The shown three-way Python code also examines the pivot itself and may make two key comparisons per record; its constant differs, but the expected order of growth does not.

For example, consider the records of sorted ranks `2` and `5`. The relevant interval contains ranks `2, 3, 4, 5`. If rank `3` or `4` becomes a pivot first, it separates the two records, which will never meet in a later recursive call. If rank `2` or `5` is first, it is compared with the other endpoint. Two of the four equally likely first pivots permit that comparison, giving probability $2/4$. The sum above adds these probabilities over pairs: an expected count can be computed without listing every possible recursion tree.

To see why $H_n$ grows like $\log n$, group the denominators into blocks: 2-3, 4-7, 8-15, and so on. In the block 4-7, all four terms lie between $1/8$ and $1/4$, so the block contributes between $1/2$ and $1$. The same argument works for any block from $m$ to $2m-1$: there are $m$ terms between $1/(2m)$ and $1/m$. Doubling $n$ adds about one block. There are $\Theta(\log n)$ full blocks and the unfinished last block contributes at most one.

With all keys equal, three-way partitioning handles the entire input in one linear pass and makes no nonempty recursive calls. Its best case over inputs allowing duplicates is therefore $\Theta(n)$, not $\Theta(n\log n)$. With distinct keys, balanced partitions give the latter best-case order.

The code mutates the input but needs a recursion stack: expected $O(\log n)$ depth for distinct keys, $O(n)$ in the worst case. Large pathological inputs can exceed Python's recursion limit before completing. A production implementation can recurse on the smaller side and iterate over the larger one to bound stack depth. Distant swaps make this version unstable.

The Dutch national flag problem uses the same four regions, with pivot `1` and only three possible keys: `0`, `1`, and `2`. When a `2` moves to the right, check what takes its place. Do you already know which region that record belongs to? The coding exercise in Section 20 uses this same invariant.

{% include interactive/article-lab.html id="sorting-partition" %}

The general sorting playground in section 1 deliberately uses the **first record as pivot**, so input order can expose unbalanced splits. The Python function samples a pivot at each partition. For reproducibility, the default `seed=0` replays the same pseudorandom stream on each call. Given that stream, one can arrange the input so that every pivot is the smallest remaining key, forcing $\Theta(n^2)$ work on every run. The expectation above holds for a fixed input with a uniformly random pivot at each partition. Pass `seed=None` for a fresh seed independent of the input on each call. Duplicate-heavy data in that playground shows why separating the equal region matters.

## 11. Heapsort: heap construction and maximum extraction <span class="sorting-section-anchor" id="11-heapsort-maintain-enough-order-to-extract-an-extreme"></span>

Selection sort scanned the remaining records to find a minimum, then started the next scan from scratch. We could just as well put a maximum at the back. If we remember which keys won earlier comparisons, can we find the next maximum without another full scan?

In a **max-heap**, every parent is at least as large as either child. This guarantees that the root is a maximum, while leaving many other pairs unordered.

In a zero-based array, index $i$ has children at $2i+1$ and $2i+2$ whenever those indices lie within the heap. The layout is a complete binary tree: all levels are full except possibly the last, which is filled from the left. Its height is $\Theta(\log n)$.

For `[3, 1, 6, 5, 2, 4, 7]`, the root is index `0` with value `3`; its children are indices `1, 2` with values `1, 6`. Index `1` owns children `3, 4` with values `5, 2`; index `2` owns children `5, 6` with values `4, 7`. The array itself stores the tree - no node objects or links are needed.

Leaves at indices `3` through `6` already satisfy heap order because they have no children. Bottom-up repair starts at `n // 2 - 1 = 2`:

```text
start:  [3,1,6,5,2,4,7]
root 2: [3,1,7,5,2,4,6]
root 1: [3,5,7,1,2,4,6]
root 0: [7,5,6,1,2,4,3]
```

The last repair first swaps `3` with the larger child `7`, then swaps that `3` with `6` below it. Choosing the **larger** child matters: swapping with `5` would leave the other child `7` above the new parent value `5`. Each chosen child is already the maximum of its own subtree, which is precisely the information needed to repair the next parent safely.

Extraction swaps the root `7` with the last active slot. The temporary array is `[3, 5, 6, 1, 2, 4 | 7]`, where the bar separates the active heap from the finished suffix. Repair moves `3` below `6`, then below `4`, producing the first row below. Repeating extraction finishes the sort:

```text
[6, 5, 4, 1, 2, 3 | 7]
[5, 3, 4, 1, 2 | 6, 7]
[4, 3, 2, 1 | 5, 6, 7]
[3, 1, 2 | 4, 5, 6, 7]
[2, 1 | 3, 4, 5, 6, 7]
[1 | 2, 3, 4, 5, 6, 7]
```

In `sift_down(root, end)`, `end` is exclusive: the sorted suffix must never participate in a repair. Heap order identifies the next maximum without fully sorting the active region. For example, `5` and `4` can sit in separate branches; no comparison between them is needed until their relationship affects a root repair.

```python
def heap_sort(a, key=lambda x: x):
    """Sort a in place using a max-heap and return a; not stable."""
    def sift_down(root, end):
        # [0, end) is the active heap. Children are already heaps.
        while 2 * root + 1 < end:
            child = 2 * root + 1
            if child + 1 < end and key(a[child]) < key(a[child + 1]):
                child += 1
            if key(a[root]) >= key(a[child]):
                break
            a[root], a[child] = a[child], a[root]
            root = child

    n = len(a)
    # Leaves need no repair. Build valid subheaps from bottom to top.
    for root in range(n // 2 - 1, -1, -1):
        sift_down(root, n)
    for end in range(n - 1, 0, -1):
        # Put the maximum into its final slot, outside the smaller heap.
        a[0], a[end] = a[end], a[0]
        sift_down(0, end)
    return a

assert heap_sort([3, 1, 6, 5, 2, 4, 7]) == [1, 2, 3, 4, 5, 6, 7]
```

During a sift, the root may violate heap order, but its child subtrees already satisfy it. Swapping with the larger child fixes the parent position; only the child's new position can still be wrong. The process moves downward, eventually restoring the subtree. Bottom-up construction can therefore build on subheaps already repaired.

### 11.1 The linear cost of bottom-up heap construction <span class="sorting-section-anchor" id="111-why-building-the-heap-takes-only-linear-time"></span>

“$n$ nodes times $\log n$” is a valid upper bound but too loose. Most nodes cannot travel $\log n$ levels. Roughly half are leaves and travel zero; a quarter are at height one, an eighth at height two, and so on. The number of nodes of height $h$ is at most $n/2^{h+1}+1$. Summing their possible downward steps gives

$$
\begin{gathered}
T_{\mathrm{build}}(n)\\
=O\left(n\sum_{h\ge0}\frac{h+1}{2^{h+1}}\right)\\
=O(n).
\end{gathered}
\tag{18}
$$

The finite-tree rounding terms add only $O(\log^2n)$, which is also $O(n)$. The construction loop itself has $\Theta(n)$ iterations, giving $\Theta(n)$ build time. Repeated insertion into an initially empty heap is a different construction and has $O(n\log n)$ worst-case time.

After construction, there are $n-1$ root removals. Each repair takes at most $O(\log n)$, so heapsort has $O(n\log n)$ worst-case time; the worst-case bound is tight. It uses $O(1)$ auxiliary record storage and no recursion.

For this early-stopping sift implementation, all equal keys give linear total time: each repair stops immediately. With distinct keys, standard binary heapsort has $\Theta(n\log n)$ best-case as well as worst-case time. The duplicate distinction and bottom-up construction bound are documented in Princeton's [heap reference](https://algs4.cs.princeton.edu/24pq/). Root-to-end swaps make the implementation unstable.

<div class="sorting-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-07-heap-network.svg" alt="A binary heap relates tree height to an array layout; a separate comparison network shows fixed parallel stages." width="1536" height="2000"></div>
<div class="sorting-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-07-heap-network-mobile.svg" alt="A heap and a fixed comparison network, stacked with their different meanings of depth." width="768" height="1936"></div>

*Figure 5. (a) A different max-heap, rooted at 9. Read the tree one level at a time from left to right to recover the array. Every parent key is at least as large as its children's keys. (b) A four-wire bitonic network with six comparators in three stages. Comparator arrows point toward the smaller output; comparators in the same stage use disjoint wires.*

## 12. The comparison-sorting lower bound <span class="sorting-section-anchor" id="12-why-comparison-sorting-cannot-always-beat-n-log-n"></span>

Merge sort and heapsort do very different things, yet both need on the order of $n\log n$ comparisons in the worst case. Could a better choice of comparisons beat them?

Imagine three cards named `a`, `b`, and `c`, each with a **different** number hidden on the back. You may ask which of two cards has the smaller number, but you may not read the numbers. The six possible orders are `abc`, `acb`, `bac`, `bca`, `cab`, and `cba`. Here `acb` means `a < c < b`.

Ask `a < b?` first. If the answer is yes, cross out every order with `b` before `a`. Of the three left, how many could you rule out by asking `a < c?` What if you ask `b < c?` instead? Select **Undo** to change your second question without changing the hidden order.

{% include interactive/article-lab.html id="sorting-decisions" %}

**Two questions can be enough for one input.** If `a < b` and `b < c`, transitivity settles `a < c` without another comparison. But if you know only `a < b` and `a < c`, then both `abc` and `acb` still fit. You know the minimum but not the order of the other two.

Draw both possible answers to each question as branches. The resulting **binary decision tree** describes a strategy, not just one run. A point with no further question is a **leaf**: the algorithm must have chosen an output by then. The height is the largest number of comparisons on any path from the root to a leaf.

<div class="sorting-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-05-lower-bound.svg" alt="A comparison decision tree must distinguish all six orders of three distinct keys." width="1536" height="1280"></div>
<div class="sorting-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-05-lower-bound-mobile.svg" alt="The six possible orders of three keys require enough comparison-tree leaves." width="768" height="1824"></div>

*Figure 6. With `a = 9`, `b = 2`, `c = 5`, follow no, no, yes. The leaf is `b < c < a`, or `[2, 5, 9]`. The two shorter paths end after just two comparisons.*

**Two questions cannot distinguish all six orders.** Even if the second question depends on the first answer, there are at most four answer sequences: yes/yes, yes/no, no/yes, no/no. Six possible orders need six different leaves. At least one path must therefore use a third comparison.

For $n$ distinct keys, the same argument needs $n!$ leaves. If two different orders reached the same leaf, the algorithm would rearrange the records in exactly the same way for both and get at least one wrong. Each additional question can at most double the number of leaves. A tree of height $h$ therefore gives

$$
\begin{gathered}
2^h\ge n!,\\
h\ge\lceil\log_2(n!)\rceil.
\end{gathered}
\tag{19}
$$

The growth rate does not require memorizing Stirling's formula. Since every factor is at most $n$,

$$
\log_2(n!)\le n\log_2n.
\tag{20}
$$

For even $n$, the last $n/2$ factors are each at least $n/2$:

$$
\begin{aligned}
n!&\ge(n/2)^{n/2},\\
\log_2(n!)&\ge\frac n2\log_2\frac n2.
\end{aligned}
\tag{21}
$$

The odd case differs only by rounding. Together these prove $\log_2(n!)=\Theta(n\log n)$, giving an $\Omega(n\log n)$ **worst-case comparison lower bound**. Merge sort and heapsort achieve that order, so the bound is tight. The comparison model and its limits are covered in [MIT's sorting lecture](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-fall-2011/resources/lecture-7-counting-sort-radix-sort-lower-bounds-for-sorting/).

The lower bound applies to the longest path. It does not require every path to be that long. An already sorted array can be recognized in linear time. But what if a coin flip chooses the pivot?

<details markdown="1">
<summary>Why randomizing comparisons cannot beat this bound on every input</summary>

Fix all the random choices of a sort that always gives the right answer. That leaves a deterministic tree. Let $k=\lfloor\log_2(n!)\rfloor-1$. At most $2^k$ leaves can occur at depths up to $k$: extending each shorter path down to that level would only increase the count. So at least half of the $n!$ possible orders need more than $k$ comparisons. Under a uniform distribution of orders, even the average is $\Omega(n\log n)$.

This holds for every fixed set of random choices. Averaging over those choices cannot bring the overall mean below the bound. At least one input must therefore cost that much in expectation.

</details>

What if you can **turn the cards over**? If every number is 0, 1, or 2, you can place a card in a pile with the same number without comparing it with another card. This changes the rules of the problem.

## 13. Counting sort: histograms, prefix sums, and stable scatter <span class="sorting-section-anchor" id="13-counting-sort-trade-comparisons-for-a-bounded-key-range"></span>

Suppose every key is an integer in $\lbrace 0,\ldots,K-1\rbrace$. The key itself can index an array of $K$ counters. Incrementing the matching counter for each record builds a **histogram**.

For `[2, 1, 2, 0, 1]`, the counts are `[1, 2, 2]`. The single zero takes slot 0, the two ones take slots 1 and 2, and the two twos take slots 3 and 4. The first slot for each key is therefore `[0, 1, 3]`.

The counts answer **how many** records each key has. The offsets answer **where their reserved space begins**. These are different questions. To find the first slot for key `2`, add the counts for keys `0` and `1`, because all those records must precede every `2`. Do not add the count for `2` itself: that would give the end of its reserved interval, not the beginning.

The tagged input in Figure 7 makes the placement step visible. Here `2a` means a record with key `2` and identity `a`; the identity is carried along, not compared.

```text
input: [2a,1a,2b,0a,1b]
count: [1,2,2]
start: [0,1,3]

2a -> 3: [ ·, ·, ·,2a, ·]
1a -> 1: [ ·,1a, ·,2a, ·]
2b -> 4: [ ·,1a, ·,2a,2b]
0a -> 0: [0a,1a, ·,2a,2b]
1b -> 2: [0a,1a,1b,2a,2b]
```

Each placement advances only that key's next-free-slot cursor. After placing `2a`, the cursor for key `2` changes from `3` to `4`; `2b` therefore goes immediately after it. The array `next_slot` begins with the offsets and then tracks the next available output position for each key. Its final contents are no longer the original starts.

```python
def counting_sort(a, K, key=lambda x: x):
    """Return a stable sorted copy for integer keys in [0, K)."""
    if K < 0:
        raise ValueError("K must be nonnegative")
    count = [0] * K
    for item in a:
        value = key(item)
        if not isinstance(value, int) or not 0 <= value < K:
            raise ValueError("keys must be integers in [0, K)")
        count[value] += 1

    # Exclusive prefix sums: each key begins after all smaller keys.
    next_slot = [0] * K
    for value in range(1, K):
        next_slot[value] = next_slot[value - 1] + count[value - 1]
    out = [None] * len(a)
    for item in a:
        value = key(item)
        out[next_slot[value]] = item
        next_slot[value] += 1  # Advance this key's next free slot.
    return out

records = [(2, "a"), (1, "a"), (2, "b"), (0, "a"), (1, "b")]
assert counting_sort(records, 3, key=lambda record: record[0]) == [
    (0, "a"), (1, "a"), (1, "b"), (2, "a"), (2, "b")
]
```

For key $v$, its initial offset is

$$
s_v=\sum_{u=0}^{v-1}\operatorname{count}[u].
\tag{22}
$$

Exactly $s_v$ records have smaller keys, so the records with key $v$ belong in the contiguous interval starting there. Scanning the input left to right and consuming positions in increasing order preserves the order of equal records. This proves stability as well as sortedness and the permutation condition.

This is an **exclusive prefix sum**: the sum stops before the current key. For the tagged example, exclusive starts are `[0, 1, 3]`, whereas inclusive cumulative counts are `[1, 3, 5]`. Either convention can support a correct counting sort, but the scatter must match it. A common alternative uses inclusive counts as one-past-the-end positions, scans the input right to left, decrements the selected count, and then writes. Using these ends as starting offsets with an increasing cursor sends the first record of the largest key to `out[n]`, outside the array. Decrementing the ends before each write but scanning left to right sorts the keys while reversing the order of equal-key records, which loses stability.

Two scans process $n$ records, and initializing and prefix-summing the arrays processes $K$ entries:

$$
\begin{gathered}
T(n,K)=\Theta(n+K),\\
S(n,K)=\Theta(n+K).
\end{gathered}
\tag{23}
$$

Calling this simply “linear time” is meaningful only when $K=O(n)$ or $K$ is otherwise controlled. Five IDs ranging from zero to one million still require a histogram with 1,000,001 slots in this direct implementation. A huge sparse key range is a poor fit even when $n$ is small.

Negative integer keys can be shifted: for a known minimum $m$, use `key(item) - m` and set $K=\max k-\min k+1$. This changes addresses, not relative ordering. A histogram alone can reconstruct plain integers, but keeping full records and stability requires a scatter such as the one above. The prefix-count/scatter pattern also underlies [Princeton's key-indexed counting and radix algorithms](https://www.cs.princeton.edu/courses/archive/fall12/cos226/lectures/51StringSorts-2x2.pdf).

## 14. LSD radix sort: stable sorting by digit <span class="sorting-section-anchor" id="14-lsd-radix-sort-let-stable-passes-accumulate-information"></span>

Counting sort needs one slot per possible **whole key**. Radix sort instead processes a small part of the key at a time. In base $b$, digit $j$ of a nonnegative integer $x$ is

$$
\operatorname{digit}_j(x)
=\left\lfloor\frac{x}{b^j}\right\rfloor\bmod b.
\tag{24}
$$

**LSD** means least significant digit first. Sort by the units digit, then tens, then hundreds, with each pass stable. Shorter numbers have leading zero digits.

When comparing two numbers of equal length we normally look at the leftmost digits first. Why start at the other end? Each pass here sorts the **entire array**. Its digit therefore gets the final say over all earlier passes. To make a more significant digit take precedence, process it later. Stability keeps the earlier work wherever that digit ties.

For `x = 237`, `place = 10`, and `base = 10`, integer division gives `237 // 10 == 23`: the units digit has been discarded. Taking `23 % 10` gives `3`, the digit now at the right edge. With `place = 1`, the same expression gives `7`; with `place = 100`, it gives `2`. Multiplying `place` by `base` moves the operation one digit to the left without converting the number to a string.

```python
# Requires the stable counting_sort from Section 13.
def radix_sort_nonnegative(a, base=10):
    """Return a sorted copy of nonnegative integers, one digit per pass."""
    if not isinstance(base, int) or base < 2:
        raise ValueError("base must be an integer of at least 2")
    # Read the input once, even if it is a single-use iterator.
    out = list(a)
    if any(not isinstance(x, int) or x < 0 for x in out):
        raise ValueError("expected nonnegative integers")
    if not out:
        return out
    # Zero has one digit, so even [0, 0] gets a units pass.
    maximum = max(1, max(out))
    place = 1
    while place <= maximum:
        out = counting_sort(
            out, base, key=lambda x: (x // place) % base
        )
        place *= base
    return out

assert radix_sort_nonnegative([170, 45, 75, 90, 802, 24, 2, 66]) == [
    2, 24, 45, 66, 75, 90, 170, 802
]
assert radix_sort_nonnegative(iter([13, 2, 1])) == [1, 2, 13]
```

### 14.1 Stability and the induction over digits <span class="sorting-section-anchor" id="141-why-must-each-pass-be-stable"></span>

Consider the four tagged records in Figure 7:

```text
input:       [21a, 13a, 21b, 12a]
units keys:  [  1,   3,   1,   2]
after units: [21a, 21b, 12a, 13a]
tens keys:   [  2,   2,   1,   1]
after tens:  [12a, 13a, 21a, 21b]
```

After the units pass, the whole numbers are **not** sorted: `21` still precedes `12`. That is expected. The pass promises only units-digit order. During the tens pass, both `12a` and `13a` enter the tens-`1` group. Their earlier order, `12a` before `13a`, survives because the pass is stable. The tens digit now takes priority, while the units digit breaks ties. The equal whole keys `21a` and `21b` also retain their input order.

After the first pass, records are ordered by their lowest digit. Suppose that after $j$ passes they are ordered by their lowest $j$ digits. The next pass groups them by digit $j$. Different digit-$j$ values now have the correct higher priority. Within equal digit-$j$ groups, stability preserves the lower-$j$-digit order already established. Thus the records are ordered by their lowest $j+1$ digits. Induction proves the final numeric order.

For example, `[12, 11]` becomes `[11, 12]` after the units pass. Both have tens digit `1`. An unstable tens pass could reverse them to `[12, 11]` and destroy the previous work. When the current digits tie, the pass must preserve the order established by lower digits.

<div class="sorting-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-06-counting-radix.svg" alt="Counting-sort prefix offsets place equal keys into adjacent slots, and stable digit passes build radix order." width="1536" height="1680"></div>
<div class="sorting-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-06-counting-radix-mobile.svg" alt="A stable counting scatter and successive LSD digit passes arranged vertically." width="768" height="1872"></div>

*Figure 7. (a) Counts and exclusive prefix sums reserve an output interval for each key. (b) The tens pass moves `12a` and `13a` ahead of both `21` records. Within the tens-`1` group, `12a` still comes before `13a` because of the units pass. The two equal keys `21a` and `21b` also keep their original order.*

The initial scan and copy cost $\Theta(n)$. Each of the $d$ digit passes examines $n$ records and uses a table with $b$ entries, so the total time is $\Theta(n+d(n+b))$. For a positive maximum $M$, $d=\lfloor\log_b M\rfloor+1$. An empty input returns immediately. For a nonempty input of zeros, both the code and the activity process the units digit once. Peak auxiliary storage for nonempty input is $\Theta(n+b)$. Since there is at least one pass, we often write the time bound as

$$
\begin{gathered}
T(n,b,d)=O(d(n+b)),\\
d\ge1.
\end{gathered}
\tag{25}
$$

With fixed-width machine integers and a fixed digit width, $d$ and $b$ can be treated as constants, giving linear time in $n$. If integers may grow arbitrarily long, digit count and the cost of integer operations must be included. Increasing the radix reduces the number of passes but makes the histogram larger; memory and cache behavior help determine a useful radix.

For signed integers in a known range, subtracting a common minimum makes all keys nonnegative without changing their order. Fixed-width implementations can instead transform the sign-bit ordering appropriately. Treating an ordinary two's-complement bit pattern as an unsigned magnitude without such a policy would put negative values in the wrong place.

{% include interactive/article-lab.html id="sorting-distribution" %}

For Figure 7(a), select **Stable counting buckets** and enter `2, 1, 2, 0, 1`. For (b), choose **Stable LSD radix** and **Base 10**, then enter `21, 13, 21, 12`. Select **Apply keys** after each edit. Figure 7 labels every record. The activity adds letters only where keys repeat. Follow the two records with value `21`. Do they ever exchange places? The animation uses a queue for each bucket: append records in input order and read them back in bucket order. The Python implementation uses counts and offsets to place them directly. Both preserve ties, but their writes need not match.

Select **Finish**. With **Base 10**, the last pass puts `12, 13` in bucket 1 and the two `21` records in bucket 2. Change only the base to **Base 2** and finish again. The last pass now checks the 16s bit, so the same groups land in buckets 0 and 1. Each pass writes four records to buckets and four back to the array. Two decimal passes cost 16 writes; five binary passes cost 40. Counting uses the whole key, so the base selector is disabled for that method.

## 15. Bucket sort: interval partitioning and input distributions <span class="sorting-section-anchor" id="15-bucket-sort-linear-expectation-needs-a-distribution"></span>

Bucket sort distributes keys into ordered intervals, sorts each bucket, and concatenates the results. Unlike counting sort, a bucket can contain many distinct keys. An inner sorting algorithm is still needed.

For example, use four buckets for `[0.78, 0.17, 0.39, 0.26, 0.72]`. Their intervals are `[0, 0.25)`, `[0.25, 0.50)`, `[0.50, 0.75)`, and `[0.75, 1)`. Multiplying a key by four and rounding down selects its bucket: `0.39` goes to bucket `1` because `floor(4 * 0.39) = 1`.

```text
after distribution:
bucket 0: [0.17]
bucket 1: [0.39, 0.26]
bucket 2: [0.72]
bucket 3: [0.78]

sort within bucket 1: [0.26, 0.39]
concatenate:
[0.17,0.26,0.39,0.72,0.78]
```

Distribution alone did not order `0.39` and `0.26`; insertion sort still had to swap their local order. It did avoid comparing them with `0.72` and `0.78`, because the interval boundaries already establish those relationships.

For values in $[0,1)$, $k$ equal-width buckets use index $\lfloor kx\rfloor$:

```python
# Requires insertion_sort from Section 7 for each local bucket.
def bucket_sort_unit(a, bucket_count=None):
    """Return a sorted copy of values in [0, 1)."""
    n = len(a)
    if bucket_count is None:
        bucket_count = max(1, n)
    if bucket_count < 1:
        raise ValueError("bucket_count must be positive")
    buckets = [[] for _ in range(bucket_count)]
    for x in a:
        if not 0 <= x < 1:
            raise ValueError("expected keys in [0, 1)")
        buckets[int(bucket_count * x)].append(x)
    out = []
    for bucket in buckets:
        insertion_sort(bucket)
        out.extend(bucket)
    return out

assert bucket_sort_unit([0.78, 0.17, 0.39, 0.26, 0.72], 4) == [
    0.17, 0.26, 0.39, 0.72, 0.78
]
```

Everything in an earlier bucket is less than everything in a later bucket. Thus locally sorting every bucket makes the concatenation globally sorted. Stable insertion and left-to-right appending preserve equal-value order in this version; a record-capable extension uses the same key consistently for bucketing and local sorting.

If the records spread out evenly, each insertion sort sees only a short list. But an empty bucket cannot offset all the work in a crowded one: putting twice as many records into a reverse-ordered list roughly quadruples the number of shifts. We need to account for the size of each list before taking an average.

Let $n_j$ be the occupancy of bucket $j$. Insertion-sorting the buckets costs at most a constant times $\sum_j n_j^2$, in addition to $O(n+k)$ distribution and concatenation work. If bucket indices are independent and uniformly distributed, then

$$
\begin{gathered}
\mathbb E\left[\sum_{j=0}^{k-1}n_j^2\right]\\
=n+\frac{n(n-1)}{k}.
\end{gathered}
\tag{26}
$$

To derive this, expand the sum as one contribution for each record and one for each ordered pair of distinct records landing in the same bucket. Each pair shares a bucket with probability $1/k$. Consequently, expected time is

$$
O\left(n+k+\frac{n^2}{k}\right).
\tag{27}
$$

Choosing $k=\Theta(n)$ yields expected $\Theta(n)$ time under those assumptions. Independence and uniform occupancy are doing real work in the proof. If every value lands in one bucket in reversed order, insertion sort in that bucket takes $\Theta(n^2)$. Uniform marginal bucket probabilities without independence are not enough to justify the same pair calculation.

The squared bucket sizes explain why distribution matters. With eight records, eight singleton buckets contribute `8 * 1² = 8` to the bound; two buckets of size four contribute `2 * 4² = 32`; one bucket of size eight contributes `8² = 64`. These are terms in a work bound, not exact comparison counts. Uniform randomness does not promise singleton buckets, but Equation (26) shows that their total squared occupancy stays linear in expectation when the number of buckets grows proportionally to the number of records.

The three distribution methods use different information. **Counting** reserves one region for an exact whole-key value. **Bucket sort** reserves one region for an interval and finishes the ordering locally. **Radix sort** repeatedly distributes by one digit; stability carries earlier digit information into later passes. Their linear-time claims therefore need different assumptions, not just the absence of comparison operators in a loop.

## 16. Hybrid sorts: combining strategies <span class="sorting-section-anchor" id="16-practical-sorts-combine-these-ideas"></span>

### 16.1 Python sorting: runs, Timsort, and Powersort <span class="sorting-section-anchor" id="161-python-sorting-stability-and-existing-runs"></span>

For ordinary Python code, use `sorted(records, key=...)` or `records.sort(key=...)`. The former returns a new list; the latter modifies the list and returns `None`. The key function is evaluated once per input record, and Python guarantees stable sorting. Some earlier examples are stable too, but may call the key function many times for the same record. [Python Sorting HOWTO](https://docs.python.org/3/howto/sorting.html).

```python
students = [
    {"name": "Mina", "score": 90},
    {"name": "Joon", "score": 75},
    {"name": "Ara", "score": 90},
]
ordered = sorted(students, key=lambda student: student["score"])
assert [student["name"] for student in ordered] == ["Joon", "Mina", "Ara"]
```

A **run** is an already ordered contiguous section. An adaptive merge sort can discover runs, extend short ones with insertion-based work, and merge them instead of pretending every record starts unordered. If the entire list is a single run, recognizing it takes linear time. This explains how a comparison sort can have a linear best case while retaining an $O(n\log n)$ worst case.

For a small run-based example, consider `[1, 4, 7, 2, 3, 8, 6, 5]`. There are two ascending runs, `[1, 4, 7]` and `[2, 3, 8]`, followed by the descending run `[6, 5]`. Reversing the last one gives `[5, 6]`. Merge the first two runs to obtain `[1, 2, 3, 4, 7, 8]`, then merge that result with `[5, 6]`. The initial order inside each run has been reused rather than reconstructed through singleton merges. This illustrates the family of methods, not the exact run-extension or merge decisions a particular Python version would make on this eight-record input.

**Extending a short run** means taking additional records immediately after it and inserting them into its sorted region until a chosen minimum run length is reached, or the input ends. It does not mean padding with made-up keys. There is still insertion work, but it is confined to small pieces; later merges then avoid handling a large number of tiny runs.

A descending-run reversal needs a stability policy. Reversing `[3a, 3b, 2a]` directly produces `[2a, 3b, 3a]`, reversing the equal `3` records. A simple stable design reverses only **strictly** descending runs. CPython 3.14 can also handle equal-key sections within descending runs by reversing those sections before reversing the whole run, restoring their original order. The simple rule and that optimized policy solve the same stability problem in different ways. [CPython's run handling](https://github.com/python/cpython/blob/3.14/Objects/listsort.txt).

Python documentation calls its algorithm Timsort. CPython 3.14 implements a stable, adaptive, run-based merge sort with a **Powersort** merge strategy, rather than the original Timsort merge policy unchanged. The design also includes techniques such as galloping during merges. Worst-case auxiliary storage is $O(n)$ even though `list.sort()` changes the original list. [CPython 3.14 sorting design](https://github.com/python/cpython/blob/3.14/Objects/listsort.txt).

For nonempty input, the number $r$ of initial runs gives another way to think about adaptivity. If $r$ equal-sized runs are merged in a balanced tree, at most $\lceil\log_2r\rceil$ merge levels suffice, with $O(n)$ work per level, plus the initial scan. That idealized merge plan takes $\Theta(n+n\log r)$ time. Unequal run lengths require a suitable merge policy; simply counting runs does not specify which merges are efficient.

### 16.2 Introsort: bounding quicksort's worst case <span class="sorting-section-anchor" id="162-introsort-insure-against-a-bad-partition-sequence"></span>

**Introsort** starts with quicksort-style partitioning but tracks recursion depth. If the partition tree grows too deep, it switches the affected subproblem to heapsort. Small pieces can use insertion sort. The original approach is described on [David Musser's author page](https://www.cs.rpi.edu/~musser/gp/index_1.html).

The depth budget is a count of partition steps along a branch, not a timer. With a hypothetical budget of four, an eight-record subproblem that repeatedly leaves sizes `7`, `6`, `5`, then `4` has consumed its budget without shrinking well. The remaining four-record piece is heapsorted instead of allowing the same bad pattern to continue. Real thresholds normally scale with the original input size rather than using this fixed illustrative number.

The depth threshold is chosen proportional to $\log n$. Before the switch, there are only $O(\log n)$ partition levels, each with at most $O(n)$ total work. The fallback heapsorts operate on disjoint remaining pieces; their combined work is at most $O(n\log n)$. This preserves a worst-case guarantee without giving up quicksort's useful partitioning behavior. The exact threshold and implementation details are library choices, not part of the word “sort.”

At a single depth, the active subarrays do not overlap, so their lengths sum to at most $n$. That is why the partition work per level is linear even when there are many recursive calls. If the fallback pieces have lengths $m_1,m_2,\ldots$, each $m_i\le n$, and their total length is at most $n$. Bounding each $m_i\log m_i$ by $m_i\log n$ gives the same global $O(n\log n)$ cap for all fallback sorts together. The guarantee is built from a bounded number of partition levels plus bounded fallback work, rather than an assumption that the pivots will improve eventually.

Hybrid algorithms are useful because workloads contain several kinds of structure at once: tiny partitions, duplicate keys, existing runs, and expensive comparisons. A single textbook method need not handle every scale best.

## 17. Sorting networks, gap sequences, and alternative models <span class="sorting-section-anchor" id="17-more-unusual-sorts-what-exactly-becomes-faster"></span>

<details markdown="1">
<summary>Bitonic networks, Shell sort, stooge sort, and sleep sort</summary>

### 17.1 Bitonic sort: comparator depth and total work <span class="sorting-section-anchor" id="bitonic-sort-parallel-depth-is-not-sequential-work"></span>

A **comparator** takes two values and outputs their minimum to one wire and maximum to the other. A sorting network fixes all comparator locations in advance; the pattern does not depend on the input values. Disjoint comparators in one stage can run simultaneously.

A bitonic sequence first rises and then falls, up to a cyclic rotation. Bitonic merging compares records separated by half the block size, then recursively handles the halves. A full bitonic sorting network repeatedly creates and merges these structures. [NIST's bitonic-sort entry](https://xlinux.nist.gov/dads/HTML/bitonicSort.html) describes its parallel formulation.

The four-wire network in Figure 5 uses three stages. Wire indices are fixed positions `0` through `3`; records move between them. An ascending comparator puts the smaller value at the smaller index, while a descending comparator puts the larger value there. The trace abbreviates these directions as `up` and `down`.

```text
input: [3,1,4,2]
stage 1: (0,1) up; (2,3) down
         [1,3,4,2]  bitonic
stage 2: (0,2) up; (1,3) up
         [1,2 | 4,3]
stage 3: (0,1) up; (2,3) up
         [1,2,3,4]
```

Stage 1 deliberately gives the two pairs opposite directions. Stage 2 compares positions half a block apart and sends each smaller value to the lower half. For a **bitonic input**, this split has the useful property that every value in the lower half is no larger than every value in the upper half; each half is itself bitonic and can be processed recursively. Merely comparing opposite positions would not establish that separation for an arbitrary input. Creating the bitonic structure first is essential. In the four-record example, only one final pairwise stage is needed to sort the two halves internally.

```python
def bitonic_four(values):
    """Return a sorted copy using the fixed six-comparator network."""
    if len(values) != 4:
        raise ValueError("this network has exactly four wires")
    a = list(values)
    stages = [
        [(0, 1, True), (2, 3, False)],  # Build opposite-order pairs.
        [(0, 2, True), (1, 3, True)],   # Split the bitonic block.
        [(0, 1, True), (2, 3, True)],   # Finish each half.
    ]
    for stage in stages:
        for i, j, ascending in stage:
            if (ascending and a[i] > a[j]) or (not ascending and a[i] < a[j]):
                a[i], a[j] = a[j], a[i]
    return a

assert bitonic_four([3, 1, 4, 2]) == [1, 2, 3, 4]
assert bitonic_four([2, 1, 2, 1]) == [1, 1, 2, 2]
```

This Python loop executes all six comparators sequentially. Hardware with enough independent comparison units can execute the two disjoint comparators in each stage together, so the six comparator operations need only three successive stages. Both counts describe the same network, but they measure different resources.

For $n=2^q$, the standard bitonic network's number of dependent stages is

$$
\begin{aligned}
D(n)&=1+2+\cdots+q\\
&=\frac{q(q+1)}2\\
&=\Theta(\log^2n).
\end{aligned}
\tag{28}
$$

Each stage has $n/2$ comparators, so total work is

$$
\begin{aligned}
W(n)&=\frac n2D(n)\\
&=\Theta(n\log^2n).
\end{aligned}
\tag{29}
$$

With sufficient processors and the assumed communication model, the parallel depth can be logarithm-squared. A sequential machine must still execute all those comparators. Calling bitonic sort simply “$O(\log^2n)$” without saying **parallel depth** confuses two different resources. Its regular structure can suit hardware and some GPU workloads even though its sequential comparison count exceeds merge sort's. Non-power-of-two lengths need an appropriate network or safe padding.

### 17.2 Shell sort: gapped insertion and gap sequences <span class="sorting-section-anchor" id="shell-sort-allow-long-distance-insertion"></span>

Shell sort insertion-sorts records separated by a gap $g$, then reduces the gap until the final gap is one. Large gaps can move a record far with one relocation, avoiding insertion sort's restriction to resolving nearby disorder.

With gap `4`, an eight-record array has four interleaved subsequences at indices `(0,4)`, `(1,5)`, `(2,6)`, and `(3,7)`. Sort each subsequence as if it were a little array. It remains in its original strided positions; the records are not collected into contiguous groups.

```text
input: [8,7,6,5,4,3,2,1]
gap 4: [4,3,2,1,8,7,6,5]
gap 2: [2,1,4,3,6,5,8,7]
gap 1: [1,2,3,4,5,6,7,8]
```

After gap `2`, the even positions contain `[2, 4, 6, 8]` and the odd positions contain `[1, 3, 5, 7]`. The array is **2-sorted**, not fully sorted. A gap-one pass finishes it, and in this example each misplaced pair is now only one position apart. Earlier passes did extra work so that the final insertion pass has less long-distance movement left.

```python
def shell_sort_halving(a, key=lambda x: x):
    """Sort a in place with halving gaps and return a; not stable."""
    gap = len(a) // 2
    while gap > 0:
        for i in range(gap, len(a)):
            item = a[i]
            item_key = key(item)
            j = i
            # Insertion sort, but neighbors are gap positions apart.
            while j >= gap and key(a[j - gap]) > item_key:
                a[j] = a[j - gap]
                j -= gap
            a[j] = item
        gap //= 2
    return a

assert shell_sort_halving([8, 7, 6, 5, 4, 3, 2, 1]) == list(range(1, 9))
assert shell_sort_halving([]) == []
tagged = [(2, "a"), (2, "b"), (1, "a"), (3, "a")]
assert shell_sort_halving(tagged, key=lambda record: record[0]) == [
    (1, "a"), (2, "b"), (2, "a"), (3, "a")
]
```

That last assertion demonstrates instability rather than endorsing it. With gap `2`, the `1a` record pushes `2a` from index `0` to index `2`, past `2b` at index `1`. The final gap-one insertion pass does not reverse equal keys again. Strict comparisons preserve order within each individual gap subsequence, but cannot preserve it between different subsequences.

The final gap-one pass guarantees correctness, since it is an ordinary insertion sort. The speed depends strongly on the **gap sequence**. There is no single tight complexity bound that applies to every algorithm called Shell sort. A sequence consisting only of gap one is just insertion sort; useful sequences do more work before that final pass so that less remains. Shell sort is generally unstable, because equal records can cross through different gap subsequences. [Princeton's elementary-sort chapter](https://algs4.cs.princeton.edu/21elementary/) includes gap-based sorting alongside insertion and selection.

The simple halving sequence in the code is an easy implementation, not a promise of an $n\log n$ worst case. It has $\Theta(\log n)$ passes, but each pass contains insertion loops whose cost depends on the remaining disorder. Even already sorted input takes $\Theta(n\log n)$ time here because every gap pass still scans the array; ordinary insertion sort would finish that input in $\Theta(n)$. Counting the number of gap values without analyzing the work inside each pass misses exactly the issue that made a nested loop expensive earlier.

For a conservative upper bound, a gap-$g$ pass sorts $g$ subsequences of roughly $n/g$ records each. Quadratic insertion work inside them sums to $O(n+n^2/g)$. Across halving gaps, the reciprocals sum to a constant: reading the gaps backward, they grow by at least a factor of two. This gives a total upper bound of $O(n\log n+n^2)=O(n^2)$; it does not establish an $O(n\log n)$ bound. Better gap sequences require their own analysis; long-distance movement is an opportunity, not a complexity proof by itself.

<details markdown="1">
<summary>Can the last pass alone take quadratic time?</summary>

Start with `[5, 1, 6, 2, 7, 3, 8, 4]`. Here is the array after each gap:

```text
gap 4: [5, 1, 6, 2, 7, 3, 8, 4]
gap 2: [5, 1, 6, 2, 7, 3, 8, 4]
gap 1: [1, 2, 3, 4, 5, 6, 7, 8]
```

The even indices already hold `5, 6, 7, 8` in order, and the odd indices hold `1, 2, 3, 4` in order. An even gap never mixes the two. At gap 1, inserting `1` shifts one larger record, inserting `2` shifts two, and so on: ten shifts in all.

Let $n=2m$ be a power of two. Interleave the upper and lower halves in increasing order: $m+1,1,m+2,2,\ldots,2m,m$. Every gap before 1 is even. At gap 1, inserting each $j$ from the lower half shifts exactly $j$ larger records. The sum $1+2+\cdots+m=m(m+1)/2$ grows as $\Theta(n^2)$. Together with the upper bound, this proves a quadratic worst case for this gap sequence.

</details>

### 17.3 Stooge sort: overlapping recursion <span class="sorting-section-anchor" id="stooge-sort-recursion-can-make-things-worse"></span>

Stooge sort compares the endpoints, then recursively sorts the first two thirds, the last two thirds, and the first two thirds again. Its correctness relies on overlapping subproblems, but that overlap is expensive:

For three records, those pieces are simply positions `(0,1)`, then `(1,2)`, then `(0,1)` again. Starting from `[3, 1, 2]`, the endpoint comparison first gives `[2, 1, 3]`; the first two-record sort gives `[1, 2, 3]`, and the other two sorts leave it unchanged. On larger inputs, the second recursive call can move smaller records into the overlap, so the first part must be sorted again. The third call is not an accidental duplicate: it repairs order that the second call may disturb. That repeated work is also why the method is slow.

$$
\begin{aligned}
T(n)&=3T(2n/3)+O(1),\\
T(n)&=\Theta\left(n^{\log_{3/2}3}\right),\\
\log_{3/2}3&\approx2.710.
\end{aligned}
\tag{30}
$$

Integer subproblem sizes use ceilings; these do not change the exponent. At recursion depth $\ell$, there are $3^\ell$ calls on pieces of size about $n(2/3)^\ell$. Reaching constant size takes $\log_{3/2}n$ levels. The number of leaves is therefore $3^{\log_{3/2}n}=n^{\log_{3/2}3}$. The geometric sum of call counts has the same order.

This is worse than quadratic. Recursion does not imply divide-and-conquer efficiency; the number, size, and overlap of subproblems determine the work.

### 17.4 Sleep sort: timers, scheduling, and key magnitudes <span class="sorting-section-anchor" id="sleep-sort-hiding-work-in-clocks-and-processes"></span>

The joke is to launch one task per number, make it sleep proportionally to that value, and print when it wakes. It delegates ordering to timers, scheduling, and output synchronization. Close values can wake in the wrong order; negative keys, huge ranges, timer resolution, and thread creation need additional policies.

For `[3, 1, 2]` and a delay of one second per unit, ideal simultaneous tasks would print `1` after one second, `2` after two, and `3` after three. Changing just the largest value to one billion changes the waiting time to about 32 years, although the input still contains only three records. This exposes the hidden parameter: elapsed time depends on key magnitude, not merely on the number of records. Reducing the delay scale makes scheduling and timer errors harder to distinguish from genuine key differences.

This is not a general linear-time replacement for comparison sorting. It changes the machine model and charges elapsed time according to key magnitudes rather than just $n$. Timing services and parallel resources are not free sorting oracles.

</details>

## 18. Performance comparison and algorithm selection <span class="sorting-section-anchor" id="18-compare-the-implementations-not-just-their-names"></span>

Does the algorithm that makes fewer comparisons also make fewer writes? Start with **Insertion vs Binary insertion** and **Sorted**. Predict the two counts for each algorithm before you select **Finish**. Change only the input to **Reverse**, run both again and check the totals against Section 8.

{% include interactive/article-lab.html id="sorting-race" %}

Start both algorithms with the same array of eight numbers. For each of the other five pairs, change only the input order or key distribution:

- **Bubble vs Insertion:** On **Reverse**, both remove 28 inversions. Bubble writes twice per swap, for 56 writes. Insertion makes 28 shifts and writes the saved record seven times, for 35 writes. On **Sorted**, which method avoids writing altogether?
- **Merge vs Quick (3-way):** Compare **Sorted** and **Reverse**. Merge writes 48 times on both. What changes in the recursion depth of quicksort? Check the next pivot: on ascending input, swapping larger records to the right leaves `3`, not `2`, at the start of the next range. On descending input the next pivot is again the largest remaining key. The peak depths are 4 and 7, respectively.
- **Quick (2-way) vs Quick (3-way):** Select **All equal**. The two-way version sends only smaller keys to the left. It fixes just one pivot per call. The three-way version finishes in one partition. Switch to **Sorted** to see how distinct keys change that comparison.
- **Heap vs Merge:** Both compare keys, but only one uses a buffer. Check **Extra slots**.
- **Merge vs Counting:** Counting uses each key as a bucket index without comparing keys. Why does it still make 16 writes? Each record goes into a bucket and then back into the array.

<details markdown="1">
<summary>How to read the counters and compare the browser with Python</summary>

**Step** advances each unfinished algorithm by one recorded event. A comparison, a copy and a swap need not take the same amount of time. Compare the final counts, not the playback time. Both browser quicksorts use the first key in each subarray as the pivot. The Python implementation samples a pivot instead.

Three-way quicksort first tests whether a key is smaller than the pivot. If not, it also tests whether it is larger. With eight equal keys, this browser implementation inspects the seven nonpivot records once each but makes 14 key tests. The Python loop starts at `i = lo`, so it examines all eight records, including the pivot, for 16 key tests.

Extra slots count record storage in temporary arrays or queues, excluding scalar variables, indices and the display itself. Merge reuses an eight-slot buffer. Counting stores eight records in queues indexed by keys 0 through 8; the nine bucket headers are additional overhead. Depth counts the peak number of active recursive subarrays containing at least two records. Nonrecursive algorithms have depth zero. These counters measure different resources, not total bytes.

</details>

The following table describes the specific implementations above under unit-cost keys. “Random distinct” means a uniformly random permutation of distinct keys. Bounds for integer methods include their extra parameters. Auxiliary space includes returned output and recursion stacks but excludes the given input.

| Method | Best time | Random distinct / expectation | Worst time | Extra space | Stable? |
| --- | --- | --- | --- | --- | --- |
| Selection | $\Theta(n^2)$ | $\Theta(n^2)$ | $\Theta(n^2)$ | $O(1)$ | No |
| Early-exit bubble | $\Theta(n)$ | $\Theta(n^2)$ | $\Theta(n^2)$ | $O(1)$ | Yes |
| Insertion | $\Theta(n)$ | $\Theta(n^2)$ | $\Theta(n^2)$ | $O(1)$ | Yes |
| Binary insertion | $\Theta(n\log n)$ | $\Theta(n^2)$ | $\Theta(n^2)$ | $O(1)$ | Yes |
| Slicing merge | $\Theta(n\log n)$ | $\Theta(n\log n)$ | $\Theta(n\log n)$ | $\Theta(n)$ | Yes |
| Random-pivot three-way quick | $\Theta(n)$ with equal keys | $\Theta(n\log n)$ expected for each fixed distinct input | $\Theta(n^2)$ | Expected $O(\log n)$ stack; worst $O(n)$ | No |
| Binary heap, early-stop sift | $\Theta(n)$ with equal keys | $\Theta(n\log n)$ | $\Theta(n\log n)$ | $O(1)$ | No |
| Stable counting | $\Theta(n+K)$ | Same parameterized bound | $\Theta(n+K)$ | $\Theta(n+K)$ | Yes |
| LSD radix | $\Theta(n+d(n+b))$ | Same for fixed $d,b$ | Same parameterized bound | $O(n+b)$ | Yes |
| Insertion-bucket | $\Theta(n+k)$ for already ordered buckets | Expected $\Theta(n)$ for independent uniform buckets and $k=\Theta(n)$ | $\Theta(n^2+k)$ | $\Theta(n+k)$ | Yes |
{: .sorting-summary-table }

The quicksort expectation is over pivot randomness, not the input column's distribution. For quicksort and heapsort restricted to distinct keys, the best-case time is $\Theta(n\log n)$. For bucket sort, $k$ denotes the number of buckets, not the key function; $K$ in counting sort denotes the number of possible integer keys. Empty and one-record inputs are trivial boundary cases rather than a different asymptotic growth law.

A useful selection rule is to ask what information is available. For general Python records, the stable built-in is the default. If the integer range is small, counting may remove comparison work. Fixed-width integer keys can suit radix passes. Data too large for memory favors designs that merge sequential streams, since memory transfers can dominate comparisons. If only a few extremes are needed, maintaining a heap can avoid fully sorting the input.

Stability, memory, worst-case requirements, and the cost of a comparison can matter more than a small difference in average comparison count. Benchmarks should use the same records, key policy, input distributions, and output requirements; timing one toy integer array cannot establish a universal winner.

## 19. Exercises: stability, complexity, and invariants <span class="sorting-section-anchor" id="19-five-illustrated-questions"></span>

The five questions test different parts of a sorting argument: the output contract, a lower bound on work, the regions left after partitioning, a key-range assumption, and a loop invariant. Each question supplies its input diagram and assumptions. Check the relevant condition before choosing an answer; a numerically sorted array, for example, need not be stable or satisfy a one-pass classification contract.

Select an answer to see why that particular choice succeeds or fails. **Hint** points to the condition to check. Moving between questions keeps your answers; resetting the activity clears them. Figure 8 collects all five inputs for working on paper.
{: .sorting-browser-only }

{% include interactive/article-lab.html id="sorting-quiz" %}

<details markdown="1">
<summary>Printable question diagrams</summary>

<div class="sorting-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-08-exercises.svg" alt="Five exercise inputs: tagged equal keys, reversed values, equal pivots, a sparse key range, and a Dutch-flag unknown region." width="1536" height="2320"></div>
<div class="sorting-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-08-exercises-mobile.svg" alt="Five sorting exercise input diagrams arranged vertically." width="768" height="2384"></div>

*Figure 8. Record labels and region boundaries expose mistakes that an unlabeled final array would hide. The questions use the same inputs in the interactive workbench.*

</details>

## 20. Coding test: implement the Dutch national flag <span class="sorting-section-anchor" id="20-coding-test-sort-three-colors-in-one-pass"></span>

An array contains only `0`, `1`, and `2`. Rearrange it in ascending order **in place**, using $O(1)$ extra storage and one classification pass. Do not call a sorting function. Counting and rewriting is a valid two-pass linear solution, but the one-pass constraint asks for the partition invariant itself.

For example, `[2, 0, 2, 1, 1, 0]` must become `[0, 0, 1, 1, 2, 2]`. Empty inputs, a single color, and repeated colors are all valid. Relative order within a color is not required. The function must modify and return the **original list object**; allocating a replacement list does not meet that API.

The **Dutch national flag** partition is the three-way partition with fixed pivot `1`. Maintain zeros, ones, unknown records, and twos:

$$
\begin{array}{ccl}
[0,\mathrm{low})&:&0,\\
[\mathrm{low},\mathrm{mid})&:&1,\\
[\mathrm{mid},\mathrm{high}]&:&\text{unknown},\\
(\mathrm{high},n)&:&2.
\end{array}
\tag{31}
$$

Each iteration should classify **exactly one** record. When `mid == high`, is there anything left to inspect? After swapping a zero to the left or a two to the right, where did the new record at `mid` come from? Decide whether you already know its color.

{% include interactive/article-lab.html id="sorting-code" %}

With the starter settings, select **Run eight tests** and expand **all-twos**. Its input is `[2, 2, 2, 2]`.
{: .sorting-browser-only }

With `[2, 2, 2, 2]`, the output is sorted even **before** the loop runs. After the first swap the starter moves both ends of the unknown interval. Its length goes from 4 to 2 to 0 in just two iterations. Crossing the pointers is not evidence that all four records were inspected. The correct lengths are `4 → 3 → 2 → 1 → 0`.

The eight tests check both the **output** and the **procedure**: the classified regions must have the right colors and the unknown interval must lose exactly one slot per iteration. With the original starter, only the empty input passes all checks. A safety limit prevents an incorrect update from looping forever.

Review TODOs 1-3 in the [Python starter]({{ site.baseurl }}/assets/code/sorting-code-test.py) or the notebook. After editing the notebook, run the cell that defines `sort_colors` before rerunning its tests. Passing all eight examples is useful evidence, but why will the same rules work for every input?

<details markdown="1">
<summary>Reference solution and termination proof</summary>

```python
def sort_colors(a):
    """Sort 0/1/2 in place in one classification pass; return a."""
    low = mid = 0
    high = len(a) - 1
    while mid <= high:
        if a[mid] == 0:
            a[low], a[mid] = a[mid], a[low]
            low += 1
            mid += 1
        elif a[mid] == 1:
            mid += 1
        elif a[mid] == 2:
            a[mid], a[high] = a[high], a[mid]
            high -= 1  # The incoming value at mid is still unknown.
        else:
            raise ValueError("colors must be 0, 1, or 2")
    return a

assert sort_colors([2, 0, 2, 1, 1, 0]) == [0, 0, 1, 1, 2, 2]
assert sort_colors([]) == []
assert sort_colors([2, 2, 0]) == [0, 2, 2]
```

When you swap a zero with `a[low]`, you get a known one if `low < mid`, or the same zero if the indices coincide. In both cases, advance `low` and `mid`. When you swap a two with `a[high]`, decrease only `high`. If `mid < high` before the swap, the incoming value still needs classification. If `mid == high`, the two was the last unknown record. Decreasing `high` alone empties the interval.

Define the number of unknown records as

$$
U=\mathrm{high}-\mathrm{mid}+1.
\tag{32}
$$

Initially $U=n$. Every valid branch reduces $U$ by exactly one, while preserving the four-region invariant. After exactly $n$ classification iterations, $U=0$. The remaining regions are zeros, ones, and twos in that order, and swaps have preserved all records. This proves $\Theta(n)$ time and $O(1)$ extra space.

The algorithm is linear because it classifies each record into a fixed set of three regions. It does not contradict the comparison lower bound for arbitrary distinct keys. That lower bound's $n!$ possible orders are absent here.

</details>

The recurring question behind sorting speed is: **what uncertainty does this operation remove?** A neighboring swap fixes one inversion. A merge uses existing order to place a whole level's records in linear work. A partition rules out cross-region comparisons. A heap keeps just enough order for repeated extraction. Counting and radix methods use key structure that comparisons alone cannot access. Their different bounds follow from those different sources of information.

## References

- [Sedgewick and Wayne, elementary sorting methods](https://algs4.cs.princeton.edu/21elementary/): selection, insertion, Shell sort, and implementation conventions.
- [Princeton Merge API](https://algs4.cs.princeton.edu/code/javadoc/edu/princeton/cs/algs4/Merge.html): a stable merge implementation with time and space bounds.
- [Sedgewick and Wayne, quicksort](https://algs4.cs.princeton.edu/23quicksort/index.php): partitioning and equal-key handling.
- [Sedgewick and Wayne, priority queues](https://algs4.cs.princeton.edu/24pq/): binary heaps, bottom-up construction, and heapsort.
- [MIT 6.006, lower bounds and linear-time sorting](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-fall-2011/resources/lecture-7-counting-sort-radix-sort-lower-bounds-for-sorting/): the comparison model, counting, and radix sorting.
- [Princeton string-sorting lecture](https://www.cs.princeton.edu/courses/archive/fall12/cos226/lectures/51StringSorts-2x2.pdf): key-indexed counting and LSD radix sorting.
- [Python Sorting HOWTO](https://docs.python.org/3/howto/sorting.html): stable sorting, key functions, and the public Python interface.
- [CPython 3.14 sorting design](https://github.com/python/cpython/blob/3.14/Objects/listsort.txt): adaptive runs, merge policy, and memory behavior.
- [David Musser, generic algorithms](https://www.cs.rpi.edu/~musser/gp/index_1.html): the original introspective sorting approach.
- [NIST Dictionary of Algorithms and Data Structures, bitonic sort](https://xlinux.nist.gov/dads/HTML/bitonicSort.html): sorting-network and parallel terminology.

---
title: "DTCO 17 · Fixing setup and hold with gate sizing and buffers"
description: "Repair a late path and an early one with a fixed clock tree. A larger gate helps its own output but asks its predecessor to drive more capacitance."
date: 2026-12-17 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, buffering, gate-sizing, ispd-2027]
topic: dtco
math: true
lang: en
translation_key: dtco-17
series: dtco-from-scratch
series_order: 17
dtco_id: "17"
dtco_part: V
image:
  path: /assets/img/posts/dtco/17-cover.png
  alt: "Routes A and B feed one capture pin through common logic"
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/17-mobile-cover.png
  mobile_width: 1280
  mobile_height: 876
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

Return to the register pair with a 300 ps clock period and a 20 ps skew. This time the clock tree is fixed. A new value at D must not disturb the previous one before 45 ps, and it must settle by 275 ps.

Both limits refer to the same D pin. The current capture edge arrives at 20 ps. Add a 20 ps hold time and 5 ps of uncertainty to get the earliest allowed change. The next capture is at 320 ps. Subtract 35 ps of setup time and 10 ps of uncertainty to get the deadline.

Call the slower path A and the faster path B. Their signals pass through a common gate before reaching D. A can take 295 ps. B can take as little as 40 ps. A is 20 ps too late and B is 5 ps too early. Which parts of the circuit can we change to speed up A without speeding up B?

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## A stronger gate has two neighbors

Choose a drive strength $x$ of 1, 2, 3 or 4 for gate U on A. Imagine its output load is fixed. As effective drive scales with $x$, the load-dependent part of U's delay might fall approximately as $100/x$ ps. But input capacitance tends to grow with size. Suppose the preceding stage takes 20 ps longer for each extra size unit.

Why opposite signs? For a given voltage swing, the charge the gate must move at its output is roughly fixed if the external capacitance stays fixed. Delivering that charge with twice the current would halve this part of the delay. On the input side a wider channel generally puts more gate area on the preceding net. The preceding driver has no more current than before but must now supply extra charge. The two terms below model these effects independently; they are not a rule for scaling all the delays in a library.

Use a fixed 195 ps for everything else, including the predecessor's original delay. The latest arrival in this illustrative model is

$$
\begin{aligned}
\frac{A_{\rm late}(x)}{\rm ps}
&=195+20(x-1)\\
&\quad+\frac{100}{x}.
\end{aligned}
$$

At size 2 the gate itself saves 50 ps, but the path saves only 30 ps. At size 4 the gate saves 75 ps, yet the path saves just 15 ps. The largest gate therefore leaves the path at 280 ps, missing setup by 5 ps. Ignoring the cost at the preceding stage would have predicted a comfortable pass.

<details markdown="1">
<summary>Why is the best continuous size near 2.24?</summary>

Differentiate the model: the slope is $20-100/x^2$. It vanishes at $x=\sqrt{5}$, and $200/x^3$ is positive there. Compare the available sizes on either side. Size 2 gives 265 ps and size 3 gives about 268.33 ps. In a library the actual discrete choices, input slews and parasitics matter more than the continuous optimum.

</details>

## Add delay only where it helps

Insert a **buffer**, a cell that repeats the input logic value, on the early branch B. It takes time to respond but can also isolate a large capacitance from a weak driver. On a long loaded net a buffer may even *speed up* the receiver. Here assume a short branch where each insertion increases the recomputed earliest arrival by 8 ps and the latest by 16 ps.

{% include dtco/diagram.html panel="2" %}

Let $m$ be the number of buffers on B. We also need a late arrival for this fast path to check setup. Assume the unbuffered value is 230 ps. The earliest and latest arrivals via B at D are $40+8m$ and $230+16m$ ps. With one buffer, the first disturbance via B can reach D at 48 ps and the final result must be there by 246 ps. With three, it can finish as late as 278 ps. A hold fix has become a setup failure.

For this exercise A never changes before 100 ps, so B sets the earliest arrival for all choices from zero to four buffers. The latest arrival is the larger of A and B. The model holds the delay through the shared gate fixed even if the input slew changes. An edit **after** the branches merge would affect both and invalidate that assumption.

Start with Stress off. The blue points give the arrival times for the four sizes of U. B bypasses U, so its orange line is horizontal. Change the buffer count to move that line. The higher of the two arrivals at the selected size determines the setup slack.

{% include dtco/experiment.html %}

How many combinations pass? Hold requires at least one buffer. Setup on B allows at most two. Only sizes 2 and 3 on A fall below the deadline. That leaves four combinations. If a size step and a buffer cost the same, which uses the least extra area?

<details markdown="1">
<summary>Why a greedy repair might stop too soon</summary>

Size 2 and one buffer cost two extra units. Start from size 1 with no buffer and consider the edits one at a time. Adding just the buffer fixes hold but leaves setup at −20 ps. Changing just the size fixes setup but leaves hold at −5 ps. An optimizer that rejects every intermediate design with even one remaining violation cannot take either step. A useful intermediate objective is smaller violation, provided the final design is still tested against every constraint.

</details>

## One passing corner is not closure

A **mode** describes how the circuit operates, such as normal operation or scan test. A **corner** specifies conditions such as device models, supply, temperature and interconnect parameters. **Multi-corner, multi-mode** analysis (MCMM) checks the applicable combinations. A path can matter in one mode and be disabled in another. A condition that makes data fast can also move the clock, so hold cannot be inferred from data delay alone.

Turn on Stress. This second analysis gives 12 ps later worst arrivals and 4 ps earlier first disturbances than the first analysis, with the same required times. These are stipulated stress margins, not a model of a particular process corner. Size 2 and one buffer used to give 10 ps setup slack and 3 ps hold slack. They now give −2 and −1 ps. A second buffer repairs hold but does nothing about the 277 ps arrival on A.

<details markdown="1">
<summary>Enumerate all edits and find the smallest period for both analyses</summary>

Charge one extra area unit per size step and one per buffer. This toy cost counts added area, not actual power. Minimize the period first, then cost. The setup deadline shifts by one picosecond per picosecond of added period. Hold is unchanged.

```python
def margins(x, m, period, stress):
    a = 195 + 20*(x-1) + 100/x
    b = 230 + 16*m
    late = max(a, b) + 12*stress
    early = 40 + 8*m - 4*stress
    return period - 25 - late, early - 45

assert margins(2, 1, 300, 0) == (10, 3)
assert margins(2, 1, 300, 1) == (-2, -1)
feasible = [(t, x-1+m, x, m)
            for t in range(260, 351)
            for x in range(1, 5) for m in range(5)
            if all(min(margins(x, m, t, c)) >= 0 for c in (0, 1))]
print(min(feasible))
assert min(feasible) == (302, 3, 2, 2)
```

There is no passing edit at 300 ps in this menu. A 302 ps period with size 2 and two buffers gives zero worst setup slack and 7 ps worst hold slack. If 300 ps is a hard specification, the design still needs a different edit, not a more generous report.

</details>

## What does an optimizer change on a placed design?

**Timing closure** means meeting the specified timing checks together. A larger cell may displace neighbors. A buffer needs a legal site and two routable nets. A lower-threshold variant can often provide more drive at the cost of more leakage. This is **multi-Vt** optimization when a library supplies several threshold choices. Even a footprint-compatible swap needs updated timing and power.

{% include dtco/diagram.html panel="3" %}

Read the top row as ten legal placement sites. U occupies two. Suppose the only stronger version needs three. There are two unused sites, but neither adjoins U. Enlarging it in place would overlap X. If X is movable, shift X one site to the right, then enlarge U into the vacated site. A single site now remains for a small buffer. If X and the driver are fixed, the same count of free sites gives a very different answer. This row illustrates placement; its site counts are independent of the cost units in the timing exercise.

Trace one side effect. Suppose a pin on X drives a separate register above this row. Moving X can lengthen that wire, even though the logic and the drive strength of X did not change. The additional load can change both the delay through X and the slew seen by the next cell. A timing report filtered to paths through U would miss that endpoint.

<details markdown="1">
<summary>How to tell whether a proposed edit survived routing</summary>

Save the original path report with the launch and capture pins, the mode and corner, and the clock contributions. After the edit, check that the new cell occupies legal sites. Compare the input capacitance seen by the preceding driver and the cell and wire contributions along the old path. Then request the worst setup and hold paths again **without restricting the search to that endpoint**. If the worst endpoint has changed, both reports are useful: one explains the local effect, the other determines what still limits the design.

</details>

For an ordinary OpenROAD design the [Resizer documentation](https://openroad.readthedocs.io/en/latest/main/openroad/rsz/README.html) describes resizing, buffering and threshold swaps. Compare timing before and after legalization, update the routing and parasitic estimates, and inspect all affected endpoints. Check maximum transition time and load limits as well. A slack improvement based on a wire that no longer fits is not a finished repair.

The [ISPD 2027 contest](https://github.com/ABKGroup/ISPD27-Contest) places this decision after clock tree synthesis. Its permitted operations and scoring rules belong to that particular benchmark. The worked example in {% include dtco/ispd.html %} follows the timing and cost reports of a public design. The toy area units above are not its score.

## Would you keep the third buffer?

Suppose size 2 and two buffers already meet the original analysis. A colleague proposes one more buffer because it adds another 8 ps of hold margin. Which endpoint would you inspect first?

<details markdown="1">
<summary>Look at the very endpoint whose hold slack improved</summary>

With two buffers the latest B arrival is 262 ps, just before A at 265 ps. With three, B reaches 278 ps and becomes the late path. The endpoint's setup slack drops from 10 ps to −3 ps. Checking only the old critical path A would miss the failure completely.

</details>

A timing repair that fits the row can still cost power. Larger gates and extra buffers change the capacitance that switches and the leakage current. To compare two implementations, specify which edits are allowed, check the same timing constraints and run the same workload. If the faster design also draws more power, how fast can each one run **under the same power limit**?

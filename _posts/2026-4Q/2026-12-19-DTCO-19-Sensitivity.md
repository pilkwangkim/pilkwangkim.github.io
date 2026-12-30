---
title: "DTCO 19 · Which path limits the clock after gate sizing?"
description: "Two paths trade places as a gate grows. Trace the change, separate an interaction from a timing bottleneck and choose a design under power and area constraints."
date: 2026-12-19 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, optimization, ppa]
topic: dtco
math: true
lang: en
translation_key: dtco-19
series: dtco-from-scratch
series_order: 19
dtco_id: "19"
dtco_part: VI
image:
  path: /assets/img/posts/dtco/19-cover.png
  alt: "A shared driver drives a resizable gate and a branch with an optional buffer."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/19-mobile-cover.png
  mobile_width: 1280
  mobile_height: 904
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

The timing report says we need to save 20 ps. The slowest path takes 100 ps. An engineer doubles the drive strength of its last gate, reruns timing and finds that the path now takes 70 ps. Enough to call it a day?

There is a second report line. It used to say 76 ps. Now it says 84 ps. The gate got faster, but the block still misses its 80 ps target.

{% include dtco/notebook.html %}

## Who else pays for a bigger input?

Picture a driver feeding both the gate we want to resize and a second branch. A wider gate can deliver more output current. It also adds input capacitance to the shared net. Both branches see the extra delay at that net; only the first gets the stronger output stage. A buffer can isolate part of the load at the expense of another cell and another timing arc. These are among the changes a real [gate resizer](https://openroad.readthedocs.io/en/latest/main/openroad/rsz/README.html) can make.

{% include dtco/diagram.html %}

Consider four available sizes $u=1,2,3,4$ and a second choice $b$: leave the branch alone (0) or add a buffer (1). To keep the arithmetic visible, suppose the **net** path delays after each change follow these synthetic fits, in ps:

$$
\begin{aligned}
D_1 &= 40+60/u,\\
D_2 &= 68+8u-b(7+3u),\\
D &= \max(D_1,D_2).
\end{aligned}
$$

The first fit already accounts for the extra input capacitance of the larger gate. We assume that buffering the other branch leaves $D_1$ unchanged.

Why does each size step add 8 ps to $D_2$ without a buffer and only 5 ps with one? In Figure 1 the buffer sits on the **other branch**. The shared driver still has to charge the input capacitance of the resized gate.

One possible model assigns 5 ps per step to the extra delay on the shared net and 3 ps per step to the slower input transition seen by the downstream stages of the second branch. Suppose the buffer restores a sharp edge and removes that 3 ps contribution. The slope then falls from 8 to 5 ps per step. A further 7 ps reduction in the size-independent delay gives the second fit. These numbers are assumptions for the example. In a real circuit the buffer can also change the load on the shared driver, so both paths need a fresh timing check.

The maximum gives the block delay here because we give both paths the same launch time, deadline and clock terms. With unequal deadlines the path with the least slack need not be the longest.

Compare each arrival with the deadline. Before resizing, the first path misses by 20 ps and the other has 4 ps to spare. After resizing, the first has 10 ps to spare, but the other misses by 4 ps. The worst violation drops from 20 ps to 4 ps. The first path gained 30 ps, but the block gained just 16 ps of timing margin. **The path that sets the limit has changed.**

With a common required time $T$, each path has slack $T-D_i$. The smallest slack is $T-\max_i D_i$. A negative result tells us how much time the limiting path still needs.

{% include dtco/diagram.html panel="2" %}

Size 4 gives the shortest first path, 55 ps. Without a buffer it also takes the second path all the way back to 100 ps. The best unbuffered choice among the four is size 2. Going from size 2 to size 4 speeds up the gate’s own path by 15 ps but makes the block 16 ps slower. We would miss the cost of that second change if we kept checking only the path that was slowest at the start.

## How much does a 1% change buy?

For a positive, continuously adjustable parameter $x$ and a positive result $y$, the **normalized sensitivity** at a particular operating point is

$$
S_{yx}=\frac{\partial\ln y}{\partial\ln x}
=\frac{x}{y}\frac{\partial y}{\partial x}.
$$

A value of $-0.6$ means a small 1% increase in $x$ gives approximately a 0.6% decrease in $y$, with other independent inputs fixed. It says nothing about whether the change is manufacturable. Nor is it a prediction for doubling $x$.

Where did the logarithms come from? A slope in ps per ohm changes numerically if we use kilohms. Divide the relative change in delay by the relative change in resistance instead. The units disappear: $(\Delta y/y)/(\Delta x/x)=(x/y)(\Delta y/\Delta x)$. For tiny changes in positive quantities these fractions are also changes of logarithms.

For the moment, treat size as continuous and leave out the buffer. At the starting size the slope of the slower path is $-60$ ps per size unit. Extending that tangent all the way to the next size would predict 40 ps. Even the first path actually takes 70 ps because the curve bends. And by then the other path is slower. A poor extrapolation and a change of limiting path are two separate errors.

<details markdown="1">
<summary>Why a derivative can change sign without a change in device physics</summary>

Temporarily let $u$ vary continuously with $b=0$. Below the crossing at $u=1.5$, the derivative of block delay is $-60/u^2$. Above it, the derivative is $8$. The left and right slopes at the crossing differ. There is no single derivative there. At $u=1$ the normalized sensitivity is $-0.6$; at $u=2$ it is $16/84$, positive.

Try taking a step of 0.1 in each direction from the crossing. The delays at $u=1.4,1.5,1.6$ are approximately 82.86, 80 and 80.8 ps. A slope through the two outer points is negative. Following it towards larger sizes would make the delay **worse**. Both neighbors are slower; the one on the left is simply farther from the minimum in delay.

For smooth responses, rerun just above and below the nominal value. If $y_+$ and $y_-$ denote the results at $x e^h$ and $x e^{-h}$, use

$$
S_{yx}\approx\frac{\ln(y_+/y_-)}{2h}.
$$

Halve the step and repeat. If the estimate jumps, check which path limits timing and whether the tools chose different layouts. Compare the difference with rerun noise. Use ordinary differences for signed slack, and actual legal steps for sheet count or cell size.

</details>

## Two changes together

At size 1 a buffer saves 10 ps on the second path. At size 2 it saves 13 ps. A four-run experiment measures the **interaction**: the buffer changes the second path by an extra $-3$ ps when we move from size 1 to size 2.

Now look at the maximum. The buffer alone saves **zero** at size 1 because path 1 still takes 100 ps. At size 2 the buffer cuts the maximum from 84 ps to 71 ps. The corresponding interaction for the block is $-13$ ps. Part of that large number comes simply from taking a maximum. Inferring a new microscopic mechanism from it would be a mistake.

{% include dtco/diagram.html panel="3" %}

<details markdown="1">
<summary>Could we have learned this with just three runs?</summary>

Suppose we skip the run with both changes. From the other three we see a 16 ps saving from sizing and zero from buffering. Adding the savings predicts 84 ps, so we might drop the buffer from consideration. The missing run is the only one of the four that meets the deadline.

For any response $Y$, define the interaction here as the **difference of two changes**

$$
\begin{aligned}
I={}&[Y(2,1)-Y(2,0)]\\
&-[Y(1,1)-Y(1,0)].
\end{aligned}
$$

This uses ps, not a percentage. In a regression with both factors coded as $-1,+1$, the coefficient of their product is $I/4$: the product changes by two within a pair and changes sign across pairs. Check the convention before comparing a fitted coefficient with a table of differences. See the [NIST guide to full factorial experiments](https://www.itl.nist.gov/div898/handbook/pri/section3/pri333.htm).

</details>

For a process study, put independent, legal choices on the axes. Contacted gate pitch can change which layouts fit. Sheet width and sheet count affect drive and charge together; equivalent oxide thickness and work function can both affect threshold voltage. If threshold voltage is a target, specify what gets retuned to hit it. Recalculate access resistance and metal parasitics when the geometry changes. Increasing drive separately by the gain already obtained from a lower resistance counts that gain twice.

With two levels on each of seven independent factors, all combinations require $2^7=128$ runs. A [fractional factorial design](https://itl.nist.gov/div898/handbook/pri/section3/pri3345.htm) uses fewer by accepting that some effects will be indistinguishable. Decide which interactions must be separated before spending the budget.

## Which designs deserve another run?

Suppose the power in mW at a common frequency low enough for every design is $P=4+1.5u+2b$, and each design needs $u+b$ placement sites. For now, enforce the area limit but keep even the slow points so we can see what meeting the delay target costs. Among designs that fit, one **dominates** another if it is no worse in both power and delay and strictly better in at least one. The remaining choices form the sampled **Pareto frontier**.

Set the site limit to three. The buffered size 1 costs 7.5 mW and takes 100 ps. The plain size 2 needs the same space, costs 7 mW and takes 84 ps. We can strike the former off the list. But the unbuffered size 1, at 5.5 mW, stays: it is slower but cheaper.

Watch the red point as you change the cap from 8.5 to 9 mW. No individual gate sped up when you moved the control. The list of affordable implementations just grew. Unlike the continuous crossing in the delay plot, this is a real jump in the best attainable delay among the listed choices.

{% include dtco/experiment.html %}

```python
def design(u, b):
    d1, d2 = 40 + 60/u, 68 + 8*u - b*(7 + 3*u)
    return 4 + 1.5*u + 2*b, max(d1, d2), u, b

def dominates(a, b):
    return a[0] <= b[0] and a[1] <= b[1] and a[:2] != b[:2]

def frontier(sites):
    runs = [design(u, b) for u in range(1, 5) for b in (0, 1)
            if u + b <= sites]
    return sorted(r for r in runs if not any(dominates(t, r) for t in runs))

print(frontier(3))  # power, delay, size, buffer
assert [r[1] for r in frontier(3)] == [100, 84, 71]
```

<details markdown="1">
<summary>Decision exercise: can 8 mW and three sites buy 80 ps?</summary>

No. At 8 mW the best affordable delay is 84 ps. Relaxing only the site limit does not help. At 9 mW, three sites let size 2 plus a buffer deliver 71 ps. If the power cap is firm, the correct result is “none of these eight,” not a recommendation to build the least bad violation.

</details>

The frontier tells us which combinations to keep, but not why a process change might move them. In the fitted delays, the cost of charging a larger gate is hidden inside a coefficient. If we separate that gate’s input capacitance from the resistance of the wire feeding it, we can ask a more specific question: would a better wire change the best gate size?

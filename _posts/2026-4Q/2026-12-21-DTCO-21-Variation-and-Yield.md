---
title: "DTCO A · The same average delay, a different timing yield"
description: "Eight gates each have the same delay distribution. When their delays rise and fall together, fewer paths meet a deadline above the mean."
date: 2026-12-21 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, static-timing-analysis, variation, yield]
topic: dtco
math: true
lang: en
translation_key: dtco-21
series: dtco-from-scratch
series_order: 21
dtco_id: "21"
dtco_part: A
image:
  path: /assets/img/posts/dtco/21-cover.png
  alt: "The same 32 individual gate offsets grouped in two different ways produce different path delays."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/21-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1078
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

Two factories make the same kind of gate. In both, gate delay has a mean of 12.5 ps and a standard deviation of 2 ps. On each die, an individual chip cut from the wafer, connect eight such gates in series. The signal travels through them in turn, so the mean path delay is 100 ps in both factories. Ship every part that passes a single test: does the signal arrive within 110 ps?

One factory might ship about 96% of its parts and the other only 80%. What would we have missed by measuring thousands of isolated gates?

{% include dtco/notebook.html %}

## Which eight gates came from the same die?

Suppose gates in the first factory vary mostly because of local differences. One slow gate often shares a path with a faster one. In the second factory a die-wide process shift makes many gates on the same die slower together. Shuffle individual gate measurements across dies and the evidence for this distinction disappears.

{% include dtco/diagram.html %}

## A two-gate experiment you can do with coins

For the moment let each gate be either 2 ps early or 2 ps late, with equal probability. We care about the **offset** from its mean, so a negative number means faster, not negative delay. Toss a separate fair coin for each of two gates. Heads adds 2 ps and tails subtracts 2 ps. Their combined offsets are $+4,0,0,-4$ ps for the four equally likely outcomes.

{% include dtco/diagram.html panel="2" %}

Now toss once and assign the same result to both gates. The chance of either sign is unchanged for an individual gate. But the path can no longer land on its mean. How do we put a number on that difference? Averaging the offsets would give zero in both experiments. Square them first so that early and late results do not cancel. The average squared offset is the **variance**.

$$
\begin{aligned}
\text{separate: } &\frac{16+0+0+16}{4}=8\ \mathrm{ps}^2,\\
\text{shared: } &\frac{16+16}{2}=16\ \mathrm{ps}^2.
\end{aligned}
$$

Take a square root to return to units of time. This **standard deviation** is 2.83 ps in the first experiment and 4 ps in the second. The coins gave us two extremes: independent offsets and identical offsets. How can we describe a die on which the gates share only part of their variation?

## How much variation do two gates share?

A convenient model gives gate $i$ two contributions. Draw one standard normal variable $G$ per die and an independent standard normal variable $L_i$ per gate. Each has mean 0 and variance 1. Define delay in ps by

$$
\begin{aligned}
d_i&=12.5+2\sqrt{\rho}\,G\\
&\quad+2\sqrt{1-\rho}\,L_i .
\end{aligned}
$$

For $0\le\rho\le1$, changing $\rho$ reallocates the variance without changing the distribution of any one gate. At $\rho=0$ the variations are independent. At $\rho=1$ every gate on a die gets exactly the same offset. Between those limits, $\rho$ is the correlation coefficient of two distinct gate delays.

For example, with $\rho=0.5$ we want half the **variance** to come from each source. Scaling a random variable by a factor scales its squared deviations by the square of that factor. So we multiply each source by $\sqrt{0.5}$ rather than by half. With independent sources the resulting gate variance is $4(0.5+0.5)=4$ in squared ps.

Why is the shared fraction also the correlation? Multiply the offsets of two different gates and average over dies. Terms containing either independent local offset average to zero. Only the product of the two identical die-wide offsets remains. Divide that average product by the product of the gate standard deviations and the shared fraction is all that remains.

A normal distribution is a bell curve extending in both directions. Its extreme tail even allows negative delays, so use this model for small deviations around an operating point, not for extrapolating rare physical failures. It ignores the way one stage's changed slew affects the next. Real correlation may depend on distance and direction, as in [Chang and Sapatnekar's statistical timing analysis](https://experts.umn.edu/en/publications/statistical-timing-analysis-under-spatial-correlations/).

## Add the delays before asking how many parts pass

The common offset adds eight times with the same sign, so its contribution to the variance grows with the **square** of the gate count. For the independent offsets, the variances simply add. The path $T=\sum_i d_i$ is normal with mean 100 ps and standard deviation

$$
\sigma_T=2\sqrt{8^2\rho+8(1-\rho)}\ \mathrm{ps}.
$$

Give the first factory independent offsets. Its path standard deviation is 5.66 ps. Give the second a correlation of 0.5. Its path standard deviation is 12 ps. A 10 ps margin that seemed generous now covers less than one standard deviation.

For the second factory, a die with $G=1$ already has an extra $\sqrt{2}$ ps per gate before we add the local deviations. Across the path that is about 11.31 ps. Even if its local deviations cancel perfectly, that die misses the deadline. This is why keeping the die label in a measurement file can matter more than collecting another batch of unlabeled gates.

{% include dtco/diagram.html panel="3" %}

The **timing yield** of this test is the probability of passing the deadline $t$. Write $\Phi(z)$ for the area under the standard normal density up to $z$. Subtract the mean from the deadline and divide by the path standard deviation to find that area:

$$
Y(t)=\Pr(T\le t)=\Phi\left(\frac{t-100}{\sigma_T}\right).
$$

At 110 ps the two results are 96.15% and 79.77%. The drop occurs because more of the distribution extends past a deadline **above** the mean. At exactly the mean a symmetric continuous distribution leaves half the parts on either side, regardless of its width.

Try 90 ps before changing the correlation. Now only unusually fast parts can pass. A wider distribution puts **more** parts in that fast tail as well as in the slow one. This is a useful diagnostic: the direction of the yield change depends on where the deadline sits. If nearly all parts must pass, a design whose mean already misses the target needs more than a change in spread.

{% include dtco/experiment.html %}

<details markdown="1">
<summary>Why the standard deviation has a square root</summary>

Variance is the mean of the squared deviation. Expand the square of a sum. For different independent local terms the cross-products average to 0; for the repeated common term, they do not. With $N$ stages and individual standard deviation $\sigma$, this gives

$$
\operatorname{Var}(T)=N\sigma^2+N(N-1)\rho\sigma^2.
$$

The standard deviation of the **average** gate delay therefore tends to $\sigma\sqrt{\rho}$ for large $N$. Adding stages cannot average away a variation they all share.

</details>

## Recreate both factories

A **Monte Carlo** estimate simply generates many virtual dies, evaluates the same test on each and counts passes. Pay attention to array shape: each row represents a die. A single die-wide draw is reused across all eight columns of that row. Generating eight different “global” offsets would silently turn the second factory back into the first.

```python
import numpy as np
from statistics import NormalDist

rng = np.random.default_rng(21)
n = 100_000
global_shift = rng.standard_normal((n, 1))
local_shift = rng.standard_normal((n, 8))
for rho in (0, .5, 1):
    gate = 12.5 + 2*(np.sqrt(rho)*global_shift
                     + np.sqrt(1-rho)*local_shift)
    path = gate.sum(axis=1)
    model = NormalDist(100, float(2*np.sqrt(64*rho + 8*(1-rho))))
    estimate = np.mean(path <= 110)
    print(rho, round(estimate, 4), round(model.cdf(110), 4))
    assert abs(estimate-model.cdf(110)) < .005
```

<details markdown="1">
<summary>How close should the simulation come to the formula?</summary>

Mark a passing die with 1 and a failing die with 0. For pass probability $p$, this indicator has mean $p$ and variance $p(1-p)$. Averaging over $n$ independently sampled dies divides the variance by $n$. With $p\approx0.8$ and 100,000 samples the standard deviation of the estimated pass fraction is about 0.00126, or 0.126 percentage points. The code's tolerance of 0.005 allows for sampling noise; it is not a bound guaranteed for every random seed.

The reverse problem is easy to miss. If the true failure probability is one in a million, a hundred thousand trials will often show no failures at all. Under independence the probability of seeing none is $(1-10^{-6})^{100000}\approx0.905$. A clean run does not establish a perfect yield.

</details>

Agreement with the formula checks the implementation of the chosen model. To test the model itself we would need delay measurements that retain die identity, positions, loads and conditions. A timing corner labeled “slow” supplies none of the probabilities in this experiment. It specifies a condition to analyze. A numerical yield requires a distribution and a definition of failure.

## Passing a path, shipping a chip, surviving in use

Imagine two paths that each pass 99% of the time. If failures are independent, both pass on 98.01% of dies. If the same dies always fail both paths, 99% pass. A block requires the **joint** event that all required checks pass, including short-path hold checks. For paths sharing cells or process shifts, keep those shared variables in the same simulated die. Defects, memory failures and repair can change the final fraction of usable parts again.

The cost consequence is immediate. If a wafer costs $W$ and yields $N$ candidate dies of which fraction $Y$ are good, wafer cost per good die is approximately $W/(NY)$ before test and packaging. A smaller die may provide more candidates while a harder process reduces the fraction that pass. In that calculation $Y$ must describe the whole die, not our eight gates.

Time introduces another question. A part can pass today and miss timing after extended use. Bias temperature instability can shift threshold voltage under electrical stress; the shift depends on operating history. [IBM's long-term measurements](https://research.ibm.com/publications/long-term-nbti-degradation-under-real-use-conditions-in-ibm-microprocessors) address this dependence in processors. A fixed offset in a worksheet tests margin; it does not predict lifetime.

<details markdown="1">
<summary>Exercise: what deadline lets 99% of paths pass this test?</summary>

At $\rho=0.5$, the 99th percentile is $100+2.326\times12\approx127.9$ ps. Add a hypothetical 0.5 ps of aging delay to each stage with no change in variance. The required deadline rises by 4 ps to 131.9 ps. If the shift varies by die or depends on which gates spend time under stress, the distribution itself needs updating.

</details>

A single timing corner tells us whether the path passes under one set of conditions. To decide how many chips can ship, we need to know which gates vary together, and which checks each die must pass. In a memory array those checks can involve millions of cells: even one weak cell can cost us a bit.

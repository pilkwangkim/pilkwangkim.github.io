---
title: "DTCO 18 · Which chip is faster? Name the power budget first"
description: "Two power–frequency curves cross. The faster filter depends on the power budget, the available voltage settings and how many pixels each clock cycle delivers."
date: 2026-12-18 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, benchmark, ppa]
topic: dtco
math: true
lang: en
translation_key: dtco-18
series: dtco-from-scratch
series_order: 18
dtco_id: "18"
dtco_part: VI
image:
  path: /assets/img/posts/dtco/18-cover.png
  alt: "Power curves for A and B crossing between the second and third samples."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/18-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1120
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

The team building a battery-powered camera wants the fastest image filter that fits within 7 mW. A second customer can cool the same filter at 15 mW. Both will run the same stream of pictures. Both ask which version of the filter is faster.

Give them the same two curves and they can quite reasonably sign different purchase orders.

{% include dtco/notebook.html %}

## Read the graph in two directions

Suppose two implementations, A and B, produce the same number of output pixels per clock cycle. Each dot below is an illustrative **operating point**: a clock frequency at which the implementation passes its timing checks and the total power it draws on the agreed workload at that setting. Imagine changing the supply voltage to obtain the next point, with layout and temperature held fixed for each implementation. The connecting segments interpolate between those points.

{% include dtco/diagram.html %}

At 7 mW, draw a horizontal line. A reaches 1.50 GHz, B only 1.25 GHz. At 15 mW, B reaches 2.50 GHz. A is somewhere between its 12 mW and 19 mW samples. How far between? Of the 7 mW separating the samples, we can afford 3 mW. Take the same fraction of the 0.50 GHz frequency interval:

$$
\begin{aligned}
f_A&=2.00+\frac{15-12}{19-12}(2.50-2.00)\\
&\approx 2.2143\ \mathrm{GHz}.
\end{aligned}
$$

Relative to A, B now runs at a clock frequency about 12.9% higher **at equal power**. The change in ranking happens at 1.75 GHz and 9.5 mW. A single percentage attached to a technology would lose the very information our two customers need.

Instead, suppose both customers need exactly 2.50 GHz. Draw a vertical line. A needs 19 mW and B needs 15 mW. The **iso-frequency power saving** relative to A is about 21.1%. We have changed both the quantity held fixed and the denominator: this time we divide the power difference by A’s power, not a frequency difference by A’s frequency.

<details markdown="1">
<summary>What is the denominator, and when can frequency stand in for performance?</summary>

Take A as the reference. Define each quantity so that a positive value favors B:

$$
\begin{aligned}
G_f(P_0)&=\frac{f_B(P_0)}{f_A(P_0)}-1,\\
S_P(f_0)&=1-\frac{P_B(f_0)}{P_A(f_0)}.
\end{aligned}
$$

For a filter that produces $b$ pixels per cycle without stalls, throughput is $bf$. If deeper pipelining, memory stalls or different architectures change the useful work per cycle, compare pixels per second directly. Similarly, energy per pixel is total active power divided by that throughput. A lower instantaneous power can still mean a higher energy per image if the job takes longer.

</details>

## The camera buys finished images, not clock cycles

At 2.50 GHz, imagine streaming one pixel per cycle through each filter. It takes a while to fill the pipeline, but for a long stream the output rate approaches 2.50 billion pixels per second. Every second, A draws 19 millijoules and B draws 15. Divide the energy used in that second by the number of pixels that actually came out:

$$
\begin{aligned}
E_A&=\frac{19\ \mathrm{mW}}{2.50\ \mathrm{Gpixel/s}}\\
&=7.6\ \mathrm{pJ/pixel},\\
E_B&=6.0\ \mathrm{pJ/pixel}.
\end{aligned}
$$

The energy saving equals the power saving because the output rates match. Now suppose B has to wait for memory: it produces a pixel in each of three cycles and stalls for the next. Assume its **average power including stalls** is still 15 mW. In a test, measure it again. The filter may switch less often while waiting.

B now produces only $2.50\times 3/4=1.875$ billion pixels per second. It spends **8.0 pJ per pixel**, more than A, despite drawing less power. For this camera, record the number of valid outputs and the energy consumed over the *same* interval. For a short burst, include pipeline fill and drain if the battery pays for them.

<details markdown="1">
<summary>How often can B stall before it loses the energy advantage?</summary>

Let $q$ be the fraction of cycles producing a pixel on B. With A still delivering a pixel every cycle at the same frequency, the energy ratio is

$$
\frac{E_B}{E_A}=\frac{15}{19q}.
$$

With those average powers held fixed, B needs $q>15/19\approx 0.7895$ to save energy. That still does not guarantee equal throughput. For equal throughput at the slower output rate per cycle, B would need a higher clock frequency. Recheck timing and measure power there.

</details>

## What counts toward the filter’s power?

At block level the power includes switching in cells and wires, internal cell power and leakage. Keep the activity source, clock gating, operating temperature and boundary of the measured block consistent. An idle filter at the same clock frequency is not the customer's filter. If a design misses timing or fails routing, its estimated power does not buy that operating point. [The OpenROAD flow tutorial](https://openroad-flow-scripts.readthedocs.io/en/latest/tutorials/FlowTutorial.html) shows where to find the design constraints, routed implementation and reports.

Try the two customer budgets, then change the requested frequency. The two guides move independently: a frequency requirement does not set the power budget.

On the upper chart the rings identify the fastest listed settings within budget. Watch them stay put while the interpolated intersections move. When a ring jumps, which new setting just became affordable?

{% include dtco/experiment.html %}

## Can we actually run at an interpolated point?

A voltage regulator may support only a short list of settings. If the five samples below are the **only** legal operating points, at 15 mW A must stop at 2.00 GHz. B can run at 2.50 GHz, a 25% gain. The same input table gave us 12.9% a moment ago. The difference is a hardware assumption, not rounding.

At 7 mW the ring for B now stops at 1.00 GHz, while A can still run at 1.50 GHz. Both customers choose the same filters as before, but in both cases the frequency gap is larger than interpolation suggested.

```python
from bisect import bisect_left

freq = [1, 1.5, 2, 2.5, 3]  # GHz
A, B = [4, 7, 12, 19, 28], [6, 8, 11, 15, 21]  # mW

def interp(x, xs, ys):
    assert all(a < b for a, b in zip(xs, xs[1:]))
    if not xs[0] <= x <= xs[-1]:
        raise ValueError("No bracket for this request")
    j = bisect_left(xs, x)
    if xs[j] == x:
        return ys[j]
    q = (x - xs[j-1]) / (xs[j] - xs[j-1])
    return ys[j-1] + q * (ys[j] - ys[j-1])

for cap in (7, 9.5, 15):
    fa, fb = (interp(cap, p, freq) for p in (A, B))
    print(cap, round(fa, 4), round(fb, 4), round(100*(fb/fa-1), 2))
assert interp(9.5, A, freq) == interp(9.5, B, freq) == 1.75
print("Saving at 2.5 GHz:", 100*(1-interp(2.5, freq, B)/19))
```

A real sweep may be noisy or nonmonotonic. Before inverting it, inspect each run. If one verified point is faster and uses less power than another under the same constraints, the slower one cannot be the fastest affordable choice. If two results differ by less than the run-to-run spread, repeat them before drawing a crossing.

## Freeze the design, or let each technology compete?

Suppose we want to know what lower via resistance alone would buy on B. Start with a layout legal for both options. Change just the via resistance in the extraction model, then recompute timing and power for the same cells and routes. This isolates the effect on **that implementation**. Switching the entire process model could change other parasitics as well. Incompatible cell footprints might even rule out a common layout.

A designer could exploit the lower resistance to remove a buffer, save its input capacitance and free a placement site. Rerunning synthesis, placement and routing asks a second question: what can each platform achieve with the same functional specification, implementation effort and area limit? Mark the resulting envelope separately. Two adjacent dots on it may describe two different layouts; a chip cannot change its placement when a regulator changes voltage.

{% include dtco/diagram.html panel="2" %}

A useful public example is [imec and Arm's comparison of backside power delivery options](https://www.imec-int.com/en/articles/backside-power-delivery-options-dtco-study). The available routing resources and the gains depend on the cell architecture and design target. Device current alone cannot predict the benefit of moving a power network.

<details markdown="1">
<summary>Decision exercise: are the curves enough for an order at 24 mW?</summary>

A has samples on both sides of 24 mW. B ends at 21 mW. We know that B can supply at least 3 GHz within budget. A reaches less than 3 GHz on the interpolated curve, so B already offers a faster demonstrated setting than A's estimate. We cannot state B's maximum at 24 mW or an exact percentage improvement there. Ask for another legal B setting, or specify that the 3 GHz point is a hard ceiling.

</details>

## Does equal threshold voltage mean equal leakage?

At block level we held power or frequency fixed. Could the process team settle the question earlier by comparing just the transistors? Even there, two apparently similar ways of matching the devices can give different answers.

Hold the leakage current $I_{\rm off}$ fixed for a transistor comparison and you are asking how much drive each design offers at a specified off-state cost. Specify the drain and gate biases, temperature and normalization: per transistor and per unit layout width can give different answers. Matching the extracted threshold voltage instead requires the same extraction convention. Even then, different subthreshold slopes can give different leakage. Neither comparison fixes the total power of the camera.

Take two hypothetical NMOS devices at the same drain bias and temperature. Define threshold here by a small reference current of 1 µA for the chosen width. Both reach it at 300 mV. Below this point, approximate each curve by a straight line on a log-current plot. The **subthreshold swing** $S$ is how much the gate voltage must change for a factor of ten in current. Assume the swings stay at 75 and 100 mV per decade all the way to zero gate voltage.

{% include dtco/diagram.html panel="3" %}

Going down by 300 mV costs the first device four decades and the second only three. Their off currents are 0.1 and 1 nA. To match the first device's leakage at unchanged swing, the second would need four decades too, or a reference point at 400 mV. That is a **different comparison**. How the on current changes depends on the rest of the transfer curve. Extending a straight subthreshold line into strong inversion would give a fictitious answer. See [Chenming Hu, Chapter 7, on leakage and scaling](https://www.chu.berkeley.edu/wp-content/uploads/2020/01/Chenming-Hu_ch7.pdf).

For higher clock frequency at the same power, extra on-current has to help on the paths that set the period. Suppose we can change just one gate on the slowest path. Can we shorten the filter’s clock period by as much as we save on that path?

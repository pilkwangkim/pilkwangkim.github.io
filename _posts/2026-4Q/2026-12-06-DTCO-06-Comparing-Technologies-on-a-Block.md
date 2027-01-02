---
title: "DTCO 06 - Which technology would you choose for a camera chip?"
description: "Compare two filters at the same power, find the limiting path and choose a gate size and wire resistance together."
date: 2026-12-07 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, benchmark, ppa, optimization, gate-sizing]
topic: dtco
math: true
lang: en
translation_key: dtco-06
series: dtco-from-scratch
series_order: 6
dtco_id: "06"
dtco_units: ["18-PPA-Benchmarks","19-Sensitivity","20-Mini-DTCO"]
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

“Filter B is faster.” A camera team could read that sentence, buy B and end up processing fewer images per second. The missing detail is the power at which the two filters were compared. A battery-powered camera can spare 7 mW for the filter. A second camera can spare 15 mW. They use the same image stream.

Suppose A and B implement the same algorithm, produce identical pixels and both fit in the space set aside for the filter. Those last words are the **area** part of **PPA**: power, performance and area. For now, area is a pass/fail test. We can spend the available space differently in A and B; we cannot borrow space from the memory next door.

What should count as performance? The sensor keeps delivering pixels whether the filter is ready or not. For a long recording, the filter has to finish at least as many pixels per second as the sensor sends. A buffer can absorb a short interruption, but if the filter is slower on average, the buffer eventually fills.

{% include dtco/notebook.html %}

## Comparing filters at the same power
{: #unit-18 }

Start with a stream in which each filter delivers one pixel on every clock cycle after start-up. Doubling the frequency then doubles the rate of useful work. Why does higher frequency usually cost power? Even if the energy per cycle stays fixed, there are more cycles each second. If meeting the shorter period also requires a higher supply voltage, charging the same capacitance costs more energy each time.

Each dot below is a hypothetical **operating point**: frequency and total power for one allowed supply and clock setting on a routed design that meets timing. Within each curve the layout, temperature and input stream are fixed. The straight lines between dots are estimates.

{% include dtco/diagram.html unit="18" %}

At 7 mW, draw a horizontal line. A reaches 1.50 GHz, B only 1.25 GHz. At 15 mW, B reaches 2.50 GHz. A is somewhere between its 12 mW and 19 mW samples. How far between? Of the 7 mW separating the samples, we can afford 3 mW. Take the same fraction of the 0.50 GHz frequency interval:

$$
\begin{aligned}
f_A&=2.00+\frac{15-12}{19-12}(2.50-2.00)\\
&\approx 2.2143\ \mathrm{GHz}.
\end{aligned}
$$

B can run at a frequency about 12.9% higher than A **at the same power**. Between the two customers’ budgets, the lines cross at 1.75 GHz and 9.5 mW. This crossing belongs to the interpolated curves. It need not be a setting either camera actually supports.

Turn the question around. Suppose a sensor requires 2.50 GHz from a filter that never stalls. Follow a vertical line up from that frequency. A needs 19 mW, B only 15 mW. At fixed frequency B saves about 21.1% of A’s power. Both percentages are correct. The first divides a difference in frequencies by A’s frequency; the second divides a difference in powers by A’s power.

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

### Count the pixels that actually leave the filter

Split the computation for a pixel across several stages, with a register between stages. While one stage finishes the first pixel, the preceding stage can work on the next one. That is a **pipeline**. The first pixel takes several cycles to emerge, but once all stages are busy a pixel can come out every cycle.

At 2.50 GHz that gives nearly 2.50 billion pixels per second on a long stream. In a second, A consumes 19 millijoules and B consumes 15. Divide each energy by the output count for the same second:

$$
\begin{aligned}
E_A&=\frac{19\ \mathrm{mW}}{2.50\ \mathrm{Gpixel/s}}\\
&=7.6\ \mathrm{pJ/pixel},\\
E_B&=6.0\ \mathrm{pJ/pixel}.
\end{aligned}
$$

So far the energy saving matches the power saving. Now suppose memory supplies B with just enough data for three pixels, then makes it wait one cycle. This pause is a **stall**. Assume for the calculation that B still averages 15 mW **including the wait**. In an experiment we would measure that power again: fewer nodes may switch during a stall.

B now produces only $2.50\times 3/4=1.875$ billion pixels per second. It spends **8.0 pJ per pixel**, more than A, despite drawing less power. For this camera, record the number of valid outputs and the energy consumed over the *same* interval. For a short burst, include pipeline fill and drain if the battery pays for them.

<details markdown="1">
<summary>How often can B stall before it loses the energy advantage?</summary>

Let $q$ be the fraction of cycles producing a pixel on B. With A still delivering a pixel every cycle at the same frequency, the energy ratio is

$$
\frac{E_B}{E_A}=\frac{15}{19q}.
$$

With those average powers held fixed, B needs $q>15/19\approx 0.7895$ to save energy. That still does not guarantee equal throughput. For equal throughput at the slower output rate per cycle, B would need a higher clock frequency. Recheck timing and measure power there.

</details>

### What counts toward the filter’s power?

Suppose B uses a local memory to avoid the stalls. A power report for the arithmetic alone would give B the benefit of that memory without charging it for the cost. Draw the boundary around the same function in both designs. Include the cells and wires that switch, power used inside the cells, leakage, and any clock or memory circuits inside that boundary. Use the same images and temperature. Record when each design stops the clock to idle circuitry, a practice called **clock gating**.

A low power estimate is of little use if routing failed or the requested clock was faster than timing allows. Check which implementation produced each report. The [OpenROAD flow tutorial](https://openroad-flow-scripts.readthedocs.io/en/latest/tutorials/FlowTutorial.html) shows how constraints, routes and reports fit together.

### Where does the 15 mW point come from?

Pick B at 0.80 V. Suppose the timing report requires a period of at least 398 ps, including setup and clock allowances. At 2.50 GHz the period is 400 ps. With hold and routing checks also clear, count the valid outputs for 2 µs after the pipeline fills: 5,000 pixels. If the integral of supply voltage times supply current over that window is 30 nJ, the average power is **15 mW** and the cost is **6 pJ per pixel**. At the same voltage, 2.75 GHz gives only 363.64 ps. Do not put that point on the curve, even if a power tool returns a number.

<details markdown="1">
<summary>Build both curves from hypothetical timing and energy reports</summary>

Each row describes a proposed operating mode of the same routed filter A or B. Keep the images, process corner and temperature fixed. Use the timing and power models for the row's voltage. Repeat the same pixel pattern without stalls. A shorter period changes the number of pixels in the window, so use the energy for that run.

```python
# Fixed 2 us window, after fill. (GHz, V, minimum period in ps, total nJ).
# Hold, area and routing checks pass in this example.
trials = {
    "A": [(1, .62, 982, 8), (1.5, .70, 655, 14), (2, .76, 485, 24),
          (2.5, .84, 392, 38), (3, .90, 331, 56)],
    "B": [(1, .62, 964, 12), (1.5, .70, 647, 16), (2, .76, 493, 22),
          (2.5, .80, 398, 30), (2.75, .80, 398, None), (3, .90, 329, 42)]
}
valid = []
for name, rows in trials.items():
    for f, v, need, energy in rows:
        if 1000/f < need:
            print("late", name, f, v)
            continue
        assert energy is not None
        valid.append((name, f, energy/2))  # nJ / us = mW

def beats(a, b):
    return a[1] >= b[1] and a[2] <= b[2] and a[1:] != b[1:]

front = [b for b in valid if not any(beats(a, b) for a in valid)]
print(front)
assert max(f for _, f, p in front if p <= 15) == 2.5
assert min(p for _, f, p in front if f >= 2.5) == 15
```

Read each frequency column in the figure again. At 1 and 1.5 GHz A uses less power; at 2, 2.5 and 3 GHz B does. The code keeps settings no other listed setting can beat in one respect without losing in the other. These five points are alternatives at design time. A camera built with B cannot switch to A at low frequency.

</details>

### Two questions for the same curves

Set the target to 2.50 GHz. Move the power limit from 7 mW to 15 mW. The filters themselves have not changed, so neither curve should move. On the upper graph, follow the intersections with the budget line to read off the fastest estimated frequencies. On the lower graph, start instead at the target frequency and read the power each filter would need.

Watch the rings on the upper graph. Each marks the fastest listed setting that fits the power budget, even if it falls short of the requested frequency. Move the power limit slowly. Why does an intersection move while the ring stays put?

{% include dtco/experiment.html lab="18" %}

### Can we actually run at an interpolated point?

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

The code deliberately refuses requests beyond the table. It also needs strictly increasing power to look up frequency from power. With noisy data, retain the measured pairs and ask which timing-clean settings are affordable. A faster setting that also uses less power rules out the slower one for this objective. Repeat close results before interpreting a crossing.

### Did the technology improve, or did we redesign the circuit?

Suppose we want to know what lower via resistance alone would buy on B. Start with a layout legal for both options. Change just the via resistance in the extraction model, then recompute timing and power for the same cells and routes. This isolates the effect on **that implementation**. Switching the entire process model could change other parasitics as well. Incompatible cell footprints might even rule out a common layout.

There is a middle option. Freeze the mapped netlist, including gate sizes and buffers, but allow a new placement and route. A shorter net can now offset a worse via. Keep the floorplan, constraints and search budget comparable. If an optimization pass inserts a buffer, it has left this experiment.

Now let the designer take advantage of the change. Removing a buffer frees a placement site. The preceding gate now drives the wire and the downstream inputs directly. Recheck its delay before counting the area saving. Rerun synthesis, placement and routing with the same function, area limit and implementation budget for each technology. This asks how good a design we can build on each platform. If we plot the best result at each target, adjacent dots may now come from different layouts. Voltage can change on a finished chip; placement cannot.

{% include dtco/diagram.html unit="18" panel="2" %}

What can a published improvement tell us? [Imec and Arm evaluated three power networks](https://www.imec-int.com/en/articles/backside-power-delivery-options-dtco-study) on a 64-bit processor block using a high-performance A14 nanosheet design kit. In their block study, vertical connections from the back of the wafer land on buried power rails. The IR drop limit was 35 mV. Change the baseline and even the size of the reported gain changes:

| Baseline for the backside design | Frequency | Core area |
| --- | ---: | ---: |
| Conventional frontside network | +6% | −16% |
| Frontside supply with buried rails | +2% | −8% |

These are block design results, distinct from both the fabrication demonstration and the ring oscillator simulations in the same article. The latter do not measure the clock of the processor.

Why might a smaller core be possible? Recall the blocked output pin. If a supply route occupies the only usable track, freeing it may eliminate a detour. If the cell is already limited by the width of its devices, freeing that track need not save area. To distinguish the two explanations, compare the detours and failed pin accesses at the same core size, then reduce the core size while checking timing, routing and IR drop again. The published percentages alone give neither the camera's route lengths nor its power at a specified throughput.

<details markdown="1">
<summary>Decision exercise: are the curves enough for an order at 24 mW?</summary>

A has samples on both sides of 24 mW. B ends at 21 mW. We know that B can supply at least 3 GHz within budget. A reaches less than 3 GHz on the interpolated curve, so B already offers a faster demonstrated setting than A's estimate. We cannot state B's maximum at 24 mW or an exact percentage improvement there. Ask for another legal B setting, or specify that the 3 GHz point is a hard ceiling.

</details>

### Does equal threshold voltage mean equal leakage?

The process team proposes a shortcut: compare the on currents of two transistors with equal threshold voltages, then build the filter with the stronger one. With the same threshold and supply voltage, both devices have the same gate overdrive when on. When the gate returns to zero, both are also the same distance below threshold. The camera draws power even between frames. Starting from the same threshold current, does the same drop in gate voltage below threshold reduce the current by the same factor in both devices?

Matching $I_{\rm off}$ compares drive at a specified off-state current. Set the gate and drain biases, temperature and width convention first: current per transistor and current per unit layout width answer different questions. Matching threshold voltage by the same constant-current criterion fixes a point on the transfer curve. Even if both teams use the same extraction method, the curves can diverge below that point.

Take two hypothetical NMOS devices at the same drain bias and temperature. Define threshold here by a small reference current of 1 µA for the chosen width. Both reach it at 300 mV. Below this point, approximate each curve by a straight line on a log-current plot. The **subthreshold swing** $S$ is how much the gate voltage must change for a factor of ten in current. Assume the swings stay at 75 and 100 mV per decade all the way to zero gate voltage.

{% include dtco/diagram.html unit="18" panel="3" %}

Going down by 300 mV costs the first device four decades and the second only three. Their off currents are 0.1 and 1 nA. To match the first device's leakage at unchanged swing, the second would need four decades too, or a reference point at 400 mV. That is a **different comparison**. How the on current changes depends on the rest of the transfer curve. Extending a straight subthreshold line into strong inversion would give a fictitious answer. See [Chenming Hu, Chapter 7, on leakage and scaling](https://www.chu.berkeley.edu/wp-content/uploads/2020/01/Chenming-Hu_ch7.pdf).

Return to the camera with the 15 mW budget. Keep the original uninterrupted stream and use B’s 2.50 GHz setting as the target for a revised design. We now have a test for a new transistor or a new wire: can the revised filter still produce a pixel every $1/(2.50\,\mathrm{GHz})=400\,\mathrm{ps}$ within the same power and area limits?

## When a faster gate slows the other branch
{: #unit-19 }

On one pipeline stage of the revised filter, suppose the 400 ps cycle must cover 320 ps for registers, clock allowances and logic we cannot change. That leaves **80 ps** for a small network with two outputs. Both must be ready. One signal takes 100 ps and the other takes 76 ps.

Replace the last gate on the slower branch with one that has twice the drive. The total delay along that path drops to 70 ps. If the signal at the fork arrived with the same timing and waveform as before, the untouched branch would still meet its deadline. Both outputs would be ready in time.

Instead, the other signal now takes 84 ps. The branches run in parallel. We wait for the later output, so the stage needs $320+\max(70,84)=404$ ps. Where did the extra time come from?

### A larger gate can slow a path that never passes through it

Follow the wires back from the two outputs until they meet. The shared driver has to charge **every** gate input on that net, including the one we just enlarged. Both branches wait for the voltage to change there. Only the first benefits from the stronger output stage.

What if we insert a buffer on the second branch? Its output can charge a large load locally, so the shared driver sees the buffer input instead of that load. The buffer itself takes space and time. A [gate resizer](https://openroad.readthedocs.io/en/latest/main/openroad/rsz/README.html) can try both kinds of change.

{% include dtco/diagram.html unit="19" %}

Start the clock at the input of the shared driver. Stop it at the output of the upper gate for $D_1$ and at the output of the lower gate for $D_2$. Each capacitor symbol represents the load at a gate input, not an extra component. The lower gate is the same in both circuits. Its delay can still change: a slower edge at its input can make its output switch later.

Choose the upper gate size $u=1,2,3,4$. Set $b$ to 0 for direct drive or 1 for a buffer on the lower branch. Use the following example model for the two **end-to-end delays**, in ps:

$$
\begin{aligned}
D_1 &= 40+60/u,\\
D_2 &= 68+8u-b(7+3u),\\
D &= \max(D_1,D_2).
\end{aligned}
$$

The first line is a fit to the delay of the **whole upper path**. Its coefficients describe the net result of a slower shared driver and a faster upper gate. They are not the delays of two individual gates. At unit size it gives 100 ps; doubling the size halves only the size-dependent term. For this comparison we neglect the effect of inserting the lower buffer on $D_1$.

Why does each size step add 8 ps to $D_2$ without a buffer and only 5 ps with one? The buffer sits **after the fork**. It cannot stop the shared driver from charging the larger gate.

For example, let each step in size add 5 ps to the time it takes the shared net to switch. With direct drive, the slower edge also adds 3 ps per step to the delay of the fixed gate. With a buffer, suppose the edge at that gate stays sharp enough to remove that extra 3 ps per step. Allow a further net saving of 7 ps independent of size, after counting the buffer’s own delay. That gives the second line. In a real circuit the buffer also changes the shared load, so both paths need to be timed again.

We can take the maximum here because both signals start together and face the same deadline. With different deadlines, a shorter path can have less time to spare.

Look at **setup slack**, the time left before each signal's deadline. Before resizing, the first signal misses its deadline by 20 ps and the second has 4 ps to spare. Afterwards the first has 10 ps to spare but the second misses by 4 ps. We saved 30 ps on one path but recovered only 16 ps of **worst slack**. The second path now limits the clock.

With a common required time $T$, each path has slack $T-D_i$. The smallest slack is $T-\max_i D_i$. A negative result tells us how much time the limiting path still needs.

{% include dtco/diagram.html unit="19" panel="2" %}

Size 4 gives the shortest first path, 55 ps. Without a buffer it also takes the second path all the way back to 100 ps. The best unbuffered choice among the four is size 2. Going from size 2 to size 4 speeds up the gate’s own path by 15 ps but makes the block 16 ps slower. We would miss the cost of that second change if we kept checking only the path that was slowest at the start.

### What does a 1% improvement predict?

Suppose a process change could reduce a resistance slightly. A slope in ps per ohm would tell us how many picoseconds we gain. For comparing a resistance change with a capacitance change, it is more useful to ask what **fraction** of the delay we save for the same fractional change in each input. For a positive continuous parameter $x$ and a positive result $y$, define the **normalized sensitivity** at the chosen operating point by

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

### What does a buffer save if we resize the gate first?

It takes four runs to answer that question. Hold the gate at size 1 and try the buffer, then repeat at size 2. On the second path, the saving grows from 10 ps to 13 ps. This dependence of one change on the other is an **interaction**. Expressed as a change in delay, the extra saving is $-3$ ps.

But the camera cares about both outputs. At size 1, no amount of help on the second path can get us below the first path’s 100 ps. At size 2, adding the buffer brings the second path down from 84 ps to 71 ps. The first takes 70 ps. This time the **whole network** saves 13 ps and meets the deadline. The interaction for the maximum is $-13$ ps. We did not discover a new physical effect in the buffer. We changed which output we had to wait for.

{% include dtco/diagram.html unit="19" panel="3" %}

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

The choice of what to vary matters just as much as the number of runs. Suppose one option lowers contact resistance. Recomputing the terminal current with that resistance already includes the gain. Multiplying the result by a separate “contact improvement” factor would count it twice.

The same problem arises with geometry. A different gate pitch may rule out an old layout. Changing the width or number of conducting sheets changes both drive and charge. To compare at the same threshold voltage, record which parameter was retuned to reach it. Recompute access resistance and metal parasitics for the new geometry.

With two levels on each of seven independent factors, all combinations require $2^7=128$ runs. A [fractional factorial design](https://itl.nist.gov/div898/handbook/pri/section3/pri3345.htm) uses fewer by accepting that some effects will be indistinguishable. Decide which interactions must be separated before spending the budget.

### Buying back the missing time with power and area

First compare the designs at a common, slower clock where all can operate. Give the block a hypothetical power in mW of $P=4+1.5u+2b$ and let the adjustable cells occupy $u+b$ placement sites. These are separate test conditions, not the filter’s power at the target clock.

Reject designs that do not fit. We still want to see how much power it takes to reach the deadline, so keep the slow designs for the moment. If a second design uses no more power and takes no longer, with a strict improvement in either, we can discard the first. The second **dominates** the first. The choices left after all such comparisons form the sampled **Pareto frontier**.

Set the site limit to three. The buffered size 1 costs 7.5 mW and takes 100 ps. The plain size 2 needs the same space, costs 7 mW and takes 84 ps. We can strike the former off the list. But the unbuffered size 1, at 5.5 mW, stays: it is slower but cheaper.

Keep the site limit at three. Move the test-power cap from 8.5 to 9 mW. The red point jumps because we can now afford a different configuration. No gate changed speed. Move the site limit down to two and the same option disappears, even with the extra power.

{% include dtco/experiment.html lab="19" %}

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

The buffered gate at size 2 is worth testing at the camera clock. It has 9 ps to spare in the timing example. Its power at the slower clock cannot tell us whether the whole filter fits in 15 mW at 2.50 GHz. We also need to know how far the result carries over to another process. The fitted delays hide the wire resistance inside their coefficients. How would we tell whether a better wire justifies using a larger gate?

## Choosing a wire and a gate together
{: #unit-20 }

In a different stage of the image filter, the last two inverters drive a control signal. The camera’s cycle lasts 400 ps. Suppose everything else in this stage takes 356 ps, leaving **44 ps**. The process team offers a 40% reduction in the resistance of the wire between those inverters. There is space to increase the size of the receiving inverter. Do we need both changes?

A wider receiver can discharge the final load faster. But its **input** is a bigger load on the wire. A lower wire resistance reduces the cost of charging that input. This time we can calculate both effects from the circuit, without fitting a delay to each branch.

### Which capacitors charge through the wire?

The first inverter is fixed at unit size. The second comes in sizes $s=1,2,3,4$. In this example its resistance scales as $R/s$, its own output capacitance as $sC_p$, and its input capacitance as $2s$ fF. Put half the wire capacitance at each end of its resistance $R_w$. This is a **π model**, named for the shape of the network. A separate capacitor $C_L$ loads the final output.

{% include dtco/diagram.html unit="20" %}

Use kΩ for resistance, fF for capacitance and ps for time. A unit driver’s effective resistance $R$ includes 3 kΩ in the channel and 1 kΩ in series outside the channel. Set $C_p=1$, $R_w=1$ and the total wire capacitance to 2. The series resistance outside the channel is still **inside the cell model**. The wire model starts at the cell pin. A [parasitic extraction flow](https://openroad.readthedocs.io/en/latest/main/openroad/rcx/README.html) needs a consistent boundary so the same geometry contributes only once.

Trace one transition. The input of the first inverter falls. Its PMOS pulls the near end of the wire up. Current through the wire raises the far end, which is the **input** of the second inverter. As that voltage rises, the second inverter's NMOS discharges the final load. The final output falls just as the original input did. We time the interval between the two falling edges at half supply.

The first PMOS never supplies current through the second gate oxide to charge the final load. The gate voltage **controls** another current path. That is why we stop counting capacitors at the input of the second inverter and start another calculation on its output. Take equal effective pull-up and pull-down resistances here so a single table works for both edges.

### From a cell delay table to a path delay

For now, replace each switching transistor network by a resistor driven by a voltage step. On a full swing in either direction the capacitor voltage crosses half supply after $\ln(2)RC$. Our cell table therefore stores the following step delays for several **external** loads $c$:

$$
t_s(c)=\ln(2)\frac{R}{s}(sC_p+c).
$$

The cell already includes its output parasitic. Do not pass it back as part of $c$. For the first driver, the table sees the whole wire capacitance and the receiver input, $2+2s$. Only the far half of the wire capacitance and the receiver input charge through the wire resistance. Estimate the path delay as

$$
\begin{aligned}
D_s\approx{}&t_1(2+2s)\\
&+\ln(2)R_w(1+2s)\\
&+t_s(C_L).
\end{aligned}
$$

Why does the receiver input appear in both of the first two terms? The same charge must pass through both $R$ and $R_w$. The near capacitor charges through $R$ alone. We are adding the effects of the two resistances, not charging the receiver twice.

The first two terms use the [Elmore first moment](https://www.eecis.udel.edu/~vsaxena/courses/ece445/Handouts/Elmore%20Delay.pdf) as the time constant of a single exponential. There are really two voltages to track, one at each end of the wire. We also assume that the second driver **starts** discharging its load at full strength when its input reaches half supply. The third term is the time from there to the output crossing. That removes the effect of input slew. If a decision rests on a tiny difference in delay, we should test whether these approximations change the answer.

Start with a lighter load to check the calculation. At $s=2$ and $C_L=8$, the three terms before multiplying by $\ln(2)$ are 28, 5 and 20 ps. The estimate is 36.74 ps. Only $5/53$ of it comes from the explicit wire resistance term. Reducing that resistance by 40% saves about 3.77% of the whole path delay.

To recover the three entries by hand, count from left to right in the drawing. Before the wire resistor there is $1+1=2$ fF. Beyond it there is $1+4=5$ fF. The unit driver sees both groups, so its contribution is $4(2+5)=28$ ps. The extra resistance on the route sees only the latter, giving $1\times 5=5$ ps. The second driver sees its own 2 fF and the final 8 fF, with half the resistance: $2(2+8)=20$ ps. The unit conversion is built in: $\mathrm{k\Omega}\cdot\mathrm{fF}=\mathrm{ps}$.

### What changes in a cell delay row?
{: id="which-process-changes-require-new-cell-tables" }

Suppose we can instead reduce the external series resistance by 20%, reduce output parasitic capacitance by 10%, or raise mobility by 10%. For the mobility experiment alone, assume channel resistance varies inversely with mobility. High-field current generally does not scale so simply. A fourth proposal lowers driver resistance but increases output capacitance. The fifth changes only the wire.

Follow the contact proposal through the code. Reducing the 1 kΩ outside the channel but inside the cell by a fifth changes the **sum** to $3+0.8=3.8$ kΩ. It does not make the entire driver a fifth better. The delay rows for all sizes change; the separate wire term does not. By contrast, for the wire proposal we can reuse every cell row. The two experiments alter resistors on opposite sides of the extraction boundary.

```python
import numpy as np
from math import log

# unit resistance (kΩ), unit output parasitic (fF), wire resistance (kΩ)
options = dict(base=(4, 1, 1), contact=(3.8, 1, 1), cap=(4, .9, 1),
               mobility=(3/1.1 + 1, 1, 1), coupled=(3.6, 1.3, 1),
               wire=(4, 1, .6))
loads = np.arange(0, 21, 5)
sizes = range(1, 5)

def characterize(R, Cp):
    return {s: log(2)*R/s*(s*Cp + loads) for s in sizes}

def evaluate(option, CL):
    R, Cp, Rw = options[option]
    table = characterize(R, Cp)
    def delay(s, c):
        assert loads[0] <= c <= loads[-1]
        return np.interp(c, loads, table[s])
    return [delay(1, 2+2*s) + log(2)*Rw*(1+2*s) + delay(s, CL)
            for s in sizes]

for name in options:
    print(name, np.round(evaluate(name, 8), 2))
assert np.isclose(evaluate("base", 8)[1], 53*log(2))
for name in ("base", "wire"):
    print(name, np.round(evaluate(name, 14), 3))
```

At size 2 with an 8 fF load, the first three proposals give 35.07, 36.18 and 34.47 ps. Changing both resistance and capacitance gives 34.91 ps; changing the wire gives 35.35 ps. The table stores only a few loads. The code estimates the entry at 8 fF by going three fifths of the way from the entry at 5 fF to the one at 10 fF. Each row is linear, so interpolation introduces no error here. With simulated waveforms, test an extra load between entries.

<details markdown="1">
<summary>Spot a double count in a 39.51 ps result</summary>

Stay with the original process, size 2 and 8 fF. Someone calls the second table with $c=8+2=10$ fF after reading the output node on the schematic. That is indeed its total capacitance. But the table takes just the **external** part and then adds the internal 2 fF itself. The spurious delay is $\ln(2)\times2\times2=2.77$ ps. Subtract it and the baseline is back.

A useful check before looking for a subtle modeling error is to read off the row at zero external load. Here the entry is not zero: it is $\ln(2)RC_p$, the time spent switching the cell's own output.

</details>

### Can we reuse yesterday's timing table?

The useful question for a process engineer is **where the resistance changed**. Keep the function, input waveform, external load, supply, temperature and workload fixed for the first comparison. Use the corresponding process corner for each option.

| Change | What can stay? | What needs a new check? |
| --- | --- | --- |
| Contact inside the cell | Footprint and external route, if compatible | Locate the contact in the card or internal RC. Update it once. Remeasure both edges, output slew and energy for the affected arcs. |
| Wire outside the pin | An unchanged cell library | Extract the new net. Propagate the new arrival and slew, looking up the next arc at its new input. Rerun timing and power. |
| New pin or footprint | Logical function | Check site, rail and pin access, adapt the library and reroute as needed. Recheck area, congestion and power at the same throughput. |

A table can be valid while **the old lookup is wrong**. For example, the same 5 fF output load can now go with a different input slew. Check that the new pair still lies inside the characterized range. If the contact also changes terminal charge, the old current fit alone cannot tell us how far the waveform moves.

<details markdown="1">
<summary>Which 1% matters most at X2 on the new wire?</summary>

Switch from the 8 fF check to the camera load of 14 fF and use $R_w=0.6$. The first driver sees 7 fF, the second sees $(2+14)/2=8$ fF after accounting for its doubled drive, and the wire resistance sees 5 fF. Both drivers share a unit channel resistance of 3 kΩ and an extra 1 kΩ inside the cell. Thus, in ps,

$$
\begin{aligned}
D_2/\ln(2)&=(3+1)(7+8)+0.6(5)\\
&=45+15+3=63.
\end{aligned}
$$

Vary just one unit resistance at a time. The normalized sensitivities to channel, series and wire resistance are $45/63$, $15/63$ and $3/63$. A 1% cut in series resistance saves $\ln(2)\times0.15\approx0.104$ ps. That is about 0.24% of the path, but after adding the other 356 ps to the denominator it is only 0.026%.

If a process variable $x$ changes both resistance and capacitance, use the chain rule. For example, when those are the only changes,

$$
\frac{dD}{dx}=
\frac{\partial D}{\partial R}\frac{dR}{dx}
+\frac{\partial D}{\partial C}\frac{dC}{dx}.
$$

Add a term for a distinct wire change. Do not insert a second term for contact resistance if it is already in the fitted drive. Even a precise change in effective current cannot in general be substituted for the negative of a resistance change: the waveform and the charge to move can change too. If a layout or the limiting path switches, compare the resulting implementations directly.

</details>

### Why X2 and X3 trade places

{% include dtco/diagram.html unit="20" panel="2" %}

Now use the control signal’s actual load in this example, 14 fF. X2 and X3 are twice and three times the unit size. The vertical axis shows the delay of X3 minus that of X2; below zero the larger gate wins. On the original wire the delays are 45.055 and 45.517 ps. Neither meets the 44 ps deadline. On the new wire they are 43.668 and 43.576 ps. Both pass, and the larger one now wins by less than a tenth of a picosecond.

{% include dtco/diagram.html unit="20" panel="3" %}

Moving from X2 to X3 adds 2 fF at the end of the wire. The first stage pays $\ln(2)\,2(R+R_w)$ in extra time. At the other end the bigger gate reduces the load-dependent delay by $\ln(2)\,R C_L/6$, because $1/2-1/3=1/6$. Its own parasitic delay is unchanged: multiplying capacitance by the size factor and dividing resistance by that same factor leaves their product unchanged.

At 14 fF we save 6.47 ps on the output either way. The extra input delay falls from 6.93 to 6.38 ps when the wire improves. The winner changes because two effects of roughly six picoseconds almost cancel.

### Does the faster size actually meet 44 ps?

The faster gate is only slightly ahead, and both gates are close to the deadline. If an approximation shifts both delays by the same amount, the ranking will survive, but the pass or fail decisions might not. If it shifts one delay more than the other, even the ranking can change.

We replaced the two voltages at the ends of the wire with one exponential response. Now keep both voltages and solve for the instant the far end reaches half supply. Leave the second inverter unchanged. The two models are labeled **One pole** and **Two nodes**. On the first graph, read the open and filled dots for the same size. To the right of 0 there is time to spare.

On the 0.6 kΩ wire, start at 14.0 fF. Add just 0.1 fF at the **final output**. Which pair of dots now straddles 0? Add another 0.1 fF. Has the faster gate changed?

{% include dtco/experiment.html lab="20" %}

At 14.1 fF the one-pole estimates are 43.807 ps and 43.668 ps for X2 and X3. The two-node calculation gives **44.061 ps and 43.940 ps**. Only X3 passes the second test. At 14.2 fF neither passes it. X3 wins every race, but winning is not enough. Each step adds $\ln(2)\,(4/s)\,0.1$ ps in both models. It is the starting margin that differs.

Return to 14 fF. On the plot of X3 minus X2, find two adjacent wire settings where the difference changes sign. This plot uses only the one-pole estimate.

<details markdown="1">
<summary>Find the exact crossover within the approximation</summary>

Only two terms depend on size after collecting constants:

$$
\begin{aligned}
\frac{D_s}{\ln(2)}&=\text{constant}\\
&\quad+2(R+R_w)s\\
&\quad+\frac{RC_L}{s}.
\end{aligned}
$$

The continuous minimum occurs at $s=\sqrt{RC_L/[2(R+R_w)]}$. To compare legal sizes directly, subtract the expression for size 2 from that for size 3. The larger gate wins when $2(R+R_w)-RC_L/6<0$. The tie moves from 15 fF to 13.8 fF. Reducing the wire resistance changes the cost of adding input capacitance; reducing $C_p$ alone shifts both delays equally in this model.

</details>

<details markdown="1">
<summary>Does the small win survive solving the two-node network?</summary>

Call the near and far voltages $v_n,v_f$ and start with both at zero. In fF, the two capacitances are $C_n=C_p+1$ and $C_f=1+2s$. Here $v_{\rm in}$ is the rising step at the supply side of the first driver resistance, not the falling logic input. At the near node the current divides between its capacitor and the wire. The wire current all goes to the far capacitor:

$$
\begin{aligned}
C_n\dot v_n&=\frac{v_{\rm in}-v_n}{R}-\frac{v_n-v_f}{R_w},\\
C_f\dot v_f&=\frac{v_n-v_f}{R_w}.
\end{aligned}
$$

We want the time at which the far voltage reaches half its final value. One route is to use a Laplace transform to turn these two differential equations into ordinary algebra. Denote the transform of a voltage $v$ by $V$. Both capacitors start discharged, so a time derivative becomes multiplication by $z$. The second equation gives the near voltage. Adding the two equations cancels the wire current:

$$
\begin{aligned}
V_n&=(1+zR_wC_f)V_f,\\
V_{\rm in}&=(1+zRC_n)V_n+zRC_fV_f.
\end{aligned}
$$

Substitute the first line into the second. The transfer function $V_f/V_{\rm in}$ is $1/(1+az+bz^2)$, with $a=R(C_n+C_f)+R_wC_f$ and $b=RR_wC_nC_f$. The single exponential used only $a$. Keeping $b$ gives two time constants: factor the denominator as $(1+h z)(1+l z)$ so that $h+l=a$ and $hl=b$. The code takes $h$ to be the longer of the two.

For a step of height 1, $V_{\rm in}=1/z$. Transforming back gives the fraction of the voltage rise still to go:

$$
1-v_f(t)=\frac{h e^{-t/h}-l e^{-t/l}}{h-l}.
$$

This fraction falls from 1 to 0. If more than half remains at the midpoint of a trial time interval, the crossing must be later. Otherwise it must be earlier or exactly there. This is the bisection loop below. Only the wire and first driver have changed models. We still add $t_s(C_L)$ for the second inverter.

```python
from math import exp, log, sqrt

def two_pole(s, Rw, CL):
    cn, cf = 2, 1+2*s
    a, b = 4*(cn+cf) + Rw*cf, 4*Rw*cn*cf
    h = (a + sqrt(a*a-4*b))/2
    l = b/h
    lo, hi = 0, 10*h
    for _ in range(60):
        t = (lo+hi)/2
        if (h*exp(-t/h)-l*exp(-t/l))/(h-l) > .5:
            lo = t
        else:
            hi = t
    return (lo+hi)/2 + log(2)*4*(1+CL/s)

for CL, count in [(14, 2), (14.1, 1), (14.2, 0)]:
    one = [log(2)*(4*(3+2*s) + .6*(1+2*s) + 4*(1+CL/s)) for s in [2, 3]]
    two = [two_pole(s, .6, CL) for s in [2, 3]]
    print(CL, [round(d, 3) for d in one + two])
    assert one[1] < one[0] <= 44 and two[1] < two[0]
    assert sum(d <= 44 for d in two) == count
```

At 14 fF X3 still crosses first, but by less than 0.1 ps. That checks the effect of the wire approximation alone. Input slew, transistor nonlinearity and coupling to neighboring wires remain untested.

</details>

<details markdown="1">
<summary>Design review: what does the faster choice cost at 0.8 V?</summary>

For one full toggle cycle on each node, size 3 adds 2 fF at the receiver input and 1 fF at its output. With full swings the extra supply energy is $3\,\mathrm{fF}\,(0.8\,\mathrm V)^2=1.92$ fJ. It also consumes one more unit of cell width under linear sizing. If size 2 already meets timing, a delay-only optimum may spend both budgets unnecessarily.

</details>

### Would the same process change help a four-sheet device?

Keep the X2 receiver, the 14 fF load and the single-exponential estimate. Suppose a different gate stack increases channel conductance by 5% but increases input charge by 10% at the same voltage. The second inverter discharges faster, but the first has more charge to supply. Which change matters more?

{% include dtco/diagram.html unit="20" panel="4" %}

With three sheets the new card saves 0.250 ps. With four it **costs** 0.171 ps. Adding a sheet increases the gate area in this example. The penalty for extra charge grows, while the channel accounts for less of the total resistance. Neither the 5% nor the 10% alone tells us which card to choose.

<details markdown="1">
<summary>Seven quantities, four choices: screen 16 process options</summary>

Here is a small **design of experiments** (DOE), a list of runs chosen to separate effects. Each row below offers two alternatives. Take one from each row. Values are hypothetical; the fitted factors are inputs, not predictions from oxide thickness.

| Choice | What follows from the choice |
| --- | --- |
| CPP 48 or 46 nm | With 32 nm reserved, contact width is 16 or 14 nm. Let unit series resistance in kΩ be 16 divided by that width in nm. |
| Metal pitch 24 or 22 nm | In a 6-track row keep 96 nm for clearances and separation. Split the rest equally: sheet width is 24 or 18 nm. Scale wire resistance inversely with pitch at fixed length and thickness, keeping wire capacitance at 2 fF. |
| 3 or 4 sheets | Use perimeter relative to 174 nm, $g=2N(w+5)/174$, with dimensions in nm. Multiply both channel conductance and input capacitance by $g$. |
| Card 0 or 1 | Equivalent oxide thickness (EOT) is 1 or 0.9 nm. Threshold magnitude is 0.30 or 0.28 V. These pairs come with the conductance and charge factors above. |

Changing CPP and then varying its derived resistance again would not isolate either effect. For an independent contact experiment keep the geometry fixed and vary resistivity. Likewise these two cards tell us nothing about the effect of EOT **alone**.

Hold output parasitics fixed. Rank results by delay in ps, energy in fJ drawn for one full cycle of the two output nodes at 0.8 V, and a 4-column cell footprint in nm². The fixed capacitance is $1+2+2+14=19$ fF, plus the X2 input. This energy excludes leakage and internal switching; the footprint is not routed block area.

```python
from itertools import product
from math import log

# CPP, metal pitch (nm), sheet count, stack ID. 0 and 1 are paired cards.
def screen(cpp, pitch, n, card):
    w = 24 if pitch == 24 else 18
    if cpp == 46 and w == 24:
        return "pin blocked"  # assumed layout check
    if (cpp, pitch, n, card) == (46, 22, 4, 1):
        return "missing Q"    # repeat this run
    eot, vt, drive, charge = [(1, .30, 1, 1), (.9, .28, 1.05, 1.10)][card]
    g = 2*n*(w+5)/174
    r_ext = 16/(cpp-32)
    r = 3/(g*drive) + r_ext
    rw, cin = .6*24/pitch, 4*g*charge
    delay = log(2)*(r*(3+cin+8) + rw*(1+cin))
    if delay > 44:
        return "late"
    return delay, (19+cin)*.8**2, 4*cpp*6*pitch

def dominates(x, y):
    return x != y and all(a <= b for a, b in zip(x, y))

runs = {}
for key in product([48, 46], [24, 22], [3, 4], [0, 1]):
    result = screen(*key)
    print(key, result)
    if not isinstance(result, str):
        runs[key] = result
front = [k for k, y in runs.items()
         if not any(dominates(x, y) for x in runs.values())]
assert len(runs) == 6 and len(front) == 4
print("Front:", front)
```

The hypothetical layout check rejects four cases. One needs a new charge calculation. Five more miss timing. Of the six eligible results, four remain on the frontier. For example, at 48 nm CPP and 24 nm pitch with four sheets, card 1 needs both more time and more energy than card 0 at equal area. Before ordering a full implementation, repeat close calls with the actual waveforms. A missing charge is a reason to retry, not evidence of poor performance.

</details>

### What would we put in the camera?

Return to the original card and 14 fF. Hold X2 fixed and change the wire. The estimate falls from 45.055 ps to 43.668 ps. Replacing X2 with X3 on the new wire saves only another 0.092 ps. Solving the two-node circuit instead gives 43.923 and 43.847 ps. The ranking holds, but the correction to **either** estimate is larger than the difference between the two sizes.

Put the remaining 356 ps back into the calculation. With the two-node model, X2 gives a stage time of 399.923 ps. That leaves only 0.077 ps. If another stage still needs 400 ps, the larger cell cannot raise the clock at all. It can only provide a little extra margin here. Could we claim the $8.7\%$ frequency gain of the five-stage ring here? No. In the ring an edge propagates once around the loop to invert the signal and a second time to restore it. With the other stage fixed at 400 ps, the camera is still limited to 2.50 GHz.

**Design exercise.** In a separate power estimate, suppose that at 2.50 GHz the complete filter with X2 on the new wire draws 14.99 mW. For a control pattern that goes from low to high and back to low every four clocks, what happens if we enlarge ten identical receivers? Assume each has space for X3 and the only energy change is in the added capacitance at 0.8 V.

<details markdown="1">
<summary>Convert a change in energy per transition into a change in block power</summary>

The input and output together add 3 fF per receiver. Each full cycle takes another 1.92 fJ from the supply. Count full cycles, not both edges as separate charges:

$$
\begin{aligned}
\Delta P_{\text{one}}&=1.92\,\mathrm{fJ}\times\frac{2.50\,\mathrm{GHz}}{4}\\
&=1.20\,\mu\mathrm W.
\end{aligned}
$$

Ten copies add 12 µW. We had only 10 µW left, so the new total is 15.002 mW. Even with plenty of area, that proposal fails the stated power test. At most eight upgrades fit this simplified calculation. Spend them only where the extra margin is useful. For a decision this close, remeasure the full block, including internal power and leakage.

</details>

At 14.1 fF the two-node estimate gives us a reason to test X3 at that location, not to upgrade all ten. Check the power baseline again if the load has changed.

At 14 fF, take X2 on the improved wire into the next check. Characterize both sizes at the actual input slew and load, extract both routes and rerun [static timing on the complete netlist](https://github.com/The-OpenROAD-Project/OpenSTA/blob/master/doc/Examples.md). Compare the power of the whole filter on the same image stream. If the smaller size still meets timing it leaves more power and space for the rest of the design.

Even an exact answer for a nominal circuit would leave a question for manufacturing. If the design has very little time to spare, how often will a chip made from that layout finish on time?

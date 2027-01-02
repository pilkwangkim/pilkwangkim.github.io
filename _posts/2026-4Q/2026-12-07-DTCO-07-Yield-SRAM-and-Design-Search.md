---
title: "DTCO 07 - From a working design to working chips: yield, SRAM and the next experiment"
description: "A camera needs a reliable line buffer as well as fast logic. Test the memory operation and decide which designs deserve the remaining simulation time."
date: 2026-12-10 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, static-timing-analysis, variation, yield, cmos, sram, bayesian-optimization, optimization, ppa]
topic: dtco
math: true
lang: en
translation_key: dtco-07
series: dtco-from-scratch
series_order: 7
dtco_id: "07"
dtco_units: ["21-Variation-and-Yield","22-SRAM","23-Sequential-Optimization"]
image:
  path: /assets/img/posts/dtco/21-cover.png
  alt: "The distribution of the delay of two gates with independent or shared variation."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/21-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1010
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

A camera can finish a pixel every 400 ps on a nominal timing report. How many of the chips made from that layout will actually meet the deadline? Suppose the filter also needs a small memory to hold recent rows of pixels. A die with fast arithmetic but one unreadable row is no use to the camera either.

Start with just one path. A **die** is an individual chip cut from a wafer. Reserve 290 ps of the cycle for everything outside a chain of eight gates, leaving 110 ps for the chain. Assume the rest of the timing is fixed. Call a die a pass for this test if the signal gets through the chain in time.

Two factories make the same design. Over all the gates in each factory the delay has a mean of 12.5 ps and a standard deviation of 2 ps. That 2 ps describes the spread of gate delays, not a guarantee that every delay is within 2 ps of the mean. The eight delays add to 100 ps on average in either factory. If the faster and slower gates mixed in the same way on each die, we would expect similar fractions of chains to beat the deadline. Yet one factory could pass about 96% of dies on this test and the other only 80%. The clue is something we might throw away when combining the measurements: **which gates shared a die**.

{% include dtco/notebook.html %}

## From one passing path to timing yield
{: #unit-21 }

Imagine sorting a spreadsheet of gate delays from smallest to largest. Both factories have similar columns of numbers. Now restore the original rows, one row per die, and add the eight entries in each row. A slow gate can share a row with a fast one if the differences are mostly local. If an entire die tends to run slow or fast, slow gates arrive in groups. The sum on that row can miss the deadline by a wide margin.

{% include dtco/diagram.html unit="21" %}

### Two gates and a pair of coins

Replace the eight gates for a moment with two. Let each gate take either 2 ps less or 2 ps more than its mean, with equal probability. A minus sign denotes an **offset**, not a negative delay. Toss one fair coin per gate. Heads adds 2 ps, tails subtracts 2 ps. The four equally likely pairs give total offsets of $+4,0,0,-4$ ps.

{% include dtco/diagram.html unit="21" panel="2" %}

Now toss one coin for the die and give both gates that result. The distribution of each individual gate is unchanged. But the path offset is never zero. If the deadline were exactly the mean path delay and arrivals at the deadline counted as a pass, three of the four independent outcomes would pass. With a shared coin only one of two would.

We need a measure of spread that does not cancel early and late arrivals. Square the offset before averaging. This is the **variance**:

$$
\begin{aligned}
\text{separate: } &\frac{16+0+0+16}{4}=8\ \mathrm{ps}^2,\\
\text{shared: } &\frac{16+16}{2}=16\ \mathrm{ps}^2.
\end{aligned}
$$

Take a square root to return to units of time. This **standard deviation** is 2.83 ps in the first experiment and 4 ps in the second. The coins gave us two extremes: independent offsets and identical offsets. How can we describe a die on which the gates share only part of their variation?

### How much variation do two gates share?

Now return to the eight gates. A change in the dimensions of a single gate might be local. A process shift across the die might affect all eight. To represent both, replace each coin by a draw from a bell-shaped distribution. A **standard normal** draw has mean 0 and variance 1. Draw $G$ once per die. For each gate draw another number $L_i$, independent of the others and of the shared draw. Define gate delay in ps by

$$
\begin{aligned}
d_i&=12.5+2\sqrt{\rho}\,G\\
&\quad+2\sqrt{1-\rho}\,L_i .
\end{aligned}
$$

For $0\le\rho\le1$, changing $\rho$ reallocates the variance without changing the distribution of any one gate. At $\rho=0$ the variations are independent. At $\rho=1$ every gate on a die gets exactly the same offset. Between those limits, $\rho$ is the correlation coefficient of two distinct gate delays.

For example, with $\rho=0.5$ we want half the **variance** to come from each source. Scaling a random variable by a factor scales its squared deviations by the square of that factor. So we multiply each source by $\sqrt{0.5}$ rather than by half. With independent sources the resulting gate variance is $4(0.5+0.5)=4$ in squared ps.

Why is the shared fraction also the correlation? Take two different gates on the same die. Multiply their offsets from the mean and average the product over dies. Each term involving a local draw averages to zero by independence. The shared term is $4\rho G^2$. Since $G^2$ averages to 1, the average product, or **covariance**, is $4\rho$ in squared ps. Divide by the product of the two standard deviations, $2\times2=4$ in the same units. The result is the dimensionless correlation $\rho$.

A normal distribution is a bell curve extending in both directions. Its extreme tail even allows negative delays, so use this model for small deviations around an operating point, not for extrapolating rare physical failures. It ignores the way one stage's changed slew affects the next. Real correlation may depend on distance and direction, as in [Chang and Sapatnekar's statistical timing analysis](https://experts.umn.edu/en/publications/statistical-timing-analysis-under-spatial-correlations/).

### How many paths finish in 110 ps?

The common offset adds eight times with the same sign, so its contribution to the variance grows with the **square** of the gate count. For the independent offsets, the variances simply add. The path $T=\sum_i d_i$ is normal with mean 100 ps and standard deviation

$$
\sigma_T=2\sqrt{8^2\rho+8(1-\rho)}\ \mathrm{ps}.
$$

Give the first factory independent offsets. Its path standard deviation is 5.66 ps. Give the second a correlation of 0.5. Its path standard deviation is 12 ps. A 10 ps margin that seemed generous now covers less than one standard deviation.

For the second factory, a die with $G=1$ already has an extra $\sqrt{2}$ ps per gate before we add the local deviations. Across the path that is about 11.31 ps. Even if its local deviations cancel perfectly, that die misses the deadline. This is why keeping the die label in a measurement file can matter more than collecting another batch of unlabeled gates.

{% include dtco/diagram.html unit="21" panel="3" %}

The **timing yield** of this test is the fraction of manufactured dies we expect to pass. The height of the bell curve is a probability density. It is the **area** over an interval that tells us the fraction of dies in that interval. The vertical line in the graph marks the deadline $t$. The area to its left counts passes; the part to its right counts misses. To use the same bell curve for both factories, subtract the mean from the deadline and measure the remaining time in units of that factory’s standard deviation. Write $\Phi(z)$ for the area under the standard normal curve up to $z$:

$$
Y(t)=\Pr(T\le t)=\Phi\left(\frac{t-100}{\sigma_T}\right).
$$

For the first factory the deadline is about $10/5.66=1.77$ standard deviations above the mean. In the second it is only $10/12\approx0.83$. At 110 ps the pass fractions are 96.15% and 79.77%. At exactly the mean, half pass in either factory. Unlike the coin example, a continuous distribution puts no probability on an exact tie.

Try 90 ps before changing the correlation. Now only unusually fast parts can pass. A wider distribution puts **more** parts in that fast tail as well as in the slow one. This is a useful diagnostic: the direction of the yield change depends on where the deadline sits. If nearly all parts must pass, a design whose mean already misses the target needs more than a change in spread.

{% include dtco/experiment.html lab="21" %}

<details markdown="1">
<summary>Why the standard deviation has a square root</summary>

Variance is the mean of the squared deviation. Expand the square of a sum. For different independent local terms the cross-products average to 0; for the repeated common term, they do not. With $N$ stages and individual standard deviation $\sigma$, this gives

$$
\operatorname{Var}(T)=N\sigma^2+N(N-1)\rho\sigma^2.
$$

The standard deviation of the **average** gate delay therefore tends to $\sigma\sqrt{\rho}$ for large $N$. Adding stages cannot average away a variation they all share.

</details>

### Simulate complete dies, not a bag of gates

In a **Monte Carlo** simulation, make many virtual dies, test each one and count passes. The array shapes in the code describe the fabrication assumption. A row holds one die. The single shared number in that row is reused in all eight columns, while the local numbers differ. Generating eight different “global” offsets would silently turn the second factory back into the first.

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

### Why yield for one path is not yield for a chip

Consider a batch of 10,000 dies. Suppose two paths each pass on 99% of them. Each path fails on 100 dies, but are they the same 100? With independent failures the probability of passing both is 98.01%. If exactly the same dies fail both tests, 99% pass. If the two sets of failures never overlap, only 98% pass.

A block needs the **joint** event that every required check passes, including short-path hold checks. Preserve shared gates and process shifts when simulating a die. Defects, memory failures and repair can change the usable fraction again.

The cost consequence is immediate. If a wafer costs $W$ and yields $N$ candidate dies of which fraction $Y$ are good, wafer cost per good die is approximately $W/(NY)$ before test and packaging. A smaller die may provide more candidates while a harder process reduces the fraction that pass. In that calculation $Y$ must describe the whole die, not our eight gates.

Time introduces another question. A part can pass today and miss timing after extended use. Bias temperature instability can shift threshold voltage under electrical stress; the shift depends on operating history. [IBM's long-term measurements](https://research.ibm.com/publications/long-term-nbti-degradation-under-real-use-conditions-in-ibm-microprocessors) address this dependence in processors. A fixed offset in a worksheet tests margin; it does not predict lifetime.

<details markdown="1">
<summary>Exercise: what deadline lets 99% of paths pass this test?</summary>

Now ask the inverse question: what deadline would let 99% pass? Solve $\Phi(z)=0.99$ for $z$. That is where the factor 2.326 comes from. At $\rho=0.5$, the 99th percentile is $100+2.326\times12\approx127.9$ ps. Add a hypothetical 0.5 ps of aging delay to each stage with no change in variance. The required deadline rises by 4 ps to 131.9 ps. If the shift varies by die or depends on which gates spend time under stress, the distribution itself needs updating.

</details>

Return to the camera. To hit a 99% target on this one path in the second factory without changing its spread, the mean must fall to roughly $110-2.326\times12=82.1$ ps. This is a very different engineering task from making the **average** path pass. And even a perfect logic path cannot recover the wrong pixel from a faulty memory. What exactly should count as a failed bit?

## Reading and writing a pixel in SRAM
{: #unit-22 }

Imagine a filter that compares each pixel with the one directly above it. By the time the sensor sends the current pixel, the previous row has gone by. The camera must store that row, look up the old pixel at the same column, then keep the new value for the next row. Even if the arithmetic is fast, the filter cannot deliver a valid pixel every cycle unless the memory keeps up.

One bit of the old pixel is a 0. Inside the memory cell a node sits near ground. To read it, the circuit connects that node to a long wire it has just charged **high**. How does it avoid changing the very bit we want to read?

Start a second wire at the same high voltage. Rather than discharging the first wire all the way to ground, the cell need only create a detectable difference between the two. We now have two ways to fail. The stored bit can change, or it can survive and still be read incorrectly.

### Which wires carry the address, and which carry the data?

**Static random-access memory (SRAM)** is one way to build a row buffer. *Random access* means we can address a location directly without reading through the preceding ones. *Static* means that a powered cell can retain its state under suitable conditions without periodic refresh. It still draws some current in standby and loses the data if we remove power long enough.

Shrink the row buffer to four pixels of two bits each. Each location holds a **word**: the bits we access together, here one pixel. The address `10` is the binary number two. A circuit called the **row decoder** raises the third horizontal wire, counting from zero. Both cells in that row respond. Their values travel on separate **pairs** of vertical wires, one pair per bit position.

{% include dtco/diagram.html unit="22" panel="4" %}

The horizontal line is the **wordline** (WL). Each vertical pair consists of a **bitline** (BL) and its partner (BLB). Each column has its own pair but all the rows in that column share it. A **sense amplifier** decides which wire is higher. During a write, a different circuit, the **write driver**, forces the wires to the desired levels. We give each column its own readout here. Larger memories can select among columns and share readout circuitry. [MIT Computation Structures: SRAM arrays][array]

The address `10` chooses *where* to look. The word `01` is *what* we find. One row in this drawing is one word of memory, not a whole row of the photograph. Move one pixel to the right in the image and the decoder must select the next word.

### How can two inverters remember a bit?

Zoom in on the left bit. A CMOS inverter uses two transistors. A high input turns on the NMOS path to ground, the **pull-down**; a low input turns on the PMOS path to the supply, the **pull-up**. Connect each inverter’s output to the other’s input. A low voltage at $Q$ produces a high voltage at $\bar Q$, which reinforces the low at $Q$. Interchange high and low and we have the other stable state.

Those two voltages encode **one bit**, not two independent bits. Add one NMOS switch on each side to connect them to the column. Count the four devices inside the loop and the two **access transistors** outside: this is a six-transistor **6T SRAM** cell.

{% include dtco/diagram.html unit="22" %}

First identify which transistors are conducting in the diagram. With $Q$ low, the PMOS in the upper inverter is on and holds $\bar Q$ high. That high voltage turns on the NMOS in the lower inverter, keeping $Q$ low. So when a wire tries to raise $Q$, it has to supply current **against an already conducting device**.

**Hold.** The diagram shows a read, with WL high. To store the bit between accesses, drive WL low. Both access transistors turn off, isolating the cell from the bitlines except for leakage. The two inverters still have power. Their feedback maintains the voltages; we are not relying on an isolated capacitor to hold a fixed charge.

Suppose a brief disturbance takes a little charge off the high node. If the other node remains low, the pull-up replaces that charge from the supply. Near this stored state, little of the voltage change reaches the other node. A larger or longer disturbance can push both inverters into the steep part of their transfer curves. There, **positive feedback** amplifies even a small voltage difference between the nodes. If the two voltages trade places, the cell can settle on the opposite bit. What matters is where the two voltages settle after the disturbance ends.

### Reading a 0 without overwriting it

Start by charging both bitlines high. This **precharge** gives them the same starting voltage. Release the precharge devices before raising WL. With $Q$ low, BL now has a path through the access transistor and pull-down to ground. BL falls slightly; BLB stays close to the supply. For the opposite stored bit the roles reverse.

{% include dtco/diagram.html unit="22" panel="5" %}

The sense amplifier in the array takes BL at its positive input and BLB at its negative input. To measure the signal for a stored **0**, we plot the difference in the opposite order: $\Delta V=V_{\rm BLB}-V_{\rm BL}$. A positive gap does not mean we read a **1**. When BL is sufficiently below BLB, the amplifier reports **0**.

Look at the interval between WL rising and the sense amplifier sampling the wires. BL is falling but still high enough to push current into $Q$. The temporary rise in $Q$ is a **read disturb**. If the feedback settles on the opposite bit, the read has destroyed the original data.

Meanwhile the sense amplifier must decide which wire is higher. If its two sides are not identical, it can favor one output even at equal inputs. We express this bias as an equivalent voltage difference at the input, called **input offset**. Sample too early and that bias may outweigh the signal. The output can be wrong even if the cell is undamaged.

A useful test is to write a known bit, read it at the requested speed, then read it again under independently verified, less demanding conditions. A bad first answer followed by the expected value points us toward the readout timing. A changed stored state calls for a stability check. In simulation we can also inspect both internal voltages after WL falls. [Guo et al., Fig. 1 and Section II][measure]

### Writing the next pixel requires the opposite behavior

Now we want to replace the old bit. Suppose the new pixel needs $Q$ high. Drive BL high and BLB low, then raise WL. This time the right access transistor **must** pull $\bar Q$ down against the PMOS holding it high. As $\bar Q$ falls, the opposite inverter drives $Q$ up. Feedback now helps complete the write. Lower WL and check that the new state remains.

Now read back the **1** we just wrote. The low node is on the right, so it is BLB that discharges. The right access transistor helped pull $\bar Q$ down during the write. During this read, it lets current flow the other way, from the precharged BLB into $\bar Q$. A stronger access device can make the write easier but the read more disruptive.

A useful **write margin** test starts with a high storage node. Hold WL and the complementary bitline at the supply, then slowly lower the bitline connected to that high node. Record the bitline voltage where the old state gives way. In this convention a **higher** trip voltage means an easier write: the driver did not have to pull as far down. Reporting the required voltage *drop* instead reverses that ranking. Specify the terminal being swept and the convention. [Grossar et al.: write ability][grossar]

A real write has a time limit. Apply a pulse, release WL, let the cell settle, then check the state. Shorten the pulse until the write no longer succeeds. The **minimum successful WL pulse width** for this pattern and bias is a dynamic metric; smaller is better. Test both directions because the transistors need not match. [Dong et al.: dynamic stability][dynamic]

How quickly can the write driver pull $\bar Q$ down? Keep the original pull-up on and model it and the right access transistor as constant conductances. The curves below track the voltage at that one node. They do not give the minimum pulse width of the full cell.

{% include dtco/diagram.html unit="22" panel="6" %}

<details markdown="1">
<summary>How can an access device be on but still fail to write?</summary>

Hold the old pull-up on for a first estimate. Let $u$ be the voltage on the initially high node. Its capacitance $C$ charges from the supply through conductance $g_u$ and discharges through $g_a$ to a bitline fixed at ground. The initial condition is $u(0)=V_{DD}$. Conservation of charge gives

$$
C\dot u=g_u(V_{DD}-u)-g_a u .
$$

The two currents balance at $u_\infty=V_{DD}g_u/(g_u+g_a)$. Subtract this equilibrium to get an exponential with time constant $\tau=C/(g_u+g_a)$:

$$
u(t)=u_\infty+(V_{DD}-u_\infty)e^{-t/\tau}.
$$

Set $C=2\,\mathrm{fF}$, $V_{DD}=0.8\,\mathrm V$ and $g_u=0.10\,\mathrm{mS}$. With $g_a=0.05\,\mathrm{mS}$ the voltage never falls below about $0.533\,\mathrm V$. With $g_a=0.15\,\mathrm{mS}$ it approaches $0.32\,\mathrm V$ with $\tau=8\,\mathrm{ps}$. It crosses a chosen $0.4\,\mathrm V$ reference after $8\ln 6\simeq14.33\,\mathrm{ps}$.

The crossing tells us when this node reaches the reference **with the pull-up held on**. In the cell the second node moves too, and the pull-up weakens as feedback takes over. A successful write leaves the new bit in place after the wordline goes low.

</details>

### How high does the stored zero rise?

Return to the original **0**. Now the low node is $Q$ on the left. The read current flows from BL through the left access transistor and the lower inverter’s pull-down to ground.

To estimate how far the voltage can rise, hold WL high and clamp both bitlines at the supply $V_{DD}$ instead of letting BL discharge. Approximate the access and pull-down devices by constant conductances $g_a$ and $g_d$. At equilibrium the two currents are equal:

$$
\begin{aligned}
g_a(V_{DD}-V_Q)&=g_d V_Q,\\
r=\frac{V_Q}{V_{DD}}&=\frac{1}{1+g_d/g_a}.
\end{aligned}
$$

At a conductance ratio of 9 and a supply of 0.8 V the low node rises to 80 mV. This is a ratio of conductances, not of transistor widths. In a real cell, raising $Q$ can lower $\bar Q$, the gate voltage of the pull-down that holds $Q$ low. At the same $V_Q$, a lower gate voltage weakens that pull-down. The actual current depends on both voltages. How much of a disturbance can the **pair** withstand?

### Two voltage curves and the square between them

Let $x$ be the voltage at $Q$ and $y$ the voltage at $\bar Q$, each divided by the supply. To convert a distance along either axis back to volts, multiply it by the supply. Suppose the two loaded inverters have the same voltage transfer curve $F$. One imposes $y=F(x)$, the other $x=F(y)$. Plot the second by swapping the coordinates of the first. Their intersections are states consistent with both inverters. The two outer intersections represent the stored bits; the middle one is unstable in this model.

{% include dtco/diagram.html unit="22" panel="2" %}

The two spaces between the curves give the **butterfly plot** its name. Fit the largest axis-aligned square into each lobe. The smaller side length, in volts, gives the conventional **static noise margin** (SNM) for equal, opposing DC noise sources in the loop. The square compares the tolerable offsets on both sides at once. See [Grossar et al. on SRAM read stability and write ability](https://lirias.kuleuven.be/retrieve/b678ddf6-09eb-46e7-a73d-8c876310fadb) for the circuit definitions and alternatives.

Our teaching curve stays at 1 up to input 0.35, drops linearly to $r$ at input 0.65 and then stays at that level. Only the lowest output changes between the two tests. In hold, WL is low and we use 0. For the static read test, WL and both bitlines are held high and we use the divider estimate for $r$. Each point on the butterfly curves gives the settled output for a fixed inverter input.

Read one point at a time at a supply of 0.8 V. At $r=0.1$, try $x=0.1$. The first inverter gives $y=1$. Feeding that back gives $F(1)=0.1$, just where we started. That intersection in the upper left represents a low of 80 mV and a high of 800 mV. Swap the two voltages to store the opposite value in the same cell.

What about the middle crossing? In the transition region a small increase of the input produces a decrease three times as large at the output. The other inverter inverts and amplifies that change again. Near the middle, a small imbalance tends to grow. Near an outer crossing both inverters have zero local gain from their own input to their own output in this model, so the same small perturbation does not propagate around the loop.

Compare the two plots in the experiment. On the first, with both bitlines held high for the read test, look at the **side length** of the shaded square, not its area. On the second, the precharge circuit releases the bitlines and BL begins to discharge. Suppose that within 20 ps of the start of discharge the voltage difference must reach 50 mV for the amplifier. This is a separate test: a cell can retain its bit perfectly and still be too slow to read.

Set the supply to 0.8 V. Increase $g_d/g_a$ from 9 to 15. The pull-down conductance stays fixed, so the access conductance $g_a$ **decreases**. The low node rises less, making the square larger. But less current leaves BL. Watch the point where the voltage difference reaches 50 mV move from before the 20 ps deadline to after it.

{% include dtco/experiment.html lab="22" %}

<details markdown="1">
<summary>Calculate the square without fitting it by eye</summary>

Write $a=0.35$, $b=0.65$ and $k=(1-r)/(b-a)$ for the magnitude of the transition slope. In the upper-left lobe, put the bottom-left corner at $(r,b)$. The upper-right corner touches the sloping edge when

$$
\begin{aligned}
b+s&=1-k(r+s-a),\\
s&=\frac{1-b+k(a-r)}{1+k}.
\end{aligned}
$$

Why not slide the square to the right? Moving its left edge right by $\delta$ lets the bottom drop by only $\delta/k$ along the reflected slope. At the right edge the ceiling drops by $k\delta$. Since $k>1$, the same square no longer fits. Moving left would cross the vertical boundary at $r$. For the displayed range $0\le r\le0.25$ this construction reaches the sloping edge. Reflecting the square across the diagonal gives the other lobe's square.

At $r=0.1$ we get $k=3$ and $s=0.275$. At 0.8 V, read SNM is 220 mV versus 280 mV in hold. The 60 mV loss is not the 80 mV node rise: the margin involves both curves.

</details>

### Why the same static margin can give different read times

The divider tells us how high the low storage node rises under a given bitline voltage. Two cells with the same divider ratio can therefore look equally safe to read. But the sense amplifier watches the bitlines, not the storage node. To make the difference visible in time, a cell must remove enough charge from one bitline before the amplifier samples it.

Release BL after charging it to 0.8 V. Keep BLB at its initial voltage in the model. Ignore the small storage-node capacitance so that $Q$ follows the divider as BL falls. Take the two conductances as constants. From BL to ground they act in series, with effective conductance

$$
g_{\rm eq}=\frac{g_a g_d}{g_a+g_d}.
$$

The ratio alone does not tell us how much current flows. At the same initial BL voltage, increasing $g_d$ at fixed $g_a$ **increases** the current. Decreasing $g_a$ at fixed $g_d$ **decreases** it. Both changes raise the ratio.

Take $g_a=0.10$ mS and $g_d=0.90$ mS. The initial current is $0.09\ \mathrm{mS}\times0.8\ \mathrm V=72\ \mathrm{\mu A}$. Halve **both** conductances. The ratio stays at 9, the initial divider voltage and the static margin stay the same, but now only 36 µA flows initially.

{% include dtco/diagram.html unit="22" panel="3" %}

With 20 fF on each bitline and a required difference of 50 mV, the faster pair needs about 14.3 ps and the weaker one needs 28.7 ps. Only the first meets a 20 ps deadline. The static test could not tell these designs apart because it depended on a ratio. The discharge time also depends on the absolute conductances. The interactive plot instead holds the pull-down at 0.90 mS and changes the access conductance alone.

<details markdown="1">
<summary>From current to the sensing time</summary>

Charge conservation gives $C_{\rm BL}\dot V_{\rm BL}=-g_{\rm eq} V_{\rm BL}$. Solve the exponential discharge for a drop of $\Delta V$

$$
t=-\frac{C_{\rm BL}}{g_{\rm eq}}\ln\left(1-\frac{\Delta V}{V_{DD}}\right).
$$

This measures bitline development time only. Wordline delay and the sense amplifier's own decision time come on top. Real access current varies with bias; an actual timing check uses transient waveforms.

</details>

### When a row is off, does it still cost power?

Leave the memory idle. An NMOS with gate voltage below threshold can still carry **subthreshold current**. Depending on the technology and bias, tunneling through the gate dielectric and currents at reverse-biased junctions can also matter. In a powered cell, the conducting devices replenish charge lost through these paths. A steady voltage means that currents balance, not that each current vanishes. [Leakage paths in a 6T cell][leak]

Track two quantities separately. Standby power is the **sum** of the power drawn from all supplies while idle. During a read the amplifier needs a **difference** between the bitline voltages. Leakage can cost standby power even if it changes both wires by exactly the same amount.

<details markdown="1">
<summary>How much energy does an idle array use while waiting for the next request?</summary>

At one supply voltage, suppose each of $N$ bit cells draws an average $I_{\rm cell}$ from that rail in standby and all other circuits together draw $I_{\rm periphery}$. The latter includes circuits such as the decoder and bitline drivers. Use separate terms for any additional rails.

$$
\begin{aligned}
I_{\rm standby}&=N I_{\rm cell}+I_{\rm periphery},\\
P_{\rm standby}&=V_{DD}I_{\rm standby}.
\end{aligned}
$$

For an illustrative $2^{20}$ bits at $0.8\,\mathrm V$, assume $10\,\mathrm{pA}$ per bit and $2\,\mu\mathrm A$ elsewhere. The total is about $12.49\,\mu\mathrm A$, or $9.99\,\mu\mathrm W$. Over $1\,\mathrm{ms}$ that costs about $9.99\,\mathrm{nJ}$ without a single access. The currents depend on the stored pattern, threshold variation, bias and temperature.

Do not multiply the selected cell's read current by the number of stored bits. That current flows on an enabled path, not in every idle cell. Nor should we add a bitline current again if the same path was already counted at the supply.

</details>

### Can a read miss the sensing requirement without a bit flip?

Put a 0 in the selected cell. Store a 1 in every other row of the same column. In those rows the low storage node is on the BLB side. Their access transistors are nominally off, yet enough small leakage currents together can discharge **the very wire we expected to stay high**. [Bitline leakage and the data pattern][column]

{% include dtco/diagram.html unit="22" panel="7" %}

For this short interval replace the earlier exponential model by constant currents, and let **both** wires move. Use the same capacitance $C_{\rm BL}$ on each. A positive discharge current lowers the voltage, so $C_{\rm BL}\,dV/dt=-I$ on either wire. BL loses charge to the selected cell and to leakage. BLB loses charge only to leakage in this model. For the signal $D=V_{\rm BLB}-V_{\rm BL}$ we subtract the BL equation from the BLB equation. That reverses the signs of both currents on BL:

$$
C_{\rm BL}\frac{dD}{dt}
=I_{\rm read}+I_{\ell,\rm BL}-I_{\ell,\rm BLB}.
$$

The last two terms are the aggregate leakage currents from the unselected rows. Equal leakage cancels in this difference, not in the individual voltages. The amplifier may still be sensitive to their average voltage, its **common-mode level**.

{% include dtco/experiment.html lab="22b" %}

With $60\,\mu\mathrm A$ of selected current, $20\,\mathrm{fF}$ per wire and $20\,\mathrm{ps}$ to develop a signal, the ideal difference is $60\,\mathrm{mV}$. Add $12\,\mu\mathrm A$ to BLB alone. The difference falls to $48\,\mathrm{mV}$, short of our $50\,\mathrm{mV}$ requirement. BLB is still the higher wire. **Missing the required margin is not the same as observing an incorrect bit.** These are total column currents during a read, not standby currents per cell.

Try adding the same leakage to BL. Both wires now end up below their ideal voltages, yet the difference is back to 60 mV. We could verify the differential signal and still miss a problem with the amplifier’s allowable input range.

<details markdown="1">
<summary>Exercise: can the timing or the column layout recover the missing signal?</summary>

For equal starting voltages the difference is $D(t)=I_{\rm net}t/C_{\rm BL}$, where $I_{\rm net}$ is the right side of the last equation. Solve for the largest adverse imbalance:

$$
\begin{aligned}
&I_{\ell,\rm BLB}-I_{\ell,\rm BL}\\
&\quad\le I_{\rm read}-\frac{C_{\rm BL}D_{\rm req}}{t_{\rm sense}} .
\end{aligned}
$$

The budget is $10\,\mu\mathrm A$. With the original imbalance, waiting until the crossing at $20.83\,\mathrm{ps}$ (rounded) suffices in this model. Try the next whole picosecond on the control. If the clock cannot wait, a shorter column can reduce both capacitance and the number of unselected leakage paths. More columns or local readout circuits can cost area and energy. Evaluate the whole memory, not just the best isolated cell.

```python
def bitlines(t_ps, leak_bl, leak_blb, selected=60, c_ff=20):
    # µA × ps / fF = mV. Voltages here are in mV.
    bl = 800 - (selected + leak_bl)*t_ps/c_ff
    blb = 800 - leak_blb*t_ps/c_ff
    return bl, blb, blb-bl

for pair in [(0, 0), (12, 12), (0, 12)]:
    print(pair, bitlines(20, *pair))
assert bitlines(20, 0, 10)[2] == 50
assert bitlines(20, 0, 12)[2] < 50 < bitlines(21, 0, 12)[2]
```

</details>

### How low can the supply go?

The **data retention voltage** (DRV) is the lowest standby supply that preserves the required data under a specified retention test. For example, write a pattern at normal voltage, lower the supply, wait, restore it and read back at normal voltage. Verify the readout independently. A successful test says nothing yet about reading *at* the lower voltage. In a common-rail array with no repair, the cell requiring the highest retention voltage sets the retention limit, assuming monotonic behavior. [Qin et al.: standby supply][drv], [Array-level DRV][arraydrv]

{% include dtco/diagram.html unit="22" panel="8" %}

In this hypothetical sweep the array still holds data at $0.50\,\mathrm V$. At $0.60\,\mathrm V$ the read passes too, but the write fails. Only at $0.70\,\mathrm V$ do all three pass. Each outlined box marks the **lowest passing setting tested** for its operation. The exact crossing could lie between settings. They are not predictions from the butterfly plot: its fixed normalized shape would misleadingly give a positive hold margin at every positive supply.

Define **minimum operating voltage** ($V_{\min}$) with the required operations, timing, patterns, temperature and target population specified. A practical test also covers the address decoder, sense amplifiers and other circuits around the cells. In this example, reducing standby voltage and reducing the operating voltage are two different design decisions.

### What would you put on a memory specification?

| Test | What to observe |
|:--|:--|
| Hold | Retained pattern after standby; hold SNM and DRV |
| Read stability | Stored state after access; read SNM and transient disturbance |
| Read timing | Bitline difference at sampling; time from request to valid data |
| Write | New state after release; trip voltage and minimum pulse width |
| Power and area | Idle power, energy per access and footprint including peripheral circuits |

Measure **access time** from a specified request edge to valid output. Measure **cycle time** between successive allowed requests of the specified kind. They can differ: the bitlines may need to recharge after the data is valid. For energy per read, integrate supply power through that restore phase and state whether the idle contribution was subtracted.

**Camera check.** The filter has to read the previous pixel value and store its replacement every 400 ps. A memory port is a set of connections for issuing an access. Suppose we have just one port and cannot read and write at the same time. The old value is available in 160 ps. Is that fast enough?

<details markdown="1">
<summary>Schedule a read, a write and the next read</summary>

Suppose the earliest legal write is 230 ps after the read starts, and the next read can begin 190 ps after the write starts. The old value arrives on time, but the full sequence needs 420 ps per pixel. The next pixel arrives 20 ps too soon. This is a throughput failure even if every access returns the right data.

One alternative is to use separate banks for the old and new rows and swap their roles at each row boundary. Each bank is a memory with independent access circuitry. We need room for both rows and a way to read one while writing the other. Recheck the area and power, the delays through the new selection logic, and the first access after swapping roles.

</details>

### Will the whole array work?

Suppose each bit independently fails a given test with probability $p$, with no repair or correction. A bit passes with probability $1-p$. All $N$ bits must pass, so the array yield is $(1-p)^N$. Suppose one bit in a million fails on average. That leaves almost all the bits working. But the camera needs an array with **no failed bits**, not just a high fraction of working bits. Take an array of $2^{20}=1{,}048{,}576$ bits. How often will the entire array pass?

We can also work backwards from a required yield $Y$. Start with $(1-p)^N\ge Y$ and take the $N$th root of both sides to get $p\le 1-Y^{1/N}$. The code computes both directions. When a probability is tiny, subtracting nearly equal numbers can discard most of its significant digits. For $x$ close to 0, the functions `log1p` and `expm1` evaluate $\ln(1+x)$ and $e^x-1$ accurately.

```python
from math import exp, log1p, expm1

N, p = 2**20, 1e-6
print(round(exp(N*log1p(-p)), 4))  # array pass probability
target = .99
p_max = -expm1(log1p(target-1)/N)
print(f"{p_max:.3g}")
assert 9.5e-9 < p_max < 9.7e-9
```

Only about 35% of these arrays pass. A 99% target requires a per-bit failure probability below about $9.6\times10^{-9}$. Shared variations, spares and error correction all change that calculation. [Large-array measurements](https://people.eecs.berkeley.edu/~bora/Journals/2009/JSSC2009-Nov.pdf) help test assumptions about cell variability.

The expected failure count is a little over one; it is not a guarantee of exactly one failure per array. Some arrays see none, others several. For small $p$, $\ln(1-p)\approx-p$, so the chance of no failures is near $e^{-Np}$. That is where the surprisingly low yield comes from.

### Passing at manufacture and working over time

That $35\%$ estimate is **yield** for a specified screen. It is not the chance of a wrong answer on the next read. A cell with a permanently weak pull-down may fail repeatedly in the same pattern. Repeating the test on that cell does not manufacture a new independent sample.

**Reliability** asks whether an initially working memory continues to meet its specification under a stated workload and environment over a stated time. Two examples call for different evidence:

* **Aging.** Bias and temperature can shift transistor thresholds over time. A cell storing the same value for long periods can stress the two sides differently. Compare the distributions of margins before and after stress, for both stored polarities. [Measured threshold shifts and SRAM stability][aging]
* **Soft error.** A particle strike can deposit charge that flips the state without permanently damaging the circuit. The new bit can persist until rewritten. Count upsets for a specified exposure and distinguish corrected events from errors seen by the user. A DC noise voltage is not the amount of transient charge that will flip the cell. [Proton-induced upsets in SRAM][upset]

{% include dtco/diagram.html unit="22" panel="9" %}

If a failure disappears on rewriting, that observation alone does not prove a particle strike. First check the pattern, supply, temperature and timing, and whether the same address fails repeatedly. A failure log is more useful than one pass percentage.

<details markdown="1">
<summary>Exercise: at 0.8 V, how far can we weaken access and still sense by 20 ps?</summary>

Keep $g_d=0.90$ mS as in the experiment. At a ratio of 12.5 the predicted sensing time is 19.36 ps. The next setting, 13, gives 20.08 ps and misses the deadline. Since $g_{\rm eq}=g_d/(1+g_d/g_a)$ decreases monotonically with the ratio, no higher setting can recover the lost time. The largest static margin on the slider is not the best choice under this constraint.

</details>

A stronger access transistor may help the camera read on time and write the new pixel, yet make it harder to retain the old bit during a read. A shorter column could help sensing at the cost of more readout circuits. A design that passes all three cell tests can still miss the required read-write schedule.

Now suppose we have dozens of possible layouts but enough simulation time to check only a handful in detail. Can we use quick estimates to choose what to test without mistaking a prediction for a passing result?

[array]: https://computationstructures.org/lectures/caches/caches.html
[measure]: https://people.eecs.berkeley.edu/~bora/Journals/2009/JSSC2009-Nov.pdf#page=2
[grossar]: https://lirias.kuleuven.be/retrieve/b678ddf6-09eb-46e7-a73d-8c876310fadb
[dynamic]: https://www.cecs.uci.edu/~papers/iccad08/PDFs/Papers/05C.1.pdf#page=3
[leak]: https://mpedram.com/Papers/dual-vt-tox-sram-tvlsi08.pdf#page=3
[column]: https://pure.tue.nl/ws/portalfiles/portal/2895107/657045.pdf#page=72
[drv]: https://www2.eecs.berkeley.edu/bears/2004/STARS/final/qin.pdf
[arraydrv]: https://doi.org/10.1109/ESSCIRC.2007.4430327
[aging]: https://research.ibm.com/publications/impact-of-nbti-induced-statistical-variation-to-sram-cell-stability
[upset]: https://research.ibm.com/publications/low-energy-proton-seus-in-32-nm-soi-srams-at-low-vdd

## Which simulation should we run next?
{: #unit-23 }

Suppose we keep the camera’s memory organization fixed and try 41 legal settings of one layout parameter. We could estimate delays quickly using wire lengths and a cell table. Placing and routing each version, extracting the wires and checking timing would cost much more. We have time for eight such runs. Where should we spend them?

First separate **finding a promising design** from **qualifying it**. For the search experiment we will assume all settings satisfy the other requirements and minimize delay. We score a search by the smallest delay it has actually obtained from the expensive calculation. A lower prediction at a setting it never tried does not count. Before choosing a camera design we will have to put the other requirements back.

### A layout search with a hidden answer

Number the settings from 0 to 40. Imagine that widening a gate helps until the extra load starts to hurt. A quick model might predict a smooth minimum at 17. The route, however, might have to change at certain widths. To mimic an imperfect prediction, add a ripple and a localized delay penalty to the quick estimate. These are two synthetic delay curves in ps, not simulations of the SRAM cell.

{% include dtco/diagram.html unit="23" %}

The dashed blue curve is the quick estimate. The solid orange curve shows the full evaluation at every setting, sometimes above the estimate and sometimes below. The code computes all the orange points in advance for scoring. During the search, however, the algorithm sees an orange point only after it chooses that setting.

### How much can one simulation tell us about its neighbors?

If a setting is a wire length, a simulation at one length might tell us something about nearby lengths. If the setting is a row number in a list of unrelated layouts, that reasoning breaks down.

This is a second use of correlation. In the factory example, gates shared a physical process shift. Here we are uncertain about the **errors of our predictions** at neighboring settings. Running the same deterministic simulator again would still give the same result.

A **surrogate** is a cheaper predictor of an expensive calculation. A Gaussian process (GP) describes a distribution of possible delay curves. At each setting $x$, start with a mean prediction $m_0(x)$. Suppose we discover that a simulation at $x$ takes longer to switch than predicted. How much should we raise our prediction at another setting $z$? Our starting assumption about the two prediction errors is encoded in this function:

$$
k(x,z)=5^2\exp\left[-\frac{(x-z)^2}{2\cdot4^2}\right].
$$

Imagine drawing many plausible curves before seeing any data. At a given setting, the heights of these curves follow a normal distribution. A GP makes a stronger assumption: the heights at **all the settings together** have a joint normal distribution.

Pick two settings. On each curve, subtract the corresponding mean from each height and multiply the two deviations. The average product is the **covariance**. It is positive when products from deviations of the same sign outweigh those from opposite signs. The function $k$, called the **kernel**, specifies this covariance. Divide by the product of the two standard deviations to get the correlation.

The two numbers in this kernel play different roles. Set $z=x$ and the exponential becomes 1. The covariance of a delay with itself is its variance, so $k(x,x)=25$ in squared ps gives a standard deviation of 5 ps. The 4 in the denominator is a distance in **setting steps**, not a delay. Two settings four steps apart have correlation $e^{-1/2}$, about 0.61. Both numbers are modeling choices. If one step forces an abrupt redesign, the assumed smoothness can be wrong.

Take a constant prior mean of 70 ps. Our first observation, at setting 0, is 76.404 ps. We underestimated the delay by 6.404 ps. At setting 4, where the correlation is smaller than one, we transfer only part of the correction: $6.404 e^{-1/2}$ ps. Our prediction there rises from 70 ps to 73.884 ps. Far from the observation, the correction fades toward zero and the uncertainty returns toward 5 ps.

{% include dtco/diagram.html unit="23" panel="2" %}

<details markdown="1">
<summary>One observation: why does the uncertainty shrink?</summary>

Let $U$ and $V$ be independent standard normal draws. For the two settings, write their possible delays as

$$
\begin{aligned}
D_0 &= 70+5U,\\
D_4 &= 70+5cU\\
&\quad+5\sqrt{1-c^2}\,V,\\
c&=e^{-1/2}.
\end{aligned}
$$

The first random draw contributes to both delays. The second affects only the prediction at the other setting. Each delay has variance 25 and the covariance is $25c$. Observing the first delay tells us $U=(76.404-70)/5$ exactly in this model. Only the term involving $V$ remains uncertain. The new mean at the second setting is 73.884 ps and its standard deviation is $5\sqrt{1-c^2}\approx3.975$ ps.

An unexpectedly low observation would shift the mean in the other direction, but leave exactly the same standard deviation. With the kernel and observation noise fixed, the uncertainty here depends on **where we looked**, not how surprising the answer was.

</details>

After each observation we update the mean $m$ and standard deviation $\sigma$. We can now use them to decide which simulation to run next. This is **Bayesian optimization**. Choosing the lowest predicted delay would make sense if we had to ship a design immediately and cared only about its expected delay. We still have time for another simulation, though. We can try a less promising setting and keep our current best if the new one is slower. One rule that allows for this possibility is to choose the untried setting with the smallest score

$$
a(x)=m(x)-w\sigma(x).
$$

The first term favors settings we expect to be fast. The second gives a setting a chance if we know very little about it: it might be much faster than our estimate. This **lower confidence bound** is a search score, not a guarantee. With $w=0$ we ignore the uncertainty.

For a small decision separate from the benchmark, suppose A is predicted at 64 ps with a standard deviation of 1 ps. B is predicted at 68 ps with a standard deviation of 5 ps. With no uncertainty bonus A wins. With weight 2, the scores are 62 ps and 58 ps. B wins the **next simulation**, not the design review. The distinction matters if its measured delay comes back at 73 ps.

{% include dtco/diagram.html unit="23" panel="3" %}

This choice between checking a promising result and learning about a poorly known region is often called **exploitation versus exploration**. The [practical guide by Snoek, Larochelle and Adams](https://www.cs.princeton.edu/~rpa/pubs/snoek2012practical.pdf) discusses several rules for making it.

<details markdown="1">
<summary>How the GP update becomes a linear solve</summary>

Let $X$ list the settings already tried and $y$ their simulated delays. Collect the values $k(x,z)$ for all pairs of settings in a matrix $K$. In $K_{XX}$ keep only rows and columns for the tried settings. For a new candidate $x$, the column $K_{Xx}$ gives the covariance with each of the tried settings. Solve for one weight per observation:

$$
(K_{XX}+\epsilon I)v_x=K_{Xx}.
$$

The weights $v_x$ combine the errors at the tried settings into a correction at $x$. Using the full table of relationships among the observations keeps us from treating two almost identical observations as independent evidence. The second line of the update subtracts the variance explained by those observations from the original variance:

$$
\begin{aligned}
m(x)&=m_0(x)\\
&\quad+(y-m_0(X))^T v_x,\\
\sigma^2(x)&=K_{xx}-K_{xX}v_x.
\end{aligned}
$$

The tiny diagonal term below helps the numerical solve. For noisy runs one would also model observation noise. [Rasmussen and Williams, chapter 2](https://gaussianprocess.org/gpml/chapters/RW2.pdf) derives these equations by conditioning a joint normal distribution. They quantify uncertainty under the chosen model, not systematically missing physics.

</details>

### What do we get for the cost of eight simulations?

Spend eight expensive calls on a regular grid, then compare with eight distinct random settings. Give an ordinary GP the same budget and a constant prior mean of 70 ps. Finally, suppose we can buy the entire cheap curve for the cost of one expensive call. A second GP can start with that curve as its mean and use the remaining seven calls to learn where the cheap model is wrong.

Both GP searches start at the two endpoints and the midpoint. Those three calls count against the budget. Set the exploration weight to 2 for both. This two-level strategy buys the cheap curve in advance; [multi-fidelity optimization](https://proceedings.mlr.press/v70/kandasamy17a.html) can also choose the accuracy at each step.

```python
import numpy as np

x = np.arange(41)
cheap = 63 + .036*(x-17)**2
truth = cheap + 3*np.cos(.60*x) + 4*np.exp(-.5*((x-20)/2)**2)
K = 25*np.exp(-.5*((x[:, None]-x[None, :])/4)**2)

def search(prior, calls, weight=2):
    seen = [0, 20, 40]
    while len(seen) < calls:
        # Columns of W contain the weights for all 41 predictions.
        A = K[np.ix_(seen, seen)] + 1e-8*np.eye(len(seen))
        W = np.linalg.solve(A, K[seen])
        mean = prior + (truth[seen]-prior[seen]) @ W
        var = K.diagonal() - (K[seen]*W).sum(axis=0)
        score = mean - weight*np.sqrt(np.maximum(0, var))
        score[seen] = np.inf
        seen.append(int(score.argmin()))
    return seen

def best(ids):
    return min(truth[ids])

grid = np.rint(np.linspace(0, 40, 8)).astype(int)
plain = search(np.full(41, 70.), 8)
mixed = search(cheap, 7)
rng = np.random.default_rng(23)
random_best = [best(rng.choice(41, 8, replace=False)) for _ in range(1000)]
for ids in (grid, plain, mixed):
    print(ids, round(best(ids), 3))
print(np.round(np.percentile(random_best, [25, 50, 75]), 3))
print(truth.argmin(), round(truth.min(), 3))
assert len(set(plain)) == 8 and len(set(mixed)) == 7
```

The grid gets 62.156 ps. Across 1,000 independent random searches, the median best delay is 62.156 ps, with the middle half between 60.623 and 63.201 ps. Each random search gets eight calls; we do not report the luckiest of 1,000 as an eight-call result.

We can check the random baseline without fitting a model. With eight distinct draws each setting has probability $8/41\approx19.5\%$ of being visited. That is also the chance of hitting the unique optimum. Missing it once tells us little. To ask a more practical question, count how many settings meet a timing target. If five qualify, missing them all requires drawing eight times from the other 36 settings

$$
\Pr(\text{no success})=\frac{36}{41}\frac{35}{40}\cdots\frac{29}{34}.
$$

Each factor is the fraction of misses still available after the previous misses. This calculation assumes uniform sampling without replacement, exactly what the code requests. The product is about 31.7%, so the chance of finding at least one passing setting is about 68.3%.

The ordinary GP gets 63.201 ps and the two-level search 63.965 ps. The grid wins among these three policies with setting 17 at 62.156 ps. All three miss setting 15, where the hidden minimum is 60.586 ps.

The experiment uses the ordinary GP. Select `4, w = 2`. With an exploration weight of 2, the model picks setting 12 after the three initial observations. Where should it look next? Compare settings 15 and 28 on the upper chart.

The blue mean predicts a shorter delay at 15, but the model is more uncertain at 28. After the uncertainty bonus, the orange scores are about 61.40 ps and 60.30 ps, respectively. The lower score sends the next call to 28. On the lower chart we can see the dip the model missed. Select `8, w = 2` and follow the query order to the last call, at setting 25.

{% include dtco/experiment.html lab="23" %}

<details markdown="1">
<summary>Exercise: try an exploration weight of 1. Did you beat the grid?</summary>

This run visits 15 and finds the minimum. Choosing the winning weight after inspecting the curve also uses information that was unavailable at launch. For a fair new comparison, freeze the policy and test it on unseen problems. Charge tuning or report its cost separately.

</details>

### Does the GP pick the receiver that makes the path faster?

Go back to the four sizes in Part 6. Keep the final load at 14 fF and start a fresh search for each wire. Use the single-exponential approximation as the evaluator. Each search can ask for **three** delays. It cannot inspect the equation to decide where to look. With a formula this cheap we could simply evaluate all four; hiding one result lets us check what the search inferred.

The GP evaluates X1 and X4, then chooses between X2 and X3. Use a prior mean of 50 ps, a standard deviation of 5 ps, a kernel length of one size step and the same exploration weight of 2. The grid takes X1, X2 and X4, rounding the midpoint down. Random search samples three distinct sizes uniformly.

| Wire resistance | GP best (ps) | Grid best (ps) | Fastest of all four |
|:--|--:|--:|:--|
| 0.6 kΩ | 43.576 | 43.668 | X3 |
| 1 kΩ | 45.517 | 45.055 | X2 |

The GP chooses X3 on **both** wires. The two untried sizes have equal uncertainty by symmetry. X4 beats X1, so the GP favors the size closer to X4. The extra input delay of X3 on the more resistive wire overturns that prediction. Random search finds the fastest size in three of the four possible samples on either wire. On the original wire even the fastest size misses 44 ps.

<details markdown="1">
<summary>Replay all three policies without showing the GP the missing delays</summary>

The covariance matrix and the positions of the first two calls are fixed. We can compute the weights and standard deviations before seeing either delay. The last four values printed for each wire are the best results of the four equally likely random samples, not four more calls available to the GP.

```python
from itertools import combinations
import numpy as np

s = np.arange(1, 5)
K = 25*np.exp(-.5*(s[:, None]-s[None, :])**2)
start = [0, 3]  # X1 and X4
W = np.linalg.solve(K[np.ix_(start, start)], K[start])
sd = np.sqrt(np.maximum(0, K.diagonal() - (K[start]*W).sum(axis=0)))

for rw in (.6, 1.):
    def run(size):
        return np.log(2)*(4*(3+2*size) + rw*(1+2*size) + 4*(1+14/size))

    measured = run(s[start])
    mean = 50 + (measured-50) @ W
    score = mean - 2*sd
    score[start] = np.inf
    third = s[score.argmin()]
    best_gp = min(measured.min(), run(third))

    # Reveal all four only for scoring and alternate policies.
    y = run(s)
    best_grid = y[[0, 1, 3]].min()
    random_bests = [min(sample) for sample in combinations(y, 3)]
    print(rw, "X"+str(third), np.round([best_gp, best_grid, y.min()], 3))
    print("Random:", np.round(sorted(random_bests), 3))
    assert sum(v == y.min() for v in random_bests) == 3
```

</details>

### Which uncertainty can we reduce?
{: id="before-running-the-chip-design-flow-automatically" }

A simulation can answer very different questions. In **active learning**, the answers so far help choose which data to collect next. A good next sample for learning a device curve need not be a good use of the last run before choosing a block.

| Question | What to fit and where to sample | Independent check |
|:--|:--|:--|
| What will TCAD predict? | Fit a GP to errors in a simple current or charge model versus geometry, bias and temperature. Sample uncertain regions near operating conditions. | Reserve an entire geometry. If the fit misses a sharp turn, sample around that transition on training devices and retest on fresh data. |
| Which compact model fits? | Predict current and charge from parameters and bias. Fit the parameters by minimizing squared residuals scaled by measurement uncertainty. Where fits tie, seek a measurement that separates them. | Test unused charge data or the other inverter edge. If neither model fits, revisit the model assumptions. |
| Which block should we build? | For mixed choices of cells, connectivity and placement settings, try an ensemble of trees on design features. Predict power, delay and area, and estimate the chance of meeting constraints. | Set aside whole designs to test prediction errors and pass probabilities. Implement the selected candidate and verify its reports. |

Two parameter sets can fit the same data. This **parameter degeneracy** does not go away when the GP becomes very confident about simulations made with one set. Recall the two resistance models in Part 3. Both give 1.3 kΩ at 0.50 V overdrive. At 0.25 V they give 2.3 and 1.8 kΩ. With the same 0.10 kΩ measurement standard deviation, the separation grows from zero to five standard deviations. Of these two biases, measure at 0.25 V. [Yu and colleagues](https://doi.org/10.1109/TCAD.2015.2514083) study bias selection by expected information gain for compact model extraction.

Does it matter which model we use? At the original bias, compare cutting the access resistance by 20% with cutting the channel resistance by 10%. Model A predicts savings of 0.06 versus 0.10 kΩ. Model B predicts 0.16 versus 0.05 kΩ. **The preferred process change reverses.** Compare the cost of a discriminating measurement plus one verification with the cost of testing both changes. If the former costs less and the measurement can settle the choice, take it first. If both models favor the same design with room to spare, test that design directly.

<details markdown="1">
<summary>How can Bayesian optimization use both models?</summary>

Suppose only these two models are possible and initially equally likely. At 0.25 V, suppose a new reading gives 2.10 kΩ. Assume Gaussian measurement error with mean 0 and standard deviation 0.10 kΩ. The errors relative to A and B are two and three standard deviations in magnitude. The likelihood ratio is $e^{(3^2-2^2)/2}\approx12.18$. A now has probability $12.18/(1+12.18)\approx0.924$. Keep B in the calculation. If both models predict the data poorly, their relative odds alone cannot rescue the fit.

For the two process changes, average each resistance saving with these weights. With equal weights we expected to save 0.110 kΩ by changing the access regions and 0.075 kΩ by changing the channel. After the measurement the expected savings are about 0.068 and 0.096 kΩ. We would now test the channel change first.

When predicting a whole block, we also have uncertainty within each model. For each design, draw a model with these probabilities, then draw the design's performance and constraints jointly from the surrogate fitted for that model. Score each draw against the same verified alternatives, giving an improvement of 0 to an infeasible outcome. Average the scores and evaluate the most promising design within budget. Refit with each new result. A simulation made with A teaches us about A's response; it is not independent evidence that A describes the device.

</details>

### Which design adds more choices?

For block design, first distinguish a routing failure from a completed design with poor timing. A [constrained search](https://proceedings.mlr.press/v32/gardner14.html) can learn where legal results are likely.

If lower power and shorter delay both matter, put a reference point above and to the right of every feasible result. Draw a rectangle from each verified result to that point. The shaded region covers power-delay combinations for which we already have a design at least as good on both counts. A candidate that adds area improves the set of available trade-offs, the **Pareto frontier**. [Expected hypervolume improvement](https://arxiv.org/abs/2006.05078) averages that possible gain over uncertain predictions.

{% include dtco/diagram.html unit="23" panel="4" %}

Read the new point as 7 mW and 80 ps. From there to the reference is a large rectangle, but the old designs already cover much of it. Only the strip from 7 to 9 mW and 80 to 95 ps is new. Its area is $2\times15=30$ mW·ps. This is a geometric score in the chosen coordinates, not energy consumed during a measured operation.

Now go back to **before** that evaluation. Suppose we can afford just one run. Both candidates cost the same. Keep the workload and reference point fixed, and treat die area as a constraint.

- A reaches the point in the drawing if it fits. Assume it has a 50% chance of fitting. If it does not fit, the gain is 0.
- B is certain to fit at 8 mW and 75 ps. Its new rectangle measures $1\times20=20$ mW·ps.

The expected gain of A is $0.5\times30=15$ mW·ps. **Try B.** If the probability $p$ that A fits rises above $2/3$, try A instead. At $p=2/3$ the scores tie. These are assumed probabilities, not pass rates from the camera.

{% include dtco/experiment.html lab="23b" %}

<details markdown="1">
<summary>One more run becomes available. After trying A, should we still try B?</summary>

Suppose a third design C is now available at 9.5 mW and 62 ps, certain to fit at the same cost. It adds $(11-9.5)(70-62)=12$ mW·ps, all to the right of A's new strip.

If A met the area limit, B can add only the strip from 8 to 9 mW and 75 to 80 ps. That leaves $1\times5=5$ mW·ps. Choose C. If A failed the area constraint, B still adds 20 mW·ps. Choose B. The second decision changes even though the forecasts for B and C did not.

</details>

### Can the agent trust the report?

A search agent can propose a design and request a run through a tool such as [OpenROAD AutoTuner](https://openroad-flow-scripts.readthedocs.io/en/latest/user/InstructionsForAutoTuner.html). Suppose today's route stops early, but the report directory still contains yesterday's excellent timing result. Parsing that number correctly would teach the search the wrong lesson.

{% include dtco/diagram.html unit="23" panel="5" %}

Give each attempt a new ID and an empty directory. Freeze the command, input files and their hashes, tool and library versions, seed, corner, workload, constraints and expected outputs in a **run manifest**. A runner executes that request. A parser extracts named quantities and units from this run's artifacts. A separate checker compares the artifacts and parsed values with the manifest. Save every attempt with its exit status, logs, artifact paths and hashes, checker verdict and actual cost. A retry spends budget and gets a new ID.

- For the Part 3 inverter, check the [ngspice](https://ngspice.sourceforge.io/docs.html) measurement `tphl` against the first rising input and falling output crossings of 0.4 V. Convert seconds to ps. A normal exit with no crossing gives **no delay measurement**. Inspect the waveform, stimulus and time window before deciding whether the device failed to switch.
- For [OpenROAD timing](https://openroad-flow-scripts.readthedocs.io/en/latest/tutorials/FlowTutorial.html), check the final stage, clock, corner, parasitic annotation and constrained paths. A stale report supplies **no observation**. A complete setup check with negative slack is a **valid violation**. Use it to learn the constraint, but keep the design off the frontier.

<details markdown="1">
<summary>Test the checker with missing, stale and late results</summary>

These are test records after unit conversion. The runner supplies the provenance and completion fields; the waveform check supplies `edges_ok`. The example checks one metric at a time. Passing one check does not qualify a block.

```python
from math import isfinite

def check(request, result):
    # Match these fields against the request, not the optimizer's summary.
    for key in ("run", "stage", "metric", "unit"):
        if result.get(key) != request[key]:
            return "mismatch: " + key
    if result.get("exit") != 0 or result.get("complete") is not True:
        return "incomplete"
    x = result.get("value")
    if type(x) not in (int, float) or not isfinite(x):
        return "no measurement"
    if request["metric"] == "tphl":
        if result.get("edges_ok") is not True:
            return "check waveform"
        ok = x <= request["limit"]
    elif request["metric"] == "setup_slack":
        ok = x >= request["limit"]
    else:
        return "unknown metric"
    return "pass" if ok else "violation"

inv = dict(run="inv7", stage="tran", metric="tphl", unit="ps", limit=20)
sta = dict(run="sta9", stage="final", metric="setup_slack", unit="ps", limit=0)
pulse = dict(inv, exit=0, complete=True, value=18.40, edges_ok=True)
path = dict(sta, exit=0, complete=True, value=-12)
for request, record, expected in [
    (inv, pulse, "pass"),
    (inv, dict(pulse, value=None, edges_ok=False), "no measurement"),
    (inv, dict(pulse, edges_ok=False), "check waveform"),
    (sta, dict(path, run="sta8", value=30), "mismatch: run"),
    (sta, dict(path, unit="ns"), "mismatch: unit"),
    (sta, dict(path, exit=1), "incomplete"),
    (sta, path, "violation"),
]:
    status = check(request, record)
    assert status == expected
    print(request["run"], status)
```

</details>

### Which camera design should we take to the next test?

Return to the 2.50 GHz filter. We have two new options. The **compute-first** design speeds up the arithmetic path. The **memory-first** design spends some of the available space on the memory readout. Both fit and both stay inside 15 mW on the agreed workload. Suppose we have a batch of 10,000 dies for each design. Test the logic and the row memory **on the same dies**. Count a memory failure if the stored data, readout or required access schedule fails.

| Screen | Compute-first | Memory-first |
|:--|--:|--:|
| Nominal logic stage (ps) | 386 | 394 |
| Logic failures | 40 | 70 |
| Memory failures | 90 | 50 |
| Dies failing both | 10 | 30 |

Suppose at least 99% of the batch must pass both screens. Which design qualifies? Would you reach the same conclusion from the two separate pass percentages alone?

<details markdown="1">
<summary>Count each rejected die only once</summary>

The compute-first design meets the 400 ps nominal deadline with more time to spare. Adding the logic and memory failures counts a die that failed both twice. Subtract the overlap once. For the compute-first design that leaves $40+90-10=120$, so only 98.8% pass both checks. The memory-first design loses $70+50-30=90$ dies and passes at 99.1%. Both designs pass each individual screen at more than 99%. Without the overlap counts we could not tell which met the combined target.

</details>

**Take the memory-first design to the next test.** Keep the die identifiers and investigate the memory failures by address, pattern and temperature. A 99.1% pass fraction qualifies this batch under the stated rule. It does not establish the yield of future lots or the reliability of the memory in use.

A larger drive current can shorten a voltage transition. In the camera, the useful result is a correct pixel, delivered on time, on a chip we can make often enough and power within the budget. That is why a process decision can change when we follow the signal all the way from the transistor to the memory and back.

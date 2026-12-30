---
title: "DTCO 06 · Measuring a gate delay with a ring oscillator"
description: "A rising edge returns to its starting point as a falling edge. Following both trips explains what a ring oscillator measures and what it misses."
date: 2026-12-06 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, cmos, ring-oscillator, spice]
topic: dtco
math: true
lang: en
translation_key: dtco-06
series: dtco-from-scratch
series_order: 6
dtco_id: "06"
dtco_part: II
image:
  path: /assets/img/posts/dtco/06-cover.png
  alt: "Five inverters close a loop; a buffer on node A drives an external counter."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/06-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1024
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

Suppose an inverter takes roughly $10$ ps to switch. You could send it an input pulse and try to measure two nearly coincident edges. Or you could connect an odd number of inverters in a loop, a **ring oscillator**. Once the signal repeats, count rising edges at one node over a known interval. The count divided by the interval gives the frequency.

Connecting the counter directly to the ring adds a load that can change the very delay we want to measure. A buffer drives the counter instead, so only the buffer input loads the ring on that branch. If the signal is too fast to count directly, a frequency divider can send one pulse to the counter for every fixed number of cycles.

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## One trip is only half the story

Connect the output of each inverter to the input of the next, then return the last output to the first input. With an odd number of inverters in this ring there is no consistent set of steady logic highs and lows. Start at a node marked high, go around the loop applying the inverter rule, and you arrive at the same node marked low.

Now give the gates finite delay. Follow **one traveling transition** after the ring has settled into regular oscillation. A rising edge at node A makes the next output fall. The next one rises. After one trip the edge at A is falling. Only after another trip does A rise again.

Let $t_{pHL}$ denote the delay **to a falling output** and $t_{pLH}$ the delay to a rising output. Measure each from the input's half-supply crossing to the output's half-supply crossing. Call the number of inverters in the loop N. In a full period every stage switches once each way. For identical stages,

$$
\begin{aligned}
T&=N(t_{pHL}+t_{pLH})\\
&=2Nt_d,\\
f_{\rm RO}&=1/T,
\end{aligned}
$$

where $t_d$ is the mean of the two delays in the operating ring. If the stages are unequal, sum their individual pairs. This [ring-oscillator delay measurement](https://sums.gatech.edu/articles/TestRing) gives an average, not a separate characterization of the two edges.

Neglect the extra load of the readout for now. Take $N=5$, a falling delay of $8$ ps and a rising delay of $12$ ps. The first trip from a rising edge contains three falls and two rises: $48$ ps. The other trip takes $52$ ps. The period is $100$ ps, or $10$ GHz. Equal numbers of rises and falls over a period do **not** imply equal high and low times.

{% include dtco/diagram.html panel="2" %}

Compare A and B on the timeline. B first **falls** at $8$ ps. Its first **rise** after the rise of A comes at $60$ ps, because A must fall at $48$ ps before B can rise. Measuring between rising edges on neighboring nodes gives the wrong gate delay: the rise at A caused a fall at B, not a rise.

Comparing like edges does answer another question: how are the periodic signals offset in time? An offset of one period corresponds to a full turn, or $360^\circ$. The rising edge at B comes $360^\circ\times60/100=216^\circ$ later in the cycle than the one at A. This is a **phase** comparison using a particular crossing. Other crossings need not give the same offset when the pulse widths differ. The fraction of the period that a signal stays high is its **duty cycle**: $48\%$ at A.

## Would a stronger NMOS buy the same percentage in frequency?

Assume the NMOS discharge current increases by $25\%$ without changing any charge or the PMOS response. In the constant-current estimate, only the falling delay changes: $8/1.25=6.4$ ps. The new period is $92$ ps and the frequency is about $10.87$ GHz. Now let the effective switched load on **both** edges grow by $10\%$. The period becomes $101.2$ ps. The current gain is still there. The frequency gain has disappeared.

Try to restore the original period using only the load control after increasing the NMOS drive. Then check whether the high time at A also returns to its original value. The traces show transition times, not analog edge shapes.

{% include dtco/experiment.html %}

A real change in NMOS width can change the input slew at the next stage and the PMOS contribution during overlap. The two delay adjustments above are deliberately independent so that the charge penalty can be isolated.

For example, with a drive factor of $1.25$ the exact load factor needed to recover the period is $100/92\approx1.087$. The nearest setting, $1.09$, gives $100.28$ ps. The high time is now $(3\times6.4+2\times12)\times1.09=47.088$ ps. Recovering the period almost exactly did not recover the original high time.

## What starts the first edge?

An inverter does not have to choose a logic level. In a perfectly symmetric ring all nodes could sit near the middle of the supply, with the current in each PMOS balanced by its NMOS. If one voltage shifts by a millivolt, the next inverter responds in the opposite direction. The response has a finite speed as well as a magnitude. Does that tiny ripple die out, or grow on successive swings?

{% include dtco/diagram.html panel="3" %}

Here the experiment has changed to **three** identical stages near their balance point. The plot tracks one node. Both curves start with the same small deviation there. A steeper inverter transfer curve can turn decay into growth. The oscillation can draw energy from the supply even though no one is driving the input with a clock.

<details markdown="1">
<summary>When does a small oscillation start growing?</summary>

At the equilibrium $V_{\rm out}=V_{\rm in}$, call the magnitude of the local slope $A$. The minus sign in the slope means inversion. Let $x$ and $y$ be small changes in the input and output voltages. Approximate the response by a single time constant $\tau$:

$$
\tau\,\frac{dy}{dt}+y=-Ax.
$$

For a constant change in input, the output approaches $-Ax$ exponentially. To follow a disturbance around a loop, try changes proportional to $e^{st}$. Differentiation now means multiplying by $s$. Its real part determines growth or decay, its imaginary part the angular frequency.

For this exponential solution the ratio of output to input amplitude at each stage is $-A/(1+s\tau)$. Multiplying the three complex ratios brings us back to the amplitude at the starting node. Their product must therefore equal one:

$$
(1+s\tau)^3=-A^3.
$$

The cube roots of $-1$ are $-1$ and $(1\pm i\sqrt{3})/2$. The first gives $s=-(1+A)/\tau$, a decaying mode. Combining the complex pair gives the real trace drawn above, with time in units of the stage time constant, $u=t/\tau$:

$$
\frac{y(t)}{y(0)}
=e^{(A/2-1)u}\cos\!\left(\tfrac{\sqrt{3}Au}{2}\right).
$$

This is one choice of starting phase. Above $A=2$ the oscillatory component grows. The [single-pole startup model](https://people.engr.tamu.edu/spalermo/ecen689/lecture28_ee689_vcos.pdf) is valid only near equilibrium. Once the swing is large, the slope varies and the linear model cannot predict the final waveform.

</details>

A growing oscillation still needs something to start it. Noise can provide that initial disturbance in hardware. In a noiseless simulation, a perfectly balanced ring can stay at an unstable equilibrium until we perturb it.

## What does “unloaded” leave in the circuit?

An unloaded ring has no *intentional extra* load at each stage. It still drives the next input, local wiring and the driver's own output capacitance. An output readout buffer also presents an input capacitance. In a short ring that one extra load can bias the inferred stage delay.

{% include dtco/diagram.html panel="4" %}

If the next gate is an identical copy, its input alone gives **FO1**, short for fan-out of one. Even then the total capacitance being switched is more than one gate input. This distinction matters when comparing two rings with the same effective drive current but different wiring or output capacitances.

A ring with replica loads tests a different question. Add three identical receiver inputs at each node and the main chain input plus the replicas now present four gate inputs. The ring generates its own slew. A separate [FO4 inverter benchmark](https://pages.hmc.edu/harris/research/FO4.pdf) can instead control the driving and receiving stages explicitly. Neither guarantees that a path containing stacked NAND devices and long wires tracks the measured speedup.

```python
def ring_period_ps(fall, rise):
    assert len(fall) == len(rise) and len(fall) % 2 == 1
    return sum(fall) + sum(rise)

# A probe doubles the delay of one stage, not of all five.
for extra in (1, 2):
    period = ring_period_ps([8]*4 + [8*extra], [12]*4 + [12*extra])
    print(period, "ps;", 1000/period, "GHz;", period/10, "ps per edge")
assert ring_period_ps([8]*5, [12]*5) == 100
```

The code doubles the delay of only the stage under the probe. One extra pair of $8+12$ ps raises the period to $120$ ps. Dividing by ten would suggest that a typical transition takes $12$ ps, yet four of the five stages still switch just as quickly as before.

<details markdown="1">
<summary>From counter readout to picoseconds</summary>

Suppose an ideal divider produces one pulse per $100$ ring cycles. Count $100$ such pulses over $1$ µs. That is $10\,000$ ring cycles in a microsecond, or $10$ GHz. The mean stage delay is $1/(2Nf_{\rm RO})=10$ ps for five stages. A difference of one count changes this frequency estimate by $1\%$. A longer counting window improves count resolution, but it cannot undo added capacitance on A.

</details>

## Count ten periods in SPICE

Return to a three-stage ring. Instead of assigning delays, use a symmetric Level 1 transistor model and a capacitor at each output. Only one node initially disagrees with its input's inversion rule. The circuit generates its own subsequent edges.

<details markdown="1">
<summary>Run the three-stage ring in ngspice</summary>

```spice
DTCO three-stage ring
.temp 27
Vdd vdd 0 0.8
.model NM nmos level=1 vto=0.25 kp=200u lambda=0.05
.model PM pmos level=1 vto=-0.25 kp=100u lambda=0.05
.subckt inv in out vdd
Mn out in 0 0 NM W=1u L=0.2u
Mp out in vdd vdd PM W=2u L=0.2u
Cload out 0 5f
.ends inv
X1 c a vdd inv
X2 a b vdd inv
X3 b c vdd inv
.ic v(a)=0.8 v(b)=0 v(c)=0.8
.tran 0.1p 6n 0 0.1p uic
.measure tran ten trig v(a) val=0.4 rise=5 targ v(a) val=0.4 rise=15
.end
```

The subcircuit describes one inverter. Each instance lists its input, output and supply in that order. Initially both C and A are high. That makes the inverter driving A pull it low, starting the first transition. Skipping the DC operating point keeps the simulator from first resetting the nodes to equilibrium. The difference between rising crossings 5 and 15 spans ten periods.

</details>

With ngspice 47, the ten periods took $1.49534$ ns at $5$ fF per stage and $2.99067$ ns at $10$ fF. Halving the maximum step from $0.1$ ps to $0.05$ ps at the smaller load left the first result unchanged at the digits shown.

The period doubles to within rounding. The Level 1 models above omit the parameters for gate-oxide, overlap and junction capacitance, so ngspice sets all three contributions to zero. Only the explicit capacitor at each output stores charge. Let $\mathbf V$ collect the stage voltages and let $I_i$ be the net current into output $i$. Each output obeys $C\,dV_i/dt=I_i(\mathbf V)$. Doubling $C$ at every stage leaves the currents at a given set of voltages unchanged, so it takes twice as long to trace the same voltage trajectory. A fabricated ring also has device and wire capacitance. Doubling only the added load need not double its period.

Divide the first interval by ten, then by the six transitions per period: $149.534/6\approx24.92$ ps per transition. To compare this number with a single inverter driven by a pulse generator, check the load **and** the input waveform: in the ring each inverter receives the preceding inverter's output.

**Bench question.** The counter reports $10$ GHz for two five-stage rings. Can one have a falling delay twice that of the other? Which additional measurement would help?

<details markdown="1">
<summary>Recover two delays from two measurements</summary>

Yes. Pairs $(6,14)$ and $(12,8)$ in ps have identical sums. For identical stages, the high time minus the low time at A is $t_{pHL}-t_{pLH}$ because the first trip contains one extra fall and the second contains one extra rise. With the sum from the period, both delays can be recovered. Unequal loading or an asymmetric readout buffer spoils that inference.

</details>

Each output charges once per period. Two rings can have the same period but charge very different loads. How much energy does the supply deliver each time one output rises and falls?

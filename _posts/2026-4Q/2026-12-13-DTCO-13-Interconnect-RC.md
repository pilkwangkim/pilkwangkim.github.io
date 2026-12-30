---
title: "DTCO 13 · Why the far end of a wire switches late"
description: "The same capacitance can cause more delay at the far end of a line. Follow the charging current to decide whether to improve the transistor, the contact or the wire."
date: 2026-12-13 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, interconnect]
topic: dtco
math: true
lang: en
translation_key: dtco-13
series: dtco-from-scratch
series_order: 13
dtco_id: "13"
dtco_part: IV
image:
  path: /assets/img/posts/dtco/13-cover.png
  alt: "Driver, wire in four RC sections and receiver capacitor"
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/13-mobile-cover.png
  mobile_width: 1280
  mobile_height: 924
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

Your inverter drives a 5 fF input. The router adds a 100 µm wire with 20 fF of its own. Could you just put a 25 fF capacitor on the output and run the inverter simulation again?

Here the inverter is the **driver** and the gate at the other end is the **receiver**. Its 5 fF represents charge drawn at its input per volt of signal change in this model. Even with an insulating gap between the wire and the conductors below it, the wire itself stores charge. So the simple addition gets something right: after a full 1 V rise the driver has delivered 25 fC to those capacitances. We can get the final charge right and still predict the wrong arrival time.

Imagine cutting that wire halfway along its length. Current charging its near half never has to cross the cut. Current charging the receiver always does. A single capacitor at the inverter pin misses this distinction.

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## Where does the resistance belong?

Start at the device. The **front end of line** (FEOL) forms the transistors. The **middle of line** (MOL) connects their terminals to local wiring. The **back end of line** (BEOL) provides the stack of metals and vias for longer connections. These process labels help locate a problem. They do not specify the terminal where a particular transistor model ends.

Suppose an on-state measurement includes a 40 Ω drain contact. Fitting the entire measured resistance into a transistor model and then adding a second 40 Ω from the layout would count the same voltage drop twice. Put the model boundary on one side of the contact and assign the resistance accordingly. Do the same for gate overlap and the electric fields that fringe from a gate toward nearby conductors.

Device simulation can include selected contacts and conductors. **Parasitic extraction** (PEX) estimates resistance and capacitance from layout and material information, often using rules calibrated against an electromagnetic field solver. [OpenRCX](https://openroad.readthedocs.io/en/latest/main/openroad/rcx/README.html) uses geometry and nearby wires to estimate grounded and coupling capacitance and wire resistance. Check which shapes each model includes before joining the networks.

## A resistance counts only the charge that crosses it

Replace the conducting transistor by an ideal voltage step behind a constant resistance $R_d$. Fold any lumped series contact resistance at the driver end of the wire into $R_d$. Take a uniform line of length $L$, resistance per length $r$, capacitance to ground per length $c$, and receiver capacitance $C_L$. Start with all capacitors discharged. Ignore inductance, branching and neighboring signals for the moment.

Before we pick a time, imagine plotting the receiver voltage as a fraction of the final step height. At the start the receiver is short of its target by 1. Eventually the shortfall falls to zero. If it stayed at the full shortfall for 10 ps and then jumped to the target, the missing rectangle would have height 1 and width 10 ps. Its area would be 10 ps. For a gradual rise, add up the thin strips of missing area instead.

A useful measure of response time is the area **above** the normalized rising step response $v(t)/V$ and below its final value of one. The area has units of time. For this RC line it is the [Elmore first moment](https://doi.org/10.1063/1.1697872):

$$
\begin{aligned}
\tau_E&=R_d(C_L+cL)\\
&\quad+rLC_L+\tfrac12rcL^2.
\end{aligned}
$$

Reading the terms from left to right gives a rule for this circuit: **multiply each resistance by the capacitance it must charge**. The driver supplies every capacitor. Every segment of wire carries the receiver’s charge, but only the first segment carries the charge for the entire wire. On average, the charge stored along the wire travels half its length. That accounts for the factor of one half.

Doubling the length doubles both the wire resistance and the wire capacitance. Only the last term, which contains their product, grows with the square of length. And none of the terms specifies a voltage threshold: the moment measures area, not the time of a logic transition.

<details markdown="1">
<summary>Why an integral of voltage gives the charge rule</summary>

At every instant, the difference between the source step and the far-end voltage is the sum of the resistive voltage drops along the path. Integrate each drop $R i(t)$ over time. The integral of current is the charge that passed through that resistor. With all capacitors initially uncharged, this equals the downstream capacitance times the final step height. Divide by the step height to obtain a time.

At position $x$, a segment $r\,dx$ supplies $C_L+c(L-x)$. Its contribution integrated along the line is

$$
\begin{aligned}
&\int_0^L r[C_L+c(L-x)]\,dx\\
&\quad=rLC_L+\frac{rcL^2}{2}.
\end{aligned}
$$

For a single exponential the halfway crossing is $\ln(2)\tau_E$. A distributed wire has several decay rates, so the same factor no longer works in general.

[Gupta et al.](https://www.cecs.uci.edu/~papers/compendium94-03/papers/1995/dac95/pdffiles/21_2.pdf) explain the distinction in terms of the mean and the median. Treat the normalized impulse response of an RC tree as a probability density over time. The Elmore delay is its mean. The step response integrates the impulse response, so the output reaches 50% of its final voltage when half the area has accumulated, at the median. For this step input, the Elmore delay is an upper bound on the 50% crossing time.

</details>

## Which improvement buys more time?

Use $R_d=400$ Ω, $r=2$ Ω/µm, $c=0.2$ fF/µm and $C_L=5$ fF. At 100 µm the three contributions are 10, 1 and 2 ps. Putting all capacitance at the driver would give only 10 ps. Doubling the length gives 18, 2 and 8 ps: 28 ps total, not four times 13 ps.

Let's reconstruct the 13 ps without calculus. Start with the four-section circuit at the top. Each section is 25 µm long, contributes 50 Ω, and has 5 fF placed at its far end. To the right of the first resistor there are four such capacitors **and** the 5 fF receiver. To the right of the second there are only three plus the receiver. Continue the count: 25, 20, 15 and 10 fF. The wire contribution in that circuit is

$$
\frac{50(25+20+15+10)}{1000}
=3.5\ \mathrm{ps}.
$$

The divisor converts Ω times fF to ps. Add the driver's 10 ps. Why do we get 13.5 ps instead of 13 ps?

{% include dtco/diagram.html panel="2" %}

The stepped approximation asks the current for each slice to travel all the way to its far edge. In the actual uniform line, the charge for that slice accumulates all along it. At the middle of each slice the downstream values are 22.5, 17.5, 12.5 and 7.5 fF. The sum is 60 fF, giving $50\times60/1000=3$ ps for the wire. The midpoint rule happens to be exact here because the straight line cuts equal triangles off opposite sides of each midpoint rectangle. It gives the exact **moment** of this uniform model; four lumped capacitors do not reproduce its entire waveform.

<details markdown="1">
<summary>What if we put all 25 fF at the far end instead?</summary>

Now the full wire resistance of 200 Ω carries the charge for everything. We predict $(400+200)\times25/1000=15$ ps. The two extreme placements give 10 ps and 15 ps. Their arithmetic mean, 12.5 ps, is still wrong: it would move the receiver to the middle as well. Only the distributed 20 fF belongs halfway along the wire for this calculation.

</details>

Try reducing either resistance by 20%. At what length does the wire improvement save more time than the driver improvement?

{% include dtco/experiment.html %}

<details markdown="1">
<summary>Locate the crossover and verify the moment with a segmented line</summary>

```python
from math import isclose

def moments(L, rd=400, r=2, c=0.2, load=5, n=100):
    # Ω × fF = 0.001 ps. Place each slice's capacitance at its midpoint.
    driver = rd * (load + c*L)
    wire = r*L*load + 0.5*r*c*L**2
    dx = L/n
    total = (rd + r*L)*load
    total += sum((rd + r*(i+0.5)*dx)*c*dx for i in range(n))
    assert isclose(driver + wire, total)
    return driver/1000, wire/1000

assert sum(moments(100)) == 13
assert sum(moments(200)) == 28
for L in range(1, 601):
    driver, wire = moments(L)
    if wire > driver:
        print(L, "µm: wire saving first exceeds driver saving")
        break
assert L == 377
```

At the default settings, the first whole-micrometer length beyond the crossover is 377 µm. The wire term grows faster, so on the long side of the crossing it is the wire resistance we would cut.

The comparison is between equal fractional changes in two **resistances**. A 20% increase in effective current is not a 20% resistance reduction, and a real device change may also change input capacitance. To compare process options, replace the model and remeasure under matched input and wiring conditions.

</details>

## What if the neighboring wire switches too?

A capacitor between two wires responds to their voltage **difference**. The current from A into that capacitance is $C_c\,d(V_A-V_B)/dt$. If both move together with identical slopes, that current vanishes. Hold B fixed and the load looks like $C_c$. Reverse B's slope with the same magnitude and A must supply twice that current.

{% include dtco/diagram.html panel="3" %}

These are three waveforms, not permanent multipliers. An offset in switching times changes the result. A neighbor can even disturb an otherwise quiet wire through the shared field, an example of **crosstalk**.

Supply wires pose another problem. A sustained current creates an $IR$ drop that reduces the voltage available to the circuit. Shrinking a metal cross-section raises current density at fixed current; scattering at boundaries can also raise resistivity. Temperature and current density matter for **electromigration**, the gradual redistribution of metal atoms under current stress. [Imec's interconnect study](https://www.imec-int.com/en/articles/mitigating-thermal-bottleneck-advanced-interconnects) connects the thermal and electrical constraints.

## Where would you put a 40 Ω via?

On the 100 µm line, put one additional via before the wire or immediately before the receiver. Does either position give the same first moment?

<details markdown="1">
<summary>Charge the capacitors on the far side of the via</summary>

At the beginning it adds $40\times25/1000=1$ ps. At the end it adds $40\times5/1000=0.2$ ps. The via has the same resistance in both layouts. It carries five times the charge in the first. This calculation neglects the via's own capacitance.

</details>

A real gate reacts to the waveform at its input. A long wire can delay the crossing at the receiver **and** stretch the time the voltage takes to rise through a given range. How can we predict the next gate’s delay without simulating every transistor in the path?

---
title: "DTCO 01 · Does a stronger transistor make a faster chip?"
description: "Two transistor options trade places at a load of 2 fF. The crossover explains why a current measurement alone cannot tell a circuit designer which one to use."
date: 2026-12-01 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, device-modeling, ppa]
topic: dtco
math: true
lang: en
translation_key: dtco-01
series: dtco-from-scratch
series_order: 1
dtco_id: "01"
dtco_part: I
image:
  path: /assets/img/posts/dtco/01-cover.png
  alt: "A driver discharges two parallel capacitances."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/01-mobile-cover.png
  mobile_width: 1280
  mobile_height: 916
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

A process engineer has found a way to draw more current through a transistor. At the same bias, the old test device A delivers $100\,\mu\mathrm A$ and the new device B delivers $110\,\mu\mathrm A$. A circuit designer has room for one of the two versions. Which should go in the next chip?

The same change raised the capacitance at the output from $1.0$ to $1.3\,\mathrm{fF}$. The circuit designer wants to know two things: **How long is the wire, and what is connected at the other end?** Both determine how much charge the transistor has to move.

{% include dtco/notebook.html %}

## A logic signal has to move charge

A digital wire is a conductor whose voltage represents a value. Call a voltage near the supply $V_{DD}$ high and a voltage near ground low. Suppose a transistor connects the wire to ground. To pull the voltage down, the transistor must remove charge from the wire and the devices attached to it.

The **driver** is the circuit doing the pulling. A **load** is something the driver must charge or discharge, including the gates that will read the signal. Even a perfectly insulating gate oxide allows charge to accumulate on the conducting gate. DC gate current is not the measure of that effort.

{% include dtco/diagram.html %}

Follow the top wire with a finger. Everything it joins is treated as one **node**, with one voltage measured relative to ground, our zero. For now the wire has capacitance but negligible resistance. A long, resistive wire will need several nodes. The short horizontal lines at the bottom are all the same ground, even though no wire joins them on the page.

The blue and orange pairs of plates are capacitors. The upper plates share the output voltage; the lower plates share ground. This is what *parallel* means. Raise the voltage by a small amount and each upper plate needs its own additional charge. The voltages are equal, so it is the capacitances that add.

Where do the charges go? The arrow is **conventional current** toward ground. In a metal an electron would move the other way. Adding electrons to a positively charged plate reduces its net positive charge. Nothing has to cross the receiver's oxide. Here *gate* can mean the metal electrode of a MOSFET or, in *logic gate*, an entire circuit built from several transistors. [MIT Computation Structures: CMOS][cmos]

Call the capacitance already present at the driver's output $C_i$ and that of the wire and receivers $C_L$. Treat both as constant. The circle with the arrow stands in for the transistor: as soon as we switch it on, it draws a constant current $I$ until the output falls to half the supply.

A current measured at one bias cannot tell us the current over that entire voltage swing. For a first comparison, suppose each transistor could sustain its measured current. Even with that simplification, we need one more step to predict speed.

A voltage drop of $V_{DD}/2$ requires the removal of charge $\Delta Q=(C_i+C_L)V_{DD}/2$. Since current is charge per second, the time is

$$
t_{1/2}=\frac{\Delta Q}{I}
=\frac{(C_i+C_L)V_{DD}}{2I}.
$$

Why stop halfway? A falling waveform may spend a long time approaching ground. Even an ideal resistor discharging a capacitor gives an exponential that never quite reaches 0. We need a reproducible landmark. Half supply is a convenient choice for comparing edges, not a claim that the next gate switches there. Change the landmark and, for a real transistor, the ranking may change too. [MIT 6.012: inverter delay][delay]

This is a discharge time. To measure the delay through a logic gate we also have to say **when the input told the driver to switch**. For this first experiment we start the clock as soon as the current turns on.

## Which driver gets to the same voltage first?

Let $V_{DD}=0.8\,\mathrm V$. At a load of $1\,\mathrm{fF}$, A must remove $0.8\,\mathrm{fC}$; B must remove $0.92\,\mathrm{fC}$. B removes charge 10% faster but has 15% more charge to remove. A reaches half supply first.

{% include dtco/diagram.html panel="3" %}

Read across at $0.4\,\mathrm V$. The magnitude of each slope is current divided by **total** capacitance. At the light load, A has less current but its voltage falls faster. Calculate the crossing times to see how small the difference is.

| Added load | A: time to half supply | B: time to half supply |
|:--|--:|--:|
| 1 fF | 8.00 ps | 8.36 ps |
| 2 fF | 12.00 ps | 12.00 ps |
| 5 fF | 24.00 ps | 22.91 ps |

At the larger load the extra internal capacitance is a small part of the total. B's extra current is now worth the cost. The supply, transistors and voltage target have not changed. Only the job has.

<details markdown="1">
<summary>From femtofarads to picoseconds, and a trap in averaging current</summary>

A farad is the capacitance that requires a coulomb for a 1 volt change. A microampere is a microcoulomb per second. Thus

$$
\begin{aligned}
1\,\mathrm{fF}\cdot 1\,\mathrm V&=10^{-15}\,\mathrm C,\\
\frac{1\,\mathrm{fC}}{1\,\mu\mathrm A}&=10^{-9}\,\mathrm s\\
&=1000\,\mathrm{ps}.
\end{aligned}
$$

For A, $1000(0.8/100)=8\,\mathrm{ps}$. Keep its total $2\,\mathrm{fF}$, but let the current drop from $100$ to $50\,\mu\mathrm A$ when the output reaches $0.6\,\mathrm V$, halfway from the starting voltage to the measurement point. Each interval removes the same $0.4\,\mathrm{fC}$.

{% include dtco/diagram.html panel="4" %}

The intervals take $4$ and $8\,\mathrm{ps}$. Using the arithmetic mean of the two currents would give $10.67\,\mathrm{ps}$ instead of $12\,\mathrm{ps}$. The weaker current flows for longer. For equal charge increments the effective current is the **harmonic mean**, $2/(1/I_1+1/I_2)$. For a continuous positive current that depends only on output voltage, the same addition of small times gives

$$
t_{1/2}=\int_{V_{DD}/2}^{V_{DD}}\frac{C_i+C_L}{I(V)}\,dV .
$$

The lower voltage comes first in the integral because we took the magnitude of the charge removed. When the input changes too, the same output voltage can occur at different gate biases and hence at different currents.

</details>

{% include dtco/experiment.html %}

<details markdown="1">
<summary>Calculate the crossover, including the cases where there isn't one</summary>

Set the two times equal and eliminate the common voltage factor:

$$
C_L^\star=\frac{I_A C_{iB}-I_B C_{iA}}{I_B-I_A}.
$$

The expression gives $2\,\mathrm{fF}$ here. It describes a realizable tie only for a nonnegative load. If the currents match, the two lines are parallel; then the smaller internal capacitance wins at every load unless both lines coincide. The intercept of each line measures the time spent discharging the driver's own capacitance. Its slope measures the cost of each additional unit of load.

```python
V = 0.8
def ps(ci_fF, load_fF, current_uA):
    # fF × V / µA gives ns; convert to ps.
    return 1000 * (ci_fF + load_fF) * V / (2 * current_uA)

for load in (1, 2, 5):
    a, b = ps(1, load, 100), ps(1.3, load, 110)
    print(f"{load} fF: {a:.2f} ps vs {b:.2f} ps")
assert abs(ps(1, 2, 100) - ps(1.3, 2, 110)) < 1e-12
```

</details>

## Who gets to choose the load?

Suppose a small logic gate drives one nearby receiver. The same gate elsewhere drives several receivers through a long metal wire. A designer can split that job using a **buffer**, an extra circuit that receives the signal and drives the next segment. Now the original gate sees a different load. The buffer costs time, energy and space. Choosing the transistor first and the wiring later can miss a better combination.

{% include dtco/diagram.html panel="2" %}

Put numbers on the drawing. Let each of the three receiver inputs contribute $1\,\mathrm{fF}$ and the wire $2\,\mathrm{fF}$. That is the heavy case in the table. Now put a buffer close enough that the short wire and its input together cost just $1\,\mathrm{fF}$. A becomes the faster **first** driver. Should we add the buffer?

The original best time was $22.91\,\mathrm{ps}$. With A the first section takes $8.00\,\mathrm{ps}$. That leaves less than $14.91\,\mathrm{ps}$ for the buffer to beat the original. We can add the two times in this simplified comparison if the buffer starts driving at the first crossing and the second time includes everything from that crossing to the receiver crossing. A buffer that takes $16\,\mathrm{ps}$ loses, even though the first wire looks much faster.

A **pin** is a place where another wire can connect to the circuit. A **contact** connects a device terminal to local wiring. Even if the transistor fits, can a wire reach the pin without passing too close to a different signal?

{% include dtco/diagram.html panel="5" %}

This is a **design–technology co-optimization (DTCO)** problem. The process team could change contact geometry or develop a process that permits closer spacing. The design team could move the pin. Either change might allow a direct route. A detour adds load, and thus delay. In a circuit that must deliver a result by the next tick of a periodic timing signal, the **clock**, that delay can make the difference between a working design and a missed deadline.

A *standard cell* is a reusable layout for a small logic function. A *block* is an interconnected collection of cells that performs a larger task. Reducing the area of each cell helps only to the extent that the block can still be wired. Consider moving power connections away from the routing space used by signals. The benefit can come from where the remaining wires fit, even without an increase in transistor current. [imec: cell scaling and system integration][imec]

## What would count as a win?

For the same useful computation, **PPA** asks three different questions. *Power*: how much energy per second at a stated workload and operating point? *Performance*: how many results per second, or how long until a result is ready? *Area*: how much silicon does the implemented circuit occupy? A smaller discharge time on one wire answers none of these in full.

A useful comparison starts with two runs. First, keep the connections and placement fixed where both options allow it. This isolates what the technology change does to that implementation. Then let each design change under the same requirements and comparable optimization effort. This asks what an engineer could deliver. A design that becomes illegal under the new rules belongs in the report as an infeasible case.

At a larger scale, one might move a memory array onto a separate die and change the interface to the logic. Choosing the system partition and the technologies together is a question of **system–technology co-optimization (STCO)**. The distinction is the set of decisions being made, not a new equation for delay. [imec: a 3D technology toolbox][imec]

## A decision to make

A wire alternates between two jobs: a light load of $1\,\mathrm{fF}$ in one configuration and a heavy load of $5\,\mathrm{fF}$ in another. Both must work.

<details markdown="1">
<summary>Which option minimizes the worst discharge time? What if two different gates can be used?</summary>

The heavy load sets the worst time for each option. B reduces it from $24.00$ to $22.91\,\mathrm{ps}$. If the jobs instead belong to separate gates and both variants are available, A is faster for the light load. That substitution does not further reduce the worst time. To decide whether stocking both variants is worthwhile, we still need their energy, footprint and implementation costs.

</details>

The stopwatch started as soon as we turned the transistor on. In a logic circuit it is the voltage from the preceding gate that turns it on. What happens if that voltage is somewhere between low and high?

[cmos]: https://computationstructures.org/notes/cmos/notes.html
[delay]: https://ocw.mit.edu/courses/6-012-microelectronic-devices-and-circuits-fall-2009/c5d77f1bbdd91687cf4173d3de2c6574_MIT6_012F09_lec15_cmos.pdf

[imec]: https://www.imec-int.com/en/imec-magazine/imec-magazine-july-2019/a-3d-technology-toolbox-in-support-of-system-technology-co-optimization

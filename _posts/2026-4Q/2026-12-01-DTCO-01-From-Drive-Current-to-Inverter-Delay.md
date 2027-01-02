---
title: "DTCO 01 - When does a stronger transistor make a faster circuit?"
description: "Two devices trade places as the load changes. Follow the charge through a CMOS inverter to find out why even the timing of the next gate can change the answer."
date: 2026-11-17 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, device-modeling, ppa, cmos, inverter, spice, capacitance]
topic: dtco
math: true
lang: en
translation_key: dtco-01
series: dtco-from-scratch
series_order: 1
dtco_id: "01"
dtco_units: ["01-Drive-Current-and-Load","02-CMOS-Inverter","03-Effective-Current","04-Terminal-Charge"]
image:
  path: /assets/img/posts/dtco/01-cover.png
  alt: "A driver discharges two parallel capacitances."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/01-mobile-cover.png
  mobile_width: 1280
  mobile_height: 964
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

The device team has two versions of an NMOS. At the same gate bias and the same drain bias, A conducts $100\,\mu\mathrm A$ and B conducts $110\,\mu\mathrm A$. There is room for either one. Pulling a voltage down takes charge off a wire. If both transistors have to remove the same charge and B maintains its higher current, B will finish first. Why not use it everywhere a voltage must fall quickly?

But the change that raised the current also increased the capacitance at the output from $1.0$ to $1.3\,\mathrm{fF}$. B now has to remove more charge for the same drop in voltage. The answer depends on how much of that work comes from the transistor itself and how much comes from the circuit beside it.

Suppose the wire is long. A stronger transistor may help, but so might placing the receiver closer. Shorten that wire and the stronger transistor may no longer save any time. Choosing the device technology and the circuit design together is **design-technology co-optimization (DTCO)**.

{% include dtco/notebook.html %}

## Current, charge and the load on a wire
{: #unit-01 }

Imagine a switch that enables a row of circuits. Its control wire is initially at the supply voltage. To disable the row, we turn on an NMOS between the wire and ground. Its source is at ground and its drain is on the wire. The question is how long the receiver at the other end still sees the old signal.

In digital logic, **high** and **low** describe ranges of voltage near the supply $V_{DD}$ and ground. For this signal, high means enabled and low means disabled. The wire voltage cannot jump between them: the charge on the wire and on the electrodes connected to it has to change.

The circuit that changes the wire voltage is the **driver**. The wire and the inputs connected to it form its external **load**. The next MOSFET's gate draws essentially no steady current in this example. Yet changing its voltage requires moving charge onto or off the gate electrode through the wire. The driver must supply or remove that charge.

{% include dtco/diagram.html unit="01" %}

Follow the top wire with a finger. Everything it joins is treated as one **node**, with one voltage measured relative to ground, our zero. For now the wire has capacitance but negligible resistance. A long, resistive wire will need several nodes. The short horizontal lines at the bottom are all the same ground, even though no wire joins them on the page.

The blue and orange pairs of plates are capacitors. The upper plates share the output voltage; the lower plates share ground. This is what *parallel* means. Raise the voltage by a small amount and each upper plate needs its own additional charge. The voltages are equal, so it is the capacitances that add.

Where do the charges go? The arrow is **conventional current** toward ground. In a metal an electron would move the other way. Adding electrons to a positively charged plate reduces its net positive charge. Nothing has to cross the receiver's oxide. Here *gate* can mean the metal electrode of a MOSFET or, in *logic gate*, an entire circuit built from several transistors. [MIT Computation Structures: CMOS][cmos]

Call the capacitance already present at the driver's output $C_i$ and that of the wire and receivers $C_L$. Treat both as constant. The circle with the arrow stands in for the transistor: as soon as we switch it on, it draws a constant current $I$ until the output falls to half the supply.

This assumption gives B a current advantage throughout the discharge. Does that guarantee B reaches half supply first? Compare the charge each device must remove to reach the same voltage.

A voltage drop of $V_{DD}/2$ requires the removal of charge $\Delta Q=(C_i+C_L)V_{DD}/2$. Since current is charge per second, the time is

$$
t_{1/2}=\frac{\Delta Q}{I}
=\frac{(C_i+C_L)V_{DD}}{2I}.
$$

Why stop halfway? A falling waveform may spend a long time approaching ground. Even an ideal resistor discharging a capacitor gives an exponential that never quite reaches 0. We need a reproducible landmark. Half supply is a convenient choice for comparing edges, not a claim that the next gate switches there. Change the landmark and, for a real transistor, the ranking may change too. [MIT 6.012: inverter delay][delay]

This is a discharge time. To measure the delay through a logic gate we also have to say **when the input told the driver to switch**. For this first experiment we start the clock as soon as the current turns on.

### Which driver gets to the same voltage first?

Let $V_{DD}=0.8\,\mathrm V$. At a load of $1\,\mathrm{fF}$, A must remove $0.8\,\mathrm{fC}$; B must remove $0.92\,\mathrm{fC}$. B removes charge 10% faster but has 15% more charge to remove. A reaches half supply first.

{% include dtco/diagram.html unit="01" panel="3" %}

Read across at $0.4\,\mathrm V$. The magnitude of each slope is current divided by **total** capacitance. At the light load, A has less current but its voltage falls faster. Calculate the crossing times to see how small the difference is.

| Added load | A: time to half supply | B: time to half supply |
|:--|--:|--:|
| 1 fF | 8.00 ps | 8.36 ps |
| 2 fF | 12.00 ps | 12.00 ps |
| 5 fF | 24.00 ps | 22.91 ps |

At the larger load the extra internal capacitance is a small part of the total. B's extra current is now worth the cost. The supply, transistors and voltage target have not changed. Only the job has.

In the experiment, change only the load first. The dots move along the two lines. Now hold the load fixed and raise B's internal capacitance. B needs more time at every load, so its line shifts up. Raising B's current instead makes the line less steep. Watch where the time difference changes sign.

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

{% include dtco/diagram.html unit="01" panel="4" %}

The intervals take $4$ and $8\,\mathrm{ps}$. Using the arithmetic mean of the two currents would give $10.67\,\mathrm{ps}$ instead of $12\,\mathrm{ps}$. The weaker current flows for longer. For equal charge increments the effective current is the **harmonic mean**, $2/(1/I_1+1/I_2)$. For a continuous positive current that depends only on output voltage, the same addition of small times gives

$$
t_{1/2}=\int_{V_{DD}/2}^{V_{DD}}\frac{C_i+C_L}{I(V)}\,dV .
$$

The lower voltage comes first in the integral because we took the magnitude of the charge removed. When the input changes too, the same output voltage can occur at different gate biases and hence at different currents.

</details>

{% include dtco/experiment.html lab="01" %}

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

### Who gets to choose the load?

Suppose a small logic gate drives one nearby receiver. The same gate elsewhere drives several receivers through a long metal wire. A designer can split that job using a **buffer**, an extra circuit that receives the signal and drives the next segment. Now the original gate sees a different load. The buffer costs time, energy and space. Choosing the transistor first and the wiring later can miss a better combination.

{% include dtco/diagram.html unit="01" panel="2" %}

Put numbers on the drawing. Let each of the three receiver inputs contribute $1\,\mathrm{fF}$ and the wire $2\,\mathrm{fF}$. That is the heavy case in the table. Now put a buffer close enough that the short wire and its input together cost just $1\,\mathrm{fF}$. A becomes the faster **first** driver. Should we add the buffer?

The original best time was $22.91\,\mathrm{ps}$. With A the first section takes $8.00\,\mathrm{ps}$. That leaves less than $14.91\,\mathrm{ps}$ for the buffer to beat the original. We can add the two times in this simplified comparison if the buffer starts driving at the first crossing and the second time includes everything from that crossing to the receiver crossing. A buffer that takes $16\,\mathrm{ps}$ loses, even though the first wire looks much faster.

A **pin** is where an external wire can connect to a circuit. A **contact** connects a device terminal to local wiring. The terminals that must be electrically connected form a **net**. Is it enough for wires on different nets simply not to touch?

Connect the wide upper pad to the lower pin in the drawing. Assume one metal layer that allows both horizontal and vertical runs. Vertical wires follow the dashed guides, called **tracks**. The upper pad spans two tracks, so we can start on either one.

{% include dtco/diagram.html unit="01" panel="5" %}

In (a), dropping straight down toward the pin leaves less than the required gap to the brown wire. Start on the right track instead, pass the obstacle, then jog one track left. In (b), moving only the lower pin eliminates that jog. If the track pitch is $p$, the route between the two terminal center levels shrinks from $6p$ to $5p$.

A shorter wire of the same cross section and material has less resistance. Delay need not fall in proportion: coupling to nearby wires can change, and moving the pin may lengthen the wiring inside the circuit. Whether the design team moves the pin or the process team changes a contact structure, count the wiring on both sides.

A **standard cell** is a reusable physical implementation of a small logic function. Connect many cells to perform a larger task and we have a **block**. Shrinking every cell does not help much if the wiring still takes up the same area. Conversely, moving power connections can free space for signal wires without changing the current of any transistor. [imec: cell scaling and system integration][imec]

<details markdown="1">
<summary>How would we judge a whole chip rather than one wire? PPA and STCO</summary>

For the same useful computation, **PPA** asks three different questions. *Power*: how much energy per second at a stated workload and operating point? *Performance*: how many results per second, or how long until a result is ready? *Area*: how much silicon does the implemented circuit occupy? A smaller discharge time on one wire answers none of these in full.

A useful comparison starts with two runs. First, keep the connections and placement fixed where both options allow it. This isolates what the technology change does to that implementation. Then let each design change under the same requirements and comparable optimization effort. This asks what an engineer could deliver. A design that becomes illegal under the new rules belongs in the report as an infeasible case.

At a larger scale, one might move a memory array onto a separate die and change the interface to the logic. Choosing the system partition and the technologies together is a question of **system-technology co-optimization (STCO)**. The distinction is the set of decisions being made, not a new equation for delay. [imec: a 3D technology toolbox][imec]

</details>

**Try it.**

A wire alternates between two jobs: a light load of $1\,\mathrm{fF}$ in one configuration and a heavy load of $5\,\mathrm{fF}$ in another. Both must work.

<details markdown="1">
<summary>Which option minimizes the worst discharge time? What if two different gates can be used?</summary>

The heavy load sets the worst time for each option. B reduces it from $24.00$ to $22.91\,\mathrm{ps}$. If the jobs instead belong to separate gates and both variants are available, A is faster for the light load. That substitution does not further reduce the worst time. To decide whether stocking both variants is worthwhile, we still need their energy, footprint and implementation costs.

</details>

There is a catch in the word “work.” The calculation tells us when the wire reaches half supply. It cannot say whether the circuit at the far end already sees a low. To find out we need to connect a receiver.

[cmos]: https://computationstructures.org/notes/cmos/notes.html
[delay]: https://ocw.mit.edu/courses/6-012-microelectronic-devices-and-circuits-fall-2009/c5d77f1bbdd91687cf4173d3de2c6574_MIT6_012F09_lec15_cmos.pdf

[imec]: https://www.imec-int.com/en/imec-magazine/imec-magazine-july-2019/a-3d-technology-toolbox-in-support-of-system-technology-co-optimization

## How an inverter reads a voltage
{: #unit-02 }

The simplest receiver we can build with both kinds of MOSFET is an **inverter**. It should give a low output for a high input, and a high output for a low input. What happens if the wire does not deliver the full supply voltage?

Take a receiver powered by $0.8\,\mathrm V$ and use an adjustable voltage source to hold its input at $0.65\,\mathrm V$. We can find out what the receiver does with that imperfect high without yet having to model the wire or the gate that produced it.

### One input, two paths for current

Our first circuit only discharged a wire. Turn off its NMOS and there is no path to charge the wire again. A capacitor could keep its old voltage even though the input has changed. This is why we add a second transistor.

In complementary MOS (CMOS), a PMOS connects the output to the positive supply and an NMOS connects it to ground. Their gate electrodes share the input; their drains meet at the output. Each body is tied to its own source here. We neglect leakage and assume the next input draws no steady current.

{% include dtco/diagram.html unit="02" %}

At $V_{in}=0$, the NMOS has a gate-to-source voltage of 0 V. The PMOS has a source-to-gate voltage of $0.8\,\mathrm V$. As long as the output sits below the supply, the PMOS supplies current to charge it. When the output reaches the supply, there is no voltage left across the PMOS channel. It can be **on** and carry **0 A**. With the input at the supply, the PMOS turns off and the NMOS discharges the output. At ground, the NMOS is still on but the current has stopped.

{% include dtco/diagram.html unit="02" panel="3" %}

Compare the outer columns first. The input voltage controls **which channel forms**. The output voltage helps determine **how much current flows** through that channel. In particular, the input source does not supply the charge that raises the output. That charge arrives through the PMOS from the supply. This is why a logic gate can drive several more gates without drawing their charging current through its own input.

### What if neither transistor is off?

Hold the input at $0.4\,\mathrm V$ and use a threshold magnitude of $0.25\,\mathrm V$ for both transistors. Both channels form. Count $I_p$ entering the output and $I_n$ leaving it as positive magnitudes. In a short interval $dt$, the PMOS delivers $I_p\,dt$ of charge and the NMOS removes $I_n\,dt$. The difference has to appear on the output capacitor. Divide by the interval and take the limit. This is **Kirchhoff's current law (KCL)** at the output:

$$
C_L\frac{dV_{out}}{dt}=I_p-I_n .
$$

Here $C_L$ denotes **all** the constant capacitance at the output, including the part we counted separately as $C_i$ when comparing drivers. The current difference is the rate at which charge accumulates on that capacitance. When $I_p=I_n$, the output stops moving. But if the currents start out unequal, what makes them converge?

Keep the input fixed and imagine briefly touching the output to a voltage source, then disconnecting that source. Start low. The NMOS has very little drain voltage to work with; the PMOS has almost the entire supply across it. Start high and the situation reverses. The graph shows the current **left over** after subtracting one from the other.

{% include dtco/diagram.html unit="02" panel="4" %}

Take a $5\,\mathrm{fF}$ load and devices with equal current strength at corresponding biases. This can require different widths because electron and hole mobilities differ. Using the model below at an output of $0.10\,\mathrm V$, about $11.64\,\mu\mathrm A$ enters and $10.05\,\mu\mathrm A$ leaves. Divide the difference by the capacitance: the output initially rises at about $0.32\,\mathrm{mV/ps}$. At $0.70\,\mathrm V$ the rate has the opposite sign. Do not extrapolate either rate all the way to the middle. The currents change as the voltage moves.

At $0.40\,\mathrm V$ each channel carries $11.475\,\mu\mathrm A$. The capacitor draws zero net current but the power supply still delivers $0.8\times11.475=9.18\,\mu\mathrm W$. Holding a CMOS input in the middle can be costly even when nothing is switching.

### Find one intersection, then repeat

For a fixed input, plot each transistor's current against a range of possible outputs. The new plot has two curves instead of one. Where they intersect, their difference is 0, just as it was at the red dot above. Read the **horizontal** coordinate of that intersection. It is the steady output voltage.

Now look at the plot of output versus input. Put the input voltage on the horizontal axis and the output you just found on the **vertical** axis. Repeat for each input to obtain the **voltage transfer characteristic** (VTC). Each point describes a separate experiment in which the circuit has had time to settle.

Here is a different experiment. This time change the **input** instead of disturbing the output. Keep the PMOS/NMOS strength ratio at unity. Try $0.395$, $0.400$ and $0.405\,\mathrm V$. The settled outputs are about $0.694$, $0.400$ and $0.106\,\mathrm V$. How can a stable output be so sensitive?

Disturb the output with the input fixed and the circuit drives the output back. Change the input and the circuit settles at a **different** output. Near the middle, both devices are in saturation. The currents respond strongly to a change in gate voltage but only weakly to a change in drain voltage. It can take a large change in drain voltage to make the two currents match again.

In the current plot, β sets the strength of a transistor at a given bias. The strength slider varies only the PMOS coefficient relative to the NMOS. Keep the input at the middle setting and increase the ratio. At the old output voltage more current now enters than leaves. The capacitor charges until the curves meet at a higher output voltage. This time the entire transfer curve changes.

{% include dtco/experiment.html lab="02" %}

<details markdown="1">
<summary>The transistor equations, the balance point and a short DC solver</summary>

Use a long-channel square-law model. Let $u$ be gate overdrive and $v$ the nonnegative voltage along the channel. For NMOS use $u=V_{in}-V_{tn}$ and $v=V_{out}$; for PMOS use $u=V_{DD}-V_{in}-\lvert V_{tp}\rvert$ and $v=V_{DD}-V_{out}$. The current magnitude is

$$
\begin{gathered}
I=\beta(1+\lambda v)\,F,\\
F=\begin{cases}
0 & u\leq 0,\\
uv-v^2/2 & 0\leq v<u,\\
u^2/2 & v\geq u>0 .
\end{cases}
\end{gathered}
$$

Here $\beta$ combines mobility, oxide capacitance per area and width divided by length. A small $\lambda$ gives the saturation curves a finite slope. Setting it to 0 can leave a whole interval of balanced outputs at the symmetric input. We omit subthreshold leakage and use $\beta=1\,\mathrm{mA/V^2}$ and $\lambda=0.05\,\mathrm{V^{-1}}$ for both devices. [MIT 6.012: digital circuits][mit], [ngspice: MOS level 1][spice]

For example, the middle column gives $u=0.15\,\mathrm V$ for both transistors. At the symmetric output both have $v=0.40\,\mathrm V$, so each is in saturation. In microamperes the answer is $1000(0.15^2/2)(1+0.05\times0.40)=11.475$. At low output the NMOS moves into the middle branch instead.

The code repeatedly halves the possible output interval. If the trial point would charge the capacitor, keep the upper half. Otherwise keep the lower half. This works because the net charging current decreases with trial voltage here. It is a **DC** calculation: the loop counter is not time.

```python
def current(u, v, beta=1000):  # V, V, µA/V² -> µA
    d = min(max(u, 0), v)
    return beta * (u*d - d*d/2) * (1 + 0.05*v)

def out(x):
    lo, hi = 0., 0.8
    for _ in range(60):
        y = (lo+hi)/2
        if current(0.8-x-0.25, 0.8-y) > current(x-0.25, y):
            lo = y  # a net inflow would raise this trial voltage
        else:
            hi = y
    return (lo+hi)/2

for x in (0.15, 0.4, 0.65):
    print(x, round(out(x), 5))
assert abs(out(0.4)-0.4) < 1e-10
```

</details>

### How far can the voltage drift?

The MOS threshold belongs to one transistor. The inverter's **switching point** $V_M$ is the input for which $V_{out}=V_{in}$. Look for the intersection of the VTC with the diagonal, not the intersection of the current curves. A stronger PMOS raises the output at the old switching point. It takes a higher input to bring the output back onto the diagonal, even though neither transistor's threshold changed.

We could use $V_M$ as a dividing line: below it the output voltage exceeds the input voltage, and above it the opposite holds. But if we feed that output to another inverter, will a small error in the original input shrink or grow along the way? Near the steep part of the VTC a tiny difference at the input makes a large difference at the output. On the flat parts, it takes a large input change to move the output at all.

{% include dtco/diagram.html unit="02" panel="2" %}

The slope tells us how much an input error changes the output. For instance, a slope of −1 means that a small upward error produces an equally large downward error, to first order. A flatter curve attenuates the error; a steeper one amplifies it.

For a smooth inverter VTC like this one, take the two points where the slope is $-1$. Call their input coordinates $V_{IL}$ and $V_{IH}$ in increasing order. Below the first or above the second, small voltage errors shrink in magnitude through this gate. In between, they can grow. The interval in between is not a third logic value. We make no digital guarantee there. [MIT 6.012: noise margins][nm]

<details markdown="1">
<summary>From a slope to a DC noise budget</summary>

{% include dtco/diagram.html unit="02" panel="5" %}

Connect two identical inverters. Compare the highest voltage the first can produce as a low with the highest voltage the second accepts as a low. The difference is the low **noise margin**. For a high, reverse the question: how much voltage can the weakest high output lose before the receiver stops recognizing a high?

Use the worst output within each accepted input range. For a decreasing VTC $F$, these are $V_{OH}=F(V_{IL})$ and $V_{OL}=F(V_{IH})$. An identical receiver allows

$$
\begin{aligned}
NM_L&=V_{IL}-V_{OL},\\
NM_H&=V_{OH}-V_{IH}.
\end{aligned}
$$

Numerically, $V_{IL}\simeq0.361\,\mathrm V$ and $V_{IH}\simeq0.439\,\mathrm V$. The corresponding worst high and low are $0.763$ and $0.037\,\mathrm V$. Each margin is about $0.324\,\mathrm V$. To reproduce the two slopes, approximate the derivative by a symmetric difference and search each half of the input range separately for a slope of −1.

```python
def current(u, v, beta=1000):  # V, V, µA/V² -> µA
    d = min(max(u, 0), v)
    return beta * (u*d - d*d/2) * (1 + 0.05*v)

def out(x):
    lo, hi = 0., 0.8
    for _ in range(60):
        y = (lo+hi)/2
        if current(0.8-x-0.25, 0.8-y) > current(x-0.25, y):
            lo = y  # a net inflow would raise this trial voltage
        else:
            hi = y
    return (lo+hi)/2

def slope(x, h=1e-6):
    return (out(x+h) - out(x-h)) / (2*h)

def edge(lo, hi):
    for _ in range(45):
        mid = (lo+hi)/2
        if (slope(lo) < -1) == (slope(mid) < -1):
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2

vil, vih = edge(.01, .4), edge(.4, .79)
print(round(vil-out(vih), 4), round(out(vil)-vih, 4))
assert abs(vil-out(vih) - 0.32350652) < 1e-7
```

A low output could be as high as $V_{OL}$ before noise. Add $NM_L$ and it is just at the receiver's low limit. For a high output, subtract $NM_H$. These are static margins for this pair. They do not tell us the response to a short pulse or guarantee operation across manufacturing and temperature variation.

</details>

### What does the next gate see?

At $0.65\,\mathrm V$, the PMOS source-to-gate voltage is only $0.15\,\mathrm V$. In our model it is off. The NMOS discharges the output to ground. A second identical inverter gives a full $0.8\,\mathrm V$ again. These gates **restore** the imperfect signal.

<details markdown="1">
<summary>Would doubling the load change the final voltage? What changes first?</summary>

A pure capacitor draws no DC current, so the same current intersection sets the final voltage. At a given input and output the same net current now changes the voltage half as fast. With a moving input, however, the circuit will visit different pairs of voltages. That is why the next experiment records both waveforms.

</details>

Now imagine recording the voltage on a second instrument instead of waiting for the output to settle. At the instant the input reaches half supply, does the output have time to reach the value on the VTC?

[mit]: https://ocw.mit.edu/courses/6-012-microelectronic-devices-and-circuits-spring-2009/118cfea55bd035e209c3bbc649698326_MIT6_012S09_lec12.pdf
[nm]: https://live.ocw.mit.edu/courses/6-012-microelectronic-devices-and-circuits-spring-2009/645f8389cfdb1018da932ff15110edd0_MIT6_012S09_rec12.pdf
[spice]: https://ngspice.sourceforge.io/docs.html

## Which current determines the delay?
{: #unit-03 }

Make two copies of the same inverter. On the first, stop the input ramp at half supply and wait. On the second, let the ramp continue and take a snapshot as it passes the same voltage. Both NMOS gates have the same voltage at the comparison point. Their drains can be at very different voltages.

The difference matters because the drain voltage appears in the current law. The familiar DC test with both gate and drain at the supply measures a useful property of a transistor. To see how much it tells us about a circuit, we will need a delay measurement on that second copy.

### Measuring one transition on two wires

Return to the inverter with the same two matched devices, a $0.8\,\mathrm V$ supply and a $5\,\mathrm{fF}$ output capacitor. Start with the input at ground and the output at the supply. Raise the input at a constant rate, reaching the supply after $20\,\mathrm{ps}$. Then hold it there. Call the start of this **ramp** time zero.

At first the PMOS is on but there is no voltage across its channel. The NMOS begins to conduct as the input passes $0.25\,\mathrm V$. As the output falls the PMOS can supply some current too. Only the **difference** discharges the load. Once the input passes $0.55\,\mathrm V$ our model turns the PMOS off. The drain voltage keeps falling and eventually the NMOS current falls with it.

{% include dtco/diagram.html unit="03" %}

Pick the time $t_i$ when the input crosses half supply, and $t_o$ when the output crosses half supply. The output goes from high to low, hence the name $t_{PHL}=t_o-t_i$. The opposite transition gives $t_{PLH}$. A spec may use their mean or the slower edge. The time it takes **one** signal to go between two thresholds is a different quantity, the transition time or **slew**. On a linear 20 ps full ramp, 10-90% takes 16 ps and 20-80% takes 12 ps.

On this trace the input reaches its midpoint at $10\,\mathrm{ps}$ and the output at about $28.40\,\mathrm{ps}$. We report the difference, $18.40\,\mathrm{ps}$. If we waited another $50\,\mathrm{ps}$ before starting the input, both readings would move by that much but the delay would stay the same.

### What happened to the charge between the two marks?

Turn a current trace into a charge measurement. Slice the shaded region below into thin strips. Each strip has height $I_n-I_p$ and width $dt$, so its area is the net charge removed in that time. Integrating the node equation gives the same amount from the voltage drop:

$$
\begin{aligned}
&C_L[V_{out}(t_i)-V_{DD}/2]\\
&\quad=\int_{t_i}^{t_o}(I_n-I_p)\,dt.
\end{aligned}
$$

{% include dtco/diagram.html unit="03" panel="3" %}

At the input midpoint the output is still about $0.7972\,\mathrm V$. At that same input, holding the voltage fixed and waiting for the matched inverter to settle would give just $0.4\,\mathrm V$. The capacitor still holds most of its initial charge because there has been so little time for current to flow.

Start the integral at the input midpoint, not when the NMOS turns on. Of the $2\,\mathrm{fC}$ needed to go from the supply to half supply, about $0.014\,\mathrm{fC}$ has already left. The shaded area is the remaining $1.986\,\mathrm{fC}$.

For $t_o>t_i$, imagine replacing that irregular area by a rectangle with the same width and area. Its height is the **time average of the net current during the delay**. At this load it is about $1000(1.986/18.40)=108\,\mu\mathrm A$. Dividing the remaining charge by this average recovers the delay exactly. It does not predict it: we already needed the waveform to draw the rectangle.

Keep the load fixed and stretch the input ramp in the experiment. Even before the input reaches half supply, the NMOS can start discharging the output. The left edge of the shaded area marks the start of the delay measurement, not the start of conduction.

### Can we avoid simulating the whole edge?

The test called $I_{on}$ here uses $V_{GS}=V_{DS}=V_{DD}$. On the other hand, near $t_i$ the gate voltage is moderate and the drain voltage may still be high. Near $t_o$ the drain voltage is moderate and the gate voltage may be high. [Na and colleagues][na] proposed sampling two such biases for the NMOS:

$$
\begin{aligned}
I_L&=I_D(V_{DD}/2,V_{DD}),\\
I_H&=I_D(V_{DD},V_{DD}/2),
\end{aligned}
$$

$$
I_{\mathrm{eff}}=(I_L+I_H)/2 .
$$

Arguments are in the order $(V_{GS},V_{DS})$. With the previous square-law model and $V_{DD}=0.8\,\mathrm V$, we get $11.7$ and $142.8\,\mu\mathrm A$, hence $77.25\,\mu\mathrm A$. These are **fixed bias probes**. The waveform need not pass through either one.

{% include dtco/diagram.html unit="03" panel="2" %}

The horizontal axis is **gate voltage, not time**. Each point on the dashed VTC comes from a separate DC solution. By contrast, the blue curve pairs the gate and drain voltages at each instant of a single transition. Follow it to the right edge. Once the gate reaches $0.8$ V, it stays there, but the load capacitor is still discharging. Only the drain voltage changes, so the path continues straight down.

The blue curve in this figure uses a slower ramp than the first timing plot. It gives the capacitor more time to discharge before the input finishes rising. Try changing just the ramp in the experiment below. Neither the dashed curve nor the two fixed test biases should move.

<details markdown="1">
<summary>Evaluate the probes and test the averaging assumption</summary>

At the first point the overdrive is $0.40-0.25=0.15\,\mathrm V$. Since the drain voltage exceeds the overdrive, use the saturation branch from the inverter model. At the second point the overdrive is $0.55\,\mathrm V$, above the drain voltage; use the linear branch. In microamperes,

$$
\begin{aligned}
I_L&=1000(0.15^2/2)\\
&\quad\times(1+0.05\cdot0.8),\\
I_H&=1000\left(0.55\cdot0.4-\frac{0.4^2}{2}\right)\\
&\quad\times(1+0.05\cdot0.4).
\end{aligned}
$$

The net current includes the opposing PMOS current, and the trace is curved. With a very fast rising input, the gate spends almost the entire measured interval near full supply. Equal weighting then gives the low-gate reading far too much influence.

</details>

Why take the mean at all? If the net current ran **linearly in time** from the first reading to the second, the area under it would be a trapezoid with that mean height. Compare the two calculations for the same $5\,\mathrm{fF}$ load and $20\,\mathrm{ps}$ ramp:

| Current used | Charge (fC) | Average (µA) | Delay (ps) |
|:--|--:|--:|--:|
| Two DC probes | 2.000 | 77.25 | 25.89 |
| Net current between crossings | 1.986 | ≈108 | 18.40 |

Divide charge by current and multiply by $1000$ to get ps in these units. The charge estimates differ by less than $1\%$. Most of the discrepancy here comes from the **current**. Stretch the ramp. The top of the red rectangle moves past the purple line even though the DC readings stay fixed. A two-point metric needs calibration against delays over the input range of interest.

{% include dtco/experiment.html lab="03" %}

### Change the input, keep the device

Here is $t_{PHL}$ in ps from [ngspice][ng], a circuit simulator. Each row changes **only** the input transition time compared with the other rows at that load.

| Full input ramp | 2 fF | 5 fF | 10 fF |
|:--|--:|--:|--:|
| 2 ps | 5.73 | 13.51 | 26.47 |
| 20 ps | 10.63 | 18.40 | 31.35 |
| 80 ps | 21.70 | 34.10 | 47.70 |

{% include dtco/diagram.html unit="03" panel="4" %}

At the middle load the two probes would give the same $25.89\,\mathrm{ps}$ estimate for every row. The estimate goes from **too long** to **too short**. This is not a fixed offset we could repair by subtracting a few picoseconds.

In the $80\,\mathrm{ps}$ case the input reaches halfway at $40\,\mathrm{ps}$. The output follows at about $74.10\,\mathrm{ps}$, before the ramp ends. The gate voltage then is only $0.8(74.10/80)\simeq0.741\,\mathrm V$. The net current averages about $57\,\mu\mathrm A$ over the delay. Compare that with $148\,\mu\mathrm A$ for the fastest input. The transistor is identical. Its terminal voltages spend different amounts of time in different parts of the current surface.

<details markdown="1">
<summary>Reproduce the middle entry: the entire SPICE input</summary>

A SPICE **netlist** is a text description of which devices share a node. The first letter identifies the component. Follow the name `out`: it occurs on two drain terminals and on one side of the capacitor. Node `0` is ground. `PULSE` sets the two voltage levels, start time, rise and fall durations, high duration and period, in that order. The suffix `p` means pico, and `f` means femto.

The `.tran` line requests a time-domain simulation. The first `.measure` starts the stopwatch (`trig`) at the first rising input crossing and stops it (`targ`) at the first falling output crossing. The second measurement reverses both directions.

Save as `inv.cir` and run `ngspice -b inv.cir`. Each MOS line lists drain, gate, source and body followed by the model name and dimensions. The PMOS has half the current coefficient `kp` and twice the width, so the strengths match. This deliberately simple Level 1 model uses an explicit load without a fitted set of intrinsic or wiring capacitances. It is not a process prediction.

```text
DTCO: symmetric inverter, one rising input
.temp 27
Vdd vdd 0 0.8
Vin in 0 PULSE(0 0.8 50p 20p 20p 250p 600p)
Mn out in 0 0 NM W=1u L=0.2u
Mp out in vdd vdd PM W=2u L=0.2u
.model NM nmos level=1 vto=0.25 kp=200u lambda=0.05
.model PM pmos level=1 vto=-0.25 kp=100u lambda=0.05
Cload out 0 5f
.tran 0.05p 550p 0 0.05p
.measure tran tphl trig v(in) val=0.4 rise=1 targ v(out) val=0.4 fall=1
.measure tran tplh trig v(in) val=0.4 fall=1 targ v(out) val=0.4 rise=1
.measure tran sf trig v(out) val=0.64 fall=1 targ v(out) val=0.16 fall=1
.end
```

The last measurement times the output fall from $80\%$ to $20\%$ of the supply. Here are the ngspice 47 readings in seconds:

```text
tphl = 1.83958e-11  targ=7.83958e-11  trig=6.00000e-11
tplh = 1.83958e-11  targ=3.48396e-10  trig=3.30000e-10
sf   = 1.87235e-11  targ=8.92604e-11  trig=7.05368e-11
```

Multiply by $10^{12}$ for ps. The input starts at 50 ps and crosses halfway at 60 ps. The output crosses halfway at 78.3958 ps. Their difference is 18.3958 ps, whereas the **output slew** is 18.7235 ps. The input slew is only 12 ps. All three measurements describe the same transition.

For a reproduction check, require all three intervals to agree within $0.01$ ps of these readings. Try changing only the stop time from `550p` to `70p`. The input reaches halfway but the output has not. ngspice reports `out of interval`: the delay is missing, not 0 ps. Restore `550p` and change just the two `20p` durations or just the `5f` load to reproduce the other entries. The interactive plots integrate the same channel laws directly, using the estimated current at the midpoint of each time step.

</details>

<details markdown="1">
<summary>Reproduce the discharge with just the current law and a time step</summary>

In these units $1\,\mu\mathrm A$ flowing for $1\,\mathrm{ps}$ into $1\,\mathrm{fF}$ changes the voltage by $0.001\,\mathrm V$. Add one such increment at a time. The code here uses the current at the **start** of each step. Halve the step to see how the result approaches the delay in the table.

```python
def ids(u, v):
    d = min(max(u, 0.), v)
    return 1000*(u*d-d*d/2)*(1+0.05*v)

def fall(ramp, load, dt):
    y = 0.8
    for j in range(int(160/dt)):
        t = j*dt
        x = 0.8*min(t/ramp, 1.)
        net = ids(x-0.25, y) - ids(0.55-x, 0.8-y)
        z = y - net*dt*0.001/load
        if z <= 0.4:
            return t + dt*(y-0.4)/(y-z) - ramp/2
        y = z
    raise ValueError("no crossing")

for step in (0.02, 0.01, 0.005):
    print(step, round(fall(20, 5, step), 5))
assert abs(fall(20, 5, 0.005) - 18.3958) < 0.01
```

</details>

### Does twice the load mean twice the delay?

For the same change in output voltage, doubling the load capacitance doubles the charge we must remove. With the same average discharge current, the time would double too. But we start the clock when the input reaches its midpoint. How much charge has already left each load by then, and do the two loads draw the same average current over the rest of the discharge to the output midpoint?

<details markdown="1">
<summary>Compare the last two columns at the fastest and slowest ramps</summary>

At 2 ps the ratio is about 1.96. At 80 ps it is only about 1.40. With a nearly instantaneous input the same current as a function of output voltage discharges both loads. Stretching time in proportion to capacitance then works well. With a slow ramp the input keeps moving on its own schedule; stretching the output trajectory alone no longer gives a solution.

This time scaling is useful when comparing circuits. It fails as soon as another time scale in the problem, here the input ramp, matters.

</details>

The devices in the experiment never changed, yet the delay depended on how quickly the preceding gate delivered the input. The other end of the circuit also matters. We have treated the receiver as a capacitor with its far plate at ground. On an actual MOSFET, part of the gate charge depends on the voltage of a drain that is itself switching.

[na]: https://research.ibm.com/publications/the-effective-drive-current-in-cmos-inverters
[ng]: https://ngspice.sourceforge.io/docs.html

## How a receiver changes its own load
{: #unit-04 }

Call the wire between two inverters X. It is the **output** of the first inverter and the **input** of the second. Call the second output Y. When we drew the load as a capacitor from X to ground, holding X steady held the voltage across the capacitor steady too. No further charge was needed. Now put the other plate at Y instead. If Y moves, the voltage **between the plates** changes even while X stays fixed.

Test this with an especially simple measurement. Clamp the gate at X, pull the drain at Y down and record the current delivered by the clamp. Assume a perfectly insulating gate oxide. What path could that current take?

### Start with two metal plates

Replace just the coupling between the two terminals by a $0.5\,\mathrm{fF}$ capacitor. Drive its plates with separate voltage sources. This lets us change one voltage without letting the transistor decide what happens to the other.

The first equation counts only the contribution from this pair of plates. Mark the charge on the gate side positive when the gate voltage is higher. Count current into the gate as positive. The other capacitor in the picture goes to ground and contributes nothing while the gate is fixed.

{% include dtco/diagram.html unit="04" %}

$$
\begin{aligned}
Q_g&=C_{gd}(V_g-V_d),\\
i_g&=C_{gd}\left(\frac{dV_g}{dt}-\frac{dV_d}{dt}\right).
\end{aligned}
$$

Hold the gate still and drop the drain by $0.8\,\mathrm V$. The source supplies $0.4\,\mathrm{fC}$ to the gate. The other plate loses the same amount of positive charge. No carriers had to cross the dielectric. At both endpoints the current is 0 A once the voltages stop changing.

### Three jobs for the previous driver

Now let the gate rise from 0 to $0.8\,\mathrm V$. Include the $1\,\mathrm{fF}$ between gate and ground and call it $C_0$. The change in **total** gate charge is

$$
\Delta Q_g=C_0\Delta V_g+C_{gd}(\Delta V_g-\Delta V_d).
$$

Charging the gate-to-ground capacitor always takes $0.8\,\mathrm{fC}$ here. The second term depends on the **difference** between the two voltage changes. Suppose the gate rises from ground to the supply while the drain falls from the supply to ground. Then $V_g-V_d$ goes from $-0.8$ to $+0.8\,\mathrm V$. The change is $1.6\,\mathrm V$, even though neither terminal ever exceeds the supply.

| Drain motion | Change in gate minus drain voltage | Total gate charge change |
|:--|--:|--:|
| Rises by 0.8 V | 0 V | 0.8 fC |
| Stays still | 0.8 V | 1.2 fC |
| Falls by 0.8 V | 1.6 V | 1.6 fC |

The last row resembles an inverter switching. The coupling branch alone costs twice as much charge as it did with a fixed drain. This is the idea behind **Miller multiplication**. It doesn't double every capacitance. The first row uses independently driven plates, not the normal behavior of an inverting gate.

### Can charge flow back to the driver?

The first row requires the least **net** charge. Does it also require the smallest peak current? Try two timings for that row. First raise both voltages together at the same rate. Then repeat, but delay the drain until the gate has finished rising. Both trials start and end at the same pair of voltages.

{% include dtco/diagram.html unit="04" panel="4" %}

In the second trial the gate driver first supplies $1.2\,\mathrm{fC}$, then **takes back** $0.4\,\mathrm{fC}$. The gate voltage is constant during the return. As the drain catches up, the field between the two plates weakens. The gate no longer needs the extra positive charge. A negative current here is not gate leakage. Nor does the return of charge alone tell us how much energy the driving circuit recovers.

{% include dtco/experiment.html lab="04" %}

<details markdown="1">
<summary>Why two cases with the same charge can draw different peak currents</summary>

In an interval where the gate voltage changes with a slope different from 0, divide the total gate current by that rate. The result is the **apparent input capacitance**: the size of a capacitor to ground that would draw the same current at that instant.

$$
C_{\mathrm{app}}=C_0+C_{gd}\left(1-\frac{dV_d}{dV_g}\right).
$$

This describes a particular path. For opposite 20 ps linear ramps with no offset, the $1.6\,\mathrm{fC}$ arrives uniformly at $80\,\mu\mathrm A$. If the drain starts falling just after the gate has finished rising, the first interval draws $60\,\mu\mathrm A$ and the second $20\,\mu\mathrm A$. Same total charge. In that second interval the gate slope is 0, so the ratio is undefined even though gate current flows.

```python
def charge(drain_step, gate_step=0.8):
    return 1.0*gate_step + 0.5*(gate_step-drain_step)  # fC

for dv in (0.8, 0., -0.8):
    print(dv, round(charge(dv), 3))
first, second = charge(0.), charge(-0.8, 0.)
assert abs(first+second-charge(-0.8)) < 1e-12
print([round(q/20*1000) for q in (first, second)])  # µA
```

</details>

### How a simulator assigns charge to each terminal

Two metal plates gave us an easy rule: whatever charge one plate gains, the other loses. A MOSFET has a gate, drain, source and body. Changing the gate voltage can draw mobile charge into the channel from **both** ends. Changing the drain voltage can redistribute that charge. To calculate the currents in the individual wires, the circuit simulator needs more than the total channel charge.

One way to account for it is **linear charge partition**. Divide the channel into thin strips. At the source end, give all the weight to the source; at the drain end, give it all to the drain. Between them, let the two weights vary linearly with position.

{% include dtco/diagram.html unit="04" panel="2" %}

What does it mean to assign a piece of the channel to a terminal? Take a strip 3/4 of the way from source to drain. In the linear partition drawn above, a change of $-0.08\,\mathrm{fC}$ in that strip contributes $-0.06\,\mathrm{fC}$ to the drain share and $-0.02\,\mathrm{fC}$ to the source share. Add over all strips. We have not measured the path of a single electron.

<details markdown="1">
<summary>Why not split the whole channel in half?</summary>

Let $q(x)$ be signed mobile charge per unit length, including the width. In the linear partition the drain and source shares of this charge are

$$
\begin{aligned}
Q_d^{ch}&=\int_0^L\frac{x}{L}q(x)\,dx,\\
Q_s^{ch}&=\int_0^L\left(1-\frac{x}{L}\right)q(x)\,dx .
\end{aligned}
$$

{% include dtco/diagram.html unit="04" panel="5" %}

For a uniform profile the first integral gives half the total. Try a triangular profile $q(x)=q_0(1-x/L)$. Its total is $q_0L/2$ and its drain share is $q_0L(1/2-1/3)=q_0L/6$. The drain gets only 1/3. More charge sits near the source, where the drain weight is small. Both examples illustrate the weighting rule, not a prescribed profile for a particular device bias. [Ward and Dutton][ward]

</details>

A **compact model** is a set of device equations designed for use inside a circuit simulator. In a quasi-static charge model we assume the charge distribution tracks the instantaneous terminal voltages without an independent time lag. We describe four terminal charges $Q_g,Q_d,Q_s,Q_b$ as functions of those voltages. The derivative $dQ_i/dt$ contributes to the current entering terminal $i$, in addition to any conduction current. [Ward and Dutton][ward] show how to build a charge-conserving model.

<details markdown="1">
<summary>What do the entries of the capacitance matrix mean?</summary>

For an infinitesimal change around a chosen bias define a **signed** matrix

$$
\begin{aligned}
J_{ij}&=\frac{\partial Q_i}{\partial V_j},\\
i_i^{(Q)}&=\sum_j J_{ij}\frac{dV_j}{dt}.
\end{aligned}
$$

Hold the other voltages fixed in each derivative. In the two-plate example, $J_{gd}=-C_{gd}$. Many tables instead name the *negative* of an off-diagonal derivative as the corresponding capacitance. Check the convention before adding terms.

* Every column of $J$ sums to 0 if the sum of the modeled terminal charges is constant. Change one voltage and account for all the charge.
* Every row sums to 0 if shifting all terminal voltages together leaves every charge unchanged. Only voltage differences matter.

Neither constraint requires $J_{gd}=J_{dg}$. The first derivative measures how a drain voltage change affects gate charge. The second measures how a gate voltage change affects the share of channel charge assigned to the drain. In the linear partition, each strip contributes a fraction $x/L$ to the drain, with $x$ measured from the source. The two weights for each strip add to 1, but this does not make the two derivatives equal.

For a large voltage change the derivatives may themselves change. If the other terminals are fixed and $J_{gg}$ changes over a 0.8 V swing, rising linearly from 1 to 2 fF, integrate the slope: the gate needs $1.5\times0.8=1.2$ fC, not the final slope times the entire swing.

</details>

### Which terminal sees the extra load?

{% include dtco/diagram.html unit="04" panel="3" %}

Ground the source. Replace the transistor's charge response, just for this exercise, with three constant capacitors. With the drain held fixed the input sees $C_{gg}=1.5\,\mathrm{fF}$. With the gate held fixed the drain sees $C_{gd}+C_{ds}=0.7\,\mathrm{fF}$. If the gate and drain move in opposite directions with equal slopes, the input instead behaves as if it had $1+2(0.5)=2\,\mathrm{fF}$. Those three numbers answer different questions about the very same drawing.

The extra $C_{ds}$ is invisible to a gate measurement at fixed drain voltage. During switching it changes how quickly the drain can move and therefore affects the gate current **indirectly** through $C_{gd}$. A measured $C_{gg}$ alone cannot specify the switching load.

<details markdown="1">
<summary>Check whether the sum of all three charge changes is 0</summary>

Keep the source as a third terminal before setting its voltage. Each capacitor between two terminals adds its value to both diagonal entries and subtracts it at the two cross entries. For example, the gate-drain capacitor contributes $+0.5$ to the gate's own derivative and $-0.5$ to its derivative with respect to drain voltage. In gate, drain, source order the signed matrix in fF is

$$
J=\begin{pmatrix}
1.5&-0.5&-1\\
-0.5&0.7&-0.2\\
-1&-0.2&1.2
\end{pmatrix}.
$$

Each row and column sums to 0. For the opposite swings, multiply by the voltage change in volts. In femtocoulombs,

$$
\Delta \mathbf Q=J
\begin{pmatrix}0.8\\-0.8\\0\end{pmatrix}
=\begin{pmatrix}1.60\\-0.96\\-0.64\end{pmatrix}.
$$

The source voltage did not change, but the source charge did. Omitting the wire that holds it at ground would leave a spurious imbalance of $0.64\,\mathrm{fC}$. This finite multiplication is exact for these constant capacitors. A bias-dependent transistor generally needs endpoint charges or an integral of its varying derivatives.

</details>

### Which capacitances are already in the model?

The channel contribution is often called **intrinsic**. Gate overlap and fringing fields can add **extrinsic** charge. The [BSIM-CMG manual][intrinsic] separates these from [additional parasitic contributions][extrinsic]. A layout extractor may separately assign capacitance to the wiring. Check where the device model stops and the extracted network starts.

<details markdown="1">
<summary>A model already includes 0.5 fF of gate-drain overlap. Should we add a matching capacitor from a second report?</summary>

Not if both describe the same field contribution. In the opposite-swing exercise this would add another $0.8\,\mathrm{fC}$ by mistake. If the second report describes separate metal wiring, include that contribution with its actual endpoints. The word “parasitic” alone does not distinguish the two.

</details>

### Back to the device choice: can the very same wire favor either transistor?

Use A or B to discharge X from $0.8$ to $0.4\,\mathrm V$. The original driver capacitances and currents are unchanged. X now has $0.25\,\mathrm{fF}$ of wire capacitance, $1\,\mathrm{fF}$ from the receiver to ground and $0.5\,\mathrm{fF}$ from X to Y. With Y held still, the external load is $1.75\,\mathrm{fF}$. It is below the $2\,\mathrm{fF}$ crossover, so A should win.

But Y is the output of an inverter. As X falls, Y may start to rise. That makes the voltage across the coupling capacitor change **more** than the voltage at X. To isolate the effect, drive Y independently from ground to the supply in a linear $20\,\mathrm{ps}$ ramp. We choose its start time; we are not assuming that a real inverter would respond on that schedule.

How much charge must leave X before the timer stops? Use the gate-charge equation with a falling gate voltage and count charge **removed** as positive. The first term already counts the coupling capacitance with its far plate fixed. The second is the extra charge due only to the rise at Y.

$$
\begin{aligned}
Q_{\rm out}&=(C_i+1.75\,\mathrm{fF})(0.4\,\mathrm V)\\
&\quad+(0.5\,\mathrm{fF})\,\Delta V_Y.
\end{aligned}
$$

Here $\Delta V_Y$ means the rise **by the time X reaches half supply**, not the eventual swing. Start Y at $12\,\mathrm{ps}$. X crosses at $11.000\,\mathrm{ps}$ for A and $11.091\,\mathrm{ps}$ for B. Both readings of $\Delta V_Y$ are 0 V because Y has not moved yet. Now move the ramp earlier. The unit on the lower graph is a femtosecond: $1000\,\mathrm{fs}=1\,\mathrm{ps}$.

The lower trace shows B's time minus A's. When it falls below zero, B wins. Look for the change in slope of X while Y rises: with the same current available, discharging X takes longer because the driver must also remove the extra charge induced by Y.

{% include dtco/experiment.html lab="04b" %}

**Exercise.** The two discharge times coincide when Y starts rising at $7\,\mathrm{ps}$. Can you find that start time without trying different values on the slider?

<details markdown="1">
<summary>Use the original crossover as a charge measurement</summary>

At a tie the external load must remove the same charge as a fixed $2\,\mathrm{fF}$ over the same voltage drop. Both timers then read $12\,\mathrm{ps}$. Relative to the stationary drain, the extra charge is $(2-1.75)\times0.4=0.10\,\mathrm{fC}$. The coupling capacitor needs a rise of $0.10/0.5=0.20\,\mathrm V$ at Y to supply this difference. At $0.04\,\mathrm{V/ps}$ that takes $5\,\mathrm{ps}$. Work backwards: the ramp starts at $12-5=7\,\mathrm{ps}$.

We can check without using the crossover. During the ramp the extra current is $20\,\mu\mathrm A$. Subtract that from each driver current when computing the rate of fall of X. In the code, currents are in fC/ps and times in ps.

```python
def crossing(current, ci, start):
    # Required charge with Y stationary; the added ramp lasts 20 ps.
    q = (ci + 1.75) * 0.4
    if q <= current * start:
        return q / current
    t = start + (q - current * start) / (current - 0.020)
    assert t <= start + 20
    return t

for start in (5, 7, 12):
    a = crossing(0.100, 1.0, start)
    b = crossing(0.110, 1.3, start)
    print(start, round(a, 3), round(b, 3))
    assert abs(a - b) < 1e-9 if start == 7 else (b < a) == (start < 7)
```

</details>

The time difference in this example is much too small to justify a process decision on its own. What changed is the measurement we would ask for. We need both waveforms under the intended load, not just a DC current and a gate capacitance measured with the drain fixed.

We can also **change** the receiver. Making the second inverter wider can help it drive Y, but it usually increases the charge the first inverter must move at X. What size gets a signal through both stages soonest?

[ward]: https://docenti.ing.unipi.it/~a008309/mat_stud/PSM/2023/Optional_Material/Articles/Dutton_Ward_JSSC_1978_charge_oriented_cap_model.pdf
[intrinsic]: https://www.simetrix.co.uk/supplementary/Docs/BSIM-CMG/BSIM-CMG_111.0.0_Technical_Manual.pdf#page=41
[extrinsic]: https://www.simetrix.co.uk/supplementary/Docs/BSIM-CMG/BSIM-CMG_111.0.0_Technical_Manual.pdf#page=44

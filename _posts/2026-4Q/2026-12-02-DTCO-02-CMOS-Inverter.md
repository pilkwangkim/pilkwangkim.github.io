---
title: "DTCO 02 · How two transistors turn a voltage into a 0 or a 1"
description: "Find an inverter’s output by balancing two currents. Then connect a second inverter to see which imperfect voltages it can still read."
date: 2026-12-02 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, cmos, inverter]
topic: dtco
math: true
lang: en
translation_key: dtco-02
series: dtco-from-scratch
series_order: 2
dtco_id: "02"
dtco_part: I
image:
  path: /assets/img/posts/dtco/02-cover.png
  alt: "PMOS above NMOS with shared input and output capacitor."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/02-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1000
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

We stopped the timer when the output reached half the supply. But a timer and a logic gate have different jobs. What voltage does the next gate actually accept as high?

Take a receiver powered by $0.8\,\mathrm V$ and use an adjustable voltage source to hold its input at $0.65\,\mathrm V$. We can find out what the receiver does with that imperfect high without yet having to model the wire or the gate that produced it.

{% include dtco/notebook.html %}

## One input, two paths for current

An **inverter** turns a high input into a low output and vice versa. In complementary MOS (CMOS), a PMOS connects the output to the positive supply and an NMOS connects it to ground. The two gates share the input; the two drains meet at the output. Each body is tied to its own source here. The output drives an insulated gate, with no DC load current in our model.

{% include dtco/diagram.html %}

At $V_{in}=0$, the NMOS has a gate-to-source voltage of 0 V. The PMOS has a source-to-gate voltage of $0.8\,\mathrm V$. As long as the output sits below the supply, the PMOS supplies current to charge it. When the output reaches the supply, there is no voltage left across the PMOS channel. It can be **on** and carry **0 A**. With the input at the supply, the PMOS turns off and the NMOS discharges the output. At ground, the NMOS is still on but the current has stopped.

{% include dtco/diagram.html panel="3" %}

Compare the outer columns first. The input voltage controls **which channel forms**. The output voltage helps determine **how much current flows** through that channel. In particular, the input source does not supply the charge that raises the output. That charge arrives through the PMOS from the supply. This is why a logic gate can drive several more gates without drawing their charging current through its own input.

## What if neither transistor is off?

Now hold the input at $0.4\,\mathrm V$. Give both transistors a threshold magnitude of $0.25\,\mathrm V$. Both channels conduct. Current $I_p$ enters the output node and $I_n$ leaves it; we use positive magnitudes. A **node** is a set of connected conductors treated as having one voltage. Conservation of charge there gives Kirchhoff's current law (KCL):

$$
C_L\frac{dV_{out}}{dt}=I_p-I_n .
$$

Here $C_L$ denotes **all** the constant capacitance at the output, including the part we counted separately as $C_i$ when comparing drivers. The current difference is the rate at which charge accumulates on that capacitance. When $I_p=I_n$, the output stops moving. But if the currents start out unequal, what makes them converge?

Keep the input fixed and imagine briefly touching the output to a voltage source, then disconnecting that source. Start low. The NMOS has very little drain voltage to work with; the PMOS has almost the entire supply across it. Start high and the situation reverses. The graph shows the current **left over** after subtracting one from the other.

{% include dtco/diagram.html panel="4" %}

Take a $5\,\mathrm{fF}$ load and devices with equal current strength at corresponding biases. This can require different widths because electron and hole mobilities differ. Using the model below at an output of $0.10\,\mathrm V$, about $11.64\,\mu\mathrm A$ enters and $10.05\,\mu\mathrm A$ leaves. Divide the difference by the capacitance: the output initially rises at about $0.32\,\mathrm{mV/ps}$. At $0.70\,\mathrm V$ the rate has the opposite sign. Do not extrapolate either rate all the way to the middle. The currents change as the voltage moves.

At $0.40\,\mathrm V$ each channel carries $11.475\,\mu\mathrm A$. The capacitor draws zero net current but the power supply still delivers $0.8\times11.475=9.18\,\mu\mathrm W$. Holding a CMOS input in the middle can be costly even when nothing is switching.

## Find one intersection, then repeat

For a fixed input, plot each transistor's current against a range of possible outputs. The new plot has two curves instead of one. Where they intersect, their difference is 0, just as it was at the red dot above. Read the **horizontal** coordinate of that intersection. It is the steady output voltage.

Now use a second plot. Put the input voltage on the horizontal axis and the output you just found on the **vertical** axis. Repeat for each input to obtain the **voltage transfer characteristic** (VTC). Each point describes a separate experiment in which the circuit has had time to settle.

Here is a different experiment. This time change the **input** instead of disturbing the output. Keep the PMOS/NMOS strength ratio at unity. Try $0.395$, $0.400$ and $0.405\,\mathrm V$. The settled outputs are about $0.694$, $0.400$ and $0.106\,\mathrm V$. How can a stable output be so sensitive?

Disturb the output with the input fixed and the circuit drives the output back. Change the input and the circuit settles at a **different** output. Near the middle, both devices are in saturation. The currents respond strongly to a change in gate voltage but only weakly to a change in drain voltage. It can take a large change in drain voltage to make the two currents match again.

{% include dtco/experiment.html %}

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

Here $\beta$ combines mobility, oxide capacitance per area and width divided by length. A small $\lambda$ gives the saturation curves a finite slope. Setting it to 0 can leave a whole interval of balanced outputs at the symmetric input. We omit subthreshold leakage and use $\beta=1\,\mathrm{mA/V^2}$ and $\lambda=0.05\,\mathrm{V^{-1}}$ for both devices. [MIT 6.012: digital circuits][mit] · [ngspice: MOS level 1][spice]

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

## How far can the voltage drift?

The MOS threshold belongs to one transistor. The inverter's **switching point** $V_M$ is the input for which $V_{out}=V_{in}$. Make the PMOS stronger. At the old crossing there is now a net inflow, so a higher input is needed to restore equality on the diagonal. Neither transistor's threshold had to change.

But $V_M$ alone is a poor promise to the next gate. Near the steep part of the VTC a tiny difference at the input makes a large difference at the output. On the flat parts, it takes a large input change to move the output at all.

{% include dtco/diagram.html panel="2" %}

The slope tells us how much an input error changes the output. For instance, a slope of −1 means that a small upward error produces an equally large downward error, to first order. A flatter curve attenuates the error; a steeper one amplifies it.

For a smooth inverter VTC like this one, take the two points where the slope is $-1$. Call their input coordinates $V_{IL}$ and $V_{IH}$ in increasing order. Below the first or above the second, small voltage errors shrink in magnitude through this gate. In between, they can grow. The interval in between is not a third logic value. We make no digital guarantee there. [MIT 6.012: noise margins][nm]

<details markdown="1">
<summary>From a slope to a DC noise budget</summary>

{% include dtco/diagram.html panel="5" %}

Think of two copies of the gate. The first promises to produce a low close to ground. The second agrees to recognize a wider range of lows. The unused space between these limits is the **noise margin**. Read the high side from the right toward the left. A high can lose some voltage and still be read correctly.

Use the worst output within each accepted input range. For a decreasing VTC $F$, these are $V_{OH}=F(V_{IL})$ and $V_{OL}=F(V_{IH})$. An identical receiver allows

$$
\begin{aligned}
NM_L&=V_{IL}-V_{OL},\\
NM_H&=V_{OH}-V_{IH}.
\end{aligned}
$$

Numerically, $V_{IL}\simeq0.361\,\mathrm V$ and $V_{IH}\simeq0.439\,\mathrm V$. The corresponding worst high and low are $0.763$ and $0.037\,\mathrm V$. Each margin is about $0.324\,\mathrm V$. To reproduce the two slopes, approximate the derivative by a symmetric difference and search each half of the input range separately for a slope of −1.

```python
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
```

A low output could be as high as $V_{OL}$ before noise. Add $NM_L$ and it is just at the receiver's low limit. For a high output, subtract $NM_H$. These are static margins for this pair. They do not tell us the response to a short pulse or guarantee operation across manufacturing and temperature variation.

</details>

## What does the next gate see?

At $0.65\,\mathrm V$, the PMOS source-to-gate voltage is only $0.15\,\mathrm V$. In our model it is off. The NMOS discharges the output to ground. A second identical inverter gives a full $0.8\,\mathrm V$ again. These gates **restore** the imperfect signal.

<details markdown="1">
<summary>Would doubling the load change the final voltage? What changes first?</summary>

A pure capacitor draws no DC current, so the same current intersection sets the final voltage. At a given input and output the same net current now changes the voltage half as fast. With a moving input, however, the circuit will visit different pairs of voltages. That is why the next experiment records both waveforms.

</details>

The VTC makes a sharp turn at the center. Does a switching inverter actually follow that curve as its input rises? If the input passes through the middle quickly, the output capacitor may have barely started to discharge.

[mit]: https://ocw.mit.edu/courses/6-012-microelectronic-devices-and-circuits-spring-2009/118cfea55bd035e209c3bbc649698326_MIT6_012S09_lec12.pdf
[nm]: https://live.ocw.mit.edu/courses/6-012-microelectronic-devices-and-circuits-spring-2009/645f8389cfdb1018da932ff15110edd0_MIT6_012S09_rec12.pdf
[spice]: https://ngspice.sourceforge.io/docs.html

---
title: "DTCO 03 · Which transistor current predicts inverter delay?"
description: "A falling output visits many points on the current–voltage curve. Compare a two-point estimate with waveforms from the same inverter under nine conditions."
date: 2026-12-03 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, cmos, inverter, spice]
topic: dtco
math: true
lang: en
translation_key: dtco-03
series: dtco-from-scratch
series_order: 3
dtco_id: "03"
dtco_part: I
image:
  path: /assets/img/posts/dtco/03-cover.png
  alt: "Input and output crossings for a 20 ps ramp driving 5 fF, measured at 0.4 V."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/03-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1020
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

A DC transfer curve gives the output **after** the circuit has settled at each input voltage. During switching the gate voltage can rise faster than the output capacitor discharges. The NMOS can briefly have a high gate voltage and a high drain voltage at the same time.

That is close to a common test for drive current: put both terminals at the supply. Is the current at that one bias a good guide to the time it takes the output to fall?

{% include dtco/notebook.html %}

## Start and stop the clock

Return to the inverter with the same two matched devices, a $0.8\,\mathrm V$ supply and a $5\,\mathrm{fF}$ output capacitor. Start with the input at ground and the output at the supply. Raise the input at a constant rate, reaching the supply after $20\,\mathrm{ps}$. Then hold it there. Call the start of this **ramp** time zero.

At first the PMOS is on but there is no voltage across its channel. The NMOS begins to conduct as the input passes $0.25\,\mathrm V$. As the output falls the PMOS can supply some current too. Only the **difference** discharges the load. Once the input passes $0.55\,\mathrm V$ our model turns the PMOS off. The drain voltage keeps falling and eventually the NMOS current falls with it.

{% include dtco/diagram.html %}

Pick the time $t_i$ when the input crosses half supply, and $t_o$ when the output crosses half supply. The output goes from high to low, hence the name $t_{PHL}=t_o-t_i$. The opposite transition gives $t_{PLH}$. A spec may use their mean or the slower edge. The time it takes **one** signal to go between two thresholds is a different quantity, the transition time or **slew**. On a linear 20 ps full ramp, 10–90% takes 16 ps and 20–80% takes 12 ps.

On this trace the input reaches its midpoint at $10\,\mathrm{ps}$ and the output at about $28.40\,\mathrm{ps}$. We report the difference, $18.40\,\mathrm{ps}$. If we waited another $50\,\mathrm{ps}$ before starting the input, both readings would move by that much but the delay would stay the same.

## What happened to the charge between the two marks?

Turn a current trace into a charge measurement. Slice the shaded region below into thin strips. Each strip has height $I_n-I_p$ and width $dt$, so its area is the net charge removed in that time. Integrating the node equation gives the same amount from the voltage drop:

$$
\begin{aligned}
&C_L[V_{out}(t_i)-V_{DD}/2]\\
&\quad=\int_{t_i}^{t_o}(I_n-I_p)\,dt.
\end{aligned}
$$

{% include dtco/diagram.html panel="3" %}

At the input midpoint the output is still about $0.7972\,\mathrm V$. At that same input, holding the voltage fixed and waiting for the matched inverter to settle would give just $0.4\,\mathrm V$. The capacitor still holds most of its initial charge because there has been so little time for current to flow.

Start the integral at the input midpoint, not when the NMOS turns on. Of the $2\,\mathrm{fC}$ needed to go from the supply to half supply, about $0.014\,\mathrm{fC}$ has already left. The shaded area is the remaining $1.986\,\mathrm{fC}$.

For $t_o>t_i$, imagine replacing that irregular area by a rectangle with the same width and area. Its height is the **time average of the net current during the delay**. At this load it is about $1000(1.986/18.40)=108\,\mu\mathrm A$. Dividing the remaining charge by this average recovers the delay exactly. It does not predict it: we already needed the waveform to draw the rectangle.

## Can we avoid simulating the whole edge?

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

{% include dtco/diagram.html panel="2" %}

The horizontal axis is **gate voltage, not time**. On the dashed VTC each point is a separate DC solution. The blue curve follows a single transition: the two coordinates come from the same instant. With a fast input the trace reaches the right side almost at the top. The slow input shown here gives the capacitor time to discharge during the ramp. Neither the DC curve nor the two test biases change when we change the ramp.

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

If a current varied linearly **in time** between these two readings during the delay, the trapezoid under it would have their arithmetic mean as its average height. Neither premise follows from the MOS equations. The probes need not be the endpoints, the net current also includes the PMOS, and the trace is curved. In the limiting case of a very fast rising input, the gate spends almost the entire measured interval near full supply. Equal weighting then gives the low-gate reading far too much influence.

</details>

Suppose we use the two-point average as a constant current to discharge $5\,\mathrm{fF}$ from the supply to half supply. We get $25.89\,\mathrm{ps}$, compared with a simulated propagation delay of $18.40\,\mathrm{ps}$. This shortcut assumes both a fixed amount of charge and a fixed average current. The two-point metric can help compare related devices once calibrated against delays; it does not by itself justify either assumption.

{% include dtco/experiment.html %}

## Change the input, keep the device

Here is $t_{PHL}$ in ps from [ngspice][ng], a circuit simulator. Each row changes **only** the input transition time compared with the other rows at that load.

| Full input ramp | 2 fF | 5 fF | 10 fF |
|:--|--:|--:|--:|
| 2 ps | 5.73 | 13.51 | 26.47 |
| 20 ps | 10.63 | 18.40 | 31.35 |
| 80 ps | 21.70 | 34.10 | 47.70 |

{% include dtco/diagram.html panel="4" %}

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
.end
```

The input starts to rise at 50 ps, so its midpoint is at 60 ps. With ngspice 47, both measured delays round to 18.396 ps. Change both 20p durations and the 5f value for the other entries. The interactive plots integrate the same channel laws directly, using the estimated current at the midpoint of each time step.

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

## Does twice the load mean twice the delay?

<details markdown="1">
<summary>Compare the last two columns at the fastest and slowest ramps</summary>

At 2 ps the ratio is about 1.96. At 80 ps it is only about 1.40. With a nearly instantaneous input the same current as a function of output voltage discharges both loads. Stretching time in proportion to capacitance then works well. With a slow ramp the input keeps moving on its own schedule; stretching the output trajectory alone no longer gives a solution.

This time scaling is useful when comparing circuits. It fails as soon as another time scale in the problem, here the input ramp, matters.

</details>

So far one plate of the load capacitor has been tied to ground. Part of a real load is the coupling between the gate and drain of the receiving transistor. The driver changes the gate voltage, and the receiver itself changes the drain voltage. How much charge must the driver supply when both voltages move?

[na]: https://research.ibm.com/publications/the-effective-drive-current-in-cmos-inverters
[ng]: https://ngspice.sourceforge.io/docs.html

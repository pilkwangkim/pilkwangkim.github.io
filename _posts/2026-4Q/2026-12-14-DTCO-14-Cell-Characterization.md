---
title: "DTCO 14 · How a SPICE waveform becomes a Liberty timing table"
description: "Measure one inverter edge, build a 49-point lookup table, then test the interpolation at a point the table has never seen."
date: 2026-12-14 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, liberty, spice]
topic: dtco
math: true
lang: en
translation_key: dtco-14
series: dtco-from-scratch
series_order: 14
dtco_id: "14"
dtco_part: V
image:
  path: /assets/img/posts/dtco/14-cover.png
  alt: "Rising input and falling output at 0.8 V with both crossings at 0.4 V"
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/14-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1012
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

A timing tool encounters the same inverter thousands of times. At one location it drives a tiny input through a short connection. At another it drives several distant gates. The transistor netlist is identical. Which delay should the tool use?

We can separate two questions. How does the cell respond at its own output pin for a given input waveform and load? How does the wire carry that response to the next pin? **Cell characterization** answers the first question for a range of conditions. We start with a single capacitor directly on the output pin so that there is no wire delay in the measurement.

Consider a particular event: input A rises, output Y falls. The voltage trace below comes from an ngspice 47 simulation of the symmetric Level 1 inverter at 0.8 V and 27 °C. The input starts rising at 50 ps and takes 20 ps to go from ground to the supply. The load is 5 fF.

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## Three intervals from two curves

The input crosses 0.4 V at 60 ps. Y crosses it about 18.396 ps later. That difference is the **propagation delay** for this transition. The time the input spends going from 20% to 80% of supply is its **slew** here: $0.6\times20=12$ ps. For a falling output, measure 80% down to 20%. The result is 18.724 ps. The output slew and the delay happen to be close. They measure different intervals.

A **timing arc** records which input can cause which output change and under what conditions. An inverter has a negative relationship: rising A drives falling Y and vice versa. For a two-input NAND, changing A can switch Y only if B is high and stays high during the experiment. Set B low and Y stays high. A missing transition in that case is not an infinite delay to put in a table.

Read the waveform experiment backwards. We wanted a **falling output**, so for an inverter we had to apply a rising input. Now ask for the rising output at the same slew and load. We must begin with Y low and let A fall. The PMOS supplies charge instead of the NMOS removing it. There is no general reason for these times to agree. That is why the words “rise” and “fall” on a delay table need a specific reference: for this combinational arc they name the **output** event.

## Why vary slew and load independently?

The upstream circuit sets the incoming waveform. The downstream gates and wires determine how much charge the output must move. Even at identical load, a slower input can leave both transistors partially on for longer. Even with identical input slew, a larger load can take longer to discharge. Characterizing the gate between those two environments makes the result reusable.

At a fixed **PVT corner** — a specified process model, supply voltage and temperature — a **nonlinear delay model** (NLDM) tabulates two functions for the falling output:

$$
\begin{aligned}
d&=f(s_{\rm in},C_{\rm load}),\\
s_{\rm out}&=g(s_{\rm in},C_{\rm load}).
\end{aligned}
$$

**Liberty** is the library format that names these functions, their units, axes, thresholds, pins and conditions. It can store other kinds of models as well. The two tables here use seven input slews and seven lumped loads. The points come from 49 simulations, each with the same transistor parameters.

{% include dtco/diagram.html panel="2" %}

## Can four nearby points predict a fifth?

Request a 15 ps input slew and a 6 fF load. These are halfway between the 12 and 18 ps rows and the 5 and 7 fF columns. Interpolate along each row, then interpolate between rows. At this particular point all four weights are one quarter.

At 12 ps, average 18.3958 and 23.5777 ps to get 20.98675 ps. At 18 ps, average 21.1207 and 26.2986 ps to get 23.70965 ps. Averaging those two results gives 22.3482 ps. The color map rounds the simulated values for display.

What if the query is closer to one corner? The two sliders below control the coordinates. Before changing either, notice how the four bars share the weight equally.

{% include dtco/experiment.html %}

At the initial settings the predicted delay is 22.3482 ps. A separate simulation with a **25 ps full ramp** (so the 20% to 80% interval is 15 ps) and 6 fF gives 22.3472 ps. The corresponding output slew prediction is 22.5111 ps versus 22.4682 ps in the simulation. The differences describe interpolation at one operating point. Even a perfect match there would say nothing about whether this illustrative Level 1 model matches a fabricated device.

Move to 13.5 ps and 6.6 fF. Between 5 and 7 fF, the requested load is 80% of the way across. Between 12 ps and 18 ps, the requested slew is only 25% of the way down. The upper-right table entry now gets most of the weight: it is in the nearer row **and** the nearer column.

{% include dtco/diagram.html panel="3" %}

<details markdown="1">
<summary>Recover the four weights and check the second query</summary>

In a row, take 20% of the left value and 80% of the right. Across rows, take 75% of the first result and 25% of the second. The first row therefore contributes $0.75\times0.20=0.15$ and $0.75\times0.80=0.60$ of the two corner values. The second gives 0.05 and 0.20. All four add to 1. The weighted delay is 23.2217 ps to four decimal places. Apply the same weights to the output slew table and get 24.7236 ps.

This is **bilinear interpolation**: linear along each axis separately. Inside the rectangle, the result cannot exceed the largest corner or fall below the smallest. Outside the measured range a weight can become negative. If a report needs such an extrapolation, first check the library's limits and how the tool handles that request.

</details>

<details markdown="1">
<summary>Recreate the sweep in ngspice and interpolate the displayed values</summary>

For each pair, set both ramp durations in `Vin` to the input slew divided by 0.6. Set `Cload` separately. Use input slews of 3, 6, 9, 12, 18, 24 and 36 ps and loads of 1, 2, 3, 5, 7, 10 and 14 fF. The [ngspice manual](https://ngspice.sourceforge.io/docs.html) documents transient measurements; [Libretto](https://github.com/snishizawa/libretto) shows how an open characterization tool automates these tasks.

```spice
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
.measure tran tf trig v(out) val=0.64 fall=1 targ v(out) val=0.16 fall=1
.end
```

Save as `inv.cir` and run `ngspice -b inv.cir`. Read the measured times in seconds and multiply by $10^{12}$ for picoseconds. The four corners below are the displayed simulation values in ps, with slew changing down the rows.

```python
from math import isclose

def interpolate(values, slew, load):
    u = (slew-12)/6
    v = (load-5)/2
    assert 0 <= u <= 1 and 0 <= v <= 1
    a, b = [(1-v)*left + v*right for left, right in values]
    return (1-u)*a + u*b

d = interpolate([[18.3958, 23.5777], [21.1207, 26.2986]], 15, 6)
s = interpolate([[18.7235, 26.2129], [18.8949, 26.2129]], 15, 6)
print(d, s)
assert isclose(d, 22.3482) and isclose(s, 22.51105)
```

</details>

## Read the units before comparing libraries

Open the [SKY130 inverter data](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_sc_hd/main/cells/inv/sky130_fd_sc_hd__inv_1__tt_025C_1v80.lib.json) and find `cell_fall,del_1_7_7`. The first two axis entries at the corner of this table are 0.01 and 0.0005. What do they mean?

The [shared Liberty definitions](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_sc_hd/main/timing/sky130_fd_sc_hd__common.lib.json) specify input transition first, total output net capacitance second, in ns and pF. Thus the first point is 10 ps and 0.5 fF. Its 0.0143656 ns entry means 14.3656 ps of delay. The SKY130 data use a different cell, supply and model. Compare the interpretation of the axes, not the relative speed of these two technologies.

Return to the inverter data and locate `pin,Y`, then its `timing` group. The `related_pin` is A. The entry `negative_unate` says that when an input change causes a transition, the output changes in the opposite direction. For rising A read `cell_fall` for delay and `fall_transition` for output slew. The same first row and column of the latter give 0.0078064 ns or 7.8064 ps. The common file sets the delay thresholds at 50% and the slew thresholds at 20% and 80%.

Suppose A reaches its reference voltage at 100 ps. Under these lookup conditions Y crosses its reference at 114.3656 ps. On an ideal wire the next cell sees a falling input with **that arrival time and a slew of 7.8064 ps**. Do not add the slew again. It describes how the signal travels through a voltage interval around the crossing; it is not a second trip through the gate.

<details markdown="1">
<summary>What gets lost in two numbers? Waveforms and energy</summary>

Two inputs can cross 20%, 50% and 80% at the same times yet spend different amounts of time near a transistor threshold. A distributed RC load need not behave like a single capacitor either. **Composite Current Source** (CCS) models provide richer time-dependent current information for calculating the interaction of driver and network. That typically requires more library data and work per evaluation. Whether it improves a given prediction should be checked against transient simulation. See [Synopsys on CCS](https://news.synopsys.com/home?item=122791).

For a power arc, integrate the supply power over the event using current **delivered to** the cell. Separate the steady leakage contribution and handle the external switching energy consistently with the library's accounting convention. Otherwise the same load can be charged in both the internal-power and net-switching reports. Measure steady leakage in the relevant static logic states separately. The public inverter data show distinct internal-power and leakage entries.

</details>

## Which number goes to the next cell?

Return to the Level 1 example. Let A rise and connect Y to a second inverter through an ideal wire. Keep the original 12 ps input slew and 5 fF total load at Y, including the new receiver input. Which input edge and slew should the second inverter see?

<details markdown="1">
<summary>Propagate the edge, not the propagation delay</summary>

The second input **falls** with a slew of about 18.724 ps under the same threshold convention. The second input crosses 50% of the supply 18.396 ps later than the first. The next lookup is for a rising output and must use that second cell's own load. A resistive wire changes both arrival time and slew before the next lookup.

</details>

Repeating these two updates gives an arrival time at the end of a path. Whether that time is acceptable depends on when another circuit tries to capture the answer.

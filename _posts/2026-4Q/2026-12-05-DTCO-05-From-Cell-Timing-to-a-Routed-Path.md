---
title: "DTCO 05 - Will the data arrive between the two clock limits?"
description: "Build a timing table from voltage traces and follow a path between registers. Compare setup and hold before and after a change to the routed circuit."
date: 2026-12-05 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, liberty, spice, static-timing-analysis, openroad, rtl, buffering, gate-sizing, ispd-2027]
topic: dtco
math: true
lang: en
translation_key: dtco-05
series: dtco-from-scratch
series_order: 5
dtco_id: "05"
dtco_units: ["14-Cell-Characterization","15-Static-Timing-Analysis","16-RTL-to-GDS","17-Timing-Optimization"]
image:
  path: /assets/img/posts/dtco/14-cover.png
  alt: "Inverter at 0.8 V, 12 ps input slew and 5 fF load: the 0.4 V crossings are 18.396 ps apart."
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

Suppose a circuit must store a new result every 300 ps. If each inverter took 18 ps, dividing the period by that delay would give a first estimate of how many inverters we could put in a row. That estimate gives the gates all 300 ps. In practice the wires and the circuits that send and store the result need time too.

Even the time per gate is worth checking. A gate driving a long wire must move more charge than one driving a short wire of the same construction with the same receiver. **The same inverter may take 18 ps in one place and 26 ps in another.**

Look at one link in the chain. An earlier gate supplies the waveform at input A. Our inverter changes the voltage at Y. A wire carries that change to the next input. Draw a boundary at Y. We want a way to predict when the voltage crosses a reference level there, and another way to predict when it crosses at the far end. Adding a wire's Elmore moment directly to a cell's threshold-crossing time would mix two different measures of delay.

To isolate the cell, connect one capacitor directly to Y. Repeat a transient simulation for several input waveforms and loads. Collecting these measurements for later reuse is **cell characterization**. A timing tool can then look up the response of a cell each time the design uses it, instead of solving the transistor equations again.

Begin with input A rising and output Y falling. The voltage trace comes from an ngspice 47 simulation of the symmetric Level 1 inverter at 0.8 V and 27 °C. The input starts rising at 50 ps and takes 20 ps to go from ground to the supply. The load is 5 fF.

{% include dtco/notebook.html %}

## From voltage waveforms to a timing library
{: #unit-14 }

{% include dtco/diagram.html unit="14" %}

### Delay and slew: which times get added?

Place a cursor at the instant A reaches 0.4 V: 60 ps. Put a second cursor where Y falls through 0.4 V: about 78.396 ps. The difference, 18.396 ps, is the **propagation delay**. Shifting the input 50 ps later would shift both cursors without changing that difference, provided the initial state was settled and the other conditions were unchanged.

Now put **both** cursors on A. The duration from 20% to 80% of supply is the input **slew** here: $0.6\times20=12$ ps. On Y measure from 80% down to 20%. The output slew is 18.724 ps. Only the propagation delay gets added to A's arrival time. Slew describes the shape of the transition already in progress. The two measurements overlap in time: when Y passes the midpoint, its fall is already under way. The fall does not start at that midpoint.

This is the 20 ps ramp from Part 1 with a 50 ps wait before it starts. Look up **12 ps and 5 fF** to recover the same falling delay of 18.3958 ps and the output slew of 18.7235 ps. The first 20 ps describes the entire input ramp. The 12 ps describes just its middle.

Which experiment should we run on a NAND? When the other input B stays high, rising A can discharge Y. With B held low, Y stays high no matter what A does. There is no delay to measure in the second case. A **timing arc** identifies a possible transition from an input to an output. A library can specify conditions on that arc. The two NAND inputs may have separate delays because they can leave different initial charge on the internal node.

Read the waveform experiment backwards. We wanted a **falling output**, so for an inverter we had to apply a rising input. Now ask for the rising output at the same slew and load. We must begin with Y low and let A fall. The PMOS supplies charge instead of the NMOS removing it. There is no general reason for these times to agree. That is why the words “rise” and “fall” on a delay table need a specific reference: for this combinational arc they name the **output** event.

For the active-low write request in Part 4, hold enable high. Choose the NAND's `cell_fall` arc to time assertion and `cell_rise` to time release. Check the pin assignment too: a data wire moved from A to B now selects B's arc.

### Why vary slew and load independently?

Slow the input ramp but leave the load alone. The NMOS takes longer to turn on fully and the PMOS can continue to supply current while the output falls. Now restore the input and increase only the load. Even with the same transistor currents at the same voltages, more charge has to leave Y. These are two independent ways to change the measured delay: the gate before us sets the input waveform, while the gates and wires after us set the load.

At a fixed **PVT corner** (a specified process model, supply voltage and temperature), a **nonlinear delay model** (NLDM) tabulates two functions for the falling output:

$$
\begin{aligned}
d&=f(s_{\rm in},C_{\rm load}),\\
s_{\rm out}&=g(s_{\rm in},C_{\rm load}).
\end{aligned}
$$

Keep the answers separate. The delay $d$ tells us when Y crosses the timing threshold. The output slew $s_{\rm out}$ describes how rapidly Y changes. If an ideal wire connects Y to another gate using the same slew thresholds, that second gate uses this slew as its input when looking up its own delay.

**Liberty** is the library format that names these functions, their units, axes, thresholds, pins and conditions. It can store other kinds of models as well. The two tables here use seven input slews and seven lumped loads. The points come from 49 simulations, each with the same transistor parameters.

{% include dtco/diagram.html unit="14" panel="2" %}

### A lookup between simulated points

Request a 15 ps input slew and a 6 fF load. These are halfway between the 12 and 18 ps rows and the 5 and 7 fF columns. Interpolate along each row, then interpolate between rows. At this particular point all four weights are one quarter.

At 12 ps, average 18.3958 and 23.5777 ps to get 20.98675 ps. At 18 ps, average 21.1207 and 26.2986 ps to get 23.70965 ps. Averaging those two results gives 22.3482 ps. The color map rounds the simulated values for display.

Try a grid point first: 12 ps and 5 fF. One table entry supplies the entire answer. Move to the center at 15 ps and 6 fF. All four bars should now be equally long (25% each). Finally, hold the input slew at 15 ps and increase the load. The dots move along the curves: look at how much of a penalty the next gate inherits in its input slew, in addition to the time already lost at this gate.

{% include dtco/experiment.html lab="14" %}

At the initial settings the predicted delay is 22.3482 ps. A separate simulation with a **25 ps full ramp** (so the 20% to 80% interval is 15 ps) and 6 fF gives 22.3472 ps. The corresponding output slew prediction is 22.5111 ps versus 22.4682 ps in the simulation. The differences describe interpolation at one operating point. Even a perfect match there would say nothing about whether this illustrative Level 1 model matches a fabricated device.

Move to 13.5 ps and 6.6 fF. Between 5 and 7 fF, the requested load is 80% of the way across. Between 12 ps and 18 ps, the requested slew is only 25% of the way down. The upper-right entry of the outlined rectangle in the earlier table (12 ps, 7 fF) now gets 60% of the weight: it is in the nearer row **and** the nearer column.

{% include dtco/diagram.html unit="14" panel="3" %}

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

<details markdown="1">
<summary>Which results go into the table? Check the raw measurements first</summary>

Run the deck above unchanged in ngspice 47. Keep the circuit, the 20 ps ramp and the 0.4 V timing threshold fixed. Change only `Cload` from 5 to 7 fF in the second run. Here are the raw times in seconds.

| Time (s) | 5 fF | 7 fF |
|:--|--:|--:|
| Input at 0.4 V | 6.00000e-11 | 6.00000e-11 |
| Output at 0.4 V | 7.83958e-11 | 8.35777e-11 |
| `tphl` | 1.83958e-11 | 2.35777e-11 |
| `tf` | 1.87235e-11 | 2.62129e-11 |

In each column, subtract the input crossing time from the output crossing time to recover `tphl`. Multiply by $10^{12}$ for ps. For a falling-delay limit of 20 ps, 18.3958 ps passes and 23.5777 ps fails. **Keep both values.** Both are valid measurements.

Now restore 5 fF and change only the stop time from 550 to 70 ps. The output has not crossed yet. Both measurements fail with `out of interval`. Leave the entries missing, extend the run and check the crossing direction before accepting a value. With 550 ps restored, halving both step settings to 0.025 ps leaves both displayed durations unchanged. Next, change the full ramp to 25 ps and the load to 6 fF to test the interpolation between entries.

</details>

### How to read an actual library entry

Open the [SKY130 inverter data](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_sc_hd/main/cells/inv/sky130_fd_sc_hd__inv_1__tt_025C_1v80.lib.json) and find `cell_fall,del_1_7_7`. The first two axis entries at the corner of this table are 0.01 and 0.0005. What do they mean?

The [shared Liberty definitions](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_sc_hd/main/timing/sky130_fd_sc_hd__common.lib.json) specify input transition first, total output net capacitance second, in ns and pF. Thus the first point is 10 ps and 0.5 fF. Its 0.0143656 ns entry means 14.3656 ps of delay. The SKY130 data use a different cell, supply and model. Compare the interpretation of the axes, not the relative speed of these two technologies.

Return to the inverter data and locate `pin,Y`, then its `timing` group. The `related_pin` is A. The entry `negative_unate` says that when an input change causes a transition, the output changes in the opposite direction. For rising A read `cell_fall` for delay and `fall_transition` for output slew. The same first row and column of the latter give 0.0078064 ns or 7.8064 ps. The common file sets the delay thresholds at 50% and the slew thresholds at 20% and 80%.

Suppose A reaches its reference voltage at 100 ps. Under these lookup conditions Y crosses its reference at 114.3656 ps. On an ideal wire the next cell sees a falling input with **that arrival time and a slew of 7.8064 ps**. Do not add the slew again. It describes how the signal travels through a voltage interval around the crossing; it is not a second trip through the gate.

<details markdown="1">
<summary>Same total load, different current: what do NLDM and CCS see?</summary>

Use a 1 V step behind 400 Ω with a 200 Ω wire. Put 20 fF at the driver pin and 5 fF at the receiver. Then swap the capacitors. The total stays at 25 fF. At 5 ps the driver supplies 1.497 mA in the first case and 1.264 mA in the second. The far end has reached 0.336 V and 0.279 V respectively. Moving charge storage past the wire resistance changes both waveforms.

```python
import numpy as np

# kΩ, fF, ps, V. Node order: driver pin, receiver.
G = np.array([[7.5, -5.0], [-5.0, 5.0]])
for c in np.array([[20, 5], [5, 20]]):
    rate, q = np.linalg.eigh(G / np.sqrt(np.outer(c, c)))
    v = 1 - q @ ((q.T @ np.sqrt(c))*np.exp(-5*rate)) / np.sqrt(c)
    print(c, (1-v[0])/0.4, "mA", v[1], "V")
```

This solves the same linear RC equations as in Part 4. A lookup using only total capacitance and a fixed input slew cannot distinguish the two networks. An NLDM timing engine can still use the wire RC to estimate an **effective capacitance** at the driver and propagate the edge to each receiver. See [OpenSTA's delay calculator](https://github.com/The-OpenROAD-Project/OpenSTA#delay-calculation).

**Composite Current Source** (CCS) models supply time-dependent driver current data for solving the interaction with the network. They typically need more data and computation. Compare predicted pin crossings and slews against transistor transients on both networks to test the gain in accuracy. The two RC calculations alone do not measure that gain. See [Synopsys on CCS](https://news.synopsys.com/home?item=122791).

</details>

<details markdown="1">
<summary>How can a falling-output entry in a power table be negative?</summary>

Start with the 5 fF, 20 ps full-ramp deck above. Add these lines before `.end` for this setting only. The first integral covers Y falling, the second Y rising. Both windows start in a settled state and end before the next input change. For a model with appreciable leakage, measure each steady state separately and subtract its baseline over the corresponding interval, switching baselines at the input midpoint. Here we neglect leakage.

```text
.measure tran qf INTEG i(Vdd) FROM=40p TO=270p
.measure tran qr INTEG i(Vdd) FROM=310p TO=540p
.measure tran ef PARAM='-0.8*qf - 1.6e-15'
.measure tran er PARAM='-0.8*qr - 1.6e-15'
```

In ngspice 47 the signed integrals are −2.31574e-18 and −4.00231e-15 C. Multiply each by −0.8 V because current delivered by the supply has negative sign. The supply delivers about 0.00185 fJ during the fall and 3.20185 fJ during the rise. Part 2 gives the same total per cycle: 3.20370 fJ.

Allocate half the external load's $CV^2$ per transition to net switching, or 1.6 fJ each way. That leaves **−1.59815 fJ** and **+1.60185 fJ** for the two internal entries. The negative residual is an accounting result: the supply did not deliver half a cycle's load energy on the fall. Repeat the integration for each valid arc, slew, load and PVT, moving the windows as needed. To estimate power, multiply event energies by the corresponding event rates and add net switching and state-weighted leakage once.

In the public SKY130 file at TT, 25 °C and 1.8 V, follow `pin,Y` → `internal_power`, with `related_pin` A. At 10 ps and 0.5 fF the first values of `fall_power,power_outputs_1` and `rise_power,power_outputs_1` are −0.0020153 and +0.0077341. [OpenSTA derives the energy unit](https://github.com/The-OpenROAD-Project/OpenSTA/blob/6e95d93a44f7c46bb572933f5e2f8a624135820b/liberty/LibertyReader.cc#L701-L706) from voltage squared times capacitance: here 1 V squared times 1 pF gives 1 pJ. Thus the pair contributes $-2.0153+7.7341=5.7188$ fJ internally. The common file sets `switching_power_split_model` to true. The separate `leakage_power` entries for A high and low use nW.

</details>

### Which number goes to the next cell?

Return to the Level 1 example. Let A rise and connect Y to a second inverter through an ideal wire. Keep the original 12 ps input slew and 5 fF total load at Y, including the new receiver input. Which input edge and slew should the second inverter see?

<details markdown="1">
<summary>Propagate the edge, not the propagation delay</summary>

The second input **falls** with a slew of about 18.724 ps under the same threshold convention. The second input crosses 50% of the supply 18.396 ps later than the first. The next lookup is for a rising output and must use that second cell's own load. A resistive wire changes both arrival time and slew before the next lookup.

</details>

Here is the **separate** 15 ps, 6 fF query as a pin report. Start A at 60 ps. Assume the wire adds 4 ps to the crossing time and delivers a 26 ps slew.

| Pin | Increment (ps) | Arrival (ps) | Slew (ps) |
|:--|--:|--:|--:|
| Inverter A ↑ | input | 60 | 15 |
| Inverter Y ↓ | 22.3482 | 82.3482 | 22.5111 |
| Next input ↓ | 4 | **86.3482** | **26** |

Read down the arrival column and across the last row. The next cell starts from **86.3482 ps** and uses **26 ps** on its input axis. Neither slew is a delay to add.

Repeating this procedure gives the time when a result reaches its destination. Our 300 ps question still needs a precise starting event and a deadline. With just a deadline, every reduction in delay looks helpful: it leaves more time before the next result is due. But until the receiver finishes taking the previous result, the same wire still has another job.

## Setup and hold between two registers
{: #unit-15 }

Think of two consecutive results, *old* and *new*. At one clock edge we want the receiving circuit to store the old result and the sending circuit to start the calculation of the new one. At the next edge the receiver should store the new result. These two actions overlap in time. **Old must survive long enough to be sampled; new must be ready for the next sample.** That is why faster is not always safer.

The **clock** is a voltage that alternates between low and high. We use each low-to-high transition, or rising edge, as a sampling event. Successive rising edges are 300 ps apart. This interval is the clock period.

A **flip-flop** stores one bit. In the rising-edge D flip-flop (**DFF**) below, D is the data input and Q is the stored output. At the rising clock edge the device samples D. The new value appears at Q after a **clock-to-Q delay**. One DFF makes a one-bit register. Several DFFs sharing a clock can store a whole word. This lets different stages work on successive words at the same time, a **pipeline**.

Call the sender the **launch register** and the receiver the **capture register**. Follow a data transition from the sender's Q through the gates and wires to the receiver's D. The gates compute a function without storing a result, so a transition at Q can propagate all the way to D before the next edge. The two registers use the same clock source, but the clock also travels through gates and wires. It need not reach both registers at the same instant.

{% include dtco/diagram.html unit="15" %}

### Draw the two limits at the receiving pin

Set time zero at the launch edge. Suppose the corresponding clock edge reaches the capturing register 20 ps later. That difference, capture time minus launch time, is the **clock skew** $s$. The capturing register sees one edge at 20 ps and the next at 320 ps.

{% include dtco/diagram.html unit="15" panel="2" %}

Cover the sending register for a moment. Start with the receiving register storing low. D is still low at the 20 ps edge. Suppose D rises at 140 ps and stays high. Q does **not** rise at 140 ps. The receiver samples high at 320 ps. If its clock-to-Q delay is 40 ps, the high value appears at Q at 360 ps. If Q followed D immediately, two successive data words could run through several stages without waiting for another clock.

This picture assumes that the register has a clear choice of which value to store. In a physical register, internal voltages need time to establish that choice. A transition at D too close to sampling can leave the circuit temporarily balanced between logic levels, a condition called **metastability**. It can also lead to the wrong bit being sampled. A timing violation means the specified behavior is no longer guaranteed, not that every such event produces an error.

The edge at 20 ps must still see the old value. Suppose D must remain stable for 20 ps after that edge, the **hold time**. The new value cannot be allowed to disturb D before 40 ps. Add a 5 ps allowance for timing uncertainty: the earliest acceptable change is now 45 ps.

The edge at 320 ps must see the new result. Suppose the register needs D stable for 35 ps before that edge, the **setup time**. Reserve another 10 ps for setup uncertainty. The new result must settle by 275 ps. These are requirements at D, not extra delays to append to the logic. [The sampling behavior of sequential logic](https://computationstructures.org/notes/sequential_logic/notes.html) explains why an input changing too close to the edge is dangerous.

The margins allow for errors in the assumed relative timing. For example, an earlier next capture edge leaves less time for the new result, while a later current edge endangers the old one.

Suppose D changes just once. A change at 140 ps satisfies both limits. A change at 40 ps leaves too little margin after the current sample. A result that settles at 295 ps misses the deadline, even though it precedes the next 320 ps edge.

What if D changes more than once as the gates finish computing? **45 ps to 275 ps** is the window in which changes are allowed, not a requirement that D stay constant throughout it. Check the first disturbance of the old value against the left boundary and the last transition to the correct new value against the right.

### Follow the fastest disturbance and the slowest result

There can be many ways for new data to reach D. Name two branches A and B. Each passes through its own gates before the two feed a shared gate. A route is **sensitizable** if some assignment of the other inputs lets a transition propagate along it. For example, a NAND passes a change on one input, inverted, when the other stays high. When the other is tied low, the change stops there.

Use the following path totals. Each cell term sums threshold-to-threshold delays at the applicable loads and slews. The wire terms are crossing-time differences between pins. These are assumed path delays, not measurements of the single inverter above.

| Contribution | A, late | B, early |
|:--|--:|--:|
| Launch clock to Q | 60 ps | 20 ps |
| Gates | 220 ps | 15 ps |
| Wires | 15 ps | 5 ps |
| Arrival at D | 295 ps | 40 ps |

On B the earliest change arrives after $20+15+5=40$ ps. On A the latest arrival is $60+220+15=295$ ps. Both times start at the sending register's clock edge. The two extremes need not occur on the same transition. For hold, even the first disturbance of the old value matters. For setup, the final correct result must have settled. We have not assumed that B always takes 40 ps or that A always takes 295 ps.

{% include dtco/diagram.html unit="15" panel="3" %}

Call the latest arrival at D $A_{\rm late}$ and the earliest $A_{\rm early}$, both measured from the launch clock edge. For setup the late arrival must be **no later than** the deadline. For hold the early arrival must be **no earlier than** the end of the protected interval. The margin in each check is its **slack**. For this one-cycle transfer, let $T$ denote the period and $U_s,U_h$ the two positive uncertainty allowances. With fixed skew, the margins are

$$
\begin{aligned}
S_{\rm setup}&=T+s-t_{\rm setup}-U_s-A_{\rm late},\\
S_{\rm hold}&=A_{\rm early}-(s+t_{\rm hold}+U_h).
\end{aligned}
$$

Both expressions are positive when there is room to spare. Here the setup slack is $275-295=-20$ ps. Hold slack is $40-45=-5$ ps. [The setup and hold report conventions](https://docs.amd.com/r/2024.2-English/ug906-vivado-design-analysis/Timing-Path-Summary-Header-Information) use opposite subtraction orders for this reason.

Increase the period to 320 ps. Watch the right boundary move until it meets the late arrival. Setup just passes. The left boundary and both data arrivals stay put, so hold still fails. Postponing the next sample does nothing to protect the old value at the **current** edge.

{% include dtco/experiment.html lab="15" %}

Return to the original period and change only the skew from 20 ps to 10 ps. This time both boundaries move together. The receiving register takes its current sample earlier, so hold now passes. But its next sample is earlier too: setup slack has gone from −20 ps to −30 ps.

There is a quick way to see why no skew alone can rescue this period. The earliest and latest arrivals span 255 ps. The allowed interval spans only 230 ps. Changing skew slides the interval without widening it. We can make the period longer, or we can change the data paths to bring the two extremes closer together.

### How can a tool find the worst arrival without simulating every word?

On a schematic, put a time beside each pin. To move a time to the next pin, follow either a timing arc through a cell or a wire between cells and add its delay. This turns the schematic into a graph: pins are nodes and possible transitions are directed edges.

In **static timing analysis** (STA), the tool propagates times through this graph. For setup it keeps the latest applicable candidate at a merge; for hold it keeps the earliest. Rising and falling events are tracked separately. The output slew from one lookup affects the next. Because the tool need not construct a single input sequence that makes every local worst case happen together, these bounds can be conservative.

For a small example, let two signals reach the inputs of a gate at 90 ps and 110 ps in a late analysis. Their respective arcs to the same output edge take 45 ps and 15 ps. The candidate arrivals at the output are 135 ps and 125 ps. Keeping only the later **input** would throw away the later **output**. STA compares the sums. This comparison assumes the arcs are applicable; the two candidate transitions need not occur together.

Now work backward from the pin being checked, the **endpoint**. In our example this is D. If the last wire takes 15 ps and D must settle by 275 ps, the driver output must settle by 260 ps. When one driver feeds several receivers, each imposes a deadline; the earliest one governs setup. In a timing report, **arrival time** comes from following the signal forward and **required time** from working back from the constraint.

The worst setup path is **critical** in that analysis. If three endpoint setup slacks are −20, −7 and +40 ps, the worst negative slack (WNS) is −20 ps and the total negative slack (TNS) is −27 ps. Count each endpoint's worst violation for this summary, not every path reaching it. A faster ring oscillator helps little if the limiting endpoint still waits for a long interconnect, or if a different path becomes critical.

Where does the clock period come from? The library describes what a cell does. The designer specifies **when the circuit must finish** in a set of timing constraints, often written as **SDC** commands.

<details markdown="1">
<summary>Which assumptions belong in the constraints? Which belong in the library?</summary>

If the time unit is ns and the top-level port is `clk`, `create_clock -period 0.300 [get_ports clk]` declares a 300 ps period. Clock uncertainty, external input and output timing, generated clocks and timing exceptions need their own definitions. A **false path** excludes a path from specified checks; it needs a functional reason such as mutually exclusive modes, not a negative slack. [OpenSTA's examples](https://github.com/The-OpenROAD-Project/OpenSTA/blob/master/doc/Examples.md) show how the constraints, library and interconnect files meet.

The flip-flop library supplies setup and hold constraints, often indexed by data and clock slew. For asynchronous controls such as reset release, **recovery** and **removal** check stability relative to a clock edge. Other clock relationships can require different edge pairs; the same-edge hold shortcut above is specific to this example. See [AMD's hold and removal examples](https://docs.amd.com/r/2024.1-English/ug906-vivado-design-analysis/Hold/Removal-Relationship).

A PVT corner sets the background operating condition. **On-chip variation** (OCV) also lets paths differ within a chip. A simple approach scales early and late delays separately. Advanced OCV can vary the factors with path depth or distance. Parametric OCV uses statistical variation information; [Liberty Variation Format](https://news.synopsys.com/2014-09-30-Synopsys-Announces-New-Additions-to-Liberty-to-Significantly-Speed-up-Timing-Closure) can convey such data. One fixed skew and two allowances cannot reproduce a full variation-aware clock analysis.

Trace a single change through the Level 1 model. As in Part 3, raise NMOS KP from 200 to 250 µA/V². At 12 ps and 5 fF, rerunning the same arc in ngspice 47 changes the falling delay from 18.3958 to 15.8026 ps and the output slew from 18.7235 to 14.9970 ps. If only this delay changed on the late path, setup slack would move from −20 to −17.4068 ps. In the full analysis, propagate the new slew as well. The KP change is a stress test, not a probability distribution. To predict variation, characterize the same arcs across process samples, preserving correlations between devices, and propagate the resulting statistics or corners through timing.

</details>

### Could a different clock schedule fix both failures?

Keep both data arrivals fixed. You may choose skew in whole picoseconds from 0 to 40 ps. What is the shortest period that passes both checks?

<details markdown="1">
<summary>Use hold to put a ceiling on the useful skew</summary>

Hold requires $s\le40-20-5=15$ ps. Setup requires $T+s\ge295+35+10=340$ ps. Choose the largest permitted skew, 15 ps. The minimum period is 325 ps, corresponding to about 3.08 GHz.

```python
def slack(period, skew):
    setup = period + skew - 35 - 10 - 295
    hold = 40 - (skew + 20 + 5)
    return setup, hold

assert slack(300, 20) == (-20, -5)
solutions = [(t, s) for t in range(250, 401) for s in range(41)
             if min(slack(t, s)) >= 0]
period, skew = min(solutions)
print(period, skew, 1000/period, "GHz")
assert (period, skew) == (325, 15)
```

This is the optimum for one isolated timing window. The same capture register can launch data into another path. Delaying its clock may reduce that next path's setup margin. A real clock tree cannot generally assign skew to one path in isolation.

</details>

Even with freely chosen skew the fastest passing period is longer than 300 ps. To keep the original specification we need to change the circuit. Before choosing what to change, we need to find out which gates and wires contributed the delay. A description of the logic alone does not give us their locations, lengths or loads.

## Where placement and routing change the path
{: #unit-16 }

The table charged 15 ps to the wires on the late path. Where does a timing tool get that number? To see what information is missing from a logic description, take a smaller, separate example with a single receiving register. Suppose it stores a one if both input bits are high at the rising clock edge and a zero otherwise. In Verilog that is just:

```verilog
module sample(input wire clk, a, b, output reg q);
  always @(posedge clk) q <= a & b;
endmodule
```

This is **register-transfer level** (RTL) design. It says what value to store and when. It does not say which gates implement the AND, where they sit or how far the data and clock travel to reach the register.

Read `posedge clk` as “at the low-to-high edge of the clock.” The expression `a & b` computes the AND of two single bits. The `<=` here is a **nonblocking assignment**, not a less-than comparison. At the edge the simulator evaluates the right-hand side and schedules the stored value to update later in the same simulation time step. This lets several registers sample the old values together. It does not specify the physical clock-to-Q delay.

Try an edge with a high and b low. The stored result is low. Let b rise while a stays high. The AND expression now evaluates to high, but q does not change until the next rising edge. Without a reset or initial value in this example, we cannot infer the starting value of q before the first successful sample.

{% include dtco/diagram.html unit="16" %}

### A logic expression has no physical length

**Logic synthesis** rewrites the computation as logic. **Technology mapping** selects implementations from an available cell library. A NAND followed by an inverter gives AND because the two inversions cancel. A library might instead supply a single AND cell. In either case the result drives the D input of a flip-flop. The **netlist** names each use of a cell, called an instance, and the connections between its pins.

Name the NAND U1 and the inverter U2. The notation U1/Y means pin Y of instance U1. With both inputs high, U1/Y settles low. The low at U2/A causes U2/Y to go high. Now move U2 closer to the register. The output wire can get shorter, but the wire from U1/Y to U2/A may grow. A faster connection at the last gate can come at the cost of a slower input to that gate.

Start at U1 and follow the signal forward. A longer first wire generally adds capacitance to the load on U1. That changes the lookup for U1's own delay and output slew. The wire also changes the waveform on its way to U2. At U2, a slower input can increase delay while a lighter output load can reduce it. Moving just one cell can change the lookup on **both axes**, with opposing effects. Even an exact measurement of how much wire length moved from one side of U2 to the other would not tell us the net change in arrival time.

A **process design kit** (PDK) supplies process-specific models, layers and rules. The standard-cell library supplies the implementations. Their views must agree. If instance U1 uses a particular NAND, its pin Y in the netlist must refer to the same output in the Liberty timing data and the LEF pin geometry. An SDC constraints file supplies the clock and other timing requirements so synthesis has a reason to choose a faster, larger cell.

### When does distance enter the design?

A **floorplan** sets the boundary of the **core**, the region reserved for the circuit. It specifies where large blocks such as memories and external pins go and which regions remain available for rows of cells. Power must reach those rows. **Placement** first looks for useful neighborhoods, balancing distance, timing and crowding. Legalization assigns cells to allowed sites without overlap. Nearby connected cells are attractive, but too many pins in one neighborhood can overwhelm its wires.

**Clock tree synthesis** (CTS) adds branches and drivers to distribute the clock. Even if the Verilog uses a single `clk` name, thousands of physical destinations cannot all sit at one point. The difference in delay between two branches gives the clock skew for that register pair. Timing checks can now use propagated clock delays instead of an idealized arrival.

{% include dtco/diagram.html unit="16" panel="2" %}

[Global routing](https://openroad.readthedocs.io/en/latest/main/openroad/grt/README.html) allocates approximate corridors through regions of finite capacity. [Detailed routing](https://openroad.readthedocs.io/en/latest/main/openroad/drt/README.html) chooses actual tracks, vias and pin connections. A region can have spare capacity in aggregate yet have no legal way to reach one particular pin.

Try moving U2 one site toward the register. Suppose the input span grows from 2 to 3 sites while the output span drops from 5 to 4. The sum stays at 7. If the new site is occupied, reject the move. If the input must now cross a channel with no free track, estimate the detour before favoring the shorter output. For a legal candidate, update loads and timing with the actual clock tree. Keep the move only if it helps the limiting check without creating a hold or routing problem.

### Why a smaller library can still need the same block area

Suppose a new cell library reduces total placed-cell area by 10%. If the team reduces the size of the entire block as well, some of the short wires may indeed get shorter. But how many wires will still fit side by side?

Draw a vertical line across the entire core, the region that contains our cells and their wiring. Every net with endpoints on opposite sides has to cross the line. Assume one horizontal routing layer, one independent track per crossing, no escape around the boundary, and two tracks reserved. For a square core of height $H$ and a deliberately coarse 2 µm pitch, count only full pitch intervals. The cut has $\lfloor H/2\rfloor-2$ usable crossings, with $H$ in µm.

Define **utilization** here as total placed-cell area divided by square core area. There are no fixed macros. With 960 µm² of cells at 60% utilization, the core area is 1,600 µm² and its side is 40 µm. Eighteen tracks are available. Seventeen independent nets fit the count.

For fixed cell area, lowering the target utilization makes the core larger. The area changes smoothly because we divide the cell area by that target. Take the square root to get the side of the square. Now divide by the pitch and discard the fractional part. This second calculation changes in steps: spare space only helps when it can accommodate a whole track.

Shrink the cells to 864 µm². The same utilization gives 1,440 µm² of core, with side about 37.95 µm. Only sixteen tracks remain. There is room for every cell, but a seventeenth wire has nowhere to cross.

Try seventeen nets at the smaller cell area. Keep the 10% saving and lower utilization from 60% to 59%. Look for the extra track at the cut. The cells did not change; the core grew just enough to admit another wire. Then raise demand to eighteen signals. How much of the original height can we give up?

{% include dtco/experiment.html lab="16" %}

At 59% the side is about 38.27 µm. That recovers the seventeenth crossing. It does not recover the eighteenth. The count gives a necessary condition: a deficit rules out this layout under our assumptions, but a surplus does not guarantee that the wires can reach their pins. A designer could also move endpoints, use another eligible layer, change the aspect ratio or free a blocked track.

<details markdown="1">
<summary>How much of the 10% saving can survive this particular cut?</summary>

Seventeen signals plus two reservations require at least 38 µm of side length. The smallest square satisfying both this cut and a maximum utilization of 60% has area 1,444 µm². The 10% cell saving becomes at most 9.75% here. At eighteen signals the lower bound jumps to 1,600 µm²: the original outline.

```python
from math import floor, sqrt

def capacity(area, utilization):
    side = sqrt(area/utilization)
    return floor(side/2) - 2

def minimum_square(area, demand, max_utilization=0.60):
    return max(area/max_utilization, (2*(demand+2))**2)

assert capacity(960, 0.60) == 18
assert capacity(864, 0.60) == 16
for demand in (17, 18):
    core = minimum_square(864, demand)
    print(demand, core, 100*(1-core/1600))
assert minimum_square(864, 18) == 1600
```

</details>

### Trace one wire from the drawing to the timing report

Go back to the connection from U1/Y to U2/A. The netlist names its endpoints but says nothing about a detour. The **DEF** file can record the placed cells and the actual route, including layer changes. To see why the detour matters electrically, we need the resistance and capacitance of the segments and vias.

Computing these parasitic elements from layout geometry and process data is **extraction**. A **SPEF** file describes the resulting electrical network for each extracted net. The timing tool can now calculate how the waveform at U1/Y changes on the way to U2/A. The full cell layouts and top-level geometry are combined into a layout file, commonly **GDSII**.

At each pin ask: **which model already includes this element?** If the Liberty arc was characterized with the drain contact inside the cell, do not add it to the external net. Likewise, check whether the receiving pin capacitance comes from the library or was included in the extracted values. Count it once.

Two checks answer different questions. **Design rule checking** (DRC) checks geometries such as wire widths and spacing against rules. **Layout versus schematic** (LVS) compares connectivity and devices extracted from the layout against the intended circuit. Two well-spaced wires attached to the wrong pins can pass a spacing check and fail LVS. Neither check establishes that the clock period is feasible.

{% include dtco/diagram.html unit="16" panel="3" %}

Read one path report from top to bottom. Some reports show both the **increment** at each pin and the **cumulative arrival time**. The increment from a NAND input to U1/Y is a cell delay. The next increment, from U1/Y to U2/A, is a wire delay. If only cumulative times are available, subtract the two arrivals **on that same path**. Do not add the cumulative times together.

For example, suppose U1/A rises at 60 ps while U1/B stays high. A 30 ps NAND increment puts U1/Y at 90 ps. If U2/A falls at 94 ps, the net increment is 4 ps. The next arc starts at U2/A and ends with U2/Y rising.

Which increment grew? A larger load can slow U1 itself, not just the wire. If the routed wire detours around a memory, inspect the placement and route. If the wire is short but U1 drives many more inputs than expected, inspect the netlist and loads. If the report has no parasitic data for this net at all, check whether the names in the timing database and SPEF match. Those three diagnoses call for different changes.

### Read one physical design before running it: Ibex on SKY130 HD

Our 300 ps example had two internal registers. A real block also exchanges data through pins on its boundary. How much time is left inside if the circuit outside it needs part of the period? The [OpenROAD Flow Scripts tutorial](https://openroad-flow-scripts.readthedocs.io/en/latest/tutorials/FlowTutorial.html) provides a public processor example with its own clock settings. The scripts are often called ORFS. Keep the [Ibex configuration](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/master/flow/designs/sky130hd/ibex/config.mk) with the checkout revision and tool versions when comparing runs.

Before running anything, read two small files. In [this revision of the configuration](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/e678204a75ca9935bc466dc7c4488b853e5e019f/flow/designs/sky130hd/ibex/config.mk), `DESIGN_NAME` is `ibex_core` and `CORE_UTILIZATION` is 50. That is a floorplanning target in percent, not a measurement after clock buffers and timing repairs have been added. Follow `SDC_FILE` to the [matching constraints](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/e678204a75ca9935bc466dc7c4488b853e5e019f/flow/designs/sky130hd/ibex/constraint.sdc). The clock period is 8.0 ns, and the I/O fraction is 0.2. What does that reserve?

{% include dtco/diagram.html unit="16" panel="4" %}

The script creates a clock on `clk_i` and a **virtual clock** with no physical pin. The second clock describes the timing of the world outside the block. It needs no clock tree inside the layout. The input delay models an arrival at the block boundary $8.0\times0.2=1.6$ ns after that reference. The output delay asks the block to produce a value 1.6 ns before the receiving reference edge.

On a simple one-cycle input-to-register path with aligned clock references, 6.4 ns remain for the internal path and setup. On a register-to-output path the same 6.4 ns include clock-to-Q. These are **different paths**: neither crosses both boundaries. A path between two internal registers crosses neither boundary. Neither external allowance applies to it. The diagram leaves out differences in clock arrival, uncertainty and path-specific exceptions. An actual timing report tells you which adjustments apply.

<details markdown="1">
<summary>Before comparing two runs, change just one assumption on paper</summary>

Suppose a second configuration keeps the fraction at 0.2 but changes the period to 7 ns. The allowance is now 1.4 ns and the nominal internal budget 5.6 ns. If an external device still needs the original 1.6 ns, the budget would be 5.4 ns instead. A frequency sweep can silently change the assumed performance of a neighboring block. Decide whether the external requirement is a fixed time or a fraction before you compare the runs.

</details>

<details markdown="1">
<summary>Run the design and identify the files behind a report</summary>

Start at the root of a configured ORFS checkout with its tools available. To test the 8.0 ns case, verify the revision and constraints above.

```bash
git rev-parse HEAD
cd flow
make DESIGN_CONFIG=./designs/sky130hd/ibex/config.mk
make gui_final DESIGN_CONFIG=./designs/sky130hd/ibex/config.mk
```

Run the following commands in the GUI's Tcl console.

After the area report, compare worst slack for max and min delay separately. Inspect the path increments in [the same fields used by ORFS](https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/e678204a75ca9935bc466dc7c4488b853e5e019f/flow/scripts/report_metrics.tcl). The power report depends on the activity available in this session.

```tcl
report_design_area
report_worst_slack -max
report_worst_slack -min
report_tns
report_checks -path_delay max -fields {slew cap input net fanout} -digits 4
report_checks -path_delay min -fields {slew cap input net fanout} -digits 4
report_power
```

</details>

<details markdown="1">
<summary>Where to look when two runs disagree</summary>

Under `results/sky130hd/ibex/base/`, compare the synthesized netlist `1_2_yosys.v` with the final netlist `6_final.v`. The [Makefile for the revision above](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/e678204a75ca9935bc466dc7c4488b853e5e019f/flow/Makefile#L399) shows how ORFS reads `1_2_yosys.v` to build the synthesis database `1_synth.odb`. Did optimization insert drivers or resize gates? Inspect `3_place.odb`, `4_cts.odb` and `5_route.odb` as snapshots of the physical database. For final timing, check that the intended constraints and parasitics from `6_final.spef` are actually loaded. A file existing on disk is not evidence of annotation.

Under `reports/sky130hd/ibex/base/`, inspect `congestion.rpt` and `5_route_drc.rpt` when generated. Distinguish an empty report after a successful check from a stage that never ran. Use the [flow variables](https://openroad-flow-scripts.readthedocs.io/en/latest/user/FlowVariables.html) to identify which floorplan dimensions or utilization targets were fixed.

Separate leakage, cell internal power and net switching power. A **VCD** records signal changes over time; a **SAIF** can summarize activity such as switching counts and time spent high. Check the workload, simulation interval and coverage of matching signal names. If default activity was used, a power estimate represents that assumption, not a measured workload.

</details>

### A routed design with no routing errors can still miss timing

A route that passes the layout checks can still take a long way around a crowded region. The checks tell us whether the shapes obey the rules, not how long it takes to charge that wire. Compare the routing and timing entries in the same run.

Open the [archived Ibex results](https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/759a184520a7efa5720a27066436fd9ec8d458e2/flow/designs/sky130hd/ibex/metadata-base-ok.json) for SKY130 HD, variant `base`. This is an upstream run dated 2025-02-14 with OpenROAD `v2.0-19022-g05f3fd926`. The recorded clock and the [archived SDC](https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/759a184520a7efa5720a27066436fd9ec8d458e2/flow/designs/sky130hd/ibex/constraint.sdc) agree on **10.0 ns**, not the 8.0 ns above. The archive revision identifies the file; the run did not record a usable scripts commit.

| Report field | Recorded result |
|:--|--:|
| Final instance area | 184,431 µm² |
| Core / die area | 300,280 / 304,549 µm² |
| Worst setup slack / setup TNS | −1.29703 / −251.904 ns |
| Setup / hold violations | 931 / 0 |
| Final detailed-route DRC errors | 0 |
| Estimated total power | 121.607 mW |

Divide instance area by core area to recover about 61.42% utilization. The final router error count says nothing about setup: **the slowest check missed by about 1.30 ns**. Zero hold violations does not tell us the smallest positive margin. Nor can we recover peak congestion from the final DRC count.

<details markdown="1">
<summary>Verify the fields, units and scope of the archived power estimate</summary>

Search for `finish__design__instance__area`, `finish__timing__setup__ws` and `detailedroute__route__drc_errors`. Use the final key, not a count suffixed with an iteration. For congestion, request the global routing report from that run.

The [archived platform settings](https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/759a184520a7efa5720a27066436fd9ec8d458e2/flow/platforms/sky130hd/config.mk) select TT, 25 °C, 1.8 V and OpenRCX rules. With those rules the [final report script](https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/759a184520a7efa5720a27066436fd9ec8d458e2/flow/scripts/final_report.tcl) extracts and reads back `6_final.spef`. These are configuration details. The summary does not establish per-net annotation coverage, activity source or workload.

Why not multiply `finish__power__total` by the platform's `1nW`? [OpenROAD's metric writer](https://github.com/The-OpenROAD-Project/OpenROAD/blob/05f3fd926b4c5c1d69672c5922a3fd04cbc99d1a/src/Metrics.tcl#L143-L164) stores the direct results of `design_power`, which [OpenSTA reports in watts](https://github.com/The-OpenROAD-Project/OpenSTA/blob/6e95d93a44f7c46bb572933f5e2f8a624135820b/power/Power.tcl#L83-L94). Internal 0.0546336 W, switching 0.0669734 W and leakage 7.62946e-08 W sum to 0.121607 W at the recorded precision. The estimate alone cannot establish energy per instruction.

</details>

<details markdown="1">
<summary>Read a complete path in a separate public timing report</summary>

The Ibex summary does not list pin-by-pin arrivals. The [ORFS setup repair tutorial](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/e678204a75ca9935bc466dc7c4488b853e5e019f/docs/tutorials/FlowTutorial.md#L1330-L1395) prints a max path for **Nangate45**, slow corner, ideal clock and placement-estimated RC on metal3. Its startpoint is `r1`, its endpoint `r2`. Read the last few pins before repair, in ns:

| Pin | Increment | Arrival |
|:--|--:|--:|
| `r1/Q` | 0.835 | 0.835 |
| Intermediate gates and nets through `u5/A` | 0.559 | 1.394 |
| `u5/Z` | 0.367 | 1.761 |
| `r2/D` | 0.048 | 1.809 |

The middle row is a difference of displayed arrivals. The final buffer costs 0.367 ns and the last net 0.048 ns. The clock period is 0.300 ns; subtract the library setup time of 0.155 ns to get a required time of 0.145 ns. Slack is $0.145-1.809=-1.664$ ns. The tutorial's later passing report also changes the period. Its slack change cannot be attributed to buffer changes alone.

</details>

**Would you run synthesis again after a technology change?**

<details markdown="1">
<summary>Ask which comparison you want</summary>

Hold the function, workload, timing constraints and area limit fixed. Distinguish three comparisons:

1. **Fixed routes.** Verify that sites, rails, pins and rules still match. If only external wire resistance changes, update the parasitics and propagate timing and power again. An unchanged cell at the same PVT can reuse its tables, but the lookup points may move.
2. **Fixed mapped netlist, new placement and routing.** Keep instances and connections fixed, disabling insertion and resizing. Specify whether the clock tree is part of that netlist. Rebuild the physical layout and extract it. This tests whether moving the same cells helps.
3. **New synthesis and layout.** Let mapping change too. Different cells can change the number of crossings that set the core size.

A change inside the cell, such as a lower contact resistance, requires updating the device model or internal extraction once and recharacterizing the affected arcs in all three comparisons. If the pins move, a fixed-route comparison may no longer exist.

</details>

Return to our two hypothetical branches, not the Ibex run. Suppose clock tree synthesis has fixed the skew at 20 ps, and timing with the routed wires gives the 295 ps late arrival and 40 ps early arrival. To keep the 300 ps period we now need a data-path repair.

## Repairing a path without breaking another
{: #unit-17 }

The early signal reaches D before the receiver has finished sampling the old value. A delay right at D would protect that value whichever branch sent the disturbance. Try adding that delay **after** the two branches merge. Suppose we can shift every arrival 5 ps later. The early disturbance moves from 40 ps to 45 ps and hold just passes. But the late arrival moves from 295 ps to 300 ps. Our setup deadline is 275 ps. We made a 20 ps failure into a 25 ps failure.

Making that shared path faster would do the reverse. We need to change something on A that B does not use, and something on B that A does not use. The clock tree stays fixed. The two limits at D, 45 ps and 275 ps, stay fixed too.

{% include dtco/diagram.html unit="17" %}

### Speed up A: what does the preceding driver see?

Choose a drive strength $x$ of 1, 2, 3 or 4 for gate U on A. Hold its output load fixed. As effective drive scales with $x$, suppose the load-dependent part of U's delay falls as $100/x$ ps. The input capacitance grows with size. Assume the preceding stage takes 20 ps longer per additional size unit.

Why opposite signs? For a given voltage swing, the charge the gate must move at its output is roughly fixed if the external capacitance stays fixed. Delivering that charge with twice the current would halve this part of the delay. On the input side a wider channel generally puts more gate area on the preceding net. The preceding driver has no more current than before but must now supply extra charge. The two terms below model these effects independently; they are not a rule for scaling all the delays in a library.

At the original size, U accounts for 100 ps of the 220 ps in gates. That leaves 120 ps in the other gates. Add the 60 ps clock-to-Q delay and 15 ps in wires to get 195 ps. This already includes the preceding gate's original delay. Add **only its change** when U grows:

$$
\begin{aligned}
\frac{A_{\rm late}(x)}{\rm ps}
&=195+20(x-1)\\
&\quad+\frac{100}{x}.
\end{aligned}
$$

At size 2 the gate itself saves 50 ps, but the path saves only 30 ps. At size 4 the gate saves 75 ps, yet the path saves just 15 ps. The largest gate therefore leaves the path at 280 ps, missing setup by 5 ps. Ignoring the cost at the preceding stage would have predicted a comfortable pass.

<details markdown="1">
<summary>Why is the best continuous size near 2.24?</summary>

Differentiate the model: the slope is $20-100/x^2$. It vanishes at $x=\sqrt{5}$, and $200/x^3$ is positive there. Compare the available sizes on either side. Size 2 gives 265 ps and size 3 gives about 268.33 ps. In a library the actual discrete choices, input slews and parasitics matter more than the continuous optimum.

</details>

### Slow down B: how many buffers are too many?

Insert a **buffer**, a cell that repeats the input logic value, on the early branch B. It takes time to respond but can also isolate a large capacitance from a weak driver. On a long loaded net a buffer may even *speed up* the receiver. Here assume a short branch where each insertion increases the recomputed earliest arrival by 8 ps and the latest by 16 ps.

{% include dtco/diagram.html unit="17" panel="2" %}

The early arrival at D through B was 40 ps. That is enough information to check hold, but now we are making B slower. We need to know **how late B can be** as well. Assume its unbuffered latest arrival is 230 ps.

Let $m$ be the number of buffers on B. The earliest and latest arrivals **through B** are $40+8m$ and $230+16m$ ps. One buffer moves those bounds to 48 ps and 246 ps. This does not guarantee that D has settled by then: a change on A could still arrive later. With three buffers, B alone can take 278 ps, past the setup deadline.

For this exercise A never changes before 100 ps, so B sets the earliest arrival for all choices from zero to four buffers. The latest arrival is the larger of A and B. The model holds the delay through the shared gate fixed even if the input slew changes. A buffer **after** the merge would delay both paths, not just B.

Start at size 1 with no buffer and Stress off. Set the size to 2. The selected blue point moves down: A now meets setup. Hold still fails because the first change comes through B.

Add a buffer on B. The hold bar improves as B's **earliest** arrival moves later. The orange line also rises, but it shows B's **latest** arrival. While it stays below the selected blue point, A still sets the setup slack. Add more buffers until the orange line overtakes the blue point. Which path now limits the clock speed?

{% include dtco/experiment.html lab="17" %}

How many combinations pass? Hold requires at least one buffer. Setup on B allows at most two. Only sizes 2 and 3 on A fall below the deadline. That leaves four combinations. If a size step and a buffer cost the same, which uses the least extra area?

<details markdown="1">
<summary>Why a greedy repair might stop too soon</summary>

Size 2 and one buffer cost two extra units. Start from size 1 with no buffer and consider the edits one at a time. Adding just the buffer fixes hold but leaves setup at −20 ps. Changing just the size fixes setup but leaves hold at −5 ps. An optimizer that rejects every intermediate design with even one remaining violation cannot take either step. A useful intermediate objective is smaller violation, provided the final design is still tested against every constraint.

</details>

### The same repair under different operating conditions

A **mode** describes how the circuit operates, such as normal operation or a scan test, in which test data can be shifted through a chain of registers. A **corner** specifies conditions such as device models, supply, temperature and interconnect parameters. **Multi-corner, multi-mode** analysis (MCMM) checks the applicable combinations. A path can matter in one mode and be disabled in another. A condition that makes data fast can also move the clock, so hold cannot be inferred from data delay alone.

Turn on Stress. This second analysis gives 12 ps later worst arrivals and 4 ps earlier first disturbances than the first analysis, with the same required times. These are stipulated stress margins, not a model of a particular process corner. Size 2 and one buffer used to give 10 ps setup slack and 3 ps hold slack. They now give −2 and −1 ps. A second buffer repairs hold but does nothing about the 277 ps arrival on A.

<details markdown="1">
<summary>Enumerate all edits and find the smallest period for both analyses</summary>

Charge one extra area unit per size step and one per buffer. This toy cost counts added area, not actual power. Minimize the period first, then cost. The setup deadline shifts by one picosecond per picosecond of added period. Hold is unchanged.

The constants in `margins` come from the original clock checks. Setup allows $T+20-35-10=T-25$ ps. The first transition must wait until $20+20+5=45$ ps for hold. The `stress` flag selects the original arrivals or their less favorable alternatives.

```python
def margins(x, m, period, stress):
    a = 195 + 20*(x-1) + 100/x
    b = 230 + 16*m
    late = max(a, b) + 12*stress
    early = 40 + 8*m - 4*stress
    return period - 25 - late, early - 45

assert margins(2, 1, 300, 0) == (10, 3)
assert margins(2, 1, 300, 1) == (-2, -1)
feasible = [(t, x-1+m, x, m)
            for t in range(260, 351)
            for x in range(1, 5) for m in range(5)
            if all(min(margins(x, m, t, c)) >= 0 for c in (0, 1))]
print(min(feasible))
assert min(feasible) == (302, 3, 2, 2)
```

There is no passing edit at 300 ps in this menu. A 302 ps period with size 2 and two buffers gives zero worst setup slack and 7 ps worst hold slack. We have found the fastest period achievable with **these particular edits**. It is not a passing solution to a fixed 300 ps requirement.

</details>

### Will the repair fit in the row?

**Timing closure** means meeting the specified timing checks together. A larger cell may displace neighbors. A buffer needs a legal site and two routable nets. A lower-threshold variant can often provide more drive at the cost of more leakage. This is **multi-Vt** optimization when a library supplies several threshold choices. Even a footprint-compatible swap needs updated timing and power.

{% include dtco/diagram.html unit="17" panel="3" %}

Read the top row as ten legal placement sites. U occupies two. Suppose the only stronger version needs three. There are two unused sites, but neither adjoins U. Enlarging it in place would overlap X. If X is movable, shift X one site to the right, then enlarge U into the vacated site. A single site now remains for a small buffer. If X and the driver are fixed, the same count of free sites gives a very different answer. This row illustrates placement; its site counts are independent of the cost units in the timing exercise.

Trace one side effect. Suppose a pin on X drives a separate register above this row. Moving X can lengthen that wire, even though the logic and the drive strength of X did not change. The additional load can change both the delay through X and the slew seen by the next cell. A timing report filtered to paths through U would miss that endpoint.

<details markdown="1">
<summary>How to tell whether a proposed edit survived routing</summary>

Save the original path report with the launch and capture pins, the mode and corner, and the clock contributions. After the edit, check that the new cell occupies legal sites. Compare the input capacitance seen by the preceding driver and the cell and wire contributions along the old path. Then request the worst setup and hold paths again **without restricting the search to that endpoint**. If the worst endpoint has changed, both reports are useful: one explains the local effect, the other determines what still limits the design.

</details>

For an ordinary OpenROAD design the [Resizer documentation](https://openroad.readthedocs.io/en/latest/main/openroad/rsz/README.html) describes resizing, buffering and threshold swaps. Compare timing before and after legalization, update the routing and parasitic estimates, and inspect all affected endpoints. Check maximum transition time and load limits as well. A slack improvement based on a wire that no longer fits is not a finished repair.

The [ISPD 2027 contest](https://github.com/ABKGroup/ISPD27-Contest) places this decision after clock tree synthesis. Its permitted operations and scoring rules belong to that particular benchmark. The worked example in {% include dtco/ispd.html %} follows the timing and cost reports of a public design. The toy area units above are not its score.

### A final timing review: what exactly fixed the path?

Suppose size 2 and two buffers already meet the original analysis. A colleague proposes one more buffer because it adds another 8 ps of hold margin. Which endpoint would you inspect first? If 300 ps is mandatory under stress, what would actually need to change?

<details markdown="1">
<summary>Look at the very endpoint whose hold slack improved</summary>

With two buffers the latest B arrival is 262 ps, just before A at 265 ps. With three, B reaches 278 ps and becomes the late path. The endpoint's setup slack drops from 10 ps to −3 ps. Checking only the old critical path A would miss the failure completely.

For the stress check, keep size 2 and **two** buffers. The late times through A and B are 277 ps and 274 ps. The earliest disturbance is at 52 ps. A misses by 2 ps; B has only 1 ps to spare on setup, though hold has 7 ps. A candidate edit that saves 3 ps on A alone, with no other effect, would make the two branches tie at 274 ps. The setup margin would then be 1 ps. Saving another 10 ps on A alone would not improve that margin at all.

This specifies what to look for in a new placement or cell option. It does not establish that an available option can deliver the saving. Recalculate the loads, slews and wire delays, then check both paths again.

</details>

Suppose we do find a legal, routed 300 ps solution. Was the technology better, or did we allow this version to use more buffers, more area and more power? A fair comparison has to say which edits were allowed, use the same workload and timing requirements, and decide what must stay fixed. One useful question is how fast each implementation can run **under the same power limit**.

---
title: "DTCO 05 · When a bigger gate slows down the circuit"
description: "Two inverters in series drive a row of switches. A larger second inverter charges the row faster but loads the first inverter more heavily. Which size minimizes the total delay?"
date: 2026-12-05 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, cmos, gate-sizing]
topic: dtco
math: true
lang: en
translation_key: dtco-05
series: dtco-from-scratch
series_order: 5
dtco_id: "05"
dtco_part: II
image:
  path: /assets/img/posts/dtco/05-cover.png
  alt: "Two cascaded inverters and stacked delay bars for three sizes of the second gate."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/05-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1012
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

An enable signal has to reach a whole row of switches. The collection of gates at the far end needs charge. The obvious fix is to put a much bigger transistor on the job.

Put two inverters in series between the source and the row. Together they form a **buffer**: the second inversion restores the original logic value. Now double the widths of both transistors in the second inverter. It can supply more current to the row, but the first inverter has to drive twice as much gate area. Which effect wins?

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## A gate is a load before it is a driver

There are two uses of the word *gate* here. A MOSFET gate is an electrode. A logic gate is a circuit, such as the triangle with a small circle in the drawing. The circle means inversion: a low input gives a high output, and a high input gives a low output. Starting with a low enable signal, the wire between the inverters is high and the row is low. Raise enable: the first NMOS discharges that wire. The second PMOS then charges the row **from its own supply connection**. The first stage does not have to deliver the charge that ends up on the row.

That separation is why inserting a driver can help. It also tells us what to count. At the intermediate wire include the drains of the first inverter and the two gate electrodes of the second. At the far end include the drains of the second inverter and the switch inputs. Counting the switch inputs at both nodes would make the first inverter look much slower than it is.

For a first estimate, divide the charge needed for a full input swing by the supply voltage. This gives a single effective input capacitance. Let $C_0$ be that capacitance for a unit inverter and $R_0$ the effective resistance of its conducting path. At size $s$, approximate these by $sC_0$ and $R_0/s$. A wider channel provides more parallel paths for current, but also more gate area to charge. Assume continuous widths and negligible contact resistance.

## Where the factor of log two comes from

First consider just the falling edge. Replace the conducting NMOS by a resistor $R$ to ground, turn the PMOS off and collect all the capacitance at that output into $C$. If the output is at voltage $v$, the discharge current is $v/R$. The charge still on the capacitor is $Cv$. Their signs matter: a positive current leaving the node **reduces** its charge.

$$
C\frac{dv}{dt}=-\frac{v}{R},
\qquad v(0)=V_{DD}.
$$

The current halves when the voltage halves. A straight ramp at the initial current would therefore reach the midpoint too soon. The exponential $v(t)=V_{DD}\exp[-t/(RC)]$ satisfies both the differential equation and its initial condition. At the midpoint the exponential must equal $1/2$, so $t_{50}=RC\ln 2$. On a rising edge the same argument applies to the voltage still missing, $V_{DD}-v$, with the resistance of the PMOS.

{% include dtco/diagram.html panel="2" %}

For $R=2$ kΩ and $C=5$ fF the time constant is $10$ ps. The half-supply crossing comes at $6.93$ ps, not at $10$ ps. Doubling the total capacitance at the same resistance moves the crossing to $13.86$ ps. These are ideal input steps. With a gradual input both devices can conduct, and the propagation delay is measured **from** the input crossing.

Now separate the load $C_L$ outside the gate from the local drain capacitance $sC_p$. Substituting both contributions and the scaled resistance gives

$$
t_{50}\approx(\ln 2)\frac{R_0}{s}(C_L+sC_p).
$$

Divide by the time unit $\tau=(\ln 2)R_0C_0$. Only the first term gets smaller with size:

$$
d=\frac{t_{50}}{\tau}\approx
\underbrace{\frac{C_L}{sC_0}}_{h}
+\underbrace{\frac{C_p}{C_0}}_{p}.
$$

The **electrical effort** $h$ is the external load capacitance divided by the gate's own input capacitance. The **parasitic delay** $p$ is what remains in this model when the external load is removed. Doubling the width doubles the local diffusion capacitance just as it halves the resistance.

**Fan-out** can mean the number of destinations. It is not always a good measure of $h$. Four identical copies of the driver as loads give an FO4 inverter test with $h=4$ if wire capacitance is negligible. One input four times as large also gives $h=4$. Those circuits need not have the same wire lengths or input waveforms. A controlled [FO4 benchmark](https://pages.hmc.edu/harris/research/FO4.pdf) even specifies how the edge driving the test inverter is generated.

## The best second stage is not the largest

Fix the first stage at size one. Let the row present $64C_0$, with no intermediate branch or wire load. Choose $p=1$ for both stages.

The first inverter drives the input of the second, so its electrical effort is the size of the second inverter. The second drives the fixed row, so doubling its size halves its effort. To add the delays, assume equal effective pull-up and pull-down resistances at unit size and treat each input as a step at its midpoint crossing. This neglects the effect of the first output slew on the second delay. The total in units of $\tau$ is

$$
D(s)=(1+s)+(1+64/s).
$$

At $s=4$ the two stages take $5+17=22$. At $s=8$ they take $9+9=18$. Going to $s=16$ gives $17+5=22$. The last stage really does get faster. An oscilloscope triggered at its input would reward exactly the change that makes the complete path slower.

There is a quick way to locate the minimum without trying every width. The extra delay over $18$ is

$$
\begin{aligned}
D(s)-18&=s+\frac{64}{s}-16\\
&=\frac{(s-8)^2}{s}.
\end{aligned}
$$

A physical size is positive. The right side cannot be negative and it vanishes only at $s=8$. The minimum is fairly flat: at $s=7$ the penalty is only $1/7$ of a time unit. If the smaller gate clears the timing requirement, a small delay penalty may be worth the area saved.

Try doubling the second stage before and after the minimum. Then change the load. The size that balances the two efforts moves with it.

{% include dtco/experiment.html %}

<details markdown="1">
<summary>Why a geometric progression minimizes the delay</summary>

For $N$ inverters in a chain with sizes $s_1=1,\ldots,s_N$, write $s_{N+1}=H=C_L/C_0$. Multiplying the successive ratios $h_i=s_{i+1}/s_i$ cancels every intermediate size. The product is $H$. Their sum is smallest when they are equal, by the arithmetic–geometric mean inequality:

$$
D_{\min}(N)=N\left(p+H^{1/N}\right).
$$

For $H=64$ a single inverting stage takes $65$ units. Three inverting stages of sizes $1,4,16$ take $15$ units and preserve the same overall inversion. Five take about $16.49$ units at their own optimum. More stages keep reducing each effort but charge another parasitic delay every time. If the output must be noninverting, compare even stage counts instead.

An intermediate wire adds capacitance that does not scale with the next gate. A branch makes the driver see more load than the one path follows. Either breaks this simple cancellation of load ratios.

</details>

## A NAND input and a NOR input are different loads

Suppose the row must stay off during a reset. A gate with two inputs could combine enable with a second bit that tells us whether operation is allowed. Label the inputs $A$ and $B$; write $1$ for high and $0$ for low. AND is high only for two highs. OR is high for either high, including both. NAND and NOR invert those answers. In [static CMOS](https://computationstructures.org/lectures/cmos/cmos.html) we can read the logic straight from the conducting paths.

{% include dtco/diagram.html panel="3" %}

Trace the two networks with $A=1$ and $B=0$. In the NAND, NB interrupts the series discharge path, and PB alone connects the output to the supply. In the NOR, NA alone connects the output to ground, and PA interrupts the series charging path. The **same input voltages** produce opposite outputs.

Now hold $B=1$ and toggle $A$. The NAND acts as an inverter. The NOR output stays low, even though its input capacitance still has to charge and discharge. To time the NOR from A, hold $B=0$ instead. For the row example, let B go low during reset. A NAND followed by an inverter now gives an AND: the row can go high only when both inputs are high. To measure the delay of that path from A, release reset first. The number of input pins is called the **fan-in**. Both gates have the same fan-in, but how much capacitance does each present at A?

Assume equal drive from a width-one NMOS and a width-two PMOS. Match the weakest conducting path in each direction to that inverter. In a NAND, one PMOS may have to charge the output alone, so keep each at width two. To discharge, double each series NMOS to width two so the pair has the resistance of one unit NMOS. Each input controls widths $2+2=4$, against $1+2=3$ for the inverter. For a NOR, one NMOS may have to discharge the output alone. Keep each at width one. The series PMOS pair needs width four per device, so each input controls $1+4=5$.

The ratio of input capacitances **at matched output drive** is the **logical effort** $g$. Taking input capacitance proportional to the total width controlled by that input gives $g=4/3$ and $5/3$, respectively. In [Harris's logical effort model](https://pages.hmc.edu/harris/class/e158/10/lect6.pdf), the gate delay becomes $d=gh+p$: at a given input capacitance the gate drives like an inverter with only $1/g$ as much input capacitance. Each gate has its own $p$.

<details markdown="1">
<summary>What changes in a stack or a compound gate?</summary>

In Boolean notation, juxtaposition means AND, a plus sign means OR, and a bar means inversion. In particular, $1+1=1$ in this notation.

For an AND-OR-invert gate with output $\overline{AB+C}$, put the series pair controlled by $A,B$ in parallel with the single NMOS controlled by $C$. The PMOS network has the dual connection: $A,B$ in parallel, in series with $C$. The OR-AND-invert function $\overline{(A+B)C}$ reverses the grouping. Different inputs can have different efforts even within one gate.

Two conducting transistors in series do not, in general, behave like two identical resistors. Their middle node changes each device's bias and holds charge. Which input switches last can change the delay. A timing library therefore distinguishes the paths from individual inputs to the output.

</details>

## Spend the same input budget

Return to the enable path without reset. Holding the first inverter at unit size keeps the load on the signal source fixed. The code compares the best continuous sizes **for each stage count**. It takes the minimum of pairs ordered by delay first, then by count. With a noninverting output the best of these even counts is four. Its ideal size ratio is $64^{1/4}\approx2.83$. A catalog of actual gates need not offer that ratio.

```python
def best_chain(load, inverting):
    # First gate fixed at one. Only compare equal output polarities.
    counts = range(1 if inverting else 2, 11, 2)
    return min((n * (1 + load**(1/n)), n) for n in counts)

delay, stages = best_chain(64, True)
assert stages == 3 and abs(delay - 15) < 1e-9
print(best_chain(64, False))
```

**Design problem.** The sizes available for a two-stage noninverting path are $1,2,4,8,16$. The first gate is fixed at one. For a load of $36C_0$, which second gate should you buy? What if the first gate can drive at most $5C_0$?

<details markdown="1">
<summary>Compare the two legal choices around the optimum</summary>

The continuous optimum is $\sqrt{36}=6$. The neighboring sizes give $D(4)=15$ and $D(8)=14.5$. Choose eight unless the first gate has the load limit. Then four is the largest legal choice and also the quickest one. Rounding a continuous solution without checking the load limit could produce an unusable design.

</details>

An odd number of inverters gives a curious alternative to timing a single pulse. Connect the last output to the first input. If the circuit oscillates, how much can its frequency tell us about the delay of one inverter?

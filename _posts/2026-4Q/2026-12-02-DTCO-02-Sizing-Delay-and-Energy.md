---
title: "DTCO 02 - How big should a buffer be? Delay, power and energy"
description: "Choose a buffer for an enable signal, check its delay against a ring oscillator and calculate the energy cost of each pulse."
date: 2026-11-22 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, cmos, gate-sizing, ring-oscillator, spice, low-power]
topic: dtco
math: true
lang: en
translation_key: dtco-02
series: dtco-from-scratch
series_order: 2
dtco_id: "02"
dtco_units: ["05-Fanout-and-Sizing","06-Ring-Oscillator","07-Switching-Energy"]
image:
  path: /assets/img/posts/dtco/05-cover.png
  alt: "Two cascaded inverters and stacked delay bars for three sizes of the second gate."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/05-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1160
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

One wire turns on a row of switches. An **enable** signal goes high to close the switches and low to open them again. Each switch presents a MOS gate to the wire. With a whole row attached, charging all those gates directly would take too long. Put two inverters between the control circuit and the row. Two inversions preserve the command, while the last inverter supplies the charging current. Together they form a **buffer**.

Suppose the row must respond within $120$ ps in **both** directions. Measure from the instant the command crosses half the supply to the instant the row wire does the same. This is an electrical timing specification for the wire, not a claim about when a particular switch is fully on.

The first inverter must stay small: the circuit issuing the command can drive only one unit input. For the second we can choose four, eight or sixteen times the unit width, scaling both transistors together. Wider transistors can supply more current to the same row of switches. On that basis we might choose the widest pair to leave the most time to spare. But those two gates are themselves the load on the first inverter. How much time does the first stage give up to save time in the second? Among the designs that meet the deadline we want the one that draws the least energy per pulse.

{% include dtco/notebook.html %}

## Sizing an enable buffer
{: #unit-05 }

{% include dtco/diagram.html unit="05" %}

### Which wire gets charged by which transistor?

Read the upper drawing from left to right. A triangle ending in a small circle is an inverter; the circle means that the logic value flips. A *logic gate* is a circuit like this one. A *MOS gate* is the electrode of a transistor. Here the first inverter drives one logic gate, the second inverter. Charging its input means charging **two** MOS gate electrodes connected to the same wire.

Start with enable low. The first PMOS holds the intermediate wire high. That turns on the second NMOS, keeping the row low. Now raise enable. The first NMOS discharges the intermediate wire. As its voltage falls the second PMOS turns on, charging the row **from its own supply connection**. Charge for the row never has to pass through the first inverter.

To work out the load, stop at each wire in turn. On the first wire, count the drains of the first inverter and the gates of the second. On the row wire, count the drains of the second inverter and the switch inputs. Widening the second inverter helps it charge the row, but makes the first wire harder to discharge. The two bars in each row of the figure represent these two waiting times.

For a first estimate, divide the charge needed for a full input swing by the supply voltage. This gives a single effective input capacitance. Let $C_0$ be that capacitance for a unit inverter and $R_0$ the effective resistance of its conducting path. At size $s$, approximate these by $sC_0$ and $R_0/s$. A wider channel provides more parallel paths for current, but also more gate area to charge. Assume continuous widths and negligible contact resistance.

### From a discharge current to a delay

First consider just the falling edge. Replace the conducting NMOS by a resistor $R$ to ground, turn the PMOS off and collect all the capacitance at that output into $C$. If the output is at voltage $v$, the discharge current is $v/R$. The charge still on the capacitor is $Cv$. Their signs matter: a positive current leaving the node **reduces** its charge.

$$
C\frac{dv}{dt}=-\frac{v}{R},
\qquad v(0)=V_{DD}.
$$

The current halves when the voltage halves. A straight ramp at the initial current would therefore reach the midpoint too soon. The exponential $v(t)=V_{DD}\exp[-t/(RC)]$ satisfies both the differential equation and its initial condition. At the midpoint the exponential must equal $1/2$, so $t_{50}=RC\ln 2$. On a rising edge the same argument applies to the voltage still missing, $V_{DD}-v$, with the resistance of the PMOS.

{% include dtco/diagram.html unit="05" panel="2" %}

For $R=2$ kΩ and $C=5$ fF the time constant is $10$ ps. The half-supply crossing comes at $6.93$ ps, not at $10$ ps. Doubling the total capacitance at the same resistance moves the crossing to $13.86$ ps. These are ideal input steps. With a gradual input both devices can conduct, and the propagation delay is measured **from** the input crossing.

Go back to the row. Imagine disconnecting every switch from the second inverter. The two drains forming its output still have capacitance. Call their combined value $C_p$ at unit size. The portion we disconnected is the external load $C_L$. At size $s$ the output must charge both $C_L$ and $sC_p$, through an effective resistance reduced to $1/s$ of its unit-size value:

$$
t_{50}\approx(\ln 2)\frac{R_0}{s}(C_L+sC_p).
$$

We can compare the three candidates before assigning a value in picoseconds to the delay. Use $\tau=(\ln 2)R_0C_0$ as one unit of time. The factors of resistance and capacitance cancel when we divide by this unit:

$$
d=\frac{t_{50}}{\tau}\approx
\underbrace{\frac{C_L}{sC_0}}_{h}
+\underbrace{\frac{C_p}{C_0}}_{p}.
$$

The **electrical effort** $h$ is the external load capacitance divided by the gate's own input capacitance. The **parasitic delay** $p$ is what remains in this model when the external load is removed. Doubling the width doubles the local diffusion capacitance just as it halves the resistance.

**Fan-out** can mean the number of destinations. It is not always a good measure of $h$. Four identical copies of the driver as loads give an FO4 inverter test with $h=4$ if wire capacitance is negligible. One input four times as large also gives $h=4$. Those circuits need not have the same wire lengths or input waveforms. A controlled [FO4 benchmark](https://pages.hmc.edu/harris/research/FO4.pdf) even specifies how the edge driving the test inverter is generated.

### The best second stage is not the largest

Suppose the switch inputs together present $64C_0$. This specifies their total capacitance, not how many switches there are. Neglect the two wires' own capacitances and assume no branch leaves the intermediate wire. For a first estimate let $p=1$ for both stages: each inverter's output drains together have the same capacitance as that inverter's input.

For the first stage the external load is the input of the second, or $sC_0$. Dividing by its own input capacitance gives $h_1=s$. The second stage drives the row, so $h_2=64/s$.

Start the clock when the buffer input crosses half the supply. Record the same crossing on the intermediate wire, then at the output. Adding the intervals gives the total delay exactly: the end of the first interval is the start of the second.

The approximation comes in estimating each interval. We replace each input waveform by a step at its midpoint crossing. This neglects the effect of **slew** on the next gate’s delay. Slew is the time a signal takes to traverse a specified voltage range. For now take the same effective resistance for a rising or falling output. The total delay in units of $\tau$ is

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

Select the three sizes below with the load set to $64$. As you enlarge the second inverter, the first stage takes longer and the second gets faster. Follow the point on the total-delay curve. Now reduce the load to $16$. Only the second stage benefits from the smaller load. Which size now balances the two delays? The optimum has moved to $s=4$: a bigger driver would save too little time on the smaller row.

For the original row the quickest buffer takes $18\tau$. Does it meet the deadline? If $\tau=5$ ps, all three candidates qualify. If $\tau=6$ ps, only the middle one does. We need a measurement of $\tau$ in picoseconds. We also need to test the assumption that the two directions take equally long.

{% include dtco/experiment.html lab="05" %}

<details markdown="1">
<summary>Why a geometric progression minimizes the delay</summary>

For $N$ inverters in a chain with sizes $s_1=1,\ldots,s_N$, write $s_{N+1}=H=C_L/C_0$. Multiplying the successive ratios $h_i=s_{i+1}/s_i$ cancels every intermediate size. The product is $H$. Their sum is smallest when they are equal, by the arithmetic-geometric mean inequality:

$$
D_{\min}(N)=N\left(p+H^{1/N}\right).
$$

For $H=64$ a single inverting stage takes $65$ units. Three inverting stages of sizes $1,4,16$ take $15$ units and preserve the same overall inversion. Five take about $16.49$ units at their own optimum. More stages keep reducing each effort but charge another parasitic delay every time. If the output must be noninverting, compare even stage counts instead.

An intermediate wire adds capacitance that does not scale with the next gate. A branch makes the driver see more load than the one path follows. Either breaks this simple cancellation of load ratios.

</details>

### Does the same sizing rule work if we add reset?

Suppose the row must stay off during a reset. A gate with two inputs could combine enable with a second bit that tells us whether operation is allowed. Label the inputs $A$ and $B$; write $1$ for high and $0$ for low. AND is high only for two highs. OR is high for either high, including both. NAND and NOR invert those answers. In [static CMOS](https://computationstructures.org/lectures/cmos/cmos.html) we can read the logic straight from the conducting paths.

{% include dtco/diagram.html unit="05" panel="3" %}

Trace the two networks with $A=1$ and $B=0$. In the NAND, NB interrupts the series discharge path, and PB alone connects the output to the supply. In the NOR, NA alone connects the output to ground, and PA interrupts the series charging path. The **same input voltages** produce opposite outputs.

Now hold $B=1$ and toggle $A$. The NAND acts as an inverter. The NOR output stays low, even though its input capacitance still has to charge and discharge. To measure a delay through the NOR from A, hold $B=0$ instead.

For the row, let B go low during reset. Replacing the **first** inverter with a NAND makes the whole buffer an AND: only a high enable and a high permission signal together can turn the switches on. During reset there is no output edge to time. After reset we recover the original logic function. Do we also recover the original delay?

The number of input pins is the **fan-in**. NAND and NOR have the same fan-in. To find how much capacitance each presents at A, count transistor widths rather than pins.

Assume equal drive from a width-one NMOS and a width-two PMOS. Match the weakest conducting path in each direction to that inverter. In a NAND, one PMOS may have to charge the output alone, so keep each at width two. To discharge, double each series NMOS to width two so the pair has the resistance of one unit NMOS. Each input controls widths $2+2=4$, against $1+2=3$ for the inverter. For a NOR, one NMOS may have to discharge the output alone. Keep each at width one. The series PMOS pair needs width four per device, so each input controls $1+4=5$.

The ratio of input capacitances **at matched output drive** is the **logical effort** $g$. Taking input capacitance proportional to the total width controlled by that input gives $g=4/3$ and $5/3$, respectively. In [Harris's logical effort model](https://pages.hmc.edu/harris/class/e158/10/lect6.pdf), the gate delay becomes $d=gh+p$: at a given input capacitance the gate drives like an inverter with only $1/g$ as much input capacitance. Each gate has its own $p$.

There is a practical snag with the reset option. A NAND as strong as the original first inverter would exceed the input budget. To bring its input back down from four units of width to three, scale all its devices by $3/4$. That raises its effective resistance by $4/3$, even before accounting for any extra capacitance inside the gate. Getting the right truth table did not preserve the old timing calculation.

<details markdown="1">
<summary>What changes in a stack or a compound gate?</summary>

In Boolean notation, juxtaposition means AND, a plus sign means OR, and a bar means inversion. In particular, $1+1=1$ in this notation.

For an AND-OR-invert gate with output $\overline{AB+C}$, put the series pair controlled by $A,B$ in parallel with the single NMOS controlled by $C$. The PMOS network has the dual connection: $A,B$ in parallel, in series with $C$. The OR-AND-invert function $\overline{(A+B)C}$ reverses the grouping. Different inputs can have different efforts even within one gate.

Two conducting transistors in series do not, in general, behave like two identical resistors. Their middle node changes each device's bias and holds charge. Which input switches last can change the delay. A timing library therefore distinguishes the paths from individual inputs to the output.

</details>

<details markdown="1">
<summary>What if we could insert more stages instead?</summary>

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

</details>

**Design problem.** The sizes available for a two-stage noninverting path are $1,2,4,8,16$. The first gate is fixed at one. For a load of $36C_0$, which second gate should you buy? What if the first gate can drive at most $5C_0$?

<details markdown="1">
<summary>Compare the two legal choices around the optimum</summary>

The continuous optimum is $\sqrt{36}=6$. The neighboring sizes give $D(4)=15$ and $D(8)=14.5$. Choose eight unless the first gate has the load limit. Then four is the largest legal choice and also the quickest one. Rounding a continuous solution without checking the load limit could produce an unusable design.

</details>

Keep the original two inverters, without reset, and the original row. We know which size minimizes the *sum* of the two relative delays. To compare either direction with $120$ ps, what could we learn from a small test circuit made with the same unit inverter?

## What a ring oscillator measures
{: #unit-06 }

A single inverter might take only $10$ ps to switch. A probe would need to distinguish two edges almost on top of each other. Instead, make the same transition repeat many times and time the whole sequence. A loop with an odd number of inverters can do that on its own. This is a **ring oscillator**.

Once the waveform repeats, count rising edges at one node over a known interval. The count divided by the interval gives the frequency. A counter connected directly to that node adds load and changes the frequency. In the circuit below, a buffer takes on the job of driving the counter. Only its input loads the ring on that branch. If the counter cannot keep up, a **frequency divider** can deliver just one pulse for every fixed number of ring cycles.

{% include dtco/diagram.html unit="06" %}

### Which edges belong to the same transition?

Imagine trying to label each wire high or low when no input is changing. At every inverter the labels on the two sides must differ. Start at A with a high. After an odd number of inversions you return to A with a low. No steady assignment of **logic levels** works. This does not rule out a steady *analog* voltage in the middle, so for the moment suppose the ring is already oscillating.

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

{% include dtco/diagram.html unit="06" panel="2" %}

Compare A and B on the timeline. B first **falls** at $8$ ps. Its first **rise** after the rise of A comes at $60$ ps, because A must fall at $48$ ps before B can rise. Measuring between rising edges on neighboring nodes gives the wrong gate delay: the rise at A caused a fall at B, not a rise.

Comparing rising edges tells us how far apart those events occur within a cycle. One period corresponds to $360^\circ$, so the rise at B comes $360^\circ\times60/100=216^\circ$ later in this cycle than the rise at A. That is a **phase** comparison. When the widths of the pulses differ, using their falling edges can give a different offset.

For the row design, keep a second reading along with the frequency. The **duty cycle** is the fraction of the period spent high: $48\%$ at A. The period tells us the *sum* of the two gate delays. With identical stages and a single traveling transition, all but one delay on each trip cancel when we subtract the low time from the high time. What remains is **one falling delay minus one rising delay**. The two readings together carry information that the frequency alone discards.

### A faster NMOS can leave the period unchanged

Assume the NMOS discharge current increases by $25\%$ without changing any charge or the PMOS response. In the constant-current estimate, only the falling delay changes: $8/1.25=6.4$ ps. The new period is $92$ ps and the frequency is about $10.87$ GHz. Now let the effective switched load on **both** edges grow by $10\%$. The period becomes $101.2$ ps. The current gain is still there. The frequency gain has disappeared.

Select the baseline, then increase just the NMOS drive. The end of the period moves left. The third preset adds a load penalty as large as the drive gain. Why does the period now end **later** than at baseline? The falling edge has recovered its old delay, but the PMOS must now charge a larger load with no extra drive.

Keep the drive gain and adjust only the load until the period nearly matches the baseline. Does the high time at A also return to its original value? The steps mark transition times, not analog edge shapes.

{% include dtco/experiment.html lab="06" %}

A real change in NMOS width can change the input slew at the next stage and the PMOS contribution during overlap. The two delay adjustments above are deliberately independent so that the charge penalty can be isolated.

For example, with a drive factor of $1.25$ the exact load factor needed to recover the period is $100/92\approx1.087$. The nearest setting, $1.09$, gives $100.28$ ps. The high time is now $(3\times6.4+2\times12)\times1.09=47.088$ ps. Recovering the period almost exactly did not recover the original high time.

### What starts the first edge?

The delay calculation started with a rising edge. Where did that edge come from? In a ring of identical inverters all nodes could sit at the same intermediate voltage, with the current in each PMOS balanced by its NMOS. At this voltage the output of one inverter is exactly the input required by the next.

If the voltage at one node rises slightly, the next inverter pulls its output down. Does the disturbance die out, or does it grow as it travels around the ring? For a **three-stage** ring, we can isolate the oscillation by raising one node by $1$ mV above equilibrium and lowering each of the other two by $0.5$ mV. The average voltage stays at the equilibrium value in this linear model.

{% include dtco/diagram.html unit="06" panel="3" %}

Both curves track the first node. The only difference is how steeply each inverter's output falls as its input rises near equilibrium. We call the magnitude of that slope $A$. At $A=1.8$ the oscillation fades. At $A=2.2$ it grows, drawing energy from the supply without an external clock.

<details markdown="1">
<summary>When does a small oscillation start growing?</summary>

At the equilibrium $V_{\rm out}=V_{\rm in}$, the local slope is $-A$. Let $x$ and $y$ be small changes in the input and output voltages. Approximate each of the three identical stages by a single time constant $\tau$:

$$
\tau\,\frac{dy}{dt}+y=-Ax.
$$

For a constant change in input, the output approaches $-Ax$ exponentially. To follow a disturbance around a loop, try changes proportional to $e^{st}$. Differentiation now means multiplying by $s$. Its real part determines growth or decay, its imaginary part the angular frequency.

For this exponential solution the ratio of output to input amplitude at each stage is $-A/(1+s\tau)$. Multiplying the three complex ratios brings us back to the amplitude at the starting node. Their product must therefore equal one:

$$
(1+s\tau)^3=-A^3.
$$

The cube roots of $-1$ are $-1$ and $(1\pm i\sqrt{3})/2$. The first gives $s=-(1+A)/\tau$. In this mode all three voltages change together. To see why it is absent from the plot, add the three stage equations. Each output is the next input, so the average deviation $m$ obeys $\tau\,dm/dt=-(1+A)m$. Our starting voltages give $m(0)=0$, so this term stays zero. Raising only one node would also excite this decaying mode.

The two complex roots give the oscillation. For the initial voltages above, the first node's deviation, with $u=t/\tau$, is

$$
\frac{y(t)}{y(0)}
=e^{(A/2-1)u}\cos\!\left(\tfrac{\sqrt{3}Au}{2}\right).
$$

The amplitude grows when $A>2$. The [single-pole startup model](https://people.engr.tamu.edu/spalermo/ecen689/lecture28_ee689_vcos.pdf) is valid only near equilibrium. Once the swing is large, the slope varies and the linear model cannot predict the final waveform.

</details>

A growing oscillation still needs something to start it. Noise can provide that initial disturbance in hardware. In a noiseless simulation, a perfectly balanced ring can stay at an unstable equilibrium until we perturb it.

### What the ring can tell us about the row driver

We have measured the time it takes an inverter in the ring to switch. If both stages of the buffer operated under the same conditions as the ring, we could simply double the mean stage delay. But each measurement includes the time spent charging or discharging a particular load. What did the inverter in the ring have to drive?

An unloaded ring has no *intentional extra* load at each stage. It still drives the next input, local wiring and the driver's own output capacitance. An output readout buffer also presents an input capacitance. In a short ring that one extra load can bias the inferred stage delay.

{% include dtco/diagram.html unit="06" panel="4" %}

If the next gate is an identical copy, its input alone gives **FO1**, short for fan-out of one. An unloaded ring can also be FO1: *unloaded* means no deliberate extra load. Even then the total capacitance being switched is more than one gate input. This distinction matters when comparing two rings with the same effective drive current but different wiring or output capacitances.

A ring with replica loads tests a different question. Add three identical receiver inputs at each node and the main chain input plus the replicas now present four gate inputs. The ring generates its own slew. A separate [FO4 inverter benchmark](https://pages.hmc.edu/harris/research/FO4.pdf) can instead control the driving and receiving stages explicitly. Neither guarantees that a path containing stacked NAND devices and long wires tracks the measured speedup.

Return to the five-stage ring and suppose it really is FO1 at every stage, with negligible wire and readout capacitance. Use the same unit inverters, voltage and temperature as in the row buffer. Assume as before that $p=1$. Each stage then has one unit of external load and one of local drain capacitance. Its delay is **two** time units, not one.

A frequency of $10$ GHz implies a mean stage delay of $10$ ps, hence a mean time unit of $5$ ps. A symmetric model would give $22\times5=110$ ps for the small and large candidates, and $18\times5=90$ ps for the middle one. On that evidence all three would pass. But the duty cycle already told us the delays are asymmetric. For the smallest buffer, the slow rise takes 122 ps and the fast fall takes 98 ps. Their average hides a missed deadline.

<details markdown="1">
<summary>Use both readings to predict the two delays of the buffer</summary>

Keep the step-input approximation and allow separate time units for discharge and charge. The ring's falling delay of $8$ ps gives $\tau_n=8/2=4$ ps; its rising delay of $12$ ps gives $\tau_p=12/2=6$ ps. Assume these coefficients also apply when the load changes. This transfer from FO1 to other loads is an assumption to test, not something the counter measured.

When enable rises, the intermediate wire **falls** and the row **rises**. Reverse those roles when enable falls. With time in ps,

$$
\begin{aligned}
t_{\rm on}&=4(1+s)+6(1+64/s),\\
t_{\rm off}&=6(1+s)+4(1+64/s).
\end{aligned}
$$

At $s=4$, turning on takes $4\times5+6\times17=122$ ps. Turning off takes just $98$ ps. Their average is indeed $110$ ps. But an average cannot satisfy a deadline on **each** edge. At $s=16$ the delays trade places. Only $s=8$ gives $90$ ps in both directions.

</details>

The distinction matters most when the two stages do very different amounts of work. At the smallest size, the PMOS charging the row makes the turn-on delay exceed the deadline. At the largest size, the first PMOS charging the intermediate wire makes turn-off too slow. Only the middle size passes both checks in this estimate. A small miss deserves a check with the actual input waveforms and wiring before ruling out a design.

<details markdown="1">
<summary>How much can a probe change the inferred delay?</summary>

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

</details>

<details markdown="1">
<summary>From counter readout to picoseconds</summary>

Suppose an ideal divider produces one pulse per $100$ ring cycles. Count $100$ such pulses over $1$ µs. That is $10\,000$ ring cycles in a microsecond, or $10$ GHz. The mean stage delay is $1/(2Nf_{\rm RO})=10$ ps for five stages. A difference of one count changes this frequency estimate by $1\%$. A longer counting window improves count resolution, but it cannot undo added capacitance on A.

</details>

### Can the circuit generate its own waveform in simulation?

So far we assigned the ring a delay for each edge. A circuit simulator such as **SPICE** instead takes a description of the connections and the transistor equations. It calculates node voltages over time. We can time the resulting waveform just as we timed the signal at the counter.

Use a separate three-stage ring with a symmetric Level 1 model, a simple long-channel MOSFET model, and one capacitor per output. To start oscillation, set the initial voltages so that one inverter has its input and output both high. That inverter begins to discharge its output without an external clock.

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

The circuit description is a **netlist**. The lines between `.subckt` and `.ends` define one inverter. The lines starting with `X` place copies of it, naming the input, output and supply in that order. For instance, `X1` takes C as input and drives A. At the start C and A are both high. The `uic` option skips the initial DC solution so the simulation starts from the specified voltages. Rising crossings 5 and 15 at A span ten periods; the first few cycles do not enter the measurement.

</details>

With ngspice 47, the ten periods took $1.49534$ ns at $5$ fF per stage and $2.99067$ ns at $10$ fF. Halving the maximum step from $0.1$ ps to $0.05$ ps at the smaller load left the first result unchanged at the digits shown.

The period doubles to within rounding. The Level 1 models above omit the parameters for gate-oxide, overlap and junction capacitance, so ngspice sets all three contributions to zero. Only the explicit capacitor at each output stores charge. Let $\mathbf V$ collect the stage voltages and for output $i$ denote the net inward current by $I_i$. Each output obeys $C\,dV_i/dt=I_i(\mathbf V)$. Doubling $C$ at every stage leaves the currents at a given set of voltages unchanged, so it takes twice as long to trace the same voltage trajectory. A fabricated ring also has device and wire capacitance. Doubling only the added load need not double its period.

Divide the first interval by ten, then by the six transitions per period: $149.534/6\approx24.92$ ps per transition. To compare this number with a single inverter driven by a pulse generator, check the load **and** the input waveform: in the ring each inverter receives the preceding inverter's output.

### Which transistor got stronger?

Put a separate inverter next to the 3-stage ring. Give **every** output the same lumped load: four assumed receiver inputs of $1.25$ fF each. This represents FO4 by capacitance alone. In the ring one input stands for the next stage and three for replicas. The model has an intrinsic input capacitance of 0, so the explicit load counts all four. Drive the separate inverter with a $20$ ps ramp in each direction.

At $27$ °C start with $0.8$ V, an added wire capacitance of 0 and NMOS and PMOS current coefficients of $200$ and $100$ µA/V². Change just one setting per row. The first two times are the separate inverter's **output** delays. The last is the ring period, measured over ten cycles with ngspice 47.

| Change from baseline | Fall (ps) | Rise (ps) | Period (ps) |
|:--|--:|--:|--:|
| None | 18.3958 | 18.3958 | 149.534 |
| `rail=0.7` | 22.6428 | 22.6428 | 197.845 |
| `wire=5f` | 31.3532 | 31.3532 | 299.067 |
| `kn=250u` | 15.8026 | 18.3993 | 134.139 |
| `kp=125u` | 18.3993 | 15.8026 | 134.139 |

The last two changes produce the **same period**. Yet the first helps a falling output and the second a rising output. Even the other edge changes slightly because the transistors briefly conduct together. Increasing the NMOS coefficient by $25\%$ cuts the isolated falling delay by about $14.1\%$, while the ring frequency rises by $149.534/134.139-1\approx11.5\%$. Neither percentage is the $8.7\%$ frequency gain of the 5-stage example with assigned delays.

<details markdown="1">
<summary>Run the two tests together and check the voltage thresholds</summary>

```spice
DTCO: four input loads on each output
.temp 27
.param rail=0.8 wire=0 kn=200u kp=100u
Vdd vdd 0 {rail}
.model NM nmos level=1 vto=0.25 kp={kn} lambda=0.05
.model PM pmos level=1 vto=-0.25 kp={kp} lambda=0.05
.subckt inv in out vdd
Mn out in 0 0 NM W=1u L=0.2u
Mp out in vdd vdd PM W=2u L=0.2u
Cload out 0 {4*1.25f+wire}
.ends inv
Vin in 0 PULSE(0 {rail} 50p 20p 20p 250p 600p)
Xtest in y vdd inv
X1 c a vdd inv
X2 a b vdd inv
X3 b c vdd inv
.ic v(y)={rail} v(a)={rail} v(b)=0 v(c)={rail}
.tran 0.05p 6n 0 0.05p uic
.measure tran tphl trig v(in) val={rail/2} rise=1 targ v(y) val={rail/2} fall=1
.measure tran tplh trig v(in) val={rail/2} fall=1 targ v(y) val={rail/2} rise=1
.measure tran ten trig v(a) val={rail/2} rise=5 targ v(a) val={rail/2} rise=15
.end
```

Save as `sweep.cir` and run `ngspice -b sweep.cir`. Edit the `.param` line for each trial, restoring all other defaults. `kn` sets NMOS KP and `kp` sets PMOS KP. `rail` sets the supply, pulse amplitude and initial highs. Both timers follow half of that voltage, so the threshold at $0.7$ V drops to $0.35$ V. Multiply `ten` in seconds by $10^{12}/10$ for a single period in ps. Halving both `0.05p` entries changed the reported inverter delays and periods by less than $0.001$ ps.

</details>

**Bench question.** The counter reports $10$ GHz for two five-stage rings. Can one have a falling delay twice that of the other? Which additional measurement would help?

<details markdown="1">
<summary>Recover two delays from two measurements</summary>

Yes. Pairs $(6,14)$ and $(12,8)$ in ps have identical sums. For identical stages, the high time minus the low time at A is $t_{pHL}-t_{pLH}$ because the first trip contains one extra fall and the second contains one extra rise. With the sum from the period, both delays can be recovered. Unequal loading or an asymmetric readout buffer spoils that inference.

</details>

A frequency counter tells us how often the ring switches. It cannot tell us how much charge the supply delivers on each cycle. Back at the row, the small and large buffers have identical mean delays. Do they draw the same energy for an enable pulse?

## How much energy does a pulse cost?
{: #unit-07 }

Imagine a meter on the supply shared by the two inverters, with the controller that launches the enable pulse on a separate supply. As the row turns on, the last inverter draws charge. As it turns off, the **first** inverter charges the intermediate wire again. A meter on the final stage alone would miss that second contribution.

Start with just one of these charging events. One inverter drives a $5$ fF load from a $0.8$ V supply. The output goes from low to high and back to low. The capacitor ends up empty, just as it started. If the charge traveled back to the supply along the same path, it could cancel the charge that passed through the meter on the way in. But the inverter charges the capacitor through the PMOS and discharges it through the NMOS to ground. Which part of the round trip does the supply meter see?

{% include dtco/diagram.html unit="07" %}

### Why a full pulse costs twice the energy stored at the peak

The supply current tells us two things. Its integral over time is charge. Multiply each increment of charge by the voltage at which it crosses the meter and we get energy: $dE=V\,dq$. This is the same relation as $P=VI$, since $I=dq/dt$. When the voltage is constant we can do the multiplication after integrating. In this example the useful unit conversion is $1$ fC times $1$ V equals $1$ fJ.

Suppose the input switches abruptly, the pull-up and pull-down paths never conduct together, and we count only the charging and discharging of a fixed load capacitance. On the rising output edge, charge $Q=CV$ passes through the pull-up transistor. Here $V$ is the **supply** voltage. Every bit of charge leaves the supply at that voltage, so the supply delivers

$$
E_{\rm supply}=\int_0^{CV} V\,dq=CV^2.
$$

The **capacitor** voltage starts at zero. When the capacitor holds charge $q$, the voltage across it is only $q/C$. Multiply each small increment of charge by this changing voltage to find the energy stored. By the end of the rise,

$$
E_{\rm stored}=\int_0^{CV}\frac{q}{C}\,dq
=\frac{1}{2}CV^2.
$$

The difference becomes heat along the charging path. On the falling edge the supply is disconnected from the load. The remaining half becomes heat in the discharge path. For the pulse above, the meter reads $3.2$ fJ, with $1.6$ fJ dissipated on each edge. A faster pull-up changes the current pulse, but not its integral if the capacitor reaches the same final voltage.

This [CMOS energy calculation](https://transport.ece.illinois.edu/ECE340S16-Lectures/CMOSInverter-Notes.pdf) assumes fixed rails and ordinary dissipative switching. The result does not require a constant transistor resistance.

<details markdown="1">
<summary>Would a smaller resistance waste less energy?</summary>

Let a resistor $R$ charge the initially empty capacitor from a fixed voltage step. The resistor sees the difference between the supply and the capacitor voltage, so its current is $i(t)=(V/R)e^{-t/(RC)}$. Integrate its heating power:

$$
\begin{aligned}
E_R&=\int_0^\infty R i^2\,dt\\
&=\frac{V^2}{R}\frac{RC}{2}\\
&=\frac12 CV^2.
\end{aligned}
$$

Halving the resistance doubles the initial power but halves the time scale. The heat is unchanged. That conclusion is for a completed charge from a fixed rail. Stop charging at $v_p<V$ and disconnect the source. It has delivered $VCv_p$, of which only $Cv_p^2/2$ is stored. The rest has already become heat. Substituting the peak voltage for **both** voltages in the full-swing formula would miscount a short pulse.

</details>

### What does one enable pulse cost?

Return to the two wires. Keep $p=1$ and set $C_0=1$ fF. For this estimate, treat each capacitance used for timing as a fixed capacitor to ground. Over a complete pulse each wire rises once, even though they rise at opposite ends of the pulse.

| Wire | Drains | Inputs driven | Total in fF |
| --- | ---: | ---: | ---: |
| Intermediate | $1$ | $s$ | $1+s$ |
| Row | $s$ | $64$ | $s+64$ |

At $0.8$ V the two stages together draw $(65+2s)\times0.8^2$ fJ per pulse. The fixed part covers the first inverter’s drains and the row. The second inverter’s size appears **twice**: once at the gate electrodes of the second inverter and again at its drains. The fixed row accounts for most of the energy at small sizes.

| Size | On (ps) | Off (ps) | Energy (fJ) |
| ---: | ---: | ---: | ---: |
| $4$ | $122$ | $98$ | $46.72$ |
| $8$ | $90$ | $90$ | $51.84$ |
| $16$ | $98$ | $122$ | $62.08$ |

The smallest and largest have the same mean delay. The largest spends an extra $15.36$ fJ because its lower resistance does not reduce the energy needed to charge the row, and its own capacitances are larger. For the original $120$ ps limit in both directions we would choose the middle size.

**Change the specification.** A new controller allows $125$ ps to turn the row on but only $100$ ps to turn it off. Which choice costs least per pulse? What if those two limits are exchanged?

<details markdown="1">
<summary>Check the two deadlines before comparing energy</summary>

With the slower turn-on allowed, the smallest and middle sizes pass. The smaller saves $51.84-46.72=5.12$ fJ per pulse. With the deadlines exchanged, the middle and largest sizes pass. The middle one now costs less and is faster on both edges. The large driver improves the last inverter's delay, but it loses at the boundaries where the specification is measured.

</details>

### How often does the circuit actually charge?

Energy per pulse becomes average power only after we specify a rate. A **clock** marks a regular sequence of time intervals called cycles. A controller might issue a command every cycle or leave the row alone for many cycles. Even a command to turn the row on costs no extra load energy if the row is already high.

Sample one wire once per cycle. Over four cycles its values, including the starting state, are $0,1,1,0,1$. Three changes, but only two charges from the supply. If nothing else happens between samples, the **activity factor** in the rising-event convention is $\alpha_{01}=2/4$.

If $f$ counts clock cycles per second, then $\alpha_{01}f$ counts charges per second. For several nodes sharing the same supply,

$$
P_{\rm load} = f V^2\sum_i \alpha_{01,i} C_i.
$$

At $1$ GHz our $5$ fF node draws $1.6$ µW on average for that activity. A report counting **both** directions needs a conversion. Over a long balanced trace the rise count is about half the toggle count. Over the four cycles above it is not. Short unwanted pulses, or **glitches**, can add switching even when the sampled logic value never changes.

{% include dtco/diagram.html unit="07" panel="2" %}

Consider an OR gate whose inputs change from (high, low) to (low, high). Either endpoint should give high. If the first input falls before the second rises, both can briefly be low. Given enough time, the output falls all the way to ground and has to be charged again. The bottom trace shows one such event between samples spaced $1$ ns apart. The sampler still reads exactly the same bits. The meter now records three charges, or $9.6$ fJ over $4$ ns, for an average of $2.4$ µW.

Even without the glitch there is a subtle difference between **energy drawn** and **heat generated** over this window. Two rises draw $6.4$ fJ. The final high leaves $1.6$ fJ on the capacitor. The heat is therefore $4.8$ fJ. Comparing the same initial and final capacitor states, as in the opening pulse, removes that boundary term.

<details markdown="1">
<summary>Is a signal that spends half its time high particularly active?</summary>

A bit alternating every cycle and a bit that stays low for a thousand cycles, then high for a thousand, both spend half their time high. Their rising-event rates differ by a factor of a thousand. If successive samples are independent with probability $p$ of a high, the probability of low **then** high is $(1-p)p$. At $p=1/2$ this gives $1/4$ charges per cycle, provided the node switches only as needed between samples. Independence is an assumption about the data, not a property of CMOS. See [Harris on switching activity](https://pages.hmc.edu/harris/class/e158/lect7-power.pdf).

</details>

For the ring oscillator we can count without a data trace. Each output rises once per ring period. Give each of the five stages an effective $5$ fF load, with full swings at $0.8$ V. A period costs $5\times3.2=16$ fJ in load charging alone. At an assumed $10$ GHz that is $160$ µW. If a heavier load slows the ring, use the **new** frequency when comparing powers. If the load doubles and the frequency halves, the energy per period doubles but the average load power stays the same.

### What the load calculation misses

The ideal capacitor model counted exactly one charging path at a time. A real input takes time to cross the gate's switching region. For part of that time both transistors may conduct, providing a direct path from supply to ground. This **short-circuit current** depends on the input slope *and* the output voltage. Even when the output has stopped moving, an off transistor can pass **leakage current**. And a gate can charge internal nodes without changing its visible output.

{% include dtco/diagram.html unit="07" panel="3" %}

The two effects leave different signatures at the supply. Direct conduction during switching adds to the current pulse near an edge. Leakage can continue during a long wait with no edges at all. To isolate the first effect, use the simple inverter with negligible leakage and the same $5$ fF capacitor. Change only the two input ramp durations.

Integrate the supply current over one full cycle after startup, then multiply the delivered charge by the supply voltage. In ngspice 47 the $20$ ps rise and fall gave $3.20370$ fJ. Lengthening both ramps to $100$ ps gave $3.26509$ fJ. The external load charged once each time. Subtract the same $3.2$ fJ from both readings. The slower input left substantially more time for the two transistors to conduct together.

<details markdown="1">
<summary>Reproduce the energy measurement and check the sign</summary>

```spice
DTCO: symmetric inverter, energy per cycle
.temp 27
Vdd vdd 0 0.8
Vin in 0 PULSE(0 0.8 50p 20p 20p 250p 600p)
Mn out in 0 0 NM W=1u L=0.2u
Mp out in vdd vdd PM W=2u L=0.2u
.model NM nmos level=1 vto=0.25 kp=200u lambda=0.05
.model PM pmos level=1 vto=-0.25 kp=100u lambda=0.05
Cload out 0 5f
.tran 0.05p 1220p 0 0.05p
.measure tran Qs INTEG i(Vdd) FROM=600p TO=1200p
.measure tran Es PARAM='-0.8*Qs'
.end
```

The current of a voltage source is positive into its positive terminal. A supply delivering charge therefore gives a negative integral: $-4.00463$ fC in the first run. Change both ramp entries in the pulse to $100$ ps for the second run. Both outputs have time to settle.

The Level 1 models above have zero gate-oxide, overlap and junction capacitance. Only the external $5$ fF load charges and discharges. Subtracting the load term $CV^2$ from the energy drawn per cycle reveals the effect of both transistors conducting at once. The supply integral already includes the load term, so do not add it again.

This example cannot predict leakage in a modern device. In a model that also accounts for changes in device charge, the excess need not be pure short-circuit energy.

</details>

### Would a lower voltage save energy on a fixed task?

Suppose we have already chosen a buffer size. Lowering the supply voltage saves energy per full swing, but it also weakens the drive. If we have to slow the clock, the circuit may spend longer drawing leakage current for the same amount of work.

To compare these effects we need a different specification from the row's fixed deadline. Imagine a block that is always busy and completes one operation per cycle. At each allowed voltage it runs as fast as it can. The question is how much energy one completed operation costs.

Represent all switched loads by a single $10$ fF load with $\alpha_{01}=0.5$. Ignore internal switching and overlap for this comparison and assume a constant leakage current $I_L=2$ µA. A clock frequency of $f$ means that one operation lasts $1/f$ seconds, so

$$
E_{\rm op}=\frac{P}{f}=\alpha_{01}CV^2+\frac{VI_L}{f}.
$$

The second term is a cost **per second** multiplied by seconds per operation. At a fixed voltage and clock rate, it stays the same even if the activity of the load falls.

How does voltage set the speed? In a rough current-limited estimate the time to charge a fixed capacitor is charge divided by drive current. Take a drive current proportional to $(V-0.3)^2$ and charge proportional to $V$. Taking the reciprocal of the resulting time gives a frequency scale. With voltages entered numerically in volts, choose the scale factor so that $f_{\max}=10(V-0.3)^2/V$ in GHz over $0.4$ to $1.0$ V. This is an assumed speed curve for the block, not a fit to the ring.

At $0.5$ V the circuit finishes $0.8$ billion operations per second at $2.5$ fJ each. At $0.4$ V it finishes only $0.25$ billion per second. Leakage alone now costs $3.2$ fJ per operation.

{% include dtco/experiment.html lab="07" %}

Try setting leakage to zero first. The energy curve is then just a rising parabola. Restore $2$ µA. The switching curve stays put, but the gap to the total grows especially large at low voltage, where each operation takes longer. The vertical gap between the curves is the energy lost to leakage during one operation. At $0.5$ V the two contributions happen to match: $1.25$ fJ to switch and $1.25$ fJ in leakage. Equality by itself is not a rule for finding the minimum. Use the code to test the voltages allowed by the control, then impose the speed requirement.

Real leakage changes with voltage, temperature and logic state. Holding it fixed here isolates the effect of time. To predict an operating point, replace the assumed leakage current and speed limit with [circuit power and delay models](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2001/ERL-01-13.pdf) for the same design.

```python
def operating_point(v, leak_uA=2):
    f_GHz = 10*(v - 0.3)**2/v
    e_fJ = 5*v*v + v*leak_uA/f_GHz
    return e_fJ, v, f_GHz

points = [operating_point(i/100) for i in range(40, 101)]
print("Lowest energy:", min(points))
print("At least 1.5 GHz:", min(p for p in points if p[2] >= 1.5))
assert abs(operating_point(0.4)[0] - 4) < 1e-10
```

**Design problem.** Among $0.4$, $0.5$ and $0.6$ V, pick the lowest-power point. Then pick the lowest-energy one. Finally require one billion operations per second. Which choice survives?

<details markdown="1">
<summary>Use a different denominator for each decision</summary>

The points consume $1$, $2$ and $3.9$ µW at their respective maximum speeds. The first uses the least power. The energies are $4$, $2.5$ and $2.6$ fJ, so the second uses the least energy. Only the third reaches the requested throughput, at $1.5$ GHz. The comparison ends when the work is done; a fixed observation window with idle power would be a different problem.

</details>

For the row, we chose a driver by tracking both edges and counting the charge on **both** wires. The most interesting choice is now the smallest driver. It missed one deadline by just $2$ ps in a model that treated its input as a step. Before spending more energy on every pulse, we could put the actual input waveform into SPICE. If the reported delay changes by a few picoseconds, how do we tell a circuit effect from a numerical error?

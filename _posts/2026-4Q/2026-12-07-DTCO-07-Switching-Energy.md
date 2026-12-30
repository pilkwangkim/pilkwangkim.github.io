---
title: "DTCO 07 · Where the energy goes when a CMOS gate switches"
description: "Charging a capacitor from a fixed supply stores only half the energy drawn. Lowering the voltage saves switching energy, but what if each operation takes longer?"
date: 2026-12-07 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, cmos, low-power, spice]
topic: dtco
math: true
lang: en
translation_key: dtco-07
series: dtco-from-scratch
series_order: 7
dtco_id: "07"
dtco_part: II
image:
  path: /assets/img/posts/dtco/07-cover.png
  alt: "One supply pulse divides into equal charging loss and stored energy; the latter is discharged as heat."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/07-mobile-cover.png
  mobile_width: 1280
  mobile_height: 980
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

One inverter drives a $5$ fF load from a $0.8$ V supply. The output starts low, goes high and returns low. At the end the capacitor is empty, exactly as it was at the start. How much energy did that pulse cost?

The answer depends on where you put the meter. Start at the positive supply terminal of the inverter. Leave the circuit that generates its input on a separate supply.

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## The supply and the capacitor see different voltages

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

## Count charges, not clock ticks

A clock marks regular intervals called cycles. Read the logic level of a node once per cycle. Over four cycles its successive values, including the starting value, are $0,1,1,0,1$. There are three changes but only two charges from the supply. Provided there were no extra pulses between samples, the **activity factor** in the rising-event convention is $\alpha_{01}=2/4$.

If $f$ counts clock cycles per second, then $\alpha_{01}f$ counts charges per second. For several nodes sharing the same supply,

$$
P_{\rm load} = f V^2\sum_i \alpha_{01,i} C_i.
$$

At $1$ GHz our $5$ fF node draws $1.6$ µW on average for that activity. A report counting **both** directions needs a conversion. Over a long balanced trace the rise count is about half the toggle count. Over the four cycles above it is not. Short unwanted pulses, or **glitches**, can add switching even when the sampled logic value never changes.

{% include dtco/diagram.html panel="2" %}

Consider an OR gate whose inputs change from high–low to low–high. Either endpoint should give high. If the first input falls before the second rises, both can briefly be low. Given enough time, the output falls all the way to ground and has to be charged again. The bottom trace shows one such event between samples spaced $1$ ns apart. The sampler still reads exactly the same bits. The meter now records three charges, or $9.6$ fJ over $4$ ns, for an average of $2.4$ µW.

Even without the glitch there is a subtle difference between **energy drawn** and **heat generated** over this window. Two rises draw $6.4$ fJ. The final high leaves $1.6$ fJ on the capacitor. The heat is therefore $4.8$ fJ. Comparing the same initial and final capacitor states, as in the opening pulse, removes that boundary term.

<details markdown="1">
<summary>Is a signal that spends half its time high particularly active?</summary>

A bit alternating every cycle and a bit that stays low for a thousand cycles, then high for a thousand, both spend half their time high. Their rising-event rates differ by a factor of a thousand. If successive samples are independent with probability $p$ of a high, the probability of low **then** high is $(1-p)p$. At $p=1/2$ this gives $1/4$ charges per cycle, provided the node switches only as needed between samples. Independence is an assumption about the data, not a property of CMOS. See [Harris on switching activity](https://pages.hmc.edu/harris/class/e158/lect7-power.pdf).

</details>

For the ring oscillator we can count without a data trace. Each output rises once per ring period. Give each of the five stages an effective $5$ fF load, with full swings at $0.8$ V. A period costs $5\times3.2=16$ fJ in load charging alone. At an assumed $10$ GHz that is $160$ µW. If a heavier load slows the ring, use the **new** frequency when comparing powers. If the load doubles and the frequency halves, the energy per period doubles but the average load power stays the same.

## What the load calculation misses

A real input takes time to cross the gate's switching region. For part of that time both transistors may conduct, providing a direct path from supply to ground. This **short-circuit current** depends on the input slope *and* what the output is doing. Even with the input held still, an off transistor can pass **leakage current**. And a gate can charge internal nodes without changing its visible output.

{% include dtco/diagram.html panel="3" %}

Try the same $5$ fF inverter with two input ramps. Integrate the current delivered by the supply over one full cycle after startup, then multiply the charge by the supply voltage. In ngspice 47 the $20$ ps rise and fall gave $3.20370$ fJ. Lengthening both ramps to $100$ ps gave $3.26509$ fJ. Both runs charged the external load once. The difference is visible to the supply meter but absent from $CV^2$.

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

## Would a lower voltage save energy on a fixed task?

Lowering the supply voltage saves energy on every full swing. It also weakens the drive current, so the circuit may have to run more slowly. Leakage draws power the whole time. Which effect wins for one completed operation?

Give a small circuit one useful operation per cycle, with one representative $10$ fF load and $\alpha_{01}=0.5$. Ignore internal switching and overlap for this comparison. Assign the circuit a constant leakage current $I_L=2$ µA while it works. Then

$$
E_{\rm op}=\frac{P}{f}=\alpha_{01}CV^2+\frac{VI_L}{f}.
$$

The second term is a cost **per second** multiplied by seconds per operation. At a fixed voltage and clock rate, it stays the same even if the activity of the load falls.

For an illustrative speed limit, take a drive current proportional to $(V-0.3)^2$ and charge proportional to $V$. Their ratio gives a frequency scale. With voltages entered numerically in volts, set $f_{\max}=10(V-0.3)^2/V$ in GHz over $0.4$ to $1.0$ V. Run at that limit. At $0.5$ V the circuit finishes $0.8$ billion operations per second at $2.5$ fJ each. At $0.4$ V it finishes only $0.25$ billion per second. Leakage alone now costs $3.2$ fJ per operation.

{% include dtco/experiment.html %}

Try setting leakage to zero first. The energy curve is then just a rising parabola. Restore $2$ µA and look at its left end. The vertical gap between the curves is the energy spent waiting for one operation to finish. At $0.5$ V the two contributions happen to match: $1.25$ fJ to switch and $1.25$ fJ in leakage. Equality by itself is not a rule for finding the minimum. Use the code to test the voltages allowed by the control, then impose the speed requirement.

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

The two input ramps charged the same load to the same voltage, yet the supply delivered different energies. To predict that difference we need the current during the transition. How can a simulator find the current when it depends on the very voltages that the current is changing?

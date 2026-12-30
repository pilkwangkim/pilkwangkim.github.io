---
title: "DTCO 20 · Why a better wire can change the best gate size"
description: "A lower wire resistance makes a larger gate faster than its smaller neighbor. How much time does the new wire save, and how much more does resizing buy?"
date: 2026-12-20 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, gate-sizing, ppa]
topic: dtco
math: true
lang: en
translation_key: dtco-20
series: dtco-from-scratch
series_order: 20
dtco_id: "20"
dtco_part: VI
image:
  path: /assets/img/posts/dtco/20-cover.png
  alt: "Two inverters, with two 1 fF shunt capacitors on a wire and separate gate and load capacitors."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/20-mobile-cover.png
  mobile_width: 1280
  mobile_height: 892
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

A process engineer can cut a wire's resistance by 40%. The circuit designer has room to enlarge one gate. Would the designer choose a different size after the process change?

A larger receiver can discharge its own load faster. But the gate ahead of it has to charge a larger input through the wire. Reducing the wire resistance cuts that penalty. Two inverters and a wire are enough to see which effect wins.

{% include dtco/notebook.html %}

## Give each capacitor one owner

The first inverter is fixed at unit size. The second comes in sizes $s=1,2,3,4$. In this example its resistance scales as $R/s$, its own output capacitance as $sC_p$, and its input capacitance as $2s$ fF. Put half the wire capacitance at each end of its resistance $R_w$. This is a **π model**, named for the shape of the network. A separate capacitor $C_L$ loads the final output.

{% include dtco/diagram.html %}

Use kΩ, fF and ps throughout. The effective resistance $R$ of a unit driver includes 3 kΩ of channel resistance plus 1 kΩ of external series resistance. Set $C_p=1$, $R_w=1$ and total wire capacitance to 2. The external series term belongs to the cell; it ends where the wire model starts. The layout extraction boundary matters just as much in a full [parasitic extraction flow](https://openroad.readthedocs.io/en/latest/main/openroad/rcx/README.html).

Trace one transition. The input of the first inverter falls. Its PMOS pulls the near end of the wire up. Current through the wire raises the far end, which is the **input** of the second inverter. As that voltage rises, the second inverter's NMOS discharges the final load. The final output falls just as the original input did. We time the interval between the two falling edges at half supply.

The first PMOS never supplies current through the second gate oxide to charge the final load. The gate voltage **controls** another current path. That is why we stop counting capacitors at the input of the second inverter and start another calculation on its output. Take equal effective pull-up and pull-down resistances here so a single table works for both edges.

## Characterize four cells, then connect them

For now, replace each switching transistor network by a resistor driven by a voltage step. On a full swing in either direction the capacitor voltage crosses half supply after $\ln(2)RC$. Our cell table therefore stores the following step delays for several **external** loads $c$:

$$
t_s(c)=\ln(2)\frac{R}{s}(sC_p+c).
$$

The cell already includes its output parasitic. Do not pass it back as part of $c$. For the first driver, the table sees the whole wire capacitance and the receiver input, $2+2s$. Only the far half of the wire capacitance and the receiver input charge through the wire resistance. Estimate the path delay as

$$
\begin{aligned}
D_s\approx{}&t_1(2+2s)\\
&+\ln(2)R_w(1+2s)\\
&+t_s(C_L).
\end{aligned}
$$

The first two terms use the [Elmore first moment](https://www.eecis.udel.edu/~vsaxena/courses/ece445/Handouts/Elmore%20Delay.pdf) as the time constant of a single exponential. A two-node network actually has two time constants. We also let the second driver switch instantly when its input reaches half supply. That convention removes dependence on the incoming slew. It makes the calculation reproducible, but would be a poor substitute for a characterized slew table in timing signoff.

At $s=2$ and $C_L=8$, the three terms before multiplying by $\ln(2)$ are 28, 5 and 20 ps. The estimate is 36.74 ps. Of that total only $5/53$ comes from the explicit wire resistance term. Cutting it by 40% saves about 3.77% of the whole path delay.

To recover the three entries by hand, count from left to right in the drawing. Before the wire resistor there is $1+1=2$ fF. Beyond it there is $1+4=5$ fF. The unit driver sees both groups, so its contribution is $4(2+5)=28$ ps. The extra resistance on the route sees only the latter, giving $1\times 5=5$ ps. The second driver sees its own 2 fF and the final 8 fF, with half the resistance: $2(2+8)=20$ ps. The unit conversion is built in: $\mathrm{k\Omega}\cdot\mathrm{fF}=\mathrm{ps}$.

## Run five proposals through the same table builder

Use separate changes: reduce external resistance by 20%, reduce output parasitic by 10%, or raise mobility by 10%. For the mobility experiment alone, assume channel resistance varies inversely with mobility. High-field current generally does not obey that simple scaling. A fourth option couples lower driver resistance with more output capacitance. The fifth changes only the wire.

Follow the contact proposal through the code. Reducing the external 1 kΩ by a fifth changes the **sum** to $3+0.8=3.8$ kΩ. It does not make the entire driver a fifth better. The delay rows for all sizes change; the separate wire term does not. By contrast, for the wire proposal we can reuse every cell row. The two experiments alter resistors on opposite sides of the extraction boundary.

```python
import numpy as np
from math import log

# unit resistance (kΩ), unit output parasitic (fF), wire resistance (kΩ)
options = dict(base=(4, 1, 1), contact=(3.8, 1, 1), cap=(4, .9, 1),
               mobility=(3/1.1 + 1, 1, 1), coupled=(3.6, 1.3, 1),
               wire=(4, 1, .6))
loads = np.arange(0, 21, 5)
sizes = range(1, 5)

def characterize(R, Cp):
    return {s: log(2)*R/s*(s*Cp + loads) for s in sizes}

def evaluate(option, CL):
    R, Cp, Rw = options[option]
    table = characterize(R, Cp)
    def delay(s, c):
        assert loads[0] <= c <= loads[-1]
        return np.interp(c, loads, table[s])
    return [delay(1, 2+2*s) + log(2)*Rw*(1+2*s) + delay(s, CL)
            for s in sizes]

for name in options:
    print(name, np.round(evaluate(name, 8), 2))
assert np.isclose(evaluate("base", 8)[1], 53*log(2))
for name in ("base", "wire"):
    print(name, np.round(evaluate(name, 14), 3))
```

At fixed size 2 and load 8 fF, the first three proposals give 35.07, 36.18 and 34.47 ps. The coupled option gives 34.91 ps; the wire option gives 35.35 ps. These are computed values for the stated model. Interpolation is exact here because each row is linear. In a transistor simulation, check extra points between samples.

<details markdown="1">
<summary>Spot a double count in a 39.51 ps result</summary>

Stay with the original process, size 2 and 8 fF. Someone calls the second table with $c=8+2=10$ fF after reading the output node on the schematic. That is indeed its total capacitance. But the table takes just the **external** part and then adds the internal 2 fF itself. The spurious delay is $\ln(2)\times2\times2=2.77$ ps. Subtract it and the baseline is back.

A useful check before looking for a subtle modeling error is to read off the row at zero external load. Here the entry is not zero: it is $\ln(2)RC_p$, the time spent switching the cell's own output.

</details>

## Where does the preferred size change?

{% include dtco/diagram.html panel="2" %}

Increase the load to 14 fF. Read the vertical axis as the delay of X3 minus the delay of X2. A negative value favors the larger gate. Before the wire change, sizes 2 and 3 take 45.055 and 45.517 ps. Afterwards they take 43.668 and 43.576 ps. The larger cell wins by less than a tenth of a picosecond. Does that justify using it?

{% include dtco/diagram.html panel="3" %}

Moving from X2 to X3 adds 2 fF at the end of the wire. The first stage pays $\ln(2)\,2(R+R_w)$ in extra time. At the other end the bigger gate reduces the load-dependent delay by $\ln(2)\,R C_L/6$, because $1/2-1/3=1/6$. Its own parasitic delay is unchanged: multiplying capacitance by the size factor and dividing resistance by that same factor leaves their product unchanged.

At 14 fF we save 6.47 ps on the output either way. The extra input delay falls from 6.93 to 6.38 ps when the wire improves. The winner changes because two effects of roughly six picoseconds almost cancel.

At this load, find two adjacent wire resistance settings where the delay difference has opposite signs. The slider can step over the exact tie. Now hold the wire resistance fixed and try to reverse the ranking by changing the load alone.

{% include dtco/experiment.html %}

<details markdown="1">
<summary>Find the exact crossover within the approximation</summary>

Only two terms depend on size after collecting constants:

$$
\begin{aligned}
\frac{D_s}{\ln(2)}&=\text{constant}\\
&\quad+2(R+R_w)s\\
&\quad+\frac{RC_L}{s}.
\end{aligned}
$$

The continuous minimum occurs at $s=\sqrt{RC_L/[2(R+R_w)]}$. To compare legal sizes directly, subtract the expression for size 2 from that for size 3. The larger gate wins when $2(R+R_w)-RC_L/6<0$. The tie moves from 15 fF to 13.8 fF. Reducing the wire resistance changes the cost of adding input capacitance; reducing $C_p$ alone shifts both delays equally in this model.

</details>

<details markdown="1">
<summary>Does the small win survive solving the two-node network?</summary>

Call the near and far voltages $v_n,v_f$ and start with both at zero. Here $v_{\rm in}$ is the rising step at the supply side of the first driver resistance, not the falling logic input. At the near node the current divides between its capacitor and the wire. The wire current all goes to the far capacitor:

$$
\begin{aligned}
C_n\dot v_n&=\frac{v_{\rm in}-v_n}{R}-\frac{v_n-v_f}{R_w},\\
C_f\dot v_f&=\frac{v_n-v_f}{R_w}.
\end{aligned}
$$

In the Laplace domain, differentiation with these initial conditions becomes multiplication by $z$. Use the second equation to eliminate the near voltage from the first.

For a unit step, the near and far capacitors are $C_n=C_p+1$ and $C_f=1+2s$. Current conservation at both nodes gives a far-end transfer function $1/(1+az+bz^2)$ in Laplace variable $z$, where $a=R(C_n+C_f)+R_wC_f$ and $b=RR_wC_nC_f$. Factor the denominator as $(1+h z)(1+l z)$. The fraction of the step still missing at time $t$ is $(h e^{-t/h}-l e^{-t/l})/(h-l)$. Bisect the time interval until half remains.

```python
from math import sqrt, exp

def two_pole(s, Rw):
    cn, cf = 2, 1+2*s
    a, b = 4*(cn+cf) + Rw*cf, 4*Rw*cn*cf
    h = (a + sqrt(a*a-4*b))/2
    l = b/h
    lo, hi = 0, 10*h
    for _ in range(60):
        t = (lo+hi)/2
        if (h*exp(-t/h)-l*exp(-t/l))/(h-l) > .5:
            lo = t
        else:
            hi = t
    return t + log(2)*4*(1+14/s)

print([round(two_pole(s, .6), 3) for s in [2, 3]])
# [43.923, 43.847]
```

The ranking survives this check. Input slew, transistor nonlinearity and coupling to neighboring wires remain untested.

</details>

<details markdown="1">
<summary>Design review: what does the faster choice cost at 0.8 V?</summary>

For one full toggle cycle on each node, size 3 adds 2 fF at the receiver input and 1 fF at its output. With full swings the extra supply energy is $3\,\mathrm{fF}\,(0.8\,\mathrm V)^2=1.92$ fJ. It also consumes one more unit of cell width under linear sizing. If size 2 already meets timing, a delay-only optimum may spend both budgets unnecessarily.

</details>

## Should we build the larger gate?

At 14 fF, keep X2 and change only the wire. The estimated delay falls from 45.055 ps to 43.668 ps. Switching to X3 on the new wire takes it down to 43.576 ps. **Almost all the saving came from the wire.** If X2 already meets timing, keeping it avoids the extra energy and area. If only X3 appears to pass, the gap is small enough to test both layouts with the same input waveform and extracted parasitics.

Does a stronger transistor make a faster chip? Our first pair of drivers traded places at a load of 2 fF. Here the load itself depends on a design choice: enlarging the receiver makes it a stronger driver for the next stage and a heavier load for the previous one. The wire determines how much that extra load costs.

Characterize the changed cells and run [static timing on a real netlist](https://github.com/The-OpenROAD-Project/OpenSTA/blob/master/doc/Examples.md). A shorter path raises the maximum clock frequency only if it reduces the period the **whole block** requires. That is the test for the process team and the designer together: which wire and gate meet the clock target within the power and area budgets?

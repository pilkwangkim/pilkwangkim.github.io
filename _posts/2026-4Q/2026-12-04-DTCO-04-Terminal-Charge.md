---
title: "DTCO 04 · What does a transistor’s gate capacitance measure?"
description: "An input makes the same 0.8 V transition three times. Change only the motion of the drain and the charge supplied by the input driver changes with it."
date: 2026-12-04 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, capacitance, cmos]
topic: dtco
math: true
lang: en
translation_key: dtco-04
series: dtco-from-scratch
series_order: 4
dtco_id: "04"
dtco_part: I
image:
  path: /assets/img/posts/dtco/04-cover.png
  alt: "Charge changes on opposite plates as the drain falls at fixed gate voltage."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/04-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1030
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

Keep the gate of a transistor at a fixed voltage. Now pull the drain down. Can the voltage source connected to the gate register a current, even with a perfectly insulating gate oxide?

A voltmeter on the gate won't help. Put a current meter in series with the source holding the gate instead. The source may need to move charge onto the gate electrode just to keep its voltage steady as the electric field changes.

{% include dtco/notebook.html %}

## Start with two metal plates

Look at the input of the next inverter. Its gate is connected to our driver, but the **drain of that same transistor** belongs to the next output. These are two different wires. To isolate the coupling, first replace the transistor by a capacitor of $0.5\,\mathrm{fF}$ between those wires. Independent voltage sources let us prescribe the motion of each plate.

The first equation counts only the contribution from this pair of plates. Mark the charge on the gate side positive when the gate voltage is higher. Count current into the gate as positive. The other capacitor in the picture goes to ground and contributes nothing while the gate is fixed.

{% include dtco/diagram.html %}

$$
\begin{aligned}
Q_g&=C_{gd}(V_g-V_d),\\
i_g&=C_{gd}\left(\frac{dV_g}{dt}-\frac{dV_d}{dt}\right).
\end{aligned}
$$

Hold the gate still and drop the drain by $0.8\,\mathrm V$. The source supplies $0.4\,\mathrm{fC}$ to the gate. The other plate loses the same amount of positive charge. No carriers had to cross the dielectric. At both endpoints the current is 0 A once the voltages stop changing.

## Three jobs for the previous driver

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

## Can charge flow back to the driver?

The first row requires the least **net** charge. Does it also require the smallest peak current? Try two timings for that row. First raise both voltages together at the same rate. Then repeat, but delay the drain until the gate has finished rising. Both trials start and end at the same pair of voltages.

{% include dtco/diagram.html panel="4" %}

In the second trial the gate driver first supplies $1.2\,\mathrm{fC}$, then **takes back** $0.4\,\mathrm{fC}$. The gate voltage is constant during the return. As the drain catches up, the field between the two plates weakens. The gate no longer needs the extra positive charge. A negative current here is not gate leakage. Nor does the return of charge alone tell us how much energy the driving circuit recovers.

{% include dtco/experiment.html %}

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

## Replace the plates with a transistor

Two metal plates gave us an easy rule: whatever charge one plate gains, the other loses. A MOSFET has a gate, drain, source and body. Changing the gate voltage can draw mobile charge into the channel from **both** ends. Changing the drain voltage can redistribute that charge. To calculate the currents in the individual wires, the circuit simulator needs more than the total channel charge.

One way to account for it is **linear charge partition**. Divide the channel into thin strips. At the source end, give all the weight to the source; at the drain end, give it all to the drain. Between them, let the two weights vary linearly with position.

{% include dtco/diagram.html panel="2" %}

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

{% include dtco/diagram.html panel="5" %}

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

Neither constraint requires $J_{gd}=J_{dg}$. A transistor carrying current is not simply a collection of reciprocal capacitors. One common partition assigns a fraction $x/L$ of a channel charge element to the drain and the rest to the source, with $x$ measured from the source. The fractions add to 1 everywhere. They are bookkeeping weights, not probabilities for individual carriers.

For a large voltage change the derivatives may themselves change. If the other terminals are fixed and $J_{gg}$ changes over a 0.8 V swing, rising linearly from 1 to 2 fF, integrate the slope: the gate needs $1.5\times0.8=1.2$ fC, not the final slope times the entire swing.

</details>

## Which terminal sees the extra load?

{% include dtco/diagram.html panel="3" %}

Ground the source. Replace the transistor's charge response, just for this exercise, with three constant capacitors. With the drain held fixed the input sees $C_{gg}=1.5\,\mathrm{fF}$. With the gate held fixed the drain sees $C_{gd}+C_{ds}=0.7\,\mathrm{fF}$. If the gate and drain move in opposite directions with equal slopes, the input instead behaves as if it had $1+2(0.5)=2\,\mathrm{fF}$. Those three numbers answer different questions about the very same drawing.

The extra $C_{ds}$ is invisible to a gate measurement at fixed drain voltage. During switching it changes how quickly the drain can move and therefore affects the gate current **indirectly** through $C_{gd}$. A measured $C_{gg}$ alone cannot specify the switching load.

<details markdown="1">
<summary>Check whether the sum of all three charge changes is 0</summary>

Keep the source as a third terminal before setting its voltage. Each capacitor between two terminals adds its value to both diagonal entries and subtracts it at the two cross entries. For example, the gate–drain capacitor contributes $+0.5$ to the gate's own derivative and $-0.5$ to its derivative with respect to drain voltage. In gate, drain, source order the signed matrix in fF is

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

## Which capacitances are already in the model?

The channel contribution is often called **intrinsic**. Gate overlap and fringing fields can add **extrinsic** charge. The [BSIM-CMG manual][intrinsic] separates these from [additional parasitic contributions][extrinsic]. A layout extractor may separately assign capacitance to the wiring. Check where the device model stops and the extracted network starts.

<details markdown="1">
<summary>A model already includes 0.5 fF of gate–drain overlap. Should we add a matching capacitor from a second report?</summary>

Not if both describe the same field contribution. In the opposite-swing exercise this would add another $0.8\,\mathrm{fC}$ by mistake. If the second report describes separate metal wiring, include that contribution with its actual endpoints. The word “parasitic” alone does not distinguish the two.

</details>

Now put two inverters in series. Making the second one wider can give it more current to drive its own load. It also tends to increase the charge its input requires from the first inverter. Saving time at the second output can cost time at the first. How large should the second inverter be to get the signal through **both** as quickly as possible?

[ward]: https://docenti.ing.unipi.it/~a008309/mat_stud/PSM/2023/Optional_Material/Articles/Dutton_Ward_JSSC_1978_charge_oriented_cap_model.pdf
[intrinsic]: https://www.simetrix.co.uk/supplementary/Docs/BSIM-CMG/BSIM-CMG_111.0.0_Technical_Manual.pdf#page=41
[extrinsic]: https://www.simetrix.co.uk/supplementary/Docs/BSIM-CMG/BSIM-CMG_111.0.0_Technical_Manual.pdf#page=44

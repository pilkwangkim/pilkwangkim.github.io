---
title: "DTCO 09 · What makes a transistor model useful to SPICE?"
description: "Two transistors can agree on drain current and disagree on switching speed. BSIM-CMG has to describe both conduction and terminal charge."
date: 2026-12-09 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, bsim-cmg, compact-modeling, spice]
topic: dtco
math: true
lang: en
translation_key: dtco-09
series: dtco-from-scratch
series_order: 9
dtco_id: "09"
dtco_part: III
image:
  path: /assets/img/posts/dtco/09-cover.png
  alt: "One gate wraps three sides of a fin. A separate circuit view shows gate charging current and drain conduction current."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/09-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1020
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

Imagine replacing the equations for a transistor with a perfect table of DC drain currents. You sample every gate and drain bias the circuit will visit. You even interpolate smoothly enough for Newton's method. Is that enough to predict the delay of a chain of inverters?

Look at the wire between two inverters. The table tells us how much current the first inverter can supply. It says nothing about the charge needed to switch the **input** of the second. Even a gate that draws no DC current can slow down the preceding stage.

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## Keep the quantities that cross the terminals

One way to find the missing charge is to calculate its distribution inside the device. A device simulator using **technology computer-aided design** (TCAD) can divide the semiconductor into small regions. In a drift–diffusion calculation it solves for the electrostatic potential and carrier transport throughout that mesh, subject to contact and material conditions. It can report where a voltage drops inside the device.

Think of the **mesh** as a set of locations at which the simulator has to find unknown values. Poisson's equation connects the distribution of charge to the electric potential. Carrier transport and charge continuity determine where electrons and holes go in that potential. Changing the contact bias can change both the potential and the charge distribution. The [DEVSIM examples](https://devsim.net/examples_short.html) show the distinction between a capacitor problem with only electrostatics and a diode problem with carrier transport.

## Two dielectrics, one terminal measurement

How much of this spatial detail does a circuit need? Take two flat plates with two layers of insulating material between them. Ignore fringing fields and trapped charge. The layers have the same thickness $d$ and area $S$, but the first has twice the permittivity of the second. If each filled a separate capacitor of thickness $d$, its capacitance would be $C_i=\epsilon_i S/d$. Choose the dimensions so these are $6$ fF and $3$ fF.

{% include dtco/diagram.html panel="2" %}

There is no free charge at the interface, so the normal electric displacement is continuous. If the positive plate carries charge $Q$, the field magnitude in each slab is $Q/(\epsilon_i S)$. Multiply by the thickness to obtain each voltage drop and add them:

$$
\begin{aligned}
V&=\frac{Q}{C_1}+\frac{Q}{C_2},\\
C_{\rm eq}&=\frac{Q}{V}
=\frac{C_1 C_2}{C_1+C_2}.
\end{aligned}
$$

Apply $0.6$ V. The terminal capacitance is $2$ fF and the charge is $1.2$ fC. Inside, the drops are $0.2$ V and $0.4$ V. The second layer sees twice the field of the first. Replacing the pair by one uniform dielectric with the same terminal capacitance would erase that field contrast. It would still predict the right charging current: a linear ramp from zero to the applied voltage in $20$ ps requires $60$ µA in either case.

If the question is which insulator sees the larger field, keep the spatial solution. If the question is how hard the driver works, the charge as a function of terminal voltage suffices for this ideal capacitor. A transistor adds several terminals and a conduction path, but the distinction survives.

The same distinction matters when SPICE solves for the delay of the inverter pair. At each trial set of terminal voltages, it asks for the currents entering each terminal and how they change when it nudges those voltages. A **compact model** supplies those relationships without repeating the spatial device solve.

In the **quasi-static** approximation the stored charge takes its steady value for the instantaneous bias. At a fixed temperature, with model parameters $\boldsymbol{\theta}$ and voltage vector $\mathbf V$, write

$$
I_i=I_{i,\rm cond}(\mathbf V;\boldsymbol{\theta})
+\frac{dQ_i(\mathbf V;\boldsymbol{\theta})}{dt}.
$$

The first term includes conduction such as channel current and any modeled leakage. Even an insulated gate with negligible DC current needs the second term. In a backward Euler step it contributes $(Q_i^{n+1}-Q_i^n)/h$. The corresponding entry in the Newton matrix plays the role of the capacitor conductance from the RC example. Here it is $(\partial Q_i/\partial V_j)/h$ at the trial bias. A model with a jump in charge would introduce a current spike that grows as the step gets smaller.

When the channel charge cannot follow the bias fast enough, an instantaneous charge function loses information. A **non-quasi-static** model can introduce internal variables with their own dynamics.

<details markdown="1">
<summary>Can a moving drain draw gate current even with the gate voltage fixed?</summary>

Include just one gate–drain coupling capacitor $C_{gd}$, with gate-side charge $Q_g=C_{gd}(V_g-V_d)$. With $C_{gd}=1$ fF and a fixed gate voltage, a drain fall of $0.6$ V adds $0.6$ fC on the gate side. If this takes $20$ ps, the source holding the gate voltage fixed supplies an average of $30$ µA to this branch. No electron needed to traverse the oxide.

For a quasi-static multi-terminal charge function the chain rule gives

$$
\frac{dQ_i}{dt}=\sum_j
\frac{\partial Q_i}{\partial V_j}\frac{dV_j}{dt}.
$$

In the capacitor example the gate row has entries $+C_{gd}$ and $-C_{gd}$. Raising both voltages by the same amount leaves the charge unchanged. The drain row is the negative of the gate row, so the two charging currents sum to zero. These are two different checks: independence of the voltage reference and conservation of charge.

</details>

## Where BSIM-CMG gets its charge

A FinFET forms the channel in a thin, upright strip of semiconductor called a fin. In the cross section at the top, a single gate electrode can control both sidewalls and the top of a fin. **Common multi-gate** refers to the shared electrical control of those surfaces. It does not give the circuit three independent input pins.

[Berkeley's BSIM-CMG](https://www.bsim.berkeley.edu/models/bsimcmg/) uses a surface-potential formulation. The **surface potential** is the electrostatic potential on the semiconductor side of the gate dielectric, measured against a reference. The applied gate voltage is not all dropped inside the semiconductor. How much falls across the dielectric depends on charge, which in turn depends on the potential in the semiconductor.

The model uses analytical descriptions of that electrostatics at the source and drain ends. A thin body can carry inversion charge well inside the semiconductor, not just at a single surface. The model accounts for this **volume inversion**. The resulting charge and transport descriptions must work across weak and strong inversion, not just at a single on-state bias.

## A smaller model we can take apart

Why can’t we recover charge from the drain-current table alone? Set aside the fin geometry and use a planar long-channel NMOS in strong inversion, with constant mobility $\mu$, oxide capacitance per unit area $C_{\rm ox}$, width $W$ and length $L$. Set the source to ground and define the overdrive $U=V_{GS}-V_T>0$. For very small $V_{DS}$ the inversion sheet charge has nearly uniform magnitude $C_{\rm ox}U$. The lateral field magnitude is approximately $V_{DS}/L$. Multiply sheet charge by drift speed and width:

$$
\begin{aligned}
G_{\rm ch}=\left.\frac{\partial I_D}{\partial V_{DS}}\right|_{0}
&\approx \mu C_{\rm ox}\frac{W}{L}U=\beta U,\\
\lvert Q_{\rm ch}\rvert &\approx C_{\rm ox}WL\,U.
\end{aligned}
$$

Here $G_{\rm ch}$ measures how easily current flows at low drain bias. The second line counts mobile charge. Mobility sets the drift speed and appears only in the first line. Oxide capacitance sets how much charge can move and appears in both. These are charge-sheet estimates, not the BSIM-CMG equations.

Suppose $\beta=2$ mA/V² and $C_{\rm ox}WL=4$ fF. At $U=0.5$ V the channel has $1$ mS conductance and $2$ fC of mobile charge in magnitude. Raise $C_{\rm ox}$ by $25\%$ and lower mobility to $80\%$ of its original value, holding threshold fixed. Every low-bias conductance in this model is unchanged. Yet the channel now holds $2.5$ fC.

{% include dtco/experiment.html %}

To estimate the timing consequence, sweep $U$ from $0.25$ to $0.50$ V at very small drain bias. Assume both endpoints are in strong inversion, the gate balances the change in mobile charge and other charge changes are negligible. The two gate-charge increments are $4\times0.25=1$ fC and $5\times0.25=1.25$ fC. With a constant $50$ µA driver, the intervals take $20$ and $25$ ps. This measures one part of an input transition, not a full inverter delay.

If both inputs also have $16$ fF of wire capacitance, the same voltage change adds $4$ fC in each case. The intervals become $100$ and $105$ ps. A $25\%$ increase in intrinsic capacitance now costs just $5\%$ in time. Adding wire capacitance masks part of the timing difference; it does not resolve the ambiguity in the conductance. A real dielectric change can also change threshold, mobility and leakage.

<details markdown="1">
<summary>Recover the familiar drain current at finite drain bias</summary>

Let $V(x)$ be the local channel voltage in the gradual-channel model. Before pinch-off, replace the sheet charge magnitude by $C_{\rm ox}[U-V(x)]$. With drift dominating and current constant along the channel,

$$
I_D\,dx=\mu W C_{\rm ox}[U-V(x)]\,dV.
$$

Integrating from source to drain gives $I_D=\beta(UV_{DS}-V_{DS}^2/2)$ for $0\le V_{DS}\le U$. Its slope at zero is the conductance above. The same product ambiguity persists throughout this idealized curve. Short-channel velocity saturation and drain-induced barrier lowering need other terms.

</details>

## Who supplies the mobile charge?

Return to the wire between the two inverters. It connects the gates of the second stage to the **drains** of the first. How much charge should we assign to those drains?

Even knowing total channel charge does not tell us how it contributes to source and drain currents. Let $q(x)$ be signed mobile charge **per unit length**, with $x=0$ at the source. A [Ward–Dutton partition](https://docenti.ing.unipi.it/~a008309/mat_stud/PSM/Archive/2020/Optional_Material/articles/Dutton_Ward_JSSC_1978_charge_oriented_cap_model.pdf) assigns complementary weights to the two ends:

$$
\begin{aligned}
Q_D&=\int_0^L \frac{x}{L}q(x)\,dx,\\
Q_S&=\int_0^L\left(1-\frac{x}{L}\right)q(x)\,dx.
\end{aligned}
$$

{% include dtco/diagram.html panel="3" %}

The two weights sum to one at every position. Thus $Q_S+Q_D$ recovers the channel charge. The gate and body supply the compensating charge in a charge-conserving intrinsic model. These weights allocate terminal charge; they are not probabilities that individual electrons leave through one contact.

For example, a small slice one quarter of the way from source to drain contains $-0.04$ fC. It contributes $-0.03$ fC to the source and $-0.01$ fC to the drain. The code repeats this operation over narrow slices, sampling the profile at each midpoint. The strong-inversion example above used a sheet charge per area; multiplying it by the width gives charge per length, then multiplying by the slice length gives the charge to divide.

```python
def partition(taper, n=1000):
    # Position in units of L; signed charge per unit fractional length in fC.
    qs = qd = 0.0
    for i in range(n):
        u = (i + 0.5)/n
        dq = -2*(1 - taper*u)/n
        qs += (1 - u)*dq
        qd += u*dq
    return qs, qd

for taper in (0, 1):
    qs, qd = partition(taper)
    assert abs(qs + qd + 2 - taper) < 1e-10
    print("Source, drain (fC):", qs, qd)
```

**Check the implementation.** The total charge changes when the profile tapers toward the drain. Can you compare the drain's **fraction** of the total in the uniform and triangular cases? Check also that the two reported charges sum to the integral of the profile. A program that always splits charge equally would pass the sum check alone.

<details markdown="1">
<summary>Check the integral against the code</summary>

For a uniform profile each end receives half. For the triangle the source receives two thirds; the drain receives the remaining third. In normalized position $u=x/L$, the source integral contains $(1-u)^2$ and the drain integral contains $u(1-u)$. These integrate to $1/3$ and $1/6$. Multiplying by $-2$ fC gives $-2/3$ and $-1/3$ fC. Adding the two contributions recovers the signed area of the triangle, as the assertion in the loop requires. This triangle is a test profile, not a universal saturation charge distribution.

</details>

## Read a model card before changing it

SPICE needs a rule for evaluating these currents and charges, values for the parameters in that rule, and a record of which terminals share a wire.

The **model implementation** contains equations, often in Verilog-A, a language for analog device behavior. The **model card** selects options and supplies numbers to those equations. An **instance** connects one device to circuit nodes and sets properties such as gate length and fin count. A simulator needs a compatible implementation, not just the card.

<details markdown="1">
<summary>Inspect an actual public sample card</summary>

Open the [BSIM-MG 105 NMOS example shipped with ngspice 39.3](https://sources.debian.org/src/ngspice/39.3%2Bds-1/examples/adms/bsimcmg/modelcard.nmos/). Its header explicitly limits it to implementation testing. Read it in groups:

- HFIN and EOT describe fin height and equivalent oxide thickness. U0 and VSAT concern low-field mobility and saturation velocity.
- RDSW concerns series resistance. CGSO and CGDO concern overlap capacitance. Do not interpret each as a complete lumped element independent of dimensions and model options.
- RTH0 and CTH0 are present, but SHMOD is zero. A thermal parameter in a file does not mean self-heating is active.

For a running setup, check the implementation version, supported selectors and terminal order against the [ngspice OSDI examples](https://sourceforge.net/p/ngspice/ngspice/ci/master/tree/examples/osdi/bsimcmg/). The [intrinsic charge model](https://www.simetrix.co.uk/supplementary/Docs/BSIM-CMG/BSIM-CMG_111.0.0_Technical_Manual.pdf#page=43) and [fringe-capacitance options](https://www.simetrix.co.uk/supplementary/Docs/BSIM-CMG/BSIM-CMG_111.0.0_Technical_Manual.pdf#page=53) also matter when deciding which capacitances to add outside the device.

</details>

With known geometry and threshold, a gate-charge sweep in our simplified model gives the oxide capacitance. The conductance then gives mobility. But there is still a catch: the resistance measured at the external terminals includes more than the channel. How do we separate those contributions?

---
title: "DTCO 10 · From TCAD curves to a SPICE model card"
description: "Two devices can have the same total resistance but different channel and access resistances. Changing the gate voltage can distinguish them, while an inverter delay can hide other errors."
date: 2026-12-10 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, compact-modeling, spice, tcad]
topic: dtco
math: true
lang: en
translation_key: dtco-10
series: dtco-from-scratch
series_order: 10
dtco_id: "10"
dtco_part: III
image:
  path: /assets/img/posts/dtco/10-cover.png
  alt: "Two allocations of access and channel resistance have the same total at 0.50 V but different totals at 0.25 V."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/10-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1034
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

Suppose we measure a transistor at one gate voltage, near zero drain bias. Its resistance is $1.3$ kΩ. One engineer assigns $0.3$ kΩ to the source and drain access regions and $1.0$ kΩ to the channel. Another assigns $0.8$ kΩ to the access regions and only $0.5$ kΩ to the channel.

Both reproduce the measurement. The first engineer recommends improving mobility; the second wants to investigate the contacts and the other parts of the access path. Before spending anything, what else could we measure?

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## Change the gate voltage

What does the meter actually measure? Hold the gate and body biases fixed and make a tiny change to the drain voltage. The incremental resistance is the limiting ratio $\Delta V_{DS}/\Delta I_D$ as the change tends to zero. Near zero drain bias a $1.3$ mV change that produces $1$ µA corresponds to $1.3$ kΩ if this interval is linear. The meter sees all the voltage drops **between its probes**. It has no probe at the internal boundary where the channel begins.

That distinction matters even before we fit a parameter. Imagine reducing the access resistance by $20\%$ without changing the channel. The first estimate promises a saving of $0.06$ kΩ, the second $0.16$ kΩ. These are different predictions about a change to the process, even though both describe today's device perfectly at the measured point.

The **access resistance** here includes the path from the external source and drain terminals to the intrinsic channel. Assume that both the sum $R_{\rm ext}$ and the channel mobility stay constant as we vary the gate voltage. At vanishing drain bias, no DC channel current flows, so the access regions have no voltage drop. For a small perturbation about this point, take the strong-inversion channel conductance to be $\beta U$, with overdrive $U=V_{GS}-V_T>0$. For now assume the threshold is known. The reciprocal of conductance gives the channel resistance, which adds in series to the access resistance:

$$
R(U)=R_{\rm ext}+\frac{a}{U},
\qquad a=\frac{1}{\beta}.
$$

Use kΩ for resistance and volts for overdrive. At $U=0.5$ V, the proposed values of $a$ are $0.50$ and $0.25$ kΩ·V. Turn the gate down to $U=0.25$ V, still in the assumed strong-inversion range. The first model predicts $2.3$ kΩ, the second $1.8$ kΩ.

In this model, halving the overdrive doubles the channel resistance but leaves the access resistance unchanged. That is why the second bias tells us something a more precise repeat at the original bias cannot.

## Every point on a line is a candidate

Turn the first measurement around. Pick any access resistance $r$ between zero and the measured total. Setting $a=(1.3-r)\times0.5$ then reproduces the observation. That is exactly what the access slider does: it adjusts the channel coefficient to keep the **first** measurement correct.

{% include dtco/diagram.html panel="2" %}

The axes of this drawing are parameters, not bias and current. Each point stands for one possible device model. At the first bias, raising $r$ by $0.1$ kΩ and lowering $a$ by $0.05$ kΩ·V leaves the sum unchanged. At the second bias the same trade changes the resistance by $0.1-0.05/0.25=-0.1$ kΩ. The two ways of changing resistance no longer compensate.

Set the second overdrive to $0.50$ V and move the access slider. All curves pass through the measurement. Now leave the candidate alone and move only the vertical measurement line toward $0.25$ V. Watch the gap between the two predicted resistances grow unless you have already chosen the reference model.

{% include dtco/experiment.html %}

Suppose the second result is $2.3$ kΩ. Plotting $R$ against $1/U$ gives a line whose slope is $a$ and whose intercept is $R_{\rm ext}$. Subtract the two equations to get $a=(2.3-1.3)/(4-2)=0.5$ kΩ·V. Substitution gives $R_{\rm ext}=0.3$ kΩ. Reserve a third point at $U=0.4$ V for a test: the prediction is $1.55$ kΩ.

This is **parameter extraction**: choose the numbers inside a specified model that reproduce a set of observations. **Identifiability** asks whether those observations actually distinguish the numbers.

With a known threshold and constant mobility, we can separate the access resistance from the channel resistance. But the channel coefficient is inversely proportional to the product of mobility and oxide capacitance. No number of additional gate biases in this model separates **those** two quantities. That is where the independent charge measurement comes in.

If the third measurement also matches, can we assign the entire intercept to access resistance? Consider a device whose mobility falls with overdrive as $\mu(U)=\mu_0/(1+\theta U)$. Define $a$ using $\mu_0$. The channel resistance alone is now

$$
R_{\rm ch}(U)=\frac{a(1+\theta U)}{U}=\frac{a}{U}+a\theta.
$$

With $a=0.5$ kΩ·V and $\theta=0.6$ V⁻¹, the channel contributes a constant $0.3$ kΩ. Zero access resistance would give all three values. Even a denser gate sweep on the same device cannot separate the two contributions to the intercept. Comparing devices of different lengths can help.

## What the code solves

Return to the constant-mobility model. With the parameters in a column, each observation contributes one row. In the units above, the first two rows are

$$
\begin{bmatrix}1&2\\1&4\end{bmatrix}
\begin{bmatrix}R_{\rm ext}\\a\end{bmatrix}
=\begin{bmatrix}1.3\\2.3\end{bmatrix}.
$$

Subtracting the top row from the bottom eliminates the constant term. If both measurements used the same bias, that subtraction would eliminate **both** unknowns. Repeating a measurement can reduce random error but cannot create a missing equation. The `rank` check below asks whether the data supply two independent constraints. With extra noisy rows, [NumPy's least-squares solver](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html) chooses coefficients that minimize the sum of squared resistance errors.

```python
import numpy as np

def extract(overdrive, resistance):
    u = np.asarray(overdrive, dtype=float)
    design = np.column_stack((np.ones_like(u), 1/u))
    coeff, _, rank, _ = np.linalg.lstsq(design, resistance, rcond=None)
    if rank < 2:
        raise ValueError("Cannot separate access and channel")
    return coeff

r, a = extract([0.5, 0.25], [1.3, 2.3])
print("Access (kΩ), slope (kΩ V):", r, a)
assert np.isclose(r + a/0.4, 1.55)
for second in (0.49, 0.25):
    # Add the same +0.01 kΩ error to the second observation.
    print(second, extract([0.5, second], [1.3, 0.3 + 0.5/second + 0.01]))
```

<details markdown="1">
<summary>Why two distinct points can still give a terrible estimate</summary>

Overestimating the second resistance by $0.01$ kΩ changes the slope by $0.01/(1/U_2-1/U_1)$. Using $0.49$ V instead of $0.25$ V for the second point magnifies the slope error from $0.005$ to $0.245$ kΩ·V. With the two biases so close together, the fit even gives a negative access resistance. That is a warning about the experiment, not evidence for an exotic contact.

The columns $1$ and $1/U$ are the sensitivities of $R$ to the two parameters. When sampled over a tiny interval they are nearly proportional. In a nonlinear model the corresponding local sensitivity matrix is the Jacobian with respect to **parameters**, not the node voltages used by SPICE. Independent columns help locally; they cannot guarantee a globally unique solution.

</details>

## What if the threshold is also unknown?

Our straight line used $1/U$, not the reciprocal of gate voltage. It assumed that someone had already supplied $V_T$. Suppose the same two observations were actually taken at gate-to-source voltages of $0.80$ and $0.55$ V. With $V_T=0.30$ V, we recover the overdrives used above. What if we choose $V_T=0.35$ V instead?

<details markdown="1">
<summary>Fit both observations again and predict a third</summary>

The overdrives become $0.45$ and $0.20$ V. Assume the same low-field model still applies at both. The new slope is $1/(1/0.20-1/0.45)=0.36$ kΩ·V and the intercept is $1.3-0.36/0.45=0.50$ kΩ. Both original observations still fit exactly.

At $V_{GS}=0.70$ V the new model predicts $0.50+0.36/0.35\approx1.529$ kΩ rather than $1.55$ kΩ. The difference is about $21$ Ω. An independent measurement with uncertainty comparable to that difference might not settle the question. A wider sweep can help, but pushing toward threshold also risks leaving the region where the assumed current law works.

</details>

There are two separate decisions here. Which parameters are we willing to regard as known? And over which bias interval do we trust the equations? Changing either answer changes the experiment we need.

## What changes when the data come from TCAD?

Calibrating a TCAD device might involve adjusting interface charge, geometry or a transport law to reproduce independent measurements. Extracting a compact model instead adjusts the terminal equations to reproduce selected outputs of that device. A fitted mobility coefficient may compensate for errors in effective length or resistance. Copying a mobility number between the two descriptions would miss this coupling.

Before fitting, decide where the device ends. If the TCAD terminals already include contacts and the fitted series resistance absorbs them, adding those contacts again during layout extraction counts them twice. Record bias polarities, current normalization per fin or per device, temperature, geometry, and the frequency and sign convention of capacitance data.

The choice of what to vary follows the same logic as the two resistance measurements. Look for conditions where the proposed explanations predict different results:

1. **Set the geometry and low-field response.** Use several lengths at small drain bias, including a long device. At each of several overdrives, plot total resistance against effective channel length. For devices with the same width and access geometry, assume the threshold and mobility law are independent of length. Both $a/U$ and $a\theta$ then scale with length. If $R_{\rm ext}$ stays fixed across the devices, each line’s intercept estimates it. Check the gate voltages needed for a specified current as well as the slopes above threshold. A horizontal shift of the curve and a mobility change need not look alike over a wide sweep.
2. **Change drain bias and length.** A larger drain voltage can lower the source barrier, a phenomenon called **drain-induced barrier lowering** (DIBL). Compare the gate voltage at the same threshold-current criterion for low and high drain bias. Fit high-field current and output slope as well; one on-current is not enough.
3. **Measure charge separately.** Include gate charge or capacitance versus bias and terminal coupling, with an explicit convention for fringe and overlap terms. Verify integrated charge changes, not just one capacitance value.
4. **Check temperature and heating.** Compare conditions with known thermal boundaries. A hot steady-state curve and a brief pulse need not describe the same channel temperature.

The BSIM-CMG manual gives concrete examples of [parameter initialization](https://www.simetrix.co.uk/supplementary/Docs/BSIM-CMG/BSIM-CMG_111.0.0_Technical_Manual.pdf#page=82), [low-bias fitting across lengths](https://www.simetrix.co.uk/supplementary/Docs/BSIM-CMG/BSIM-CMG_111.0.0_Technical_Manual.pdf#page=85) and [thermal and leakage terms](https://www.simetrix.co.uk/supplementary/Docs/BSIM-CMG/BSIM-CMG_111.0.0_Technical_Manual.pdf#page=92). Recheck earlier curves after changing a later group. In a short device even the assumption of gate-independent access resistance may fail.

<details markdown="1">
<summary>How to combine currents, charges and slopes in one fit</summary>

Give each observation $y_k$ a positive error scale $s_k$ in its own units. Dividing the model error by this scale gives a dimensionless residual $r_k$. Choose the parameters $\boldsymbol{\theta}$ that minimize the sum of squared residuals within the physical bounds:

$$
\begin{aligned}
L(\boldsymbol{\theta})&=\sum_k r_k(\boldsymbol{\theta})^2,\\
r_k(\boldsymbol{\theta})&=\frac{y_k^{\rm model}(\boldsymbol{\theta})-y_k^{\rm target}}{s_k}.
\end{aligned}
$$

If independent measurement errors have known standard deviations, using them for $s_k$ gives [inverse-variance weighting](https://itl.nist.gov/div898/handbook/pmd/section1/pmd143.htm). Engineering tolerances can instead encode acceptable error, but do not then interpret the loss as a statistical confidence measure.

Absolute current error can nearly ignore leakage. A log-current residual for positive current magnitudes above a stated noise floor can supplement it. Inspect residuals by bias, geometry and temperature. A single sum can hide a systematic failure on the shortest devices.

For instance, an error of $2$ µA against a tolerance of $1$ µA and an error of $0.1$ fC against $0.05$ fC each contribute $4$ to this loss. Changing the charge unit to coulombs changes both numbers in the charge ratio, leaving the trade intact. But adding a hundred similar current points can still overwhelm one charge observation. Report the error for each quantity separately.

</details>

## Can a wrong model pass an inverter test?

One falling delay can hide errors in both current and charge. A larger current empties the load faster, while a larger load takes longer to empty. To isolate that cancellation, use an external capacitor to stand in for the charge error. In the symmetric Level 1 inverter, increase the NMOS current parameter KP by $25\%$. Then separately increase the output capacitor by $25\%$. Finally do both together.

{% include dtco/diagram.html panel="3" %}

The baseline falling delay is $18.3958$ ps. The two changes together give $18.3929$ ps. The stronger discharge and extra charge almost cancel. But the rising delay goes from $18.3958$ to $21.6371$ ps: the PMOS received no corresponding increase in drive.

<details markdown="1">
<summary>Reproduce all four ngspice 47 cases</summary>

```spice
DTCO: inverter cross-check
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

Run the four combinations of NMOS KP at $200$ and $250$ µA/V² with load at $5$ and $6.25$ fF. At fixed load the KP change alone gives a falling delay of $15.8026$ ps. At fixed KP the load change alone gives $21.6342$ ps.

</details>

**Release question.** Four lengths are available. You fit every other gate-voltage point on all four lengths and verify the remaining points. Can you claim accurate length scaling for a fifth device?

<details markdown="1">
<summary>Hold out the variable the model needs to predict</summary>

You have tested bias interpolation at known lengths. Reserve an entire length before fitting to test geometry scaling, and distinguish interpolation from extrapolation. Check both inverter edges over a range of input slopes and loads against an independent target. If the target itself is TCAD, agreement establishes fidelity to that simulation, not necessarily to silicon.

</details>

A useful card travels with a model version, an extraction boundary and a tested range. Process, voltage and temperature **corners** specify selected conditions; they do not supply a probability distribution. Monte Carlo simulation needs additional variation and correlation data, including local differences between nominally identical devices.

Even a well-tested card cannot say how much layout area a circuit will occupy. Consider replacing the first inverter of the enable buffer with a two-input NAND, as we did to add reset. The gate now needs twice as many transistors and one more input wire. Does it need twice the space?

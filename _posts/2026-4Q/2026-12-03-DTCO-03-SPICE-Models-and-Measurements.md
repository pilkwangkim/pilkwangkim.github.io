---
title: "DTCO 03 - Can we trust the delay predicted by SPICE?"
description: "Two simulations agree on the falling edge. Trace the calculation from one time step to a fitted transistor model and test both predictions on the rising edge."
date: 2026-11-26 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, circuit-simulation, spice, bsim-cmg, compact-modeling, tcad]
topic: dtco
math: true
lang: en
translation_key: dtco-03
series: dtco-from-scratch
series_order: 3
dtco_id: "03"
dtco_units: ["08-SPICE-Solver","09-Compact-Models","10-Parameter-Extraction"]
image:
  path: /assets/img/posts/dtco/08-cover.png
  alt: "Source, resistor and capacitor with branch currents. Below, the capacitor becomes a step-dependent conductance and a current source."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/08-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1316
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

Two SPICE runs predict the same falling delay to one decimal place: $18.4$ ps. The specification allows $20$ ps for each direction. Both simulations finished without an error message. An inverter charges and discharges the same output node. With a fixed load capacitance, mirror-image pull-up and pull-down currents, and equal but opposite input ramps, the two transitions should take the same time. Did matching the falling delay actually establish that symmetry?

The two runs are for a single inverter, not the 2-stage row buffer with a $120$ ps deadline. The delay starts when the input crosses half the supply and ends when the output crosses the same level in the opposite direction. To settle the question, we need to separate two tasks. **Solving the circuit** means finding the voltages and currents implied by the equations. **Choosing the equations** means deciding which device properties and loads should have gone into the calculation in the first place.

We can test the solver against a circuit whose answer is known. Replace the conducting PMOS with a resistor, disconnect the NMOS and charge a capacitor from a fixed supply. This will not predict the inverter's delay. It will tell us how an error in time can survive even when every current appears to balance.

{% include dtco/notebook.html %}

## How SPICE computes a waveform
{: #unit-08 }

{% include dtco/diagram.html unit="08" %}

### Where does the current go while the capacitor charges?

For the top circuit in the drawing, read each uninterrupted ideal conductor as one **node**: all the terminals on it have the same voltage. The three nodes are ground, the source terminal at voltage $u$ and the upper plate of the capacitor at voltage $v$. All voltages are relative to ground.

Count currents leaving a node as positive. The resistor has conductance $G=1/R$. At its left end the current leaving the source node through the resistor is $G(u-v)$. At its right end the current leaving the capacitor node through that same resistor is $G(v-u)$. These have opposite signs because the same current that leaves one node enters the other.

Kirchhoff's current law says that the signed currents at each node sum to zero. How can that be true when charge is accumulating? In this circuit all storage at the output is assigned to the capacitor. Charge arriving on its upper plate is already counted as a current **into that branch**. The ideal junction joining the resistor and capacitor stores nothing in addition. Counting charge accumulation again at the junction would count the plate twice.

A voltage source creates a different bookkeeping problem. It specifies a voltage, but the circuit determines how much current it supplies. Introduce an unknown $j$, positive when current enters the positive source terminal. With the source set to $V_s$, write one balance for the source node, one for the capacitor node, and one equation for the voltage imposed by the source:

$$
\begin{aligned}
G(u-v)+j&=0,\\
G(v-u)+C\,dv/dt&=0,\\
u&=V_s.
\end{aligned}
$$

Initially $v=0$ and $u=0.8$ V. For $R=2$ kΩ, the resistor carries $400$ µA to the capacitor, so $j=-400$ µA. That minus sign is why the energy measurement in the previous experiment negated the source current.

Using node voltages together with selected extra unknowns like $j$ is [modified nodal analysis](https://faculty.sist.shanghaitech.edu.cn/faculty/zhoupq/Teaching/Fall16/Assignments/Ref2-MNA.pdf), or **MNA**. A circuit description becomes a system of equations by adding the contribution of each element at its terminals. A device need not know what is connected to its far side.

### Why a simulator needs an initial condition and a time step

Ask for a **DC operating point** and the simulator looks for steady voltages at constant input. All time derivatives vanish. Our capacitor then carries no current, $v=u$, and the source delivers nothing. Starting from that state with an unchanged supply would produce a perfectly flat line. A supply voltage alone does not specify a charging experiment.

Instead specify an empty capacitor at the start. A **transient** calculation follows the circuit as it evolves from that state. Let $t_n$ be the last time at which we know the capacitor voltage, $v_n$. A time step of duration $h$ ends at $t_{n+1}=t_n+h$. The change in stored charge over this interval is capacitance times the voltage change. Divide by the duration to get an average current and use it to approximate the current at the end of the step:

$$
i_C^{n+1}\approx \frac{C}{h}(v_{n+1}-v_n).
$$

This is **backward Euler**. Read the lower drawing as a recipe for supplying that current to the solver. One branch carries $(C/h)v_{n+1}$ away from the node, just like a resistor with conductance $C/h$. The other injects $(C/h)v_n$, a current that we already know. The currents cancel if the voltage stays fixed.

Neither branch is a new physical device. If we halve the time step we must double the conductance and, for the same stored voltage, double the injected current. The physical capacitor has not changed.

<details markdown="1">
<summary>Assemble the matrix for one step</summary>

Collect the two node voltages and the source current at the new time in $\mathbf x_{n+1}$. Their coefficients form the rows of $\mathbf A$. The right-hand side $\mathbf b_n$ contains only known quantities: the previous capacitor voltage and the applied source voltage determine its nonzero entries.

$$
\begin{gathered}
\mathbf A\mathbf x_{n+1}=\mathbf b_n,\\[4pt]
\mathbf A=
\begin{bmatrix}
G & -G & 1\\
-G & G+C/h & 0\\
1 & 0 & 0
\end{bmatrix},\\[4pt]
\mathbf x_{n+1}=\begin{bmatrix}u\\v\\j\end{bmatrix}_{n+1},\\[4pt]
\mathbf b_n=\begin{bmatrix}
0\\(C/h)v_n\\V_s
\end{bmatrix}.
\end{gathered}
$$

The resistor adds $+G$ on two diagonal entries and $-G$ on two off-diagonal entries. That small pattern is called a **stamp**. In a large circuit most pairs of nodes have no direct element between them. Solvers can exploit the resulting sparse matrix instead of storing every zero.

</details>

The name *backward* refers to where we approximate the derivative. Stand at the new time and look back one step for the difference in voltage. The resistor current must also be evaluated at the **new** voltage. Before we rearrange anything, the balance is

$$
G(V_s-v_{n+1}) = \frac{C}{h}(v_{n+1}-v_n).
$$

The left side is what the resistor can supply at the end of the step. The right side is the average current needed to account for the change in stored charge. This approximation equates the two. During charging the actual current decreases, so its final value is lower than its average. Expect a large step to leave the voltage too low.

For $C=5$ fF, $RC=10$ ps. Substituting $u=V_s$ in the node equations and solving the current balance above for the new voltage gives

$$
v_{n+1}=\frac{v_n+(h/RC)V_s}{1+h/RC}.
$$

Take one enormous step of $10$ ps. The result is exactly $0.4$ V. But the exact solution $V_s(1-e^{-t/RC})$ has already reached $0.506$ V. Satisfying the matrix equations perfectly did not give an accurate waveform. The resistor current falls as the capacitor charges. Using the end-of-step current for the entire interval underestimates how much charge arrives.

The physical crossing comes at $10\ln 2\approx6.93$ ps. The computed waveform takes over 3 ps longer to reach that voltage. To test the calculation, vary the **time step**, leaving every circuit parameter fixed.

Watch the computed waveform approach the exact one as you reduce the step. In the second plot, the error is the difference between the computed and exact crossing times, not a voltage difference. A straight segment joins each pair of successive samples. The crossing time is estimated by linear interpolation along the segment containing half the supply. The bends on the error curve occur when a different pair of samples brackets that crossing. Find a time step that brings the error below $0.5$ ps.

{% include dtco/experiment.html lab="08" %}

Try $h=5$ ps. At $5$ ps the voltage is $0.2667$ V; at $10$ ps it is $0.4444$ V. The target lies about three quarters of the way up this segment, so the crossing estimate is $5+0.75\times5=8.75$ ps. That is better than a single giant step, but it still misses the exact time by more than $1$ ps. Interpolation helps locate a point on a segment; it cannot put the endpoints in the right place.

At $h=0.5$ ps, the crossing comes at about $7.105$ ps, only $0.174$ ps late. In a transistor circuit we rarely have an exact answer. We can still run the same input with smaller steps and compare the **measured delay** each time. A plot drawn at screen resolution could hide a shift that decides whether a design passes.

<details markdown="1">
<summary>Why halving the step helps even if every linear solve is exact</summary>

Write the remaining voltage gap as $w_n=V_s-v_n$. Each step divides it by $1+h/(RC)$. For the initially empty capacitor, after $m$ equal steps ending at the same physical time $t=mh$,

$$
\begin{aligned}
\frac{w_m}{V_s}&=\left(1+\frac{t}{mRC}\right)^{-m}\\
&\longrightarrow e^{-t/(RC)}.
\end{aligned}
$$

At fixed elapsed time the exact exponential emerges only in the small-step limit. At finite step size the remaining gap is too large because $1+x<e^x$ for positive $x$. The direction of the error here follows from this RC circuit and this method, not from a general rule that simulators overestimate delay.

</details>

```python
from math import log

def crossing_ps(h, tau=10, vs=0.8):
    t, v = 0.0, 0.0
    while v < vs/2:
        old = v
        v = (old + (h/tau)*vs)/(1 + h/tau)
        if v >= vs/2:
            return t + h*(vs/2 - old)/(v - old)
        t += h

for step in (10, 5, 1, 0.1):
    print(step, crossing_ps(step), crossing_ps(step) - 10*log(2))
assert abs(crossing_ps(0.1) - 10*log(2)) < 0.05
```

<details markdown="1">
<summary>Check the same initial condition in ngspice</summary>

```spice
DTCO RC step
Vsrc in 0 0.8
R1 in out 2k
C1 out 0 5f IC=0
.tran 0.05p 50p 0 0.05p uic
.measure tran t50 WHEN v(out)=0.4 RISE=1
.end
```

The capacitor initial condition and the instruction to skip the operating point specify an initially discharged capacitor. With a maximum step of $0.05$ ps, ngspice 47 reported $6.93149$ ps, versus $10\ln 2=6.93147$ ps. This run uses the simulator's default integration settings, not our fixed-step Euler loop. The [ngspice manual](https://ngspice.sourceforge.io/docs.html) distinguishes the requested output step, the maximum internal step and the integration method.

</details>

### How does the solver find a current that depends on the unknown voltage?

So far the current through the resistor was linear in voltage. A single linear solve gave the next sample. A MOSFET is different: the unknown drain voltage is one of the inputs to its own current law. We can reproduce the difficulty with one simple nonlinear branch.

Connect an additional device from the output to ground. Let it draw $kv^2$ for positive voltage, with $k=1.25$ mA/V². This is a test load, not a MOSFET equation. First find the **DC** solution so there is no time-step error to confuse the issue. The resistor's conductance is $0.5$ mS. With $v$ in volts and currents in mA, the sum of the two outgoing currents is

$$
F(v)=0.5(v-0.8)+1.25v^2=0.
$$

$F$ is the **residual**: the current left over after attempting to balance the node. At $v=0.8$ V the resistor supplies nothing and the load draws $0.8$ mA. The guess is too high.

{% include dtco/diagram.html unit="08" panel="2" %}

A voltage guess turns the unknown current into a number, but how far should the voltage move? Approximate the curve by its tangent at the guess. On that line a voltage change times the slope is the corresponding current change. To cancel the residual we need a change of $-F$. Dividing by the slope gives the correction in volts. Repeating this construction is **Newton's method**:

$$
v^{(r+1)}=v^{(r)}-\frac{F(v^{(r)})}{F'(v^{(r)})}.
$$

At $0.8$ V the slope is $2.5$ mA/V, so the next guess is $0.48$ V. Another correction gives about $0.405$ V. At $0.4$ V the resistor and the load each carry $0.2$ mA. The iteration index $r$ counts guesses at a single operating point, not elapsed time.

A transistor model can help the solver without knowing the answer. At trial voltage $v_\star$ it supplies a current and a slope. The load approximation is then

$$
kv^2\approx (2kv_\star)v-kv_\star^2.
$$

The coefficient of voltage is a conductance. The constant term is a current source; its minus sign means that current points into the node for a positive trial voltage. At the trial voltage the pair gives exactly the device current and exactly the slope. The remaining network can be solved with the same linear algebra as the resistor circuit. Then the model is evaluated again at the corrected voltage.

### Which loop advances time?

For a transient solve, keep the nonlinear load and include the capacitor current in the balance. Start at zero, use the original supply, and request a first step of $10$ ps. Now $C/h=0.5$ mS. Calling the unknown new voltage $v$, the transient equation is

$$
F_h(v)=F(v)+0.5(v-0)=0.
$$

{% include dtco/diagram.html unit="08" panel="3" %}

The DC solution of $0.4$ V cannot be right at the end of this step. At that voltage the resistor supplies exactly what the nonlinear branch draws, leaving nothing for charging. The discrete equation would still require $0.2$ mA for the capacitor. The new root must be lower.

Start Newton at zero. The residual is $-0.4$ mA and the slope is $1$ mS, giving a first guess of $0.4$ V. The next two corrections give $0.3$ V and about $0.29286$ V. All these guesses refer to **the same instant**. Through every correction the old capacitor voltage stays at zero.

There are two loops. The **inner loop** corrects the voltage until the current balance at the proposed time is accurate enough. The **outer loop** advances time, or retries a step if the error estimate is too large. Only after accepting the step do we update the stored voltage. A shorter retry must start from the last accepted history, not from the discarded answer.

This explains why increasing the number of voltage corrections cannot rescue an excessively long time step. We already solved the linear RC example exactly at each step and still misplaced the crossing.

With several nodes, nudging one voltage can alter several current balances. Put the change of residual $F_i$ per small change in voltage $v_j$ in row $i$, column $j$ of a matrix. This matrix of partial derivatives, the **Jacobian**, plays the role of the single slope in Newton's method. A resistor gives a simple example: raising one terminal voltage increases the current leaving that terminal and decreases the current leaving the other. Changing one node voltage therefore changes two rows in the current balance, even before we move to the next time step.

**Debugging problem.** A run reaches a very small current residual at each step. Halving the maximum step still changes the measured delay by $8\%$. Would more Newton iterations necessarily help?

<details markdown="1">
<summary>Separate three possible errors</summary>

No. Check the time resolution of the input, integration and crossing measurement first. Repeat with smaller steps until the quantity of interest stabilizes. A large residual would instead suggest a problem solving the equations at one time. Even if both checks pass, the current and charge equations might be wrong for the device. Numerical convergence cannot certify a transistor model.

</details>

Back to the two runs at $18.4$ ps. Even if the result stops changing as we reduce the step, we have tested the numerical calculation only. Suppose the device equations reproduced every measured DC current. Would that be enough to predict the delay of an inverter driving another inverter?

## What a DC current table leaves out
{: #unit-09 }

Connect the output of one inverter to the input of another. Replace the second by a table that returns its DC terminal currents for any combination of voltages. Make the table exact and its interpolation smooth enough for Newton's method. Neglect leakage through the gate oxide. How much current will the first inverter have to supply to the second according to this table?

At a steady bias the gate current is zero. A simulator using the DC table alone would predict zero even during a transition. In that calculation, disconnecting the second inverter would not change the first inverter's output waveform at all.

In the circuit, the first inverter must supply current through the wire whenever the charge on the second inverter's gate increases. No electron needs to cross the oxide. The table lacks the **change in terminal charge** as voltages change, not more samples of DC current.

{% include dtco/diagram.html unit="09" %}

### What information must leave a device simulator?

One way to find the missing charge is to calculate its distribution inside the device. A device simulator using **technology computer-aided design** (TCAD) can divide the semiconductor into small regions. In a drift-diffusion calculation it solves for the electrostatic potential and carrier transport throughout that mesh, subject to contact and material conditions. It can report where a voltage drops inside the device.

Think of the **mesh** as a set of locations at which the simulator has to find unknown values. Poisson's equation connects the distribution of charge to the electric potential. Carrier transport and charge continuity determine where electrons and holes go in that potential. Changing the contact bias can change both the potential and the charge distribution. The [DEVSIM examples](https://devsim.net/examples_short.html) show the distinction between a capacitor problem with only electrostatics and a diode problem with carrier transport.

### Can two different structures be identical at their terminals?

How much of this spatial detail does a circuit need? Take two flat plates with two layers of insulating material between them. Ignore fringing fields and trapped charge. The layers have the same thickness $d$ and area $S$, but the first has twice the permittivity of the second. If each filled a separate capacitor of thickness $d$, its capacitance would be $C_i=\epsilon_i S/d$. Choose the dimensions so these are $6$ fF and $3$ fF.

{% include dtco/diagram.html unit="09" panel="2" %}

There is no free charge at the interface, so the normal electric displacement is continuous. If the positive plate carries charge $Q$, the field magnitude in each slab is $Q/(\epsilon_i S)$. Multiply by the thickness to obtain each voltage drop and add them:

$$
\begin{aligned}
V&=\frac{Q}{C_1}+\frac{Q}{C_2},\\
C_{\rm eq}&=\frac{Q}{V}
=\frac{C_1 C_2}{C_1+C_2}.
\end{aligned}
$$

Apply $0.6$ V. The terminal capacitance is $2$ fF and the charge is $1.2$ fC. Inside, the drops are $0.2$ V and $0.4$ V. The second layer sees twice the field of the first. Replacing the pair by one uniform dielectric with the same terminal capacitance would erase that field contrast. It would still predict the right charging current: a linear ramp from zero to the applied voltage in $20$ ps requires $60$ µA in either case.

The single capacitor gives the correct charging current but cannot tell us which layer sees the larger field. Even knowing the fields would not by itself tell us which layer breaks down first: the two materials can have different breakdown strengths.

### What a compact model gives SPICE

A **compact model** describes a device at its terminals without solving the spatial problem anew every time SPICE revises a voltage guess. For a MOSFET the solver needs more than a single capacitance. A change at the drain may affect the gate current, and the channel can also carry current while every voltage is fixed.

Let $\mathbf V$ list all the terminal voltages and $\boldsymbol{\theta}$ collect parameters such as geometry and mobility. Count current positive into terminal $i$. At fixed temperature, the **quasi-static** approximation assigns each terminal the charge it would have if the voltages were held at their instantaneous values long enough to settle. Then

$$
I_i=I_{i,\rm cond}(\mathbf V;\boldsymbol{\theta})
+\frac{dQ_i(\mathbf V;\boldsymbol{\theta})}{dt}.
$$

The first term includes conduction such as channel current and any modeled leakage. The second describes how much charge has to enter or leave the terminal as the voltages change. It survives even for the perfectly insulated gate that defeated the DC table.

In one backward Euler step the second term contributes $(Q_i^{n+1}-Q_i^n)/h$. Changing trial voltage $V_j$ changes this current at a rate $(\partial Q_i/\partial V_j)/h$. This is the multi-terminal version of the capacitor conductance in the RC example. A discontinuity in the modeled charge would produce a current spike that grows as the time step shrinks.

When the channel charge cannot follow the bias fast enough, an instantaneous charge function loses information. A **non-quasi-static** model can introduce internal variables with their own dynamics.

<details markdown="1">
<summary>Can a moving drain draw gate current even with the gate voltage fixed?</summary>

Include just one gate-drain coupling capacitor $C_{gd}$, with gate-side charge $Q_g=C_{gd}(V_g-V_d)$. With $C_{gd}=1$ fF and a fixed gate voltage, a drain fall of $0.6$ V adds $0.6$ fC on the gate side. If this takes $20$ ps, the source holding the gate voltage fixed supplies an average of $30$ µA to this branch. No electron needed to traverse the oxide.

For a quasi-static multi-terminal charge function the chain rule gives

$$
\frac{dQ_i}{dt}=\sum_j
\frac{\partial Q_i}{\partial V_j}\frac{dV_j}{dt}.
$$

In the capacitor example the gate row has entries $+C_{gd}$ and $-C_{gd}$. Raising both voltages by the same amount leaves the charge unchanged. The drain row is the negative of the gate row, so the two charging currents sum to zero. These are two different checks: independence of the voltage reference and conservation of charge.

</details>

### How a FinFET model relates gate voltage to charge

In the FinFET cross section, the channel sits in a thin upright strip of semiconductor called a fin. The same gate electrode can cover both sidewalls and the top. **Common multi-gate** means those surfaces are under the same electrical control. The circuit still has only one gate terminal.

[Berkeley's BSIM-CMG](https://www.bsim.berkeley.edu/models/bsimcmg/) uses a surface-potential formulation. The **surface potential** is the electrostatic potential on the semiconductor side of the gate dielectric, measured against a reference. The applied gate voltage is not all dropped inside the semiconductor. How much falls across the dielectric depends on charge, which in turn depends on the potential in the semiconductor.

The model uses analytical descriptions of that electrostatics at the source and drain ends. A thin body can carry inversion charge well inside the semiconductor, not just at a single surface. The model accounts for this **volume inversion**. The resulting charge and transport descriptions must work across weak and strong inversion, not just at a single on-state bias.

In the section through the gate, the blue dot marks one place to read the surface potential $\psi_s$. The source and drain lie **out of the section**, along the fin. At the same terminal voltages a drift-diffusion calculation can solve for potential $\phi$ and carrier densities $n,p$ at many locations along and across it. BSIM-CMG instead relates the gate bias to the surface potentials near the two ends of the channel. The difference in inversion charge along the channel affects conduction; integrating and allocating that charge gives the terminal charging terms. Both descriptions can supply terminal currents and charges. Only the spatial calculation here supplies a map of the field inside the fin.

### Same conductance, different charging times

Imagine a channel of known length carrying a steady current, with the carriers drifting at nearly uniform speed throughout the channel. The charge that passes the drain in one transit time equals the mobile charge in the channel. So a current measurement could tell us that charge if we also knew the speed. Can two devices instead give the same current with different amounts of charge? To test the idea, set aside the fin geometry. Take a planar long-channel NMOS in strong inversion with constant mobility $\mu$, oxide capacitance per unit area $C_{\rm ox}$, width $W$ and length $L$. Set the source to ground and define the overdrive $U=V_{GS}-V_T>0$.

At very small $V_{DS}$ the inversion sheet charge has nearly uniform magnitude $C_{\rm ox}U$. The lateral field magnitude is approximately $V_{DS}/L$. Multiplying that field by mobility gives the drift speed. Multiplying the speed by the sheet charge and width gives current. Divide by the small drain voltage to get conductance. To get **charge** instead, multiply the sheet charge by channel area:

$$
\begin{aligned}
G_{\rm ch}=\left.\frac{\partial I_D}{\partial V_{DS}}\right|_{0}
&\approx \mu C_{\rm ox}\frac{W}{L}U=\beta U,\\
\lvert Q_{\rm ch}\rvert &\approx C_{\rm ox}WL\,U.
\end{aligned}
$$

Here $G_{\rm ch}$ measures how easily current flows at low drain bias. The second line counts mobile charge. Mobility sets the drift speed and appears only in the first line. Oxide capacitance sets how much charge can move and appears in both. These are charge-sheet estimates, not the BSIM-CMG equations.

Suppose $\beta=2$ mA/V² and $C_{\rm ox}WL=4$ fF. At $U=0.5$ V the channel has $1$ mS conductance and $2$ fC of mobile charge in magnitude. Start at the baseline in the experiment. Raise $C_{\rm ox}$ by $25\%$. Both curves for the modified device become steeper. Now lower mobility to $80\%$ of its original value, holding threshold fixed. The conductance curves coincide again because $1.25\times0.8=1$. The channel still holds $2.5$ fC. At fixed overdrive, changing mobility affects how fast carriers drift. It does not change the inversion charge in this model.

{% include dtco/experiment.html lab="09" %}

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

### Which part of the channel charge belongs to each terminal?

Return to the wire between the two inverters. At one end it connects to the input gates of the second stage. At the other it connects to the **drains** of the first. The current balance on this wire needs the charge change at those drains, not just the total charge change in each transistor.

Imagine two channel profiles with equal total charge, one concentrated near the source and the other near the drain. Splitting both equally would ignore where the charge sits. Let $q(x)$ be signed mobile charge **per unit length**, with $x=0$ at the source. A [Ward-Dutton partition](https://docenti.ing.unipi.it/~a008309/mat_stud/PSM/Archive/2020/Optional_Material/articles/Dutton_Ward_JSSC_1978_charge_oriented_cap_model.pdf) assigns complementary weights to the two ends:

$$
\begin{aligned}
Q_D&=\int_0^L \frac{x}{L}q(x)\,dx,\\
Q_S&=\int_0^L\left(1-\frac{x}{L}\right)q(x)\,dx.
\end{aligned}
$$

{% include dtco/diagram.html unit="09" panel="3" %}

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

### Which part of a SPICE file determines the device behavior?

If two simulations disagree, compare the files before adjusting the mobility. The equations, the values inserted into them and the circuit connections can all differ. In a simple SPICE netlist they often sit just a few lines apart.

The **model implementation** contains the equations. They may be built into a simulator or described in Verilog-A, a language for analog device behavior. The **model card** selects options and supplies parameter values. An **instance** connects one device to specific nodes and sets properties such as gate length and fin count.

For example, in the inverter netlist, a line beginning with `.model NM` chooses an NMOS model and sets parameters shared by devices that use it. The line beginning with `Mn out in 0 0 NM` describes one such device. Its drain connects to the output, its gate to the input, and its source and body to ground. Widening that instance changes one transistor. Editing the shared model may change many. A card alone cannot run without a compatible implementation.

<details markdown="1">
<summary>Inspect an actual public sample card</summary>

Open the [BSIM-MG 105 NMOS example shipped with ngspice 39.3](https://sources.debian.org/src/ngspice/39.3%2Bds-1/examples/adms/bsimcmg/modelcard.nmos/). Its header explicitly limits it to implementation testing. Read it in groups:

- HFIN and EOT describe fin height and equivalent oxide thickness. U0 and VSAT concern low-field mobility and saturation velocity.
- RDSW concerns series resistance. CGSO and CGDO concern overlap capacitance. Do not interpret each as a complete lumped element independent of dimensions and model options.
- RTH0 and CTH0 are present, but SHMOD is zero. A thermal parameter in a file does not mean self-heating is active.

For a running setup, check the implementation version, supported selectors and terminal order against the [ngspice OSDI examples](https://sourceforge.net/p/ngspice/ngspice/ci/master/tree/examples/osdi/bsimcmg/). The [intrinsic charge model](https://www.simetrix.co.uk/supplementary/Docs/BSIM-CMG/BSIM-CMG_111.0.0_Technical_Manual.pdf#page=43) and [fringe-capacitance options](https://www.simetrix.co.uk/supplementary/Docs/BSIM-CMG/BSIM-CMG_111.0.0_Technical_Manual.pdf#page=53) also matter when deciding which capacitances to add outside the device.

</details>

In the long-channel example, a gate-charge sweep can determine the oxide capacitance if geometry and threshold are known and the gate balances the change in mobile charge. Conductance would then determine mobility **if we could measure the channel alone**. But the probes sit outside the device. How much of the measured resistance belongs to the channel?

## Testing a fitted model on a different edge
{: #unit-10 }

At one gate voltage, very close to zero drain bias, the probes report $1.3$ kΩ. Suppose we want to predict what would happen if a process change lowered resistance on the way into and out of the channel. Consider two explanations of the same measurement.

| Model | Access | Channel | Total |
| --- | ---: | ---: | ---: |
| A | $0.3$ kΩ | $1.0$ kΩ | $1.3$ kΩ |
| B | $0.8$ kΩ | $0.5$ kΩ | $1.3$ kΩ |

In A the channel accounts for most of the resistance. In B the larger contribution is outside the channel. If a simulator accepts either description, how do we decide which prediction to use?

{% include dtco/diagram.html unit="10" %}

### Choose a measurement where the two explanations disagree

What does the meter actually measure? Hold the gate and body biases fixed and make a tiny change to the drain voltage. The incremental resistance is the limiting ratio $\Delta V_{DS}/\Delta I_D$ as the change tends to zero. Near zero drain bias a $1.3$ mV change that produces $1$ µA corresponds to $1.3$ kΩ if this interval is linear. The meter sees all the voltage drops **between its probes**. It has no probe at the internal boundary where the channel begins.

That distinction matters even before we fit a parameter. Imagine reducing the access resistance by $20\%$ without changing the channel. The first estimate promises a saving of $0.06$ kΩ, the second $0.16$ kΩ. These are different predictions about a change to the process, even though both describe today's device perfectly at the measured point.

The **access resistance** includes the paths from both external terminals to the intrinsic channel. Assume their sum $R_{\rm ext}$ and the channel mobility stay constant as we vary the gate voltage. At zero drain bias there is no DC channel current to produce an access voltage drop. A tiny change in drain bias produces the same current through the access regions and the channel. Their small voltage drops add, so their incremental resistances add.

Use the strong-inversion estimate $G_{\rm ch}=\beta U$ with overdrive $U=V_{GS}-V_T>0$ and a known threshold. Take the reciprocal to get the channel resistance:

$$
R(U)=R_{\rm ext}+\frac{a}{U},
\qquad a=\frac{1}{\beta}.
$$

Use kΩ for resistance and volts for overdrive. At $U=0.5$ V, the proposed values of $a$ are $0.50$ and $0.25$ kΩ·V. Turn the gate down to $U=0.25$ V, still in the assumed strong-inversion range. The first model predicts $2.3$ kΩ, the second $1.8$ kΩ.

In this model, halving the overdrive doubles the channel resistance but leaves the access resistance unchanged. That is why the second bias tells us something a more precise repeat at the original bias cannot.

### What a perfect fit leaves undetermined

The table showed two possible models. How many more are there? Pick any positive access resistance $r$ below the measured total. Setting $a=(1.3-r)\times0.5$ reproduces the first observation. The access slider does just this: it adjusts the channel coefficient as you move the slider.

{% include dtco/diagram.html unit="10" panel="2" %}

The axes of this drawing are parameters, not bias and current. Each point stands for one possible device model. At the first bias, raising $r$ by $0.1$ kΩ and lowering $a$ by $0.05$ kΩ·V leaves the sum unchanged. At the second bias the same trade changes the resistance by $0.1-0.05/0.25=-0.1$ kΩ. The two ways of changing resistance no longer compensate.

Select the $0.50$ V preset. The second measurement simply repeats the first one. Move the access slider. The experiment adjusts the channel term to keep the first resistance fixed. As the candidate curve pivots, the difference at the measurement point stays zero. Select the $0.48$ V and then the $0.25$ V preset. Both presets compare model B with A. Moving the vertical line changes where we measure the gap between the same two curves. The larger separation is a reason to choose the lower overdrive, as long as both devices remain in the regime assumed by the model.

{% include dtco/experiment.html lab="10" %}

Suppose the result at the lower of those two overdrives is $2.3$ kΩ. Plotting $R$ against $1/U$ gives a line whose slope is $a$ and whose intercept is $R_{\rm ext}$. Subtract the two equations to get $a=(2.3-1.3)/(4-2)=0.5$ kΩ·V. Substitution gives $R_{\rm ext}=0.3$ kΩ. Reserve a third point at $U=0.4$ V for a test: the prediction is $1.55$ kΩ.

Fitting the parameters of a chosen model to observations is **parameter extraction**. Whether the observations distinguish different parameter combinations is a separate question, called **identifiability**. We used two readings to make a prediction. We still need an independent measurement to test it. Even an exact match would not prove that only one physical mechanism can explain the data.

With a known threshold and constant mobility, we can separate the access resistance from the channel resistance. But the channel coefficient is inversely proportional to the product of mobility and oxide capacitance. No number of additional gate biases in this model separates **those** two quantities. That is where the independent charge measurement comes in.

With constant mobility the channel term falls toward zero as overdrive increases. That is why we assigned the entire intercept to the access regions. If the third measurement also lands on our line, does it confirm that interpretation or only the shape of the line? Consider a device whose mobility falls with overdrive as $\mu(U)=\mu_0/(1+\theta U)$. With $\mu_0$ as the reference mobility, use the corresponding coefficient $a$. The channel resistance alone is now

$$
R_{\rm ch}(U)=\frac{a(1+\theta U)}{U}=\frac{a}{U}+a\theta.
$$

With $a=0.5$ kΩ·V and $\theta=0.6$ V⁻¹, the channel contributes a constant $0.3$ kΩ. Zero access resistance would give all three values. Even a denser gate sweep on the same device cannot separate the two contributions to the intercept. Comparing devices of different lengths can help.

### Two distinct measurements can still be too similar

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

### What if the threshold is also unknown?

Our straight line used $1/U$, not the reciprocal of gate voltage. It assumed that someone had already supplied $V_T$. Suppose the same two observations were actually taken at gate-to-source voltages of $0.80$ and $0.55$ V. With $V_T=0.30$ V, we recover the overdrives used above. What if we choose $V_T=0.35$ V instead?

<details markdown="1">
<summary>Fit both observations again and predict a third</summary>

The overdrives become $0.45$ and $0.20$ V. Assume the same low-field model still applies at both. The new slope is $1/(1/0.20-1/0.45)=0.36$ kΩ·V and the intercept is $1.3-0.36/0.45=0.50$ kΩ. Both original observations still fit exactly.

At $V_{GS}=0.70$ V the new model predicts $0.50+0.36/0.35\approx1.529$ kΩ rather than $1.55$ kΩ. The difference is about $21$ Ω. An independent measurement with uncertainty comparable to that difference might not settle the question. A wider sweep can help, but pushing toward threshold also risks leaving the region where the assumed current law works.

</details>

There are two separate decisions here. Which parameters can we reasonably treat as known? And over which bias interval do we trust the equations? Changing either answer changes the experiment we need.

For the mobility example there is a way to change the experiment without going closer to threshold. Double the channel length at fixed width. Suppose mobility, threshold, overdrive and the access geometry stay the same. The channel coefficient $a$ doubles; the access resistance does not. At $U=0.5$ V, model A now gives $0.3+2\times1.0=2.3$ kΩ. A model with zero access resistance and the same original curve due entirely to mobility degradation gives $2\times1.3=2.6$ kΩ. Two explanations indistinguishable at **every gate bias** on the first device now differ by $0.3$ kΩ.

### What changes when the data come from TCAD?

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

### The two simulations that agreed at 18.4 ps

Return to the inverter with a $20$ ps limit on each edge. Take a symmetric Level 1 inverter as the reference. At the same voltages a higher NMOS current can empty the load faster. A larger capacitor has the opposite effect. If these errors cancel on the falling edge, what should we check next?

Use a separate external capacitor to stand in for a load error. Raise the NMOS current parameter KP by $25\%$ with the PMOS unchanged. Then try increasing the capacitor by $25\%$ instead. Finally try both changes together. This is a controlled change to a circuit and its model, not a prediction that a particular fabrication process will change these two quantities together.

{% include dtco/diagram.html unit="10" panel="3" %}

The reference falling delay is $18.3958$ ps. With both changes it is $18.3929$ ps. Both round to the number we started with. On the rising edge the PMOS must charge the larger load without a corresponding increase in drive. The delay grows from $18.3958$ to $21.6371$ ps. The reference passes both limits. The modified circuit misses the rising-edge limit by about $1.64$ ps.

Why is the cancellation not exact? During a finite input ramp both transistors can conduct. Scaling the NMOS current parameter and the capacitor by the same factor does not scale the opposing PMOS current. The ratio of **net** current to capacitance can still change.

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

**Design review.** You can make one more measurement before accepting a model fitted to the falling delay. You can repeat that falling edge, measure the rising edge at the same load, or halve the simulation time step. Which choice tests the suspected cancellation? Would the answer change if the predicted delay still moved by several picoseconds every time the step changed?

<details markdown="1">
<summary>Which uncertainty limits the decision?</summary>

With numerically stable delays, measure the rise. It uses the unchanged PMOS to probe the larger capacitance. Repeating the fall may reduce measurement noise but does not remove the cancellation. Reducing the time step tests the numerical solution, not the device parameters. If the delay still moves by several picoseconds, resolve that first: the numerical uncertainty may exceed the margin we are trying to judge.

A rising-edge mismatch does not uniquely identify an erroneous capacitor. A weaker PMOS could also slow the rise. An independent charge measurement and a PMOS current sweep help distinguish them.

</details>

**A different prediction.** Four lengths are available. You fit every other gate-voltage point on all four lengths and verify the remaining points. Can you claim accurate length scaling for a fifth device?

<details markdown="1">
<summary>Hold out the variable the model needs to predict</summary>

You have tested bias interpolation at known lengths. Reserve an entire length before fitting to test geometry scaling, and distinguish interpolation from extrapolation. Check both inverter edges over a range of input slopes and loads against an independent target. If the target itself is TCAD, agreement establishes fidelity to that simulation, not necessarily to silicon.

</details>

A usable model card therefore needs a version, a record of which contacts and parasitics it already includes, and a range of biases, geometries and temperatures over which it was checked. A **corner** is a selected combination of process assumptions, supply voltage and temperature. A few such combinations do not tell us how likely any one of them is. Estimating probabilities by repeated random simulations would require additional data on variation and correlation.

### Can one current measurement select a BSIM-CMG card?

Take three cards that differ only in the NMOS gate work function, `PHIG`. Changing the gate material can shift the gate voltage needed to draw a given current. Here the work function is a **fitting parameter**. Fixing every other parameter makes the test deliberately easier than extracting a full card from TCAD.

Use a separate $0.7$ V test at $25$ °C. Each transistor has three fins and $L=21$ nm. On a single NMOS hold the drain at $0.7$ V, ground the source and body, and sweep the gate. Pick the card with the smallest current error at **gate voltage $0.35$ V only**. The target is a fourth simulation with a value of `PHIG` outside the candidate list. Which measurements can still prove the choice inadequate?

Reserve the current at $0.70$ V and the gate charge increment for a swing from 0 to the supply. One attocoulomb (aC) is $10^{-18}$ C. Also test both output delays of a separate inverter with $20$ ps ramps and a $5$ fF external load. Set tolerances of $1$ µA, $0.5$ aC and $0.25$ ps per edge for these four errors.

| PHIG (eV) | 0.35 V (µA) | 0.70 V (µA) | ΔQ (aC) | Fall (ps) | Rise (ps) |
|:--|--:|--:|--:|--:|--:|
| 4.372 | 5.997 | 106.180 | 76.74 | 23.281 | 26.975 |
| 4.392 | 3.777 | 99.882 | 74.58 | 24.662 | 26.973 |
| 4.412 | 2.216 | 93.456 | 72.49 | 26.217 | 26.970 |
| Target | 3.503 | 98.926 | 74.26 | 24.884 | 26.973 |

The $4.392$ eV card wins on the first current alone. The held-out errors are about $0.956$ µA, $0.318$ aC, $0.221$ ps and less than $0.001$ ps. It passes this test. Tighten the falling-delay tolerance to $0.20$ ps and it fails despite remaining the best current fit. The target uses the same equations, so this checks parameter recovery on a coarse grid, not agreement with silicon.

<details markdown="1">
<summary>Build the model and adapt the public card</summary>

Use the [BSIM-CMG 111.2.1 Verilog-A directory](https://github.com/dwarning/VA-Models/tree/11f5d3aec8e518b438de7276fbc7e24f712c95ad/code/bsimcmg/vacode) including its local headers. In a fresh working copy of that directory put the [ASAP7 TT parameter file](https://raw.githubusercontent.com/The-OpenROAD-Project/asap7_pdk_r1p7/58d72c9d291e186a77468586ab0c43d8a21eda6a/models/hspice/7nm_TT_160803.pm). The original HSPICE file selects version 107. For this exercise we import its coefficients into 111.2.1, **not** an equivalent implementation of the original deck. The command changes the model type, sets polarity explicitly and drops the old version selector and four names this implementation does not accept: `coremod`, `capmod`, `nseg` and `etaqm`.

```sh
openvaf-r bsimcmg.va
sed -E '
  s/ nmos level = 72/ bsimcmg_va type=1/
  s/ pmos level = 72/ bsimcmg_va type=-1/
  s/(version|coremod|capmod|nseg|etaqm) *= *[0-9.]+//g
' 7nm_TT_160803.pm > rvt.lib
```

The runs used [OpenVAF Reloaded v24.0.3mob](https://github.com/OpenVAF/OpenVAF-Reloaded/releases/tag/v24.0.3mob) and ngspice 47 with [OSDI](https://ngspice.sourceforge.io/osdi.html), the interface that loads the compiled device. Check that `bsimcmg.osdi` loads without unknown model or parameter warnings. In the regular-threshold pair (`rvt`), `type=1` selects NMOS and `type=-1` PMOS. The four electrical nodes are drain, gate, source and body. Self-heating and non-quasi-static operation are off (`shmod=0`, `nqsmod=0`). No thermal terminal is wired. The series-resistance model stays in the card; there is no extra contact resistor.

Save the following as `cmg.cir` beside the compiled model. Run `ngspice -b cmg.cir` in that directory. In `rvt.lib`, find `.model nmos_rvt`. Change only `phig` from $4.372$ to each candidate and finally to $4.395$ eV for the target. Restart the simulator for each value.

```spice
DTCO: one NMOS probe and an independent inverter
.temp 25
.include rvt.lib
Vdd vdd 0 0.7
Vin in 0 pulse(0 0.7 50p 20p 20p 250p 600p)
Nn out in 0 0 nmos_rvt L=21n NFIN=3
Np out in vdd vdd pmos_rvt L=21n NFIN=3
Cload out 0 5f
Vd d 0 0.7
Vg g 0 pulse(0 0.7 50p 20p 20p 250p 600p)
Nx d g 0 0 nmos_rvt L=21n NFIN=3
.control
pre_osdi ./bsimcmg.osdi
dc Vg 0 0.7 0.01
meas dc i1 find i(Vd) at=0.35
meas dc i2 find i(Vd) at=0.70
tran 0.05p 550p 0 0.05p
meas tran qu integ i(Vg) from=40p to=80p
meas tran qd integ i(Vg) from=310p to=350p
meas tran tphl trig v(in) val=0.35 rise=1 targ v(out) val=0.35 fall=1
meas tran tplh trig v(in) val=0.35 fall=1 targ v(out) val=0.35 rise=1
quit
.endc
.end
```

</details>

<details markdown="1">
<summary>Recover charge from two ramps and check the raw readings</summary>

The drain supply reports current into its positive terminal. Negate that reading to get the current entering the NMOS. The gate supply has the same sign convention. Since gate tunneling is enabled (`igcmod=1`), integrating its current in one direction alone also counts leakage.

The two $40$ ps windows cover reversed gate trajectories with the same dwell times and fixed drain voltage. In the quasi-static model the leakage integral is the same, while the charging term changes sign. Thus $\Delta Q_g=(q_d-q_u)/2$ for the signed source integrals `qd` and `qu`. At $4.392$ eV, halving both `0.05p` entries changed this estimate by less than $0.01$ aC and each delay by less than $0.001$ ps.

```python
# ngspice: PHIG in eV, Vd currents in A, Vg integrals in C, delays in s
def readings(i1, i2, qu, qd, fall, rise):
    return -i1*1e6, -i2*1e6, (qd-qu)*0.5e18, fall*1e12, rise*1e12

cards = {
    4.372: readings(-5.99674e-6, -1.06180e-4, -7.67466e-17, 7.67304e-17, 2.32813e-11, 2.69753e-11),
    4.392: readings(-3.77733e-6, -9.98824e-5, -7.45905e-17, 7.45744e-17, 2.46624e-11, 2.69729e-11),
    4.412: readings(-2.21646e-6, -9.34564e-5, -7.24949e-17, 7.24792e-17, 2.62171e-11, 2.69704e-11),
}
target = readings(-3.50300e-6, -9.89260e-5, -7.42722e-17, 7.42562e-17, 2.48837e-11, 2.69725e-11)
best = min(cards, key=lambda p: abs(cards[p][0] - target[0]))
errors = [abs(a-b) for a, b in zip(cards[best][1:], target[1:])]
print("PHIG (eV):", best, "errors (uA, aC, ps, ps):", errors)
assert best == 4.392
assert all(e <= limit for e, limit in zip(errors, (1, 0.5, 0.25, 0.25)))
```

</details>

With TCAD data, keep the same terminal boundaries when replacing the target row. If the input is $C_{gg}$, integrate it over gate voltage at the **same fixed drain, source and body voltages** to obtain the quasi-static gate-charge increment. A DC sweep alone cannot supply the inverter targets. Reserve independent transient results and other geometries before adjusting additional parameters.

### Did the small row buffer really miss the deadline?

The $20$ ps limit applied to one Level 1 inverter. The row has **two** stages and a $120$ ps limit from enable to row on each edge. The $s=4$ estimate was $122$ ps on and $98$ ps off. Neither single-inverter experiment settles that $2$ ps miss.

Keep the unit driver, the $64C_0$ row load, both wires, the supply and the temperature fixed. Drive each candidate with the same measured enable pulse. Let the first stage generate the second stage's input. Time both directions from enable to row, check step convergence to well below $2$ ps, and compare energy per pulse only among designs that meet both limits. Without those waveforms and calibrated loads, the smallest buffer remains undecided.

If the process team changes a contact, first locate it. If the card already includes the contact, update the card; if it belongs to the cell wiring, update that resistance instead. Recompute the affected transitions once with the new model. A change confined to the wire **between** cells can leave the cell data valid while changing the input waveform at the next gate.

Even a well-tested card cannot say how much layout area a circuit will occupy. Consider replacing the first inverter of the enable buffer with a two-input NAND, as we did to add reset. The gate now needs twice as many transistors and one more input wire. Does it need twice the space?

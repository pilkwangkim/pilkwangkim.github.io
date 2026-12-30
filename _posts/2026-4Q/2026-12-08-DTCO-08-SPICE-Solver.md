---
title: "DTCO 08 · How SPICE finds a voltage it does not know yet"
description: "A resistor, a capacitor and a nonlinear load reveal three different jobs in a transient simulation: balance the currents, advance time and correct a guess."
date: 2026-12-08 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, circuit-simulation, spice]
topic: dtco
math: true
lang: en
translation_key: dtco-08
series: dtco-from-scratch
series_order: 8
dtco_id: "08"
dtco_part: III
image:
  path: /assets/img/posts/dtco/08-cover.png
  alt: "Source, resistor and capacitor with branch currents. Below, the capacitor becomes a step-dependent conductance and a current source."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/08-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1120
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

The output voltage of an inverter sets the drain currents, which in turn change the output voltage. SPICE can solve for both together. At each new time it tries a set of voltages, checks the current imbalance at each node and corrects the voltages until those imbalances are small.

How do we know the result is accurate? Replace the conducting transistor with a resistor. Leave the output capacitor in place and charge it from a constant supply. We already know the exact voltage at every instant for this RC circuit, so we can check the computed waveform point by point.

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## Put a current balance at every node

The lines connecting terminals with an ideal conductor form one **node**. Choose ground as the zero of voltage. Let $u$ be the voltage at the positive terminal of an ideal source and $v$ the voltage at the capacitor. Count currents leaving each node as positive. A resistor of conductance $G=1/R$ contributes $G(u-v)$ at one end and $G(v-u)$ at the other.

Kirchhoff's current law says that the signed currents at each node sum to zero. How can that be true when charge is accumulating? In this circuit all storage at the output is assigned to the capacitor. Charge arriving on its upper plate is already counted as a current **into that branch**. The ideal junction joining the resistor and capacitor stores nothing in addition. Counting charge accumulation again at the junction would count the plate twice.

At the source we know the voltage but not the current. Give that branch its own unknown $j$, measured into the positive terminal. With a supply $V_s$, Kirchhoff's current law and the source constraint give

$$
\begin{aligned}
G(u-v)+j&=0,\\
G(v-u)+C\,dv/dt&=0,\\
u&=V_s.
\end{aligned}
$$

Initially $v=0$ and $u=0.8$ V. For $R=2$ kΩ, the resistor carries $400$ µA to the capacitor, so $j=-400$ µA. That minus sign is why the energy measurement in the previous experiment negated the source current.

Using node voltages together with selected extra unknowns like $j$ is [modified nodal analysis](https://faculty.sist.shanghaitech.edu.cn/faculty/zhoupq/Teaching/Fall16/Assignments/Ref2-MNA.pdf), or **MNA**. A circuit description becomes a system of equations by adding the contribution of each element at its terminals. A device need not know what is connected to its far side.

## Why the previous voltage matters

A DC operating point sets derivatives to zero. Our capacitor then carries no current, $v=u$, and the source delivers nothing. Starting a simulation in that state with a constant supply would produce a perfectly flat line.

Instead start the capacitor at zero. At time $t_n$ its voltage $v_n$ is known. Approximate the current at $t_{n+1}=t_n+h$ by

$$
i_C^{n+1}\approx \frac{C}{h}(v_{n+1}-v_n).
$$

This is **backward Euler**. In the equation for the new voltage, the first term acts like a conductance $C/h$ to ground. The second acts like a known current injected into the node. The circuit in the lower half of the opening diagram is equivalent to the capacitor for this step only. If the voltage stays unchanged, the two currents cancel, just as they should for a capacitor at DC.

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

Take one enormous step of $10$ ps. The result is exactly $0.4$ V. But the exact solution $V_s(1-e^{-t/RC})$ has already reached $0.506$ V. Satisfying the matrix equations perfectly did not give an accurate waveform.

At the end of that step the computed voltage has only just reached half the supply. The predicted delay is therefore too long. Reduce the step until the half-supply time is within $0.5$ ps of the exact result. The plotted segments join successive numerical samples. The reported crossing is interpolated between them. The second plot shows how late that estimate is at each step size. Its bends occur when a different pair of samples begins to bracket the crossing.

{% include dtco/experiment.html %}

Try $h=5$ ps. At $5$ ps the voltage is $0.2667$ V; at $10$ ps it is $0.4444$ V. The target lies about three quarters of the way up this segment, so the crossing estimate is $5+0.75\times5=8.75$ ps. That is better than a single giant step, but it still misses the exact time by more than $1$ ps. Interpolation helps locate a point on a segment; it cannot put the endpoints in the right place.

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

## What if the load current is nonlinear?

The RC circuit needed just one linear solve per step. What happens when doubling the voltage more than doubles the current? Add a device from the output to ground that draws $kv^2$ for positive voltage. Use $k=1.25$ mA/V² as an illustrative nonlinear load. Ask for the **DC** solution first, with $v$ entered in volts and currents in mA:

$$
F(v)=0.5(v-0.8)+1.25v^2=0.
$$

$F$ is the **residual**: the current left over after attempting to balance the node. At $v=0.8$ V the resistor supplies nothing and the load draws $0.8$ mA. The guess is too high.

{% include dtco/diagram.html panel="2" %}

Approximate the curve by its tangent at the guess. Find where that line reaches zero, then draw a new tangent there. This is **Newton's method**:

$$
v^{(r+1)}=v^{(r)}-\frac{F(v^{(r)})}{F'(v^{(r)})}.
$$

At $0.8$ V the slope is $2.5$ mA/V, so the next guess is $0.48$ V. Another correction gives about $0.405$ V. At $0.4$ V the resistor and the load each carry $0.2$ mA. The iteration index $r$ counts guesses at a single operating point, not elapsed time.

A transistor model can help the solver without knowing the answer. At trial voltage $v_\star$ it supplies a current and a slope. The load approximation is then

$$
kv^2\approx (2kv_\star)v-kv_\star^2.
$$

The first term acts like a conductance and the second like a current source. At the trial voltage the pair gives exactly the device current and exactly the slope. The remaining network can be solved with the same linear algebra as the resistor circuit. Then the model is evaluated again at the corrected voltage.

## One time step, several voltage guesses

For a transient solve, keep the nonlinear load and include the capacitor current in the balance. Start at zero, use the original supply, and request a first step of $10$ ps. Now $C/h=0.5$ mS. Calling the unknown new voltage $v$, the transient equation is

$$
F_h(v)=F(v)+0.5(v-0)=0.
$$

{% include dtco/diagram.html panel="3" %}

The DC solution of $0.4$ V cannot be right at the end of this step. At that voltage the resistor supplies exactly what the nonlinear branch draws, leaving nothing for charging. The discrete equation would still require $0.2$ mA for the capacitor. The new root must be lower.

Start Newton at zero. The residual is $-0.4$ mA and the slope is $1$ mS, giving a first guess of $0.4$ V. The next two corrections give $0.3$ V and about $0.29286$ V. All these guesses refer to **the same instant**. Through every correction the old capacitor voltage stays at zero.

Convergence of these guesses tells us that we solved the discrete equation. Whether the step was short enough to track the waveform is a separate question. Only after accepting the step do we update the stored voltage. If we try again with a shorter step, we must start from the last accepted history, not from a discarded answer.

With several nodes, nudging one voltage can alter several current balances. Put the change of residual $F_i$ per small change in voltage $v_j$ in row $i$, column $j$ of a matrix. This matrix of partial derivatives, the **Jacobian**, plays the role of the single slope in Newton's method. The resistor stamp above is already an example: raising one terminal voltage increases the current leaving that terminal and decreases the current leaving the other.

**Debugging problem.** A run reaches a very small current residual at each step. Halving the maximum step still changes the measured delay by $8\%$. Would more Newton iterations necessarily help?

<details markdown="1">
<summary>Separate three possible errors</summary>

No. Check the time resolution of the input, integration and crossing measurement first. Repeat with smaller steps until the quantity of interest stabilizes. A large residual would instead suggest a problem solving the equations at one time. Even if both checks pass, the current and charge equations might be wrong for the device. Numerical convergence cannot certify a transistor model.

</details>

In the circuit above, the nonlinear load supplied a current and a slope, while the capacitor accounted for stored charge. A transistor does both jobs, and a change at its drain can draw current at its gate. How should a transistor model describe that coupling to SPICE?

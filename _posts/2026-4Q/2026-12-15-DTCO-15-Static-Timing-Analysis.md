---
title: "DTCO 15 · How late is too late, and how early is too early?"
description: "Setup protects the new result at the next clock edge. Hold protects the old one at the current edge, even when the clock runs slowly."
date: 2026-12-15 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, static-timing-analysis]
topic: dtco
math: true
lang: en
translation_key: dtco-15
series: dtco-from-scratch
series_order: 15
dtco_id: "15"
dtco_part: V
image:
  path: /assets/img/posts/dtco/15-cover.png
  alt: "Two registers share a clock source but have different arrival times"
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/15-mobile-cover.png
  mobile_width: 1280
  mobile_height: 894
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

Imagine a pipeline processing a new word of data every 300 ps. One stage works on the current word while the next works on the previous one. If a result gets there late, the next stage misses it. What could go wrong if a result gets there almost immediately?

The stages take their cue from a **clock**, a voltage that alternates between low and high. Each low-to-high transition is a rising edge. The time from one rising edge to the next is the period. We need a circuit at each stage boundary that remembers one result until it is time to accept another.

A **flip-flop** stores one bit. Our rising-edge D flip-flop, or **DFF**, samples its input D on the rising edge and presents the stored value at Q after a short **clock-to-Q delay**. One DFF makes a one-bit register. A row of DFFs sharing a clock can store a whole word.

Put some logic between the Q of the sending register (Launch) and the D of the receiving one (Capture). This logic has no memory: a change at Q can propagate all the way to D without waiting for another clock edge. Both registers use the same clock source, but the edges reach them through different wires.

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## The two edges have different jobs

Set time zero at the launch edge. Suppose the corresponding clock edge reaches the capturing register 20 ps later. That difference, capture time minus launch time, is the **clock skew** $s$. The capturing register sees one edge at 20 ps and the next at 320 ps.

{% include dtco/diagram.html panel="2" %}

Start with the receiving register storing a low bit. Its input is still low when its clock rises at 20 ps. Suppose D goes high at 140 ps and stays there. Nothing happens to the stored output at 140 ps. The circuit samples high at 320 ps and Q rises after the register's own clock-to-Q delay, here 40 ps. If Q simply followed every change at D, the stage boundary would do nothing to separate successive words.

This picture assumes that the register has a clear choice of which value to store. In a physical register, internal voltages need time to establish that choice. A transition at D too close to sampling can leave the circuit temporarily balanced between logic levels, a condition called **metastability**. It can also lead to the wrong bit being sampled. A timing violation means the specified behavior is no longer guaranteed, not that every such event produces an error.

The edge at 20 ps must still see the old value. Suppose D must remain stable for 20 ps after that edge, the **hold time**. The new value cannot be allowed to disturb D before 40 ps. Add a 5 ps allowance for timing uncertainty: the earliest acceptable change is now 45 ps.

The edge at 320 ps must see the new result. Suppose the register needs D stable for 35 ps before that edge, the **setup time**. Reserve another 10 ps for setup uncertainty. The new result must settle by 275 ps. These are requirements at D, not extra delays to append to the logic. [The sampling behavior of sequential logic](https://computationstructures.org/notes/sequential_logic/notes.html) explains why an input changing too close to the edge is dangerous.

The extra margins cover uncertainty in our assumed relative timing. For example, a slightly earlier next capture edge leaves less time for the new result, while a slightly later current edge endangers the old one.

## Follow the fastest disturbance and the slowest result

Suppose there are two possible routes through the logic to D. A route is **sensitizable** if some choice of the other signals lets a transition propagate along it. For example, a rising input of a NAND gate can cause its output to fall when the other input stays high. If that input is tied low, the transition stops there.

One route can take 60 ps from clock to Q, 220 ps through cells and 15 ps through wires. Its latest arrival at D is 295 ps. On the faster route, the corresponding early delays add up to $20+15+5=40$ ps. These extreme cases need not occur on the same transition. The early check cares about the first possible disturbance, even if it is a brief pulse. The late check needs the final correct value to have settled.

{% include dtco/diagram.html panel="3" %}

Call the latest arrival at D $A_{\rm late}$ and the earliest $A_{\rm early}$, both measured from the launch clock edge. For setup the late arrival must be **no later than** the deadline. For hold the early arrival must be **no earlier than** the end of the protected interval. The margin in each check is its **slack**. For this one-cycle transfer, let $T$ denote the period and $U_s,U_h$ the two positive uncertainty allowances. With fixed skew, the margins are

$$
\begin{aligned}
S_{\rm setup}&=T+s-t_{\rm setup}-U_s-A_{\rm late},\\
S_{\rm hold}&=A_{\rm early}-(s+t_{\rm hold}+U_h).
\end{aligned}
$$

Both expressions are positive when there is room to spare. Here the setup slack is $275-295=-20$ ps. Hold slack is $40-45=-5$ ps. [The setup and hold report conventions](https://docs.amd.com/r/2024.2-English/ug906-vivado-design-analysis/Timing-Path-Summary-Header-Information) use opposite subtraction orders for this reason.

Increase the period to 320 ps. Setup just passes. Hold still fails. Moving the next capture edge did nothing to protect the old value at the **current** edge.

{% include dtco/experiment.html %}

Try changing only the skew from 20 ps to 10 ps at the original period. The receiving register takes its current sample earlier, so we no longer have a hold violation. But its next sample is earlier too. Setup slack has gone from −20 ps to −30 ps. Watch the two ends of the permissible interval: **changing skew translates the window, changing period stretches it from one end**.

## How can a tool find these paths without trying every input?

In **static timing analysis** (STA), pins are nodes in a graph. Cell timing arcs and net connections carry transitions between nodes. Start with launch times. For a late check, add each incoming arc's delay to its source arrival and keep the latest applicable candidate. For an early check, keep the earliest. Rise and fall are tracked separately. The output slew from one lookup affects the next lookup.

For a small example, let two signals reach the inputs of a gate at 90 ps and 110 ps in a late analysis. Their respective arcs to the same output edge take 45 ps and 15 ps. The candidate arrivals at the output are 135 ps and 125 ps. Keeping only the later **input** would throw away the later **output**. STA compares the sums. This comparison assumes the arcs are applicable; the two candidate transitions need not occur together.

A tool can also propagate deadlines backward. If the last arc takes 15 ps and its receiver must settle by 275 ps, the driver must deliver by 260 ps. Where paths branch, the tightest applicable upper deadline wins. This reveals where an edit might help several endpoints at once.

The worst setup path is **critical** in that analysis. If three endpoint setup slacks are −20, −7 and +40 ps, the worst negative slack (WNS) is −20 ps and the total negative slack (TNS) is −27 ps. Count each endpoint's worst violation for this summary, not every path reaching it. A faster ring oscillator helps little if the limiting endpoint still waits for a long interconnect, or if a different path becomes critical.

<details markdown="1">
<summary>Which assumptions belong in the constraints? Which belong in the library?</summary>

**SDC** is a command format for constraints. For example, if the time unit is ns and the top-level port is `clk`, `create_clock -period 0.300 [get_ports clk]` declares a 300 ps period. Clock uncertainty, external input and output timing, generated clocks and timing exceptions need their own definitions. A **false path** excludes a path from specified checks; it needs a functional reason such as mutually exclusive modes, not a negative slack. [OpenSTA's examples](https://github.com/The-OpenROAD-Project/OpenSTA/blob/master/doc/Examples.md) show how the constraints, library and interconnect files meet.

The flip-flop library supplies setup and hold constraints, often indexed by data and clock slew. For asynchronous controls such as reset release, **recovery** and **removal** check stability relative to a clock edge. Other clock relationships can require different edge pairs; the same-edge hold shortcut above is specific to this example. See [AMD's hold and removal examples](https://docs.amd.com/r/2024.1-English/ug906-vivado-design-analysis/Hold/Removal-Relationship).

A PVT corner sets the background operating condition. **On-chip variation** (OCV) also lets paths differ within a chip. A simple approach scales early and late delays separately. Advanced OCV can vary the factors with path depth or distance. Parametric OCV uses statistical variation information; [Liberty Variation Format](https://news.synopsys.com/2014-09-30-Synopsys-Announces-New-Additions-to-Liberty-to-Significantly-Speed-up-Timing-Closure) can convey such data. One fixed skew and two allowances cannot reproduce a full variation-aware clock analysis.

</details>

## How fast can this circuit run?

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

We chose the wire delays and the skew in this example. In a real design both depend on where the registers and gates sit, how the data wires reach them and how the clock branches. None of that is specified by the logic function.

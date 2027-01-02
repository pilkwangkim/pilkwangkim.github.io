---
title: "ISPD 2027: Signal Timing Optimization in Chip Design"
description: "A signal can arrive too early. The public ISPD 2027 AES example goes from 195 hold violations to seven, yet pays no hold penalty at the fast corner. Try the circuit edits and work out why."
date: 2026-12-12 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, ispd-2027, buffering, eda, gate-sizing, openroad, optimization, static-timing-analysis]
math: true
interactive_labs: [ispd, ispdcell, ispdcost]
image:
  path: /assets/img/posts/ispd-2027/cover.webp
  alt: "A clock tree in amber feeds three registers. The teal data net has a buffer on only one branch."
  width: 2160
  height: 1215
  fit: contain
  hide_caption: true
pin: false
published: true
topic: dtco
lang: en
translation_key: ispd-2027-post-cts-buffering-and-sizing
---

<style>
article .content :is(h2,h3)[id]{scroll-margin-top:4.5rem}
article .content :is(#two-bits,#contest-task,#hold-limits,#design-costs,#vt-step,#rank-edits,#compare-methods){scroll-margin-top:9rem}
.ispd-plot{max-width:576px;margin:1.8rem auto 2rem;scroll-margin-top:4.5rem}
@media(min-width:769px){
.gslide-image img[src*="/assets/img/posts/ispd-2027/"][src$=".svg"]{width:min(88vw,900px);height:auto;max-height:94vh;object-fit:contain}
}
article .content .ispd-plot .img-link{display:block;width:100%;margin:0}
.ispd-plot img{display:block;width:100%;height:auto;border-radius:10px}
.ispd-plot figcaption{font-size:.94rem;line-height:1.65;margin:.75rem .25rem 0}
article .content details.ispd-proof{margin:1.2rem 0 1.65rem;padding:.75rem 1rem;border-left:3px solid #268c88;background:rgba(69,132,148,.055);border-radius:0 .45rem .45rem 0}
article .content .ispd-proof summary{cursor:pointer;font-weight:600;line-height:1.55}
article .content .ispd-proof[open] summary{margin-bottom:1rem}
article .content .ispd-proof>:last-child{margin-bottom:.3rem}
article .content .ispd-proof summary,article .content .ispd-plot figcaption{word-break:keep-all;overflow-wrap:anywhere}
article .content table.ispd-slacks:not(.rouge-table) :is(th,td):first-child{white-space:nowrap;width:4.75rem}
@media(max-width:520px){
article .content details.ispd-proof{padding:.6rem .7rem}
article .content mjx-container[display="true"]{font-size:min(104%,4.6vw)!important}
}
@media(max-width:575.98px){
article.technical-article .content .table-wrapper table:is(.ispd-samples,.ispd-hold,.ispd-contributions){width:100%;min-width:0;font-size:.84rem;font-variant-numeric:tabular-nums}
article.technical-article .content .table-wrapper table:is(.ispd-samples,.ispd-hold,.ispd-contributions) :is(th,td){padding:.52rem .27rem;white-space:nowrap}
}
@media(max-width:415px){
article.technical-article .content .table-wrapper table.ispd-contributions{font-size:clamp(.73rem,3.6vw,.84rem)}
article.technical-article .content .table-wrapper table.ispd-contributions :is(th,td){padding:.45rem .11rem}
}
@media(max-width:380px){
article.technical-article .content .table-wrapper table.ispd-samples :is(th,td){font-size:.8rem;white-space:normal;word-break:keep-all}
}
</style>

A sensor reports `0, 1, 1, 0` as a single object passes in front of it. A 1 means the object is present. A 0 means it is absent. Counting every 1 would count this object twice. We can count it once by looking for **a 0 on the previous reading and a 1 on the current one**.

If we only wanted to display the latest reading, a shorter delay would get it on screen sooner. To count arrivals, we have to copy the old reading to a second storage element while the first one takes the new reading. If the new bit reaches the second element before it has finished copying the old one, both elements may end up holding the same value. We could miss the arrival entirely. That is one reason an optimizer in the [ISPD 2027 contest][contest] may deliberately slow down a signal.

One way to test for a previous 0 is to **invert the previous bit**. The result is 1 exactly when the object was absent. An **inverter** performs that operation. We can store the previous reading and then invert it, or invert it on the way into storage. The timing comparison below places the inverter on the way in. All three circuits in the drawing use that arrangement. In the sensor example we will keep both readings in their original form so we can read them side by side.

The **clock** tells each element when to read its input. Contestants keep the clock network fixed. To delay an early signal, they can insert a **buffer** that copies its input. To speed up a late signal, they can try a stronger inverter. Which edit is worth making depends on the new arrival times, power and how long the optimizer spends finding it.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/contest-overview.svg" alt="The same registers connected by the original inverter, by the inverter plus a buffer, or by a stronger inverter." width="540" height="494">
<figcaption>The triangle with a circle at its tip is an inverter. In all three rows Q falls from 1 to 0 and D rises from 0 to 1. The dashed line marks the original arrival at D. Here a buffer delays that transition and a stronger inverter (X2 instead of X1) advances it.</figcaption>
</figure>

**Jump to** [Contest task](#contest-task) / [Two-path timing lab](#lab-ispd-timing-window) / [AES scoring](#public-data) / [Ranking edits](#rank-edits) / [Submission](#delivery)

## 0. How can the circuit tell this reading from the last?

**When does a flip-flop store a bit?**

A **flip-flop** stores one bit, either 0 or 1. **D** is the input and **Q** is the output that shows the stored bit. The **CK** pin receives the clock, a signal that alternates between 0 and 1. The clock determines when to sample D.

The flip-flop in Figure 1A samples D whenever CK changes from 0 to 1, on each **rising edge**. Q starts at 0. Set D to 1 well before the edge. The flip-flop samples 1 at the edge, and Q rises to 1 a little later. The time from the edge at CK to the resulting change at Q is the **clock-to-Q delay**. Even if D drops back to 0, Q holds the 1 until the next rising edge.

**Why must D stay steady on both sides of the edge?** On a chip, low and high voltages represent 0 and 1. A voltage change at D takes time to reach the internal storage circuit. The clock also takes time to close the input path. A late bit may not reach the storage circuit in time. An early change to the next bit can interfere with the one being stored.

- **Setup time** is the minimum time D must already be stable **before** the edge.
- **Hold time** is the minimum time that same value must remain stable **after** the edge.

The interval [during which D must stay stable][capture] is its **timing window**. Suppose setup takes 40 ps and hold takes 35 ps. With the rising edge at 0 ps, D must hold the same value **from −40 ps through +35 ps**. One picosecond (ps) is a trillionth of a second.

<figure class="ispd-plot" id="capture-window">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/capture-window.svg" alt="Relative to the rising clock edge at 0 ps, input D stays high from −40 to +35 ps. Output Q rises after the edge and remains high when D later drops to 0." width="540" height="488">
<figcaption>Figure 1A. Time runs from left to right. A high trace means 1 and a low trace means 0. D stays at 1 across the blue and green intervals. The flip-flop samples 1 at the white circle. At the far right, D falls back to 0 while Q still reads 1.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>Does 35 ps of hold mean Q must wait 35 ps to change?</summary>

**Q can change sooner.** Hold constrains the input D. With a clock-to-Q delay of 25 ps, the 1 sampled at the edge appears at Q after 25 ps. D must still stay high for another 10 ps. That is why Q rises inside the green interval in Figure 1A.

If D violates the input timing requirement, [the output value and the time it becomes valid are no longer guaranteed][ff-timing]. The flip-flop might capture the intended bit or a different one. Its internal voltage can also linger between the two logic levels, delaying the decision. This is **metastability**, one possible outcome of a violation.

</details>

**Why do we need a separate copy of the previous reading?**
{: #two-bits }

If both flip-flops store the new 1, we cannot tell whether the object just arrived or was already there. We need two flip-flops to hold **readings from different times**. Connect the sensor to the left D and the left Q to the right D. The opening diagram put the inverter between the two storage elements. The sensor circuit stores the previous reading unchanged and inverts it at the output of the right flip-flop. When the left flip-flop samples the new bit, the right one must sample the bit that was on the left Q before the update.

Initialize both outputs to 0. The first sensor reading is also 0, so the outputs stay at `00`. The right 0 is the initial value, not a second measurement. The next two readings are both 1. Assume that each reading meets setup and hold at the left D. After the outputs settle, read them in the order **left Q (current), right Q (previous)**.

| When | Outputs | Meaning |
|---|:---:|---|
| First reading | `00` | Object absent |
| First detection | `10` | Just arrived |
| Next detection | `11` | Still present |
{: .ispd-samples }

**`10` means “present now, absent one sample ago.”** The pair `11` means “present both times.” The middle state in `00 → 10 → 11` is the only one that signals a new arrival. Go straight from `00` to `11` and the counter misses the object entirely.

<details class="ispd-proof" markdown="1">
<summary>What if just one reading is high? Compare both cases in Verilog</summary>

With readings `1, 0, 0` the states are `00 → 10 → 01 → 00`. The pair `01` means the object was present last time but has gone. We still see `10` exactly once.

Verilog is a language for describing circuit behavior and connections. Save this example as `sample.v`. The expression `posedge ck` selects rising edges. Both nonblocking assignments (`<=`) read their inputs before either output updates, so the right side takes the previous left Q. The detection signal `rose` is 1 only for `10`.

This test checks **the sequence of stored bits**. Both flip-flops see an ideal clock at the same instant. The statement `#5 ck = ~ck` toggles the clock after 5 ns, giving a 10 ns period. We account for wire delays separately in the physical example below.

```verilog
`timescale 1ns/1ps
module sample;
  reg ck = 0, sensor = 0;
  reg left_q = 0, right_q = 0;
  wire rose = left_q & ~right_q;

  always @(posedge ck) begin
    left_q  <= sensor;
    right_q <= left_q;
    $strobe("sensor=%b  Q=%b%b  rose=%b",
            sensor, left_q, right_q, rose);
  end

  initial begin
    #2 sensor = 1;
    repeat (4) #5 ck = ~ck;
    sensor = 0;
    repeat (4) #5 ck = ~ck;
  end
endmodule
```

With Icarus Verilog installed, run `iverilog -g2012 -o sample.vvp sample.v && vvp sample.vvp`. The code above models **two consecutive detections**.

```text
sensor=1  Q=10  rose=1
sensor=1  Q=11  rose=0
sensor=0  Q=01  rose=0
sensor=0  Q=00  rose=0
```

Change the first `repeat (4)` to `repeat (2)`. Now the sensor is high for only one rising edge and `01` follows `10`.

</details>

**Why would the same clock reach the right side 40 ps later?**

Both flip-flops share a clock source, but the edge travels a different route to each CK. Follow the blue lines in Figure 1B from the source at the bottom to the two clock pins. The right CK sees an edge even if the left Q never changes. **The green wire from the left Q to the right D carries data on a separate path.**

The blue lines look similar in length because a **schematic shows connections**. Actual wire lengths on the chip can differ. Even at equal lengths, different resistances or different numbers of attached inputs can change the time it takes the voltage to rise. The blue triangles are **buffers**. Each drives the same logic value onto the next wire and takes time to do so.

<figure class="ispd-plot" id="clock-routes">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/clock-routes.svg" alt="After a shared 50 ps segment, one buffer and its wires take 50 ps to reach the left CK. The branch with two buffers takes 90 ps to reach the right CK." width="540" height="509">
<figcaption>Figure 1B. Read delay from the bars below the schematic. Assume 50 ps to reach the fork, then another 50 ps to the left CK or 90 ps to the right CK.</figcaption>
</figure>

The edge reaches the left CK in 50 + 50 = **100 ps** and the right CK in 50 + 90 = **140 ps**. The difference in arrival times for the same edge is [**clock skew**][clock-skew]. The shared 50 ps cancels, so the right side is **90 − 50 = 40 ps** later. The 40 ps comes from the branch delays we assumed. Counting triangles alone cannot tell us the skew.

<details class="ispd-proof" markdown="1">
<summary>How much can the load alone change the delay? Try two branches in SPICE</summary>

Raising a voltage takes charge. A larger **capacitance** C needs more charge for the same voltage change. **Resistance** R limits the current that supplies that charge. In a [clock network][cts-wire], a buffer can even reduce delay by sharing the work of driving a long wire.

To isolate one effect, omit the buffers and set the resistance of each branch to 1 kΩ. Give one branch 144 fF of capacitance and the other 202 fF. Apply a voltage step at `src` and measure how long `a` and `b` each take to reach 0.5 V. **SPICE** is a circuit simulator that can calculate these voltages over time.

```text
* Same wire resistance, different total capacitance
Vclk src 0 PULSE(0 1 100p 1p 1p 600p 1200p)
R1 src a 1k
R2 src b 1k
C1 a 0 144f
C2 b 0 202f
.tran 0.1p 650p
.meas tran ta TRIG v(src) VAL=0.5 RISE=1 TARG v(a) VAL=0.5 RISE=1
.meas tran tb TRIG v(src) VAL=0.5 RISE=1 TARG v(b) VAL=0.5 RISE=1
.meas tran skew_ps PARAM='(tb-ta)*1e12'
.end
```

Save this as `two-loads.cir` and run `ngspice -b two-loads.cir`. The resistors are `R1` and `R2`, the capacitors are `C1` and `C2`, and node `0` is the voltage reference. Each `.meas` delay starts when the input crosses 0.5 V and stops when the corresponding output crosses 0.5 V.

With ngspice 41, `ta` was 9.981344 × 10⁻¹¹ s (99.81 ps) and `tb` was 1.400159 × 10⁻¹⁰ s (140.02 ps). Their difference, `skew_ps`, is about **40.2 ps**. For an ideal step the time to half voltage in a simple RC circuit is approximately 0.693 × R × C. The difference here is 0.693 × 1,000 Ω × (202 − 144) fF ≈ 40.2 ps. Capacitance alone can produce a time difference comparable to the one in Figure 1B.

</details>

**Can the new bit reach the right D before the clock does?**

In this example the clock arrives first. **The right flip-flop must still read 0 on that first edge.** Set time zero at the first rising edge on the left CK. Subtract 100 ps from both times in Figure 1B to get 0 ps on the left and 40 ps on the right. Both are arrivals of **the same first edge**.

Suppose the new bit takes 25 ps to appear at the left Q and another 60 ps to reach the right D, for a total of **85 ps**. Use a **clock period** of 800 ps between successive rising edges. The second edge then arrives at 800 ps on the left and 840 ps on the right.

<figure class="ispd-plot" id="two-samples">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/two-samples.svg" alt="Left Q rises at 25 ps, but right D stays low until 85 ps. The right flip-flop reads 0 at 40 ps and 1 at 840 ps. Its Q rises at 865 ps." width="540" height="505">
<figcaption>Figure 1C. The two columns zoom in on successive rising edges of the same circuit. The long interval in between is omitted. The green bands mark when the right D must stay stable. The white circles mark the two sampled values, 0 and 1.</figcaption>
</figure>

- **0 to 25 ps.** The left flip-flop reads 1 at 0 ps. Its Q rises 25 ps later.
- **40 ps.** The right flip-flop reads 0. The left Q is already 1, but the change has yet to reach the right D. The right Q stays at 0, leaving the pair at **`10`**.
- **85 ps.** The right D rises to 1. The hold interval ended at 40 + 35 = 75 ps. Even though D has changed, **the right Q is still 0**.
- **800 and 840 ps.** The left side reads 1 again at 800 ps, so its Q stays high. At 840 ps the right side samples 1. Its Q rises at **865 ps**, giving **`11`**.

**Is arriving after the clock enough?**

No. To capture 0 at 40 ps, the right D must stay low for 40 ps before that edge and 35 ps after it, **from 0 through 75 ps**. Imagine sliding the white circle in [Figure 1A](#capture-window) to 40 ps. The 40 ps setup time is a property of the flip-flop. The 40 ps skew comes from the two clock paths. Their values happen to coincide here.

<figure class="ispd-plot" id="first-edge">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/intro-edge.svg" alt="The right clock rises at 40 ps. A change at D at 85 ps leaves 10 ps to spare. At 65 ps, D changes 10 ps before the 75 ps hold limit." width="540" height="435">
<figcaption>Figure 1D. Blue shows the right CK. The two D traces are alternatives. In Figure 1C the right D changes at 85 ps, after the 75 ps hold limit. The right Q stays at 0 until 865 ps. If D changes at 65 ps instead, hold fails and we cannot predict the stored bit from these traces.</figcaption>
</figure>

Shorten just the trip from the left Q to the right D from 60 to 40 ps. The new bit arrives at 25 + 40 = **65 ps**. That is 25 ps after the clock, yet 10 ps short of the required 35 ps. This is a **hold violation**.

**Did the circuit actually go from `00` to `11`?** The traces cannot tell us. The signal that changed at 65 ps was D. The right Q may have remained at 0. A hold violation means we can no longer guarantee that the outputs settle to `10`.

Suppose a buffer delays the new 1 by 20 ps. It now arrives at 85 ps and passes hold. How late could it arrive? To read 1 on the next edge at 840 ps, the right side needs it **by 800 ps**, 40 ps in advance. Any later arrival causes a **setup violation**.

**What do we gain by meeting both checks?** The [two outputs](#two-bits) now hold the current and previous readings side by side. Two logic elements (**gates**) can compare them and produce a signal called `rose` that goes high on the first detection.

- **NOT** flips a bit. Invert the right Q to get a 1 when the object was absent on the previous reading.
- **AND** gives a 1 only when both inputs are 1. Feed it the left Q and the inverted right Q.

<figure class="ispd-plot" id="arrival-detector">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/arrival-detector.svg" alt="The left Q feeds an AND gate directly. The right Q passes through NOT first. Only the pair 10 makes rose high." width="540" height="466">
<figcaption>Figure 1E. The small circle at the tip of the triangle marks inversion. In the green row the right Q is 0, so the inverter supplies a 1. Only that row gives the AND gate two ones. Each row shows settled values.</figcaption>
</figure>

For the original readings `0, 1, 1, 0`, the settled pairs are `00 → 10 → 11 → 01`. The `rose` signal reads **0 → 1 → 0 → 0**. Two high readings count as one arrival. The flip-flops provide the memory. The two gates determine `rose` from the current Q values alone. This is **combinational logic**. Once the inputs change, the result is available after the signals propagate through the gates.

Entrants in the [ISPD 2027 contest][contest] write a program that preserves the circuit’s function while choosing **which paths to speed up or slow down, and by how much**. The judges run it on eight hidden designs and score timing, power, changes to placement and routing, and runtime. A hold violation means the old value may not be sampled reliably. It would make sense to deduct points for every such warning. But does the score depend on the number of warnings or on how far the circuit missed the limits?

> **The organizers’ optimized AES encryption circuit still has seven hold violations at the fast corner (BC). Why is the hold penalty zero?**
>
> **Both the largest shortfall and the total fall within the [scoring tolerances][config].** The [organizers’ results][aesr] give a maximum of **0.7747 ps** against a 10 ps limit and a total of **2.786 ps** against a 1,000 ps limit. The [provisional December formula][scorer] charges only for excess time. [Section 6](#hold-limits) explains the two limits. [Section 7](#public-data) compares these seven violations with the original 195.
{: .prompt-tip }

**Circuits and timing** - [1. OpenROAD](#openroad) / [2. Clock models](#2-from-ideal-clocks-to-a-fixed-clock-tree) / [3. Timing lab](#timing) / [4. Legal edits](#moves) and [PPA](#ppa) / [5. Operating conditions](#scenes)

**Scoring and experiments** - [6. Scoring](#score) / [7. AES example](#public-data) / [8. Python examples](#examples) and [local setup](#run) / [9. Reading reports](#optimizer)

**Optimization and submission** - [10. Ranking edits](#rank-edits) / [11. Comparing methods](#compare-methods) / [12. Submission](#delivery)

**Interactive labs** / [Delay window](#lab-ispd-timing-window) / [Buffer position](#lab-ispd-buffer) / [Corners](#lab-ispd-corners) / [Hold penalty](#lab-ispd-hold-budget) / [NAND swap](#lab-ispd-vt-trial) / [Edit ranking](#lab-ispd-edit-rank) / [Runtime](#lab-ispd-runtime)

## 1. What the optimizer takes in and hands back

In [Figure 1D](#first-edge) we put a buffer between two flip-flops to delay the signal by 20 ps. Your program finds paths that need changes like this, chooses the components and decides where to place them. It receives **a circuit with its cells placed and its clock network built**, edits the data paths and returns **two files describing the revised circuit and its layout**.
{: #contest-task }

The [International Symposium on Physical Design (ISPD)][symposium] brings together researchers who study how to turn logic into chip layouts. Yiting Liu of UC San Diego’s ABKGroup leads the 2027 contest, **MCMM Post-CTS Buffering and Sizing**.

Consider how the sensor circuit might reach that stage. A **register** stores a value in one or more flip-flops. The sensor circuit has two one-bit registers. At the **register-transfer level (RTL)** we specify what each edge does. The left register stores the new reading and the right one stores what the left one held just before the edge. That description alone cannot tell us whether the 1 will reach the right D in 65 ps or 85 ps.

To calculate the delay, we need to know which components implement the logic, where they sit and how the clock reaches them. By the time the contest program starts, the design has gone through three stages.

1. **Logic synthesis** implements gates and flip-flops with ready-made building blocks called **standard cells**. The library describes each cell type, or **master**, including its pins, dimensions and timing. Each copy used in the circuit is an **instance**.
2. **Placement** assigns each instance a position. **Legalization** aligns cells to allowed positions called sites, arranged in rows, and removes overlaps.
3. **Clock tree synthesis (CTS)** builds the **clock tree**, a network of cells and wires that delivers clock edges to the registers. The contest begins here, **post-CTS**.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/placement.svg" alt="A netlist with U1, U2 and U3 above the corresponding row of placed cells and a clock branch to both registers." width="540" height="414">
<figcaption>Figure 2. The netlist shows that U2 drives U3. The placement below shows how far apart they are. Blue marks the clock network.</figcaption>
</figure>

Figure 2 isolates the connection between the two sensor registers. U1 sends the bit and U3 receives it. The **buffer** U2 between them has no circle at the tip of its triangle, unlike the NOT gate in Figure 1E. It reproduces the input bit, so we can change when the bit arrives while preserving its value.

U1, U2 and U3 in Figure 2 are instance names. The notation `U1/Q` identifies output pin Q on U1. Follow the signal from that pin along **n1, through the triangular buffer U2 and along n2** to `U3/D`.

- A **net** connects pins that carry one signal. The output pin is the **driver**. Each receiving input pin is a **load**. The number of loads is the **fanout**.
- Inside a cell, a **timing arc** describes how a change at an input propagates to an output. A **path** follows the signal through wires and cells to its destination.

In Figure 3, call the sending register L (Launch), the buffer U and the receiving register G. Add a second receiver, F. Net n1 runs from `L/Q` to just two inputs, `F/D` and `U/A`, so its **fanout is 2**. The pin `G/D` belongs to a separate net, n2, driven by `U/Y`.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/net-path.svg" alt="Net n1 fans out from Q to F/D and to buffer U. A separate net n2 runs from U to G/D." width="540" height="324">
<figcaption>Figure 3. The green net reaches the inputs of F and U. The path to F ends there. The path to G continues through U and along the orange net.</figcaption>
</figure>

If data reaches G too early, we could replace U with a slower buffer. **Why check F again when its path never passes through U?** L drives both inputs on n1. If the new input of U takes more charge to reach the same voltage, the voltage on n1 may rise more slowly and the signal may reach F later too. [Section 4](#branch-load) puts numbers to that load.

### Where does OpenROAD fit?
{: #openroad }

[**OpenROAD**][road] is an open-source application for placing cells, routing wires and analyzing timing. Your program can use it to check both F and G before and after replacing U in Figure 3.

1. **Trace the connections.** [OpenDB][odb] holds the design in memory. Look up U's location and cell type, then find F's input on the same net, n1.
2. **Estimate the wire resistance and capacitance.** Planning approximate routes (**global routing**) gives us the wire lengths and layers needed to estimate resistance (R) and capacitance (C). Both affect how long it takes a voltage to change.
3. **Check setup and hold at F and G.** [OpenSTA][sta] uses library delays and wire RC to compute early and late signal arrivals. It compares them with timing requirements derived from constraints such as the clock period. Working through path delays this way, without simulating a sequence of input bits, is **static timing analysis (STA)**.

<figure class="ispd-plot" id="toolchain">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/toolchain.svg" alt="The optimizer queries OpenROAD and decides which edits to keep. The contest scripts read the saved DEF and Verilog." width="540" height="470">
<figcaption>Figure 4. The horizontal arrows show a question and its answer during optimization. Follow the downward arrows to see what the judges receive and evaluate.</figcaption>
</figure>

**Entrants write the code that decides whether to replace U.** The organizers use the optimization routines in OpenROAD’s [Resizer][rsz] to produce a reference design. The [contest rules][clarify] prohibit entrants from invoking those routines directly or through other commands.

Your program returns one design in two files. A **Verilog netlist** (`.v`) identifies the cells and connections. A **Design Exchange Format** file (`.def`) records connectivity and placement. If you add U, the two files must agree on its name and the connections on both sides. The evaluator reads them back, checks logical equivalence and placement legality, plans fresh routes and measures timing and power.

<details class="ispd-proof" markdown="1">
<summary>How would I check the two files against each other?</summary>

Suppose you just added U in Figure 3. Before the edit, `L/Q` drove `F/D` and `G/D` directly. In each file, start at an output pin and list the input pins you can reach without crossing another cell.

- From `L/Q` you should find `F/D` and `U/A`.
- From `U/Y` you should find just `G/D`.

If only the Verilog changed, the DEF still connects `G/D` directly to `L/Q`. The bit eventually reaching G agrees, yet only one file routes it through U. The two descriptions would give the timer different wires to measure. Once the connections agree, check the DEF to make sure U also fits without overlapping another cell.

</details>

<details class="ispd-proof" markdown="1">
<summary>Read the wiring in Figure 3 from four lines of Verilog</summary>

Here is a netlist fragment with short, illustrative cell names. `DFF` is a flip-flop and `BUF` a buffer. The chip library supplies their definitions. Read `.D(n1)` as “connect pin D to net n1.”

```verilog
DFF L (.CK(clk), .D(din), .Q(n1));
DFF F (.CK(clk), .D(n1),  .Q(qf));
BUF U (.A(n1),   .Y(n2));
DFF G (.CK(clk), .D(n2),  .Q(qg));
```

Find all three occurrences of `n1`. The first is the driver `L/Q`. The others are the loads `F/D` and `U/A`. The output `U/Y` starts a new net, `n2`, which feeds `G/D`. Both F and G see the same bit, but only the path to G passes through U. The netlist alone cannot tell you how long either wire is.

</details>

<details class="ispd-proof" markdown="1">
<summary>What choices does the contest title describe?</summary>

| Term | What it means for the optimizer |
|---|---|
| Post-CTS | Preserve the supplied clock tree. Change only permitted parts of the data paths. |
| Buffering | Choose which receivers to drive directly and which branches to buffer. |
| Sizing | Choose the drive strength and threshold voltage of an equivalent cell. The contest also permits swaps between equivalent input pins. |
| MCMM, multi-corner multi-mode | Produce one circuit that works across electrical conditions (corners) and modes of operation. |

</details>

<details class="ispd-proof" markdown="1">
<summary>Which skills help with a first implementation?</summary>

| Learn | Test your understanding |
|---|---|
| Boolean logic and sequential circuits | Identify Q, trace the bit that should reach D and explain why an odd number of inversions changes it. |
| CMOS, resistance and capacitance | Predict how increasing drive strength can slow the preceding gate. |
| Timing graphs and constraints | Calculate both slacks by hand and name the clock edges used. |
| Placement and routing | Find a legal site for one buffer and identify the net whose load will change. |
| Numerical optimization | Compare discrete moves in score units, then explain a prediction that failed after rerouting. |
| Linux, Tcl and Python or C++ | Repeat a run in a fresh process. Check the units and verify that both output files describe the same circuit. |

</details>

Changing U changes when the data arrives. To decide whether it arrives on time, we also need to know when the clock reaches F and G. The contest keeps that clock tree fixed.

## 2. From ideal clocks to a fixed clock tree

Keep the **65 ps data arrival** from the red trace in Figure 1D. An **ideal clock** reaches both sides simultaneously. The right D only needs to stay low through 35 ps, leaving 65 − 35 = **30 ps to spare**. Follow the [two clock paths in Figure 1B](#clock-routes) instead. The right CK rises 40 ps later, so the right D must stay low through 75 ps. Now 65 − 75 = **−10 ps**. The same design passes one check and fails the other.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/ideal-clock.svg" alt="Aligned ideal clock edges above a propagated clock example with 40 ps of positive skew." width="540" height="490">
<figcaption>Figure 5. The 2026 model used ideal clocks. In the 2027 example the clock reaches the receiver 40&nbsp;ps later than the sender. Setup gains 40&nbsp;ps of margin and hold loses 40&nbsp;ps.</figcaption>
</figure>

When a result arrives too late, a longer interval between samples gives the circuit more time to compute it. In this hold violation the new result arrives too early, before the receiver has finished sampling the old one.

**Would a slower clock fix this hold violation?** No. Keep the first edge and the data delays fixed and stretch the period from 800 to 1,000 ps. The right side still reads its first 0 at 40 ps. The 0 must still last through 40 + 35 = **75 ps**.

What moves is **the next edge, the one that reads the 1**. It shifts from 840 to 1,040 ps, moving the setup deadline from 800 to 1,000 ps. That buys time for late data.

<figure class="ispd-plot" id="longer-period">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/longer-period.svg" alt="At both periods the first capture edge is at 40 ps. The next edge moves from 840 to 1,040 ps." width="540" height="422">
<figcaption>Figure 5A. Both traces show the right CK, timed from the first left edge. Green marks hold after the first edge. Blue marks setup before the next one. Even with a period 200&nbsp;ps longer, the 65&nbsp;ps arrival is still 10&nbsp;ps early.</figcaption>
</figure>

The [2026 contest][y26] used ideal clocks after detailed placement. It checked only setup at one operating condition, so the hold check we just calculated was outside its scope. In [2027][rules] the evaluator follows the clock tree and checks **the same circuit under several conditions**. Voltage and temperature affect signal speed. A faster gate that rescues setup under slow conditions can break hold under fast ones.

A **corner** describes electrical conditions such as process, voltage and temperature. A **mode** describes how the circuit is used. During a test, for example, two registers normally separated by several gates may become neighbors that shift bits one place at a time. This is the **multi-corner multi-mode (MCMM)** analysis in the contest title.

<details class="ispd-proof" markdown="1">
<summary>Earlier contests and three papers on buffering and sizing</summary>

In the [2012][y12] and [2013][y13] ISPD gate-sizing contests, designers chose among library variants to reduce leakage while meeting timing and electrical constraints. A stronger cell could speed up a late signal. On a path with time to spare, a smaller cell with lower leakage might still meet its deadline. The [2013 problem][wire13] introduced interconnect RC in place of a lumped wire capacitance. Two pins on one net could now see different wire delays.

The [2025 contest][y25] focused on performance-driven global routing for large designs. The 2026 contest carried placement checks, global routing and wire parasitic estimation into the evaluation of buffering and sizing.

- [Van Ginneken, 1990][vg]. For a fixed tree of resistors and capacitors, work back toward the driver, tracking load and the latest acceptable arrival time. The optimal placement depends on the tree, available sites and delay model.
- [Trident2.0, ICCAD 2013][trident]. Compare a fast model’s delay and slew estimates with the final timing engine’s results. For this contest, measure how often the model gets the **direction** of a change wrong.
- [Mangiras and Dimitrakopoulos, 2021][lr]. The gates in the existing design inform the initial Lagrange multipliers for incremental sizing. The synthetic corners in these experiments had no early timing violations. In this contest, check hold separately.

</details>

## 3. The two edges a data path must respect
{: #timing }

Return to the **800 ps** period in [Figure 1C](#two-samples). The right register must read 0 at 40 ps and 1 at 840 ps. From [Figure 1A](#capture-window), D must stay stable from 40 ps before each edge (setup) until 35 ps after it (hold). Two samples give us **two intervals when D must be stable**.

- **0-75 ps** for the first sample, 0.
- **800-875 ps** for the next sample, 1.

The right D can switch from 0 to 1 **between 75 and 800 ps**, in the gap between those two intervals.

In [Figure 1D](#first-edge), **65 and 85 ps** were the arrivals **before and after** buffering one path. Now consider **two different paths in the same unbuffered circuit**. In Figure 6 both sending registers receive the same clock edge at the same time. They drive different inputs of an AND gate and share the wire from its output to D.

Hold one AND input at 1 and the output follows the other input. Swap their roles to examine the other path. Starting at the launch clock edge, suppose the short path can change D at **65 ps** and the long path at **770 ps**, both including clock-to-Q delay. These are two possible ways to change D, not two transitions that must occur in a single cycle.

**Why check both extremes?** Looking only at 770 ps, we might conclude that the old 0 is safe well past 75 ps. Yet the short path preserves it for only 65 ps, 10 ps too little. Compare the **earliest arrival with the lower bound (75 ps)** and the **latest with the upper bound (800 ps)**.

Reports that start the clock at its source, as in [Figure 1B](#clock-routes), use different timestamps. Add the 100 ps it takes the clock to reach the left CK to every time above. The window becomes **175-900 ps** and the two arrivals become **165 ps and 870 ps**. The early arrival still misses by 10 ps.

The edge reaches both senders, the **launch registers**, at L = 100 ps and the receiver, the **capture register**, at C = 140 ps. Their difference is **clock skew**, here s = C − L = +40 ps. The positive sign means the receiver sees the edge later. A **propagated clock** model computes these arrivals by following the clock cells and wires to each register.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/clock.svg" alt="Clock arrivals are 100 ps at both launch registers and 140 ps at capture. The paths meet at an AND with an optional buffer on its output." width="540" height="472">
<figcaption>Figure 6. A buffer after the AND affects arrivals from either input. With data delays fixed, the extra 40 ps of clock delay at the receiver adds 40 ps to setup margin and subtracts 40 ps from hold margin.</figcaption>
</figure>

**Slack** measures the margin to each limit. Both slacks are nonnegative inside the interval. A negative slack tells us how far an arrival falls outside it.

The data arrival time is the **launch clock arrival + clock-to-Q + the delay from Q to D**. The last two terms together give the 65 ps and 770 ps delays we assumed.

The **capture clock** sets the limits. The old 0 must survive for 35 ps after the edge at 140 ps. The new 1 must be ready 40 ps before the next edge at 140 + 800 = 940 ps. The setup requirement and the skew happen to be 40 ps each in this example.

| Check | Timing in Figure 6 |
|---|---|
| Setup | Arrival at 100 + 770 = 870 ps<br>Ready by 800 + 140 − 40 = 900 ps<br>Slack = 900 − 870 = **+30 ps** |
| Hold | Arrival at 100 + 65 = 165 ps<br>Stable through 140 + 35 = 175 ps<br>Slack = 165 − 175 = **−10 ps** |
{: .ispd-slacks }

<figure class="ispd-plot" id="ispd-slack-window">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/slack-window.svg" alt="Setup arrival at 870 ps precedes the 900 ps deadline. Hold arrival at 165 ps precedes the 175 ps lower limit." width="540" height="484">
<figcaption>Figure 7. At the same D input, the long path delivers data at 870 ps, 30 ps before the setup deadline of 900 ps. The short path can deliver it at 165 ps, 10 ps before the hold limit of 175 ps. Green marks the acceptable interval for each check.</figcaption>
</figure>

At R/D **the long path passes setup by 30 ps and the short path fails hold by 10 ps**. Subtract 100 ps from both times in the hold row and we are back at the 65 ps arrival and 75 ps limit of Figure 1D. The lab also uses the launch clock edge as time zero.

<details class="ispd-proof" markdown="1">
<summary>Why do setup and hold subtract in opposite directions?</summary>

For setup, arriving earlier leaves more time before the deadline. For hold, arriving later leaves more time after the protected interval. The subtractions run in opposite directions.

Try delaying each arrival by 5 ps. For the 900 ps deadline, arrival at 875 instead of 870 leaves 25 rather than 30 ps of setup margin. For the 175 ps hold limit, arrival at 170 instead of 165 cuts the shortfall from 10 to 5 ps.

Write A for an **arrival time** at D and R for the **required time** it must meet. Add the shortest or longest data delay (*d*<sub>min</sub> or *d*<sub>max</sub>) to the launch time L to get A. Each margin *U*<sub>s</sub> or *U*<sub>h</sub> includes the cell library requirement and the clock uncertainty specified in the constraints. Use the same L and C for both checks.

$$
\begin{aligned}
A_{\max}&=L+d_{\max},\\
A_{\min}&=L+d_{\min},\\
R_s&=T+C-U_s,\\
R_h&=C+U_h.
\end{aligned}
$$

Substituting s = C − L shows why a later capture edge helps setup and hurts hold.

$$
\begin{aligned}
S_s &= R_s-A_{\max}=T+s-U_s-d_{\max},\\
S_h &= A_{\min}-R_h=d_{\min}-s-U_h.
\end{aligned}
$$

</details>

Let b be the **net change in arrival time at D**, not the delay through the buffer alone. Suppose a shared buffer just before D adds b ps to both the earliest and latest arrivals. Each extra picosecond adds 1 ps to hold slack and subtracts 1 ps from setup slack. With times in ps, both slacks need to stay at or above zero.

$$
\begin{aligned}
S_{\rm setup}&=30-b\ge 0,\\
S_{\rm hold}&=b-10\ge 0.
\end{aligned}
$$

Hold sets the lower bound and setup sets the upper bound. Any added delay in **10 ≤ b ≤ 30** works in this model. Try **Equal slack** below. At b = 20 ps each check has 10 ps to spare.

{% include interactive/article-lab.html id="ispd-timing-window" %}

Select **One solution**. At a period of 780 ps only b = 10 ps passes. Nudge b by 1 ps in each direction and watch which check fails.

Select **No overlap**. The period drops to 770 ps and the extra delay is 10 ps. Hold just passes at 0 ps, but setup is −10 ps. Any reduction in delay to help setup immediately breaks hold.

Add the two slack equations to see why. Each picosecond of extra delay b adds one to hold and takes one from setup. The slacks originally summed to −10 + 30 = **20 ps**. Shortening the period by 30 ps moves the next edge 30 ps earlier, bringing the sum to **−10 ps**. For period T, that sum is **T − 780 ps**.

<details class="ispd-proof" markdown="1">
<summary>Why is 780 ps the boundary? Add the slacks</summary>

Let the period T and skew s vary. Write S<sub>s</sub> for setup slack and S<sub>h</sub> for hold slack, with all times in ps.

$$
\begin{aligned}
S_s&=T+s-40-(770+b),\\
S_h&=65+b-s-35,\\
S_s+S_h&=T-780.
\end{aligned}
$$

Increasing b trades setup margin for an equal amount of hold margin. Increasing s does the reverse. Both terms cancel in the sum. For both slacks to be nonnegative, their sum must also be nonnegative. The period must therefore be at least (770 − 65) + 40 + 35 = **780 ps**.

At 780 ps the slacks sum to zero. With s = 40 ps and b = 20 ps, for example, setup is −10 ps and hold is +10 ps. Their sum is zero but setup fails. **For both checks to pass**, each slack must be exactly zero. Setting the hold slack to zero gives **b = s − 30**. The lab can only add delay, so reaching this bound requires at least 30 ps of skew. With zero skew, for example, setup requires a period of at least 770 + 40 = **810 ps** even with no added delay.

</details>

Keep skew at 40 ps and vary the period. At **800 ps**, the two checks have 20 ps to share. At **780 ps**, only b = 10 ps works, with both slacks exactly zero. At **770 ps**, their sum is −10 ps, so at least one check must fail. The sliders let us vary period and skew to explore the model. Contestants must keep the supplied clock and constraints fixed and edit the data path.

<details class="ispd-proof" markdown="1">
<summary>Python lab - Which added delays pass both checks?</summary>

Each line gives the added delay b, setup slack and hold slack in ps, followed by whether both checks pass. Try changing the period from 800 to 770.

```python
def slack(period, skew, b):
    setup = period + skew - 40 - (770 + b)
    hold = 65 + b - (skew + 35)
    return setup, hold

for b in (0, 8, 10, 20, 30):
    setup, hold = slack(800, 40, b)
    print(b, setup, hold, min(setup, hold) >= 0)
```

```text
0 30 -10 False
8 22 -2 False
10 20 0 True
20 10 10 True
30 0 20 True
```

An extra 8 ps still leaves hold 2 ps short. An extra 20 ps leaves 10 ps on both sides. We use that difference to choose a buffer in [Section 4](#ppa).

</details>

So far we have delayed both paths at their shared endpoint by the same amount. In a larger circuit, the short path that fails hold may branch away from the long path that barely meets setup. A buffer after the fork can target just the short branch. To find that branch, we need to compare arrival times along different paths.

<details class="ispd-proof" markdown="1">
<summary>When the simple skew equation is insufficient</summary>

A conservative setup check can pair late launch and late data with early capture. Hold can pair early launch and early data with late capture. Use the actual clock edges and timing exceptions specified for each case. The contest's [AES configuration][mcmm] specifies propagated clocks and no additional on-chip variation (OCV) derating. Use the supplied uncertainties as given.

A generated clock, a multicycle exception or a path beginning at an input port can change the edge relationship or the arrival model. A false path for hold can still be timed for setup. Where a timer applies a common-path correction, include it once. Use the required and arrival times in the expanded report to reconcile the slack. A large unexplained mismatch usually deserves attention before any gate is changed.

</details>

### From one path to a timing graph

Draw a point for each pin and an arrow for each way a signal can propagate. This is a **timing graph**. [STA][sta] adds delays along the arrows to calculate arrival times at each pin. In Figure 8, A changes at 20 ps and B at 35 ps. **The earlier input, A, can cause the later transition at Y.** The arc from A adds 40 ps, giving 20 + 40 = 60 ps. From B it adds only 10 ps, giving 35 + 10 = 45 ps. Each time assumes that the corresponding input can affect Y. The calculation does not predict two transitions at Y in one cycle.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/timing-graph.svg" alt="Two paths from Q to Y take 20 plus 40 ps via A and 35 plus 10 ps via B." width="540" height="462">
<figcaption>Figure 8. The signal reaches A first, yet the route through A has the later arrival at Y. Compare the two sums at Y to get the late arrival of 60&nbsp;ps and the early arrival of 45&nbsp;ps in this fixed-delay example.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>How STA repeats this calculation across a timing graph</summary>

Each pin is a vertex. A directed edge from pin u to pin v represents a timing arc or a net connection. Add the delay of that edge to the arrival time at u. For the latest arrival at v, take the largest sum using the maximum edge delays. For the earliest, take the smallest sum using the minimum delays. Only compare paths with compatible timing conditions.

$$
\begin{aligned}
A_{\max}(v)&=\max_{u\to v}\{A_{\max}(u)+d^{\max}_{uv}\},\\
A_{\min}(v)&=\min_{u\to v}\{A_{\min}(u)+d^{\min}_{uv}\}.
\end{aligned}
$$

Arrival times propagate forward with the signal. Required times propagate backward. For example, if Y must be ready by 70 ps and the A-to-Y delay is 40 ps, A must be ready by 30 ps.

</details>

An **endpoint** is where a path ends and a timing check takes place, such as the D input of a register. When several paths reach the same D, the smallest slack determines whether that D passes. Pairing one corner with one mode gives a **scene**. Within a scene, summarize setup and hold separately.

For the **single worst violation**, read **worst negative slack (WNS)**, the most negative slack across endpoints. For the **total shortfall**, read **total negative slack (TNS)**, the sum of negative slacks counted once per endpoint. Both are zero if every endpoint passes.

**If two paths to D are both late, how many endpoints fail?** One. Connect Y in Figure 8 to a register input D through a wire with 10 ps of delay. With a 50 ps deadline at D, the path via A misses by 20 ps and the path via B by 5 ps. The receiver must meet its deadline in either case, so the worse slack, −20 ps, represents D. No bit takes those paths in series.

<figure class="ispd-plot" id="one-endpoint">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/one-endpoint.svg" alt="Paths via A and B can reach the same D at 70 and 55 ps. A deadline of 50 ps gives the endpoint a setup slack of −20 ps." width="540" height="425">
<figcaption>Figure 8A. Add 10&nbsp;ps of wire delay from Y in Figure 8 to D. The same wire carries either arrival from Y to D. Only −20&nbsp;ps enters TNS for this pin.</figcaption>
</figure>

If the same slacks belonged to **two different D pins**, both would count. With every other endpoint passing, WNS would still be −20 ps, but TNS would be −20 − 5 = **−25 ps**.

Take four setup slacks of [−80, −50, −10, +20] ps. WNS is −80 ps. TNS is −80 − 50 − 10 = −140 ps. The 20 ps to spare at the last endpoint cannot cancel a shortfall elsewhere.

Improve the first slack by 40 ps to get [−40, −50, −10, +20] ps. Now the second endpoint sets WNS at **−50 ps**. WNS improves by only 30 ps, while TNS improves by the full 40 ps to **−100 ps**.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/endpoint-slack.svg" alt="Endpoint A improves from −80 to −40 ps. Endpoint B stays at −50 ps and becomes the worst." width="540" height="515">
<figcaption>Figure 9. A gains 40&nbsp;ps. TNS gets all 40&nbsp;ps, while WNS gains only the 30&nbsp;ps that originally separated A and B.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>How to count each endpoint once</summary>

For endpoint i, let Sᵢ be the worst slack across applicable paths, rising and falling transitions and clock relationships after timing exceptions. Taking the smaller of zero and Sᵢ discards any positive slack.

$$
\begin{aligned}
\mathrm{WNS}&=\min(0,\min_i S_i),\\
\mathrm{TNS}&=\sum_i\min(0,S_i).
\end{aligned}
$$

</details>

At the fast corner (BC) of the [AES reference][aesr], the seven hold violations give **WNS of −0.7747 ps** and **TNS of −2.786 ps**. The opening quoted positive shortfalls. The timing report records them as negative slacks, the convention we use in [Section 7](#public-data).

Summing predicted gains over the worst few paths in a report can double-count an endpoint. A path can also drop off that list simply because another path got worse. Match endpoint identities before and after each edit and count newly failing and recovered endpoints separately.

## 4. What can actually be changed?
{: #moves }

In Figure 9, getting data to endpoint A 40 ps sooner improved its setup slack from −80 to −40 ps. A still fails. Should we speed up the path again? **First check how much hold margin would remain if the earliest data also arrived sooner.** The two checks together tell us which paths to speed up or slow down and by how much.

The [contest rules][rules] allow three kinds of data-path edits. We can insert or remove **repeaters** that drive a signal onto the next wire, replace a cell with an equivalent one or swap connections between equivalent input pins. A buffer repeats the input bit. An **inverter** turns 0 into 1 and 1 into 0, like the NOT gate in Figure 1E. If we use inverters, **each receiver** must still get the bit it would have received before the edit.

**Gate sizing** means choosing among cells that compute the same logic function. Why can two such cells run at different speeds? Even the step from 0 to 1 drawn as a vertical line in a timing diagram takes time on a chip. Raising the voltage on a wire requires supplying charge. Lowering it requires removing charge. The greater the **capacitance**, the more charge it takes to change the voltage by the same amount.

A **transistor** inside a cell acts as a voltage-controlled switch. A lower **threshold voltage (VT)** usually lets it turn on sooner and carry more current once on. The load charges or discharges faster, at the cost of higher off-state leakage. A cell with greater **drive strength** can supply or remove more charge in a given time. The ×2 label in Figure 10 indicates a drive strength. It does not guarantee half the delay. How much delay it saves depends on the load from the wires and input pins it drives.

| Edit | Why it can help | First thing to recheck |
|---|---|---|
| Change threshold voltage, VT | A lower threshold often reduces delay but increases leakage power. | Hold margin at every corner and leakage power across normal operating conditions |
| Change drive strength | A stronger output stage can charge a large load faster. | Input capacitance seen by the previous driver, cell width and available space |
| Add, remove or replace a data repeater | Divide a long wire or move some receivers onto a separate net. A weak buffer can also delay an early arrival. | Polarity, transition time on each branch, placement and routing space |
| Swap equivalent inputs | Connect the later signal to the pin with the shorter delay to the output. | Pin capacitances, routing access, delays on other arcs and logical equivalence at every output |
{: .ispd-rows }

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/cell-choice.svg" alt="An RVT ×1 cell is compared with LVT ×1 and RVT ×2 alternatives driving the same load." width="540" height="545">
<figcaption>Figure 10. All three cells drive the same output load. Switching from regular threshold voltage (RVT) to low threshold voltage (LVT) can increase leakage. A stronger cell can have more input capacitance, leaving the preceding driver U with more charge to supply.</figcaption>
</figure>

We can also speed up a path without changing the cell. The AND gate in Figure 1E outputs 1 only when both inputs are 1. A NAND gate inverts that result. For either gate, exchanging the inputs preserves the output for every input pair. The transistor layout and pin shapes can still differ, giving the two inputs **different delays to the output**.

In Figure 11, two signals reach an AND gate at 90 ps and 70 ps. The delay from pin A to the output is 18 ps, and from pin B it is 10 ps. Keep both input arrival times fixed and calculate the output arrival along each path.

- **Before the swap**, the path through A gives 90 + 18 = 108 ps. The path through B gives 70 + 10 = 80 ps.
- **After the swap**, the later signal goes to B, giving 90 + 10 = 100 ps. The earlier signal goes to A, giving 70 + 18 = 88 ps.

The earlier signal incurs 8 ps of extra delay, yet 88 ps is still earlier than 100 ps. The latest output arrival moves from 108 ps to 100 ps, **saving 8 ps**.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/pin-swap.svg" alt="The late signal moves from AND input A to B. The calculated output arrival drops from 108 to 100 ps." width="540" height="465">
<figcaption>Figure 11. Add each arc delay to its input arrival and compare the larger sum before and after the swap. In a real layout, wire lengths and pin capacitances can change, so recalculate the input arrival times too.</figcaption>
</figure>

A multiplexer has a different constraint. Its select signal chooses which data input reaches the output. Swapping the select pin with a data pin changes which signal makes that decision. Check the supplied equivalence information and the [validator][legality] before exchanging pins.

### Why placing a buffer can make a wire faster

The first buffer in the sensor example bought us time by adding a gate delay. If all the other delays stayed the same, adding a gate would always slow the path. Follow the charging current on a long wire, though. Without a buffer the driver has to charge even the far end through the resistance of the whole wire.

When the input rises to 1, the buffer **draws charge from its power supply to drive the outgoing wire**. The original driver now charges only the first segment and the buffer input. **The signal arrives sooner if the wire delay saved exceeds the buffer delay and any extra delay from the change in load.**

To estimate the **load** C<sub>L</sub> on a driver, add the capacitances of the wire and all the receiving pins. A common unit is the femtofarad (fF). **Fanout** counts the receiving pins. Two nets with the same fanout can have very different loads if one wire is much longer.

In Figure 12, a larger load increases both **delay** and **slew**. Delay measures how long an input change takes to reach the output. Slew measures how long a single waveform takes to rise or fall between two voltage thresholds.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/slew-load.svg" alt="Rising input and output waveforms with a light and a heavy load. Delay spans the two 50% crossings, and slew spans 10% to 90% of the output." width="540" height="583">
<figcaption>Figure 12. Here, delay spans the 50% crossings on two waveforms. Slew spans the 10% and 90% crossings on the output alone. The voltage thresholds come from the Liberty file that describes the cell and can differ between libraries.</figcaption>
</figure>

For each arc, the **Liberty** file tabulates delay as a function of input slew and output load. A separate table gives output slew. Account for the wire and you have the input slew at the next cell. This is why changing one load can alter the delay of the next gate too.

<details class="ispd-proof" markdown="1">
<summary>How does the 50% line in Figure 12 differ from transistor VT?</summary>

**50% is a voltage chosen for timing measurements.** On a 0.8 V supply, mark when a signal crosses 0.4 V. If the input crosses at 10 ps and the output at 35 ps, the delay is 25 ps. If that same output takes 30 ps to rise from 0.08 V to 0.72 V, its 10-90% slew is 30 ps.

**VT is a property of the transistor.** Keep the timing measurement convention fixed when comparing two cells with different VT values.

</details>

<details class="ispd-proof" markdown="1">
<summary>Reading a Liberty table as a function</summary>

Sum the capacitances of the receiving pins j and the wire. The function f<sub>arc</sub> is a table lookup for a particular arc and output direction (rising or falling). Here s<sub>in</sub> means input slew. It has a different meaning from clock skew s in Section 3.

$$
\begin{aligned}
C_L&\simeq C_{\rm wire}+\sum_j C_{\mathrm{pin},j},\\
d_{\rm cell}&=f_{\rm arc}(s_{\rm in}, C_L).
\end{aligned}
$$

</details>

Why can splitting the wire save time? In Figure 13 each zigzag represents **resistance (R)**, which limits current, and each pair of parallel lines represents **capacitance (C)** that needs charging. For a uniform wire, the **wire’s own delay** scales with the product RC. Doubling the length doubles both R and C, quadrupling the delay.

A midpoint buffer drives the second half separately. Each segment is half as long and contributes a quarter of the original wire delay. Together they contribute 1/4 + 1/4 = 1/2. On a wire with 60 ps of delay that saves 30 ps. Even if the buffer and the change in load add 20 ps, the signal still arrives **10 ps earlier**.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/wire-rc.svg" alt="Distributed wire RC without a buffer, with a midpoint buffer and with a buffer one quarter of the way along the wire." width="540" height="536">
<figcaption>Figure 13. Square the length of each separately driven segment before adding the wire delays. The midpoint minimizes this sum for one buffer. The drawing omits buffer delay and pin loads.</figcaption>
</figure>

Could a buffer also **delay** an early signal as in [Figure 1D](#first-edge)? Yes. On a shorter wire with 24 ps of delay, halving the delay saves only 12 ps. If the buffer and load change still cost 20 ps, the signal arrives 8 ps later.

<figure class="ispd-plot" id="buffer-delay">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/buffer-delay.svg" alt="With a midpoint buffer the long wire goes from 60 to 50 ps, while the short wire goes from 24 to 32 ps." width="540" height="424">
<figcaption>Figure 13A. Blue shows wire delay. Each half of the buffered wire contributes a quarter of the original delay. Adding the 20&nbsp;ps in brown gives 15 + 20 + 15 = 50&nbsp;ps above and 6 + 20 + 6 = 32&nbsp;ps below.</figcaption>
</figure>

Keep the original wire delay at 60 ps and the buffer and load overhead at 20 ps. Slide the buffer from the midpoint toward one end. Once the wire saves less than 20 ps, the signal arrives later. The quantity corresponding to b in [Section 3](#timing) is the **change in total delay**, not the 20 ps overhead.

{% include interactive/article-lab.html id="ispd-buffer" %}

<details class="ispd-proof" markdown="1">
<summary>Elmore delay - What if the midpoint is blocked?</summary>

If the only free site is a quarter of the way along, **5/8** of the original wire delay remains. The midpoint would leave **1/2**, but the available site still saves 3/8.

Consider a uniform wire of length ℓ with resistance r and capacitance c per unit length. The wire’s own contribution to **Elmore delay**, a first-order estimate of RC delay, is r c ℓ² / 2. A buffer at the midpoint gives two independently driven halves. Each contributes r c ℓ² / 8, for a total of **r c ℓ² / 4**. If the only legal site is a quarter of the way along, the segments have lengths ℓ/4 and 3ℓ/4. Their total becomes **5 r c ℓ² / 16**.

For a quick comparison, square and add the length fractions. The two positions give (1/4)² + (3/4)² = 5/8 and (1/2)² + (1/2)² = 1/2.

</details>

If a path fails setup and there is no room for a buffer, try a faster cell that fits in the same place. Consider a two-input NAND gate in the contest’s [ASAP7 library][asap7]. Hold the input slew at 15 ps and the output load at 4.32 fF. With B high, a falling A makes Y rise. Lowering VT cuts the delay of this transition by **about 5.34 ps under slow conditions and 2.12 ps under fast conditions**. If setup is tightest at the slow corner and hold at the fast corner, the two checks draw on different entries.

<details class="ispd-proof" markdown="1">
<summary>Lab - How many picoseconds does one ASAP7 NAND swap buy?</summary>

Find `NAND2x2_ASAP7_75t_R` and `NAND2x2_ASAP7_75t_L` in the [equivalent cell list][cell-groups]. Both are two-input NAND gates with the same nominal drive strength. One has regular threshold voltage (RVT), the other low threshold voltage (LVT). A NAND outputs zero only when both inputs are one. Hold B at one and let A fall from one to zero. Output Y rises. Look for **cell_rise** on the timing arc whose `related_pin` is A. The nearby `rise_transition` table describes the slew of the rising output.

Open the [ASAP7 NLDM libraries][nldm] whose names contain `SIMPLE_RVT_SS` and `SIMPLE_LVT_SS`. NLDM stands for nonlinear delay model. In the filenames, `SS` denotes the slow corner and `FF` the fast one. Check the template for the variable order, here input slew in ps followed by output capacitance in fF. Read the indices on the arc itself when they override the template. A 15 ps input slew and 4.32 fF load sit halfway between 10 and 20 ps and halfway between 2.88 and 5.76 fF. Bilinear interpolation at the center amounts to averaging the four corners of the rectangle.

| Input slew | RVT, 2.88 fF | RVT, 5.76 fF | LVT, 2.88 fF | LVT, 5.76 fF |
|---|---:|---:|---:|---:|
| 10 ps | 21.4107 | 30.8339 | 17.2274 | 24.7196 |
| 20 ps | 24.9434 | 34.3372 | 20.3672 | 27.8371 |
{: .ispd-matrix }

All table entries are in ps. At the slow SS corner the estimated delay goes from 27.8813 to 22.5378 ps, a **5.3435 ps** saving. Repeat the calculation at the same slew and load in the files containing `SIMPLE_RVT_FF` and `SIMPLE_LVT_FF`. The estimate goes from about 15.0301 to 12.9096 ps, a **2.1205 ps** saving. With all other delays fixed, setup gains about 5.3 ps at SS and hold loses about 2.1 ps at FF. A short path through the same arc and transition also loses about 5.3 ps of hold margin at SS. Check hold at every corner. Real input slew differs between corners, and a change in input capacitance requires updating the upstream driver first.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/nand-grid.svg" alt="Two NAND2 delay tables bracket the midpoint at 15 ps input slew and 4.32 fF output load, with B held high." width="540" height="580">
<figcaption>Figure 14. With B high, a falling A makes Y rise. The query lies halfway between the rows and the columns of each SS table, so all four entries have equal weight.</figcaption>
</figure>

</details>

Now try delaying just one branch as proposed in [Section 3](#timing). Figure 15 uses a different circuit from Figure 3. The output `U/Y` of cell U drives both input `F/D` of flip-flop F and input `G/A` of logic gate G. Data reaches F/D too early for hold. The path through G/A has little setup margin, so delaying the signal before it branches could cause that path to fail setup.

Place the buffer on the F/D branch alone. **The signal can now reach G/A sooner even though its connection to U is unchanged.** U no longer has to charge the input of F directly.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/branch.svg" alt="Before the edit U drives F and G on one net. After the edit a noninverting buffer drives F on a new net, leaving G connected to U." width="540" height="438">
<figcaption>Figure 15. U/Y still drives G/A. F/D now sees the output of the buffer. Even though G has the same driver, its arrival time can change because the load on n₁ changed.</figcaption>
</figure>

Initially U drives 15 fF of wire plus 8 fF for F and 2 fF for G, or 25 fF. After the split, U sees 9 fF of wire, 2 fF for G and 3 fF for the buffer input, or just 14 fF. An earlier arrival at G/A helps setup on that path but could cause a new hold violation downstream of G.

<figure class="ispd-plot" id="branch-load">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/branch-load.svg" alt="The load on U falls from 25 to 14 fF. The buffer drives another 14 fF. Its input adds 3 fF to the combined load." width="540" height="440">
<figcaption>Figure 15A. Each bar shows the load charged by the cell on the left. Total wire capacitance in gray stays at 9 + 6 = 15&nbsp;fF. The buffer takes over the 8&nbsp;fF at F/D in green. Its own input adds 3&nbsp;fF in brown to the load on U.</figcaption>
</figure>

Does the lighter load on U save power? **The two nets together draw 12% more switching power than the original net.** The 8 fF at F and the 6 fF of wire still need charging. The buffer does that work now, and U has an extra 3 fF to charge at the buffer input. The two outputs together charge 14 + 6 + 8 = 28 fF. At the same voltage and number of charges per second, **switching power** scales with capacitance. The increase is **28 / 25 − 1 = 12%**.

That percentage applies only to these two nets. The chip’s **dynamic power** also includes switching power on other nets and power consumed inside each cell as its transistors switch. Even when a signal stays constant, a small current can flow, producing **leakage power**.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/cell-power.svg" alt="A capacitor charges from VDD during a rising transition. A small current can still reach ground while the output stays high." width="540" height="532">
<figcaption>Figure 16. During a transition the supply charges the load. Once the voltage settles, leakage can continue. The two equivalent circuits isolate these contributions for one output.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>Estimating switching power and leakage</summary>

Let α count the average number of 0-to-1 transitions per cycle, f the clock frequency and V<sub>DD</sub> the supply voltage. Charging the load once draws approximately C<sub>L</sub>V<sub>DD</sub>² of energy from the supply. Multiply by αf charges per second to obtain power. For leakage, multiply the supply voltage by the leakage current I<sub>leak</sub>.

Suppose a signal alternates between 0 and 1 on successive cycles at 0.8 V and 1.25 GHz. The sequence 0 → 1 → 0 draws charge from the supply once in two cycles, so α = 1/2. At 25 fF the average switching power is 0.5 × 25 × 0.8² × 1.25 = **10 µW**. If both nets follow the same pattern, their combined 28 fF draws **11.2 µW**. Using fF and GHz gives the factor 10⁻¹⁵ × 10⁹ = 10⁻⁶ for microwatts.

$$
\begin{aligned}
P_{\rm switch}&\simeq \alpha C_L V_{DD}^2 f,\\
P_{\rm leak}&\simeq V_{DD} I_{\rm leak}.
\end{aligned}
$$

</details>

### Which buffer gives the better PPA trade-off?
{: #ppa }

**Choose the small buffer for F/D in Figure 15.** Assume the earliest and latest arrivals at F/D are the same as the [Section 3 lab](#timing). At a period of 800 ps (1.25 GHz) and skew of 40 ps, setup slack is +30 ps and hold slack is −10 ps. Suppose the earliest and latest arrivals shift by the same amount. We need at least 10 ps of extra delay to meet hold and can afford at most 30 ps before setup fails. If the small buffer adds 20 ps of path delay and the stronger one adds 8 ps, including load and wiring changes, only the small one fits that range.

**PPA** stands for **power, performance and area**. How much performance does one faster path buy? Suppose the small buffer leaves 10 ps of setup slack at F/D. That path alone could tolerate reducing the clock period from 800 to 790 ps. If another path on the same clock has just 3 ps of setup slack, **the period must be at least 797 ps**. Speeding up F/D again leaves that bound unchanged.

Frequency is the reciprocal of the period. **One cycle every 800 ps** gives 1.25 billion cycles per second, or 1.25 GHz. With the same work per cycle, a shorter period increases throughput. It also charges the same loads more often, raising switching power even at fixed voltage and activity per cycle. The contest fixes the periods, so we look for opportunities to save power while meeting setup and hold at the specified rates.

<details class="ispd-proof" markdown="1">
<summary>Why does slowing the clock leave a hold violation in place?</summary>

In the [single-cycle model from Section 3](#timing), s is clock skew. The data delay ranges from *d*<sub>min</sub> to *d*<sub>max</sub>. Reserve *U*<sub>s</sub> before the next edge for setup and *U*<sub>h</sub> after the current edge for hold. Requiring both slacks to be at least zero gives these bounds.

$$
\begin{aligned}
\text{Setup}\quad & T \ge d_{\max}+U_s-s,\\
\text{Hold}\quad & d_{\min}\ge s+U_h.
\end{aligned}
$$

For each path on the same clock, the right-hand side of the setup inequality gives the shortest period that path can tolerate. The largest of these values sets the minimum clock period. Speeding up a different path leaves this limit unchanged. T is absent from the hold inequality, so lengthening the period cannot fix a hold violation.

</details>

Figure 17 compares timing, load and placement space for the two alternatives. The stronger buffer charges the load at F/D more quickly, which makes it harder to meet hold in this example.

<figure class="ispd-plot" id="ispd-ppa-tradeoff">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/ppa-tradeoff.svg" alt="The two-site buffer leaves 10 ps of both setup and hold slack. The four-site buffer leaves 22 ps of setup slack but misses hold by 2 ps. Their combined net loads are 28 and 30 fF respectively." width="540" height="602">
<figcaption>Figure 17. Only the small buffer keeps both slacks at or above zero in the upper plot. The lower bars add the loads on the original and new nets. Brown squares count the sites occupied by each buffer.</figcaption>
</figure>

- **Performance.** The small buffer leaves 10 ps for each check. The stronger one leaves 30 − 8 = 22 ps for setup but fails hold by 2 ps. Here it pays to spend 20 ps of the original 30 ps of setup margin to meet hold.
- **Power.** The small buffer gives the 28 fF total calculated above. If the stronger buffer has 5 fF of input capacitance instead of 3 fF, the total reaches 30 fF. Relative to the original 25 fF, switching power on these connections rises 12% with the small buffer and 20% with the stronger one at the same voltage and activity.
- **Area.** Suppose the small and large buffers have the same height and occupy two and four sites respectively. The chip has a fixed size, so the larger one leaves two fewer sites free. When space is tight, moving neighboring cells can change wire lengths and timing on other paths.

We can also use spare setup margin to reduce power and area. A smaller cell can save area and reduce the upstream load. A higher-VT cell with the same footprint can reduce leakage. In either case, recheck paths through the edited cell and paths that share its upstream driver, just as we checked the branch through G/A after buffering F/D in Figure 15.

<details class="ispd-proof" markdown="1">
<summary>From a drawn branch to a legal pair of files</summary>

1. Read the driver, every load, directions, signal type and cell status from a design database. Resolve hierarchy and escaped names using the parser. A dot inside a name need not denote a new pin.
2. Check that the selected connection belongs to a data net. Verify that the candidate master is allowed and the buffer has a legal orientation, site and width. Record the original connectivity before the change.
3. For Figure 15, disconnect only F/D. Connect the buffer input to n₁. Put the buffer output and F/D on a fresh n₂. The input of G remains on n₁. With inverters, count the parity on every affected route.
4. Find a legal location in the row. A rectangle that looks blank may contain a blockage or be narrower than the footprint. Check site alignment, row orientation, power rails, overlap and displacement after legalization.
5. Write the DEF and Verilog from the same state. Read both back. Require the expected driver and load set for every affected net and preserve the original logical source at every protected data input. A Boolean proof alone will not catch a moved clock sink.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/polarity.svg" alt="With one inverter before the fork and one on the F branch, F gets X and G gets its complement. Moving both to the F branch preserves X at both loads." width="540" height="442">
<figcaption>Figure 18. Two inverters in the circuit can still leave one load inverted. Trace the path to G in each drawing. It crosses one inverter above and none below.</figcaption>
</figure>

</details>

### What must stay fixed?

Find room for the buffer in the cell placement region (**core**) of the chip (**die**). Avoid large predesigned blocks (**macros**) and areas reserved against placement (**blockages**). Die and core boundaries, I/O pins, macros, blockages, power network, routing resources and protected objects are fixed.

If F in Figure 15 is a protected register, distinguish the clock input from the data input. Preserve the entire clock tree, including cell types, locations, connections and receiving pins (**clock sinks**). At the data input the [checker traces the logical source and polarity][protected]. This lets a permitted repeater deliver the same bit to the unchanged register.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/legal-site.svg" alt="A three-site buffer overlaps U4 in row 2 but fits at sites 4 through 6 in row 3, clear of the fixed clock cell and blockage." width="540" height="514">
<figcaption>Figure 19. This separate placement example uses a three-site buffer. It overlaps U4 in the second row but fits in three consecutive sites in the third. Check the row orientation and power rails as well.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>Check a replacement master against the contest restrictions</summary>

The [destination check][blocked] excludes newly inserted or changed masters matching `*x1p*_ASAP7*`, `*xp*_ASAP7*`, `SDF*` or `ICG*`. An approved group alone does not override that test. The input can already contain such cells. Do not treat the list as an instruction to delete them. Gate cloning and general logic restructuring are [outside the allowed transformations][cloning].

</details>

**Decide which edits to make with your own algorithm.** The organizers [allow][clarify] OpenROAD infrastructure such as OpenDB, OpenSTA, global routing, parasitic estimation and detailed placement for legalization. The organizers use **Resizer** to produce a reference design. Contestants may not invoke its optimizer, directly or indirectly, through Tcl, Python bindings or C++ wrappers. That includes calls to `repair_design` and `repair_timing`. Returning the untouched input or replaying a stored solution for each design is also prohibited.

Suppose we have found two adjacent sites for the small buffer in Figure 17 and verified its connections. How much of the 10 ps of hold margin at F/D will survive a change in voltage or temperature?

## 5. One layout, three or six timing scenes
{: #scenes }

**A path with 10 ps of margin can miss hold by 2 ps.** Why would that happen with the circuit in [Figure 17](#ispd-ppa-tradeoff) unchanged? Manufacturing variations affect the electrical properties of nominally identical transistors. Even on a single chip, the time a gate takes to charge a load depends on supply voltage and temperature. STA uses delays for a particular combination of process, voltage and temperature (PVT). Each such combination is a **corner**.

The [library list][libraries] pairs **BC** (best case) with fast `FF` files, **TC** (typical case) with `TT` and **WC** (worst case) with slow `SS`. In the NAND example in Section 4 the same swap saves 2.12 ps at BC and 5.34 ps at WC.

Suppose the **+10 ps of hold slack** in Figure 17 came from TC. As in [Figure 1D](#first-edge), take the launch edge as time zero. The receiver samples a 0 at 40 ps and needs it for another 35 ps, so F/D must stay low **through 75 ps**. At TC it rises at 75 + 10 = 85 ps. For this example keep the 75 ps boundary fixed and vary only the data arrival time.

<figure class="ispd-plot" id="corner-arrivals">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/corner-arrivals.svg" alt="The same F/D pin rises at 73 ps in BC, 85 ps in TC and 93 ps in WC. Only the BC transition precedes the 75 ps boundary." width="540" height="386">
<figcaption>Figure 19A. Each row zooms in on the same input near 75&nbsp;ps at a different corner. F/D must stay low until the dashed line. It rises 2&nbsp;ps too soon at BC, with 10&nbsp;ps to spare at TC and 18&nbsp;ps at WC.</figcaption>
</figure>

If the data that arrived at 85 ps in TC arrives 12 ps earlier in BC, hold slack falls to 73 − 75 = **−2 ps**. The “best” corner for cell speed can be the hardest for hold. In a real analysis, clock tree delays and flip-flop requirements can change too. Recompute the boundary at each corner.

Suppose the path also includes the [Section 4](#moves) NAND. Changing it from RVT to LVT saves about 2.12 ps at BC and 5.34 ps at WC under the load and slew conditions used there. Assume a saving of 3.50 ps at TC. We have **one circuit**: if we replace the NAND, we must evaluate the replacement at all three corners. Compare the cells with the hold boundary at 75 ps, then at 83 ps. At TC the transition moves from 85 ps to 81.50 ps. Which boundary does it cross?

{% include interactive/article-lab.html id="ispd-corners" %}

Even at the same voltage and temperature, the clocks and paths to check depend on what the chip is doing. Each way of operating the chip is a **mode**. Pair one corner with one mode to get a **scene**. Three corners in normal operation (functional mode) give three scenes. Scan designs add a test mode at each corner, bringing the total to six.

In the table below, AES and AES scan are separate designs. **All scenes of a given design use the same DEF and Verilog netlist.** We cannot add a buffer for BC alone.

The [six public cases][bench] use the same standard cell library from [ASAP7][asap7], a research kit that models a 7 nm process. The 7.5-track designation describes cell height in units of routing pitch, the spacing between neighboring wiring tracks. The [contest description, §5][rules] lists the number of cell instances and utilization, the fraction of placement space they occupy. Read the periods in BC / TC / WC order.

| Case | Instances | Utilization | Hold uncertainty (ps) | Periods (ps) |
|---|---:|---:|---:|---|
| `aes` | 15,343 | 50% | 55 | 248 / 308 / 429 |
| `aes/scan` | 15,362 | 50% | 55 | 248 / 308 / 429 |
| `jpeg` | 56,061 | 65% | 35 | 407 / 550 / 770 |
| `jpeg/scan` | 56,199 | 65% | 35 | 407 / 550 / 770 |
| `nyuzi` | 337,874 | 55% | 50 | 787 / 1,012 / 1,444 |
| `coralnpu` | 1,300,007 | 70% | 50 | 1,358 / 1,850 / 2,779 |
{: .ispd-rows }

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/corners.svg" alt="The public AES clock has periods of 248 ps at BC, 308 ps at TC and 429 ps at WC, plotted to the same scale." width="540" height="348">
<figcaption>Figure 20. The intervals between rising edges come from the public AES constraints. Compare both the cell delays and the clock period when moving across corners.</figcaption>
</figure>

In the first row, AES has 248 ps between rising edges at BC and 429 ps at WC. BC has faster cells but also 181 ps less time per cycle. To find the larger setup margin, compare the path delay with the deadline at each corner. Check both setup and hold in every scene.

Where does the **75 ps** limit in Figure 19A come from? The receiving clock edge arrives at 40 ps and the example flip-flop needs another **35 ps** of hold time. We assumed no clock uncertainty. The **55 ps** in the AES row is a separate allowance for uncertainty in the relative clock arrivals, not the flip-flop’s hold time.

The **hold uncertainty** in the table and the **10 ps scoring tolerance** enter at different stages. A common shift of the same clock edge cancels in the arrival-time difference. For AES, STA adds 55 ps to the hold requirement it reads from the cell library. The public designs specify 0 ps for setup and 35-55 ps for hold. The scorer then applies the 10 ps tolerance to the resulting **hold WNS** to determine the penalty. Adding that 10 ps to the circuit’s timing constraint would understate slack by 10 ps.

### What scan changes

To test a manufactured chip, we need to load known bits into internal registers and read back the results. There are too few external pins to access every register directly. In a **scan** design, each scan register has its usual data input D and a serial input SI. Both paths are physically present. Selecting SI during testing lets the registers pass bits from one to the next in a **scan chain**.

1. **Shift in.** A selector (multiplexer) at each register chooses SI. Each clock edge advances the test pattern by one position.
2. **Capture.** Select the usual data input D and store the result from the logic under test.
3. **Shift out.** Select SI again and clock the stored bits out for comparison with the expected result.

During shifting, one register feeds the next register in the scan chain, not necessarily its nearest physical neighbor, as in [Figure 1C](#two-samples). The short path bypasses gates used in normal operation. With the same clock skew, fresh data can now arrive too early.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/scan-chain.svg" alt="A scan multiplexer selects a path through logic at D or the short connection from the previous register at SI." width="540" height="538">
<figcaption>Figure 21. Follow the highlighted connection in each mode. In shift mode the new bit can reach the next register after very little data delay, making hold especially sensitive to skew.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>What goes wrong if a 1 advances two positions in a single shift?</summary>

Take three registers A, B and C in that order. Start with three zeros and feed 1, 0, 0 into A. At each edge B samples the previous A and C samples the previous B.

| Shift | Input | A B C |
|---|---:|---|
| Start | - | `000` |
| First | 1 | `100` |
| Second | 0 | `010` |
| Third | 0 | `001` |
{: .ispd-compact }

Suppose B samples the new A on the first edge, giving `110`. Two correct shifts then give `011` and `001`. The final state matches the table, so what did we lose? Look at **the bit read out of C just before the third edge**. After the second shift, C should hold a 0 as in the table. Here it holds a 1. The new 1 has replaced the 0 originally held by A. A hold violation makes this error possible.

Slowing the test clock postpones the next edge. The race between A sending a new bit and B reading the previous one happens on the same edge. A longer period alone leaves hold slack unchanged if the skew and data delay stay fixed.

</details>

Each [scan design][scan] has four chains, with 562 scan flip-flops in total on AES and 4,325 on JPEG. The **Synopsys Design Constraints (SDC)** files specify which paths to check in each mode.

- With `scan_enable=0`, timing excludes paths ending at SI.
- With `scan_enable=1`, the test clock shifts the bits and the test SDC excludes functional paths ending at D.

For example, `BC` and `BC_test` share the same fast corner. Compare them to see whether data arrives too early at a register’s D input in normal operation or at its SI input during shifting.

How do the two modes affect the score? In a scan design, **hold counts in all six scenes**. Setup, power and **electrical rule checking (ERC)** count only in the three functional scenes. ERC checks limits on transition time (slew), load capacitance and the number of inputs driven by one output (fanout).

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/scan.svg" alt="Functional scenes each have weight one third for setup, power and ERC. All six scenes each have one sixth for hold." width="540" height="421">
<figcaption>Figure 22. Provisional weights for a scan design. A test scene with zero setup weight still contributes to hold. In a functional-only design, all four columns have weight 1/3 per corner.</figcaption>
</figure>

Suppose the unweighted hold penalty is 0.30 in one functional scene. In a functional-only design it costs 0.30 / 3 = 0.10 points. In a scan design it costs 0.30 / 6 = 0.05. Add a 0.60 penalty in one test scene and the combined cost is (0.30 + 0.60) / 6 = **0.15 points**. Analyzing only the functional mode would miss that second penalty.

<details class="ispd-proof" markdown="1">
<summary>How to read the input directory without guessing units</summary>

| File | Look for |
|---|---|
| `benchmark.json`, `geometry.json` | Top module, technology and geometry. Check the evaluated periods against the SDC, especially if generation periods also appear. |
| `input.def`, `input.v` | Instance locations, orientation, nets and ports in DEF and their matching logical connections in Verilog. |
| Technology and cell LEF | Library Exchange Format (LEF) files describe tracks, layers, sites, cell outlines, obstructions and pin geometry. Liberty supplies electrical timing, power and logic models. |
| `mcmm.tcl`, `sdc/` | Active scenes, clock definitions, propagated clocks, case analysis, uncertainties and exceptions. |
| `rc.tcl` or platform RC | Per-corner wire parameters. Nyuzi scales capacitance by 0.9 / 1 / 1.1. |
| `macros/` | Additional LEF and Liberty for the hard macros on Nyuzi and Coral NPU. |

Load the standard-cell Liberty files (ps, fF) before the macro files (ns, pF). [The first Liberty file sets OpenSTA's units][units]. An SDC `set_units` cannot repair a reversed order here. Macro slew uses 20-80% thresholds and standard cells use 10-90%. Let the timer convert between them.

Read each exception in its mode. Nyuzi and Coral NPU exclude hold checks starting at input ports or ending at hard-macro inputs. The AES scan test mode excludes hold paths starting at input ports. Do not turn those into blanket setup exceptions. Scan-chain metadata can help with diagnostics, but the evaluator reads the circuit and its constraints.

</details>

We now know how much weight each scene carries. To see where the penalty itself comes from, let’s convert a timing violation in picoseconds into points.

## 6. How much is one picosecond worth?
{: #score }

**A 1 ps improvement in hold WNS can earn about 0.03333 points or zero.** Consider one of the three scenes in a functional-only design and isolate its hold WNS term. Going from −12 to −11 ps earns points. Going from −9 to −8 ps earns none. The difference comes from the 10 ps allowance. Only the excess counts against the score.

At −12 ps the excess is 2 ps. At −11 ps it is 1 ps. Divide the 1 ps reduction by the 10 ps allowance and apply the [scene weight][config] of 1/3 to get (1 / 10) × (1 / 3) ≈ 0.03333 points. Both −9 and −8 ps are within the allowance, so there is no penalty to recover.

The scan design in the previous section divides the hold weight evenly among six scenes. Moving from −12 to −11 ps in just one of them earns half as much, (1 / 10) × (1 / 6) ≈ **0.01667 points**. Both estimates omit a small correction in the denominator.

In these calculations **1 ps is the improvement in the scene’s WNS**. Improving one endpoint by 1 ps may achieve less. Back in the three-scene design, suppose the two worst hold slacks in a scene are −12 and −11.8 ps. Improve the first to −11 ps and the second now sets WNS. The change from −12 to −11.8 ps earns only 0.2 / 10 / 3 ≈ **0.00667 points**. TNS improves by the full 1 ps, but the TNS penalty depends on its own allowance, discussed below.

For setup WNS the denominator comes from **the original timing deficit**. If WNS was −200 ps, recovering 1 ps eliminates 1 / 200 of that deficit. With a scene weight of 1/3 the gain is about **0.00167 points**. The table shows which comparison to look for in the [scoring code][scorer] and its [configuration][config].

| Quantity | Compared with |
|---|---|
| Setup, dynamic power, leakage, electrical violations | The released unoptimized case, `baseline.csv` |
| Hold and overflow | Absolute tolerance or threshold |
| Average displacement | The organizers’ optimized result, `resizer.csv` |
| Tool and total-flow runtime | The two reference times in `runtimes.json` |

Read the subscripts in the equations as labels on three reports. B is the original design (`baseline.csv`), X is the legal candidate (`summary.csv`) and R is the organizers’ Resizer reference (`resizer.csv`). The [weights][config] are **provisional as of December 14, 2026**.

Weight the setup and power contributions from each functional scene and add them to get P<sub>PPA</sub>. Subtract four terms to get **Q₀, the score excluding runtime**. H accounts for hold, E for electrical rule violations, D for average cell displacement and O for routing overflow (demand beyond available capacity). Subtract the runtime term to get the full score Q. Higher is better for both scores.

$$
\begin{aligned}
Q_0 &= P_{\rm PPA}-H-E-D-O,\\
Q &= Q_0-R_{\rm time}.
\end{aligned}
$$

Watch the signs. H and O are always zero or positive. E, D and the runtime term can each turn negative when the candidate beats the corresponding benchmark. Subtracting a negative term raises the score.

### Setup and power

Look at setup WNS in the same scene before and after an edit. Keep the negative sign and use ns. One nanosecond (ns) is 1,000 ps, so a slack of −50 ps becomes −0.05 ns. With no violation, record zero. Now compare two designs that both recover 50 ps.

- From −0.20 to −0.15 ns, we recover 50 ps out of 200 ps. That earns about 0.25 points before scene weighting.
- From −1.00 to −0.95 ns, we recover the same 50 ps out of 1,000 ps. That earns about 0.05 points.

Compute the fraction recovered for setup TNS the same way. Add the WNS and TNS fractions, then apply a weight of 1/3 per functional scene. Take particular care with scenes that originally passed setup. A zero deficit leaves just the correction of 0.000001 ns in the denominator. One small violation can then cause a large loss in both terms.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/normalization.svg" alt="A 50 ps improvement removes one quarter of a 200 ps deficit but only one twentieth of a 1,000 ps deficit." width="540" height="345">
<figcaption>Figure 23. Both green segments have the same length. The original deficit sets the denominator, so the first gain is about five times the second before weighting.</figcaption>
</figure>

The [evaluator][power-metrics] records **switching power across all nets plus internal cell power** in `dynamic_power_w`. The 12% increase on the two nets in [Section 4](#ppa) alone cannot tell us the percentage change in this column.

For dynamic and leakage power separately, divide the savings by the original power and multiply by 0.05. The three functional scene weights add up to 1. Cutting either kind of power by 10% in all three scenes therefore earns 0.05 × 0.10 = 0.005 points. An increase gives negative savings and costs points.

<details class="ispd-proof" markdown="1">
<summary>How the scorer combines setup and power</summary>

Let x be setup WNS or TNS in ns. The gain g compares the candidate value x<sub>X</sub> with the original x<sub>B</sub>. The scorer adds a small constant ε<sub>t</sub> (epsilon) **inside** the absolute value in the denominator. Keep full precision until the end. For example, if setup WNS in a functional scene with weight 1/3 falls from 0 to −1 ps, the WNS term alone costs 0.001 / 0.000001 / 3 ≈ **333.33 points**. The same violation also enters TNS.

$$
\begin{aligned}
g(x)&=\frac{x_X-x_B}{|x_B+\epsilon_t|},\\
\epsilon_t&=10^{-6}\ {\rm ns}.
\end{aligned}
$$

For either power measurement p, p★ is the fractional reduction. In functional scene c, G<sub>c</sub> and P<sub>c</sub> are the setup and power contributions before weighting. Sum over the set F of functional scenes with w<sub>c</sub> = 1/3 each.

$$
\begin{aligned}
p^\star&=\frac{p_B-p_X}{p_B},\\
G_c&=g(\mathrm{WNS}_c)+g(\mathrm{TNS}_c).
\end{aligned}
$$

$$
\begin{aligned}
P_{\rm PPA}&=\sum_{c\in F}w_c(G_c+P_c),\\
P_c&=0.05(p^\star_{\rm dyn,c}+p^\star_{\rm leak,c}).
\end{aligned}
$$

</details>

The contest measures performance through improvements in setup WNS and TNS at the specified clock periods. In [Figure 17](#ispd-ppa-tradeoff), replacing the small buffer with the stronger one raises setup slack at F/D from +10 to +22 ps. If all other endpoints stay unchanged, **the extra 12 ps earn zero setup points**. Both slacks were already nonnegative.

The evaluator records area in `summary.csv`. The current score gives area no separate weight, but fitting a wider cell can displace neighbors or cause routing overflow, adding costs through D and O.

### Hold has two independent thresholds

Each scene has two independent hold allowances. The largest deficit (the magnitude of WNS) has a **10 ps** allowance. The sum of all deficits (the magnitude of TNS) has a **1 ns = 1,000 ps** allowance. Only the excess in each term counts. Being within one allowance still leaves the other to check.
{: #hold-limits }

In [Figure 17](#ispd-ppa-tradeoff) the stronger buffer caused a 2 ps hold violation at F/D. In [Figure 19A](#corner-arrivals) the smaller buffer at BC produced the same deficit. If F/D is the only failing endpoint in its scene, the largest deficit and the total are both 2 ps in either example. Both fit within their allowances, so **the hold penalty is zero**.

If the initial −10 ps in the [Section 3 experiment](#timing) is the worst slack in its scene, it lands exactly on the WNS threshold and incurs no WNS penalty. The TNS penalty still depends on how many other endpoints fail and by how much.

Suppose 50 endpoints each miss hold by 12 ps and every other endpoint passes. Hold WNS is −12 ps and hold TNS is 50 × (−12 ps) = −600 ps. In a three-scene design, here is what this scene costs.

- **WNS.** The worst deficit of 0.012 ns exceeds 0.010 ns by 0.002 ns. Divide the excess by the tolerance plus 0.000001 ns. That gives 0.002 / 0.010001 ≈ 0.200 points. Apply the scene weight of 1/3 to get about 0.06666 points.
- **TNS.** The total deficit of 0.60 ns stays within 1 ns. This term costs zero.

Fix one endpoint and the other 49 still have −12 ps, so the WNS penalty stays the same. Improving **all 50** to −9 ps clears that penalty. Improving them further to −2 ps earns no more WNS points.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/cost.svg" alt="The hold WNS penalty is zero through 10 ps and increases linearly beyond it. At 12 ps it is approximately 0.2 before weighting." width="540" height="424">
<figcaption>Figure 24. In a three-scene design, each 1&nbsp;ps reduction in the portion of the worst deficit above 10&nbsp;ps earns about 0.03333 points if that endpoint stays worst. Inside the tolerance the slope is zero.</figcaption>
</figure>

The reverse can also happen. If 200 endpoints each have −6 ps of hold slack, WNS is within tolerance but TNS is 200 × (−6 ps) = −1.2 ns. **Only TNS exceeds its allowance**, by 0.2 ns. With three scenes, this one costs about 0.2 / 3 = **0.06667 points**.

<figure class="ispd-plot" id="hold-distribution">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/hold-distribution.svg" alt="Fifty 12 ps misses have a peak of 12 ps and a sum of 600 ps. Two hundred 6 ps misses peak at 6 ps but sum to 1,200 ps. Only WNS costs points above, only TNS below." width="540" height="530">
<figcaption>Figure 24A. Each vertical bar represents ten endpoints with identical deficits. The tallest bar gives the magnitude of WNS. The horizontal bar shows the magnitude of TNS. Red marks the excess above 10&nbsp;ps in the top example and 1,000&nbsp;ps in the bottom one.</figcaption>
</figure>

The two penalties are almost identical, yet they call for different fixes. In the top example **all 50 endpoints** need at least 2 ps of relief each. In the bottom example the **total** must fall by 200 ps. Saving 1 ps at each of 200 endpoints works just as well as saving 5 ps at each of 40, assuming no other slack gets worse.

Take the upper example and spend exactly **100 ps** of improvement. Compare fixing 10 ps at each of ten endpoints with fixing 2 ps at all fifty. Both leave TNS at −500 ps. Which endpoints explain why only the first choice still costs points?

{% include interactive/article-lab.html id="ispd-hold-budget" %}

A negative slack still fails the timing check. A team doing chip signoff would need to resolve it even if the contest charged nothing.

<details class="ispd-proof" markdown="1">
<summary>How to compute the hold penalty across scenes</summary>

Use the signed hold WNS or TNS in ns for x. Its deficit is −x. Subtract the tolerance τ and keep only positive excess, written [z]₊ = max(0, z). The denominator includes ε<sub>t</sub> = 0.000001 ns. H<sub>c</sub> adds the two penalties in scene c. Its weight v<sub>c</sub> is 1/3 for three scenes or 1/6 for six.

$$
h(x,\tau)=\frac{[-x-\tau]_+}{\tau+\epsilon_t}.
$$

$$
\begin{aligned}
H &= \sum_c v_c H_c,\\
H_c &= h(\mathrm{WNS}^{h}_c,0.01)\\
    &\quad +h(\mathrm{TNS}^{h}_c,1).
\end{aligned}
$$

</details>

<details class="ispd-proof" markdown="1">
<summary>Complete the calculation with ERC, displacement, overflow and runtime</summary>

For each scene and electrical rule j, sum the excess over the limit at each violating pin to get e. Two designs can have the same number of violating pins but very different sums. The three limits are maximum slew (ps), capacitance (fF) and fanout (counts). The corresponding epsilons are 0.001, 0.000001 and 0.000001. The scorer uses the same scene weights as setup.

$$
E=0.1\sum_c w_c\sum_{j}
 \frac{e_{X,c,j}-e_{B,c,j}}{e_{B,c,j}+\epsilon_j}.
$$

Increasing total slew excess from zero to 1 ps in one functional scene would cost 0.1 × 1 / 0.001 / 3 ≈ 33.33 points. A single electrical violation can wipe out a promising timing gain.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/slew-excess.svg" alt="At a 50 ps slew limit, pins A, B and C exceed the limit by 0.6, 0 and 0.4 ps, for a total of 1 ps." width="540" height="405">
<figcaption>Figure 25. Assume a 50&nbsp;ps limit for these three pins. B has 0.5&nbsp;ps to spare, but only the red excesses at A and C enter the sum.</figcaption>
</figure>

Displacement is the mean Manhattan distance (absolute horizontal movement plus absolute vertical movement) in µm over the original movable cells that remain in the edited design. New buffers have no original coordinates.

In D, the bar over d means the average displacement. For routing, let o be the excess demand over capacity. O adds the penalties for the maximum overflow at any one resource and the total across all resources. Both thresholds θ are currently zero. The positive part [z]₊ = max(0, z) discards any unused allowance, and the denominator is at least one.

$$
\begin{aligned}
D&=0.05\frac{\bar d_X-\bar d_R}{\bar d_R+10^{-6}},\\
O&=\sum_{j\in\{\max,\rm total\}}
\frac{[o_j-\theta_j]_+}{\max(1,\theta_j+10^{-6})}.
\end{aligned}
$$

D and O apply once per design. If one resource exceeds its capacity by one unit and all others stay within capacity, both the maximum and the total are one, costing two points. When average displacement falls below the reference, D is negative. Subtracting it increases the score.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/physical-cost.svg" alt="A cell moves 2 µm horizontally. At a separate routing crossing four wires compete for three tracks." width="540" height="367">
<figcaption>Figure 26. The move contributes 2&nbsp;µm before averaging. If the red wire is the only excess demand in the design, maximum and total overflow are both one.</figcaption>
</figure>

Tool time t measures the contestant process. Flow time f includes that process, validation and evaluation. Each is compared with its own positive reference time.

$$
\begin{aligned}
R_{\rm time}&=0.05\left(\frac{t_X}{t_R}-1\right)\\
&\quad+0.05\left(\frac{f_X}{f_R}-1\right).
\end{aligned}
$$

If routing takes longer even though the tool runs just as fast, only the flow term increases. The organizers plan to remeasure the reference times on the official machine.

</details>

### When does a faster path cost points?

Consider two hypothetical AES candidates that both pass the legality checks. The one with the faster data path earns 0.024 more points for setup, loses 0.003 on power and incurs an extra ERC penalty of 0.002. If hold and all other terms stay the same, its lead before runtime is **ΔQ₀ = 0.024 − 0.003 − 0.002 = +0.019**.

Suppose the edit adds 10 seconds to the tool run and nothing else slows down. The whole flow takes 10 seconds longer too, since it includes the tool. Each time term has a coefficient of 0.05. Using the [AES reference times][times], the cost is 0.05 × (10 / 83.357 + 10 / 255.5233) ≈ 0.00796. The candidate still leads by **0.0110 points**.

Now suppose the faster path also pushes hold WNS from −9 to −11 ps in one corner. TNS stays within tolerance. Only 1 ps of that 2 ps regression falls beyond the 10 ps allowance. In ns, the added WNS penalty is 0.001 / 0.010001 / 3 ≈ 0.03333 points. Even before runtime the lead has turned into a loss, 0.019 − 0.03333 ≈ −0.01433. Including runtime brings the difference to **−0.0223 points**.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/score-swing.svg" alt="The example score change shrinks from +0.0190 to +0.0110 with runtime and turns negative at −0.0223 with hold." width="540" height="377">
<figcaption>Figure 27. The first two bars assume equal hold penalties and show the lead before and after runtime costs. The last bar includes both runtime and a change in hold WNS from −9 to −11&nbsp;ps. Just 1&nbsp;ps beyond the allowance reverses the ranking.</figcaption>
</figure>

## 7. Where the points come from on AES
{: #public-data }

In [Section 6](#score), one endpoint just 1 ps over the hold limit reversed the ranking. Yet **seven hold violations at BC in the public AES reference cost zero points**. The largest deficit is 0.7747 ps, below 10 ps. All seven together add up to 2.786 ps, well below 1,000 ps. Both values fall within the [Section 6 allowances](#hold-limits).

Compare the **BC row** in the [original `baseline.csv`][aesb] and the [Resizer reference `resizer.csv`][aesr]. The first three rows below come from the reports, with WNS converted to ps and both timing values rounded. The last two rows give the penalties calculated from the unrounded values, including the BC weight of 1/3.

| BC hold | Input | Reference |
|---|---:|---:|
| Violations | 195 | 7 |
| WNS (ps) | −18.5681 | −0.7747 |
| TNS (ns) | −1.379746 | −0.002786 |
| WNS penalty | 0.285576 | 0 |
| TNS penalty | 0.126582 | 0 |
{: .ispd-hold }

The input exceeds both limits and loses **0.412158 points at BC alone**. The single largest deficit determines the WNS penalty of 0.285576 points. The TNS calculation includes that same deficit in the sum over all 195 failing endpoints, costing another 0.126582 points.

<details class="ispd-proof" markdown="1">
<summary>Convert units and apply the BC weight to get 0.412158 points</summary>

1. Convert WNS to ns. Since 1 ns = 1,000 ps, −18.56813 ps becomes −0.01856813 ns. TNS is already in ns.
2. Subtract each tolerance from the corresponding deficit. WNS exceeds its limit by 0.00856813 ns and TNS by 0.37974643 ns.
3. Divide each excess by its tolerance plus 0.000001 ns. Weight each term by 1/3 because BC is one of three scenes. The total is the BC contribution to H.

$$
\begin{aligned}
v_{\rm BC}H_{\rm BC}
&=\frac{1}{3}\frac{0.01856813-0.010}{0.010001}\\
&\quad+\frac{1}{3}\frac{1.37974643-1}{1.000001}\\
&\simeq 0.412158.
\end{aligned}
$$

</details>

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/aes-hold.svg" alt="In the public AES BC scene the input exceeds both hold limits. The reference reaches only 7.75% of the WNS limit and 0.28% of the TNS limit." width="540" height="369">
<figcaption>Figure 28. The dashed line marks 10&nbsp;ps for WNS and 1&nbsp;ns for TNS. Seven endpoints still fail hold in R, yet neither bar crosses its threshold.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>Check the AES hold penalties in Python</summary>

Run this in Python 3.6 or later. The WNS and TNS lines show the excess in ns followed by the weighted penalty. To check the reference, replace the first argument in each call with `-0.0007747` and `-0.002786` respectively, using the rounded table values in ns. Both penalties should be zero.

```python
# One BC scene out of three. Times in ns.
weight = 1 / 3

def hold(slack, limit):
    excess = max(0.0, -slack - limit)
    cost = weight * excess / (limit + 1e-6)
    return excess, cost

w, wc = hold(-0.01856813, 0.010)
t, tc = hold(-1.37974643, 1.000)
print(f"WNS  {w:.8f} ns  {wc:.6f} pt")
print(f"TNS  {t:.8f} ns  {tc:.6f} pt")
print(f"BC total         {wc + tc:.6f} pt")
```

Expected output for the input design

```text
WNS  0.00856813 ns  0.285576 pt
TNS  0.37974643 ns  0.126582 pt
BC total         0.412158 pt
```

</details>

**Neither the input nor the reference incurs a hold penalty at TC or WC.** Convert the deficits in the other two rows of the [input][aesb] and [reference][aesr] to ps to see why.

- **TC** goes from 109 failing endpoints to 95. The largest deficit falls from 7.7336 to 5.0452 ps and the total from 226.772 to 200.604 ps.
- **WC** goes from 47 failing endpoints to 44. The largest deficit falls from 3.8552 to 3.8536 ps and the total from 68.113 to 65.934 ps.

Both corners started within the 10 ps and 1,000 ps allowances. BC therefore accounts for the entire input hold penalty, **H(B) = 0.412158**, while the reference has **H(R) = 0**. The same pin can fail at several corners. Adding 7 + 95 + 44 on the reference therefore counts violations across corners, potentially counting a given pin more than once.

Use the same two files to see how much the reference gains on setup and gives back on power. Start with **setup WNS in the WC row**. It improves from −0.444280 to −0.261485 ns. Recovering 0.182795 ns of the original 0.444280 ns earns about 0.182795 / 0.444280 × 1/3 ≈ 0.13715 points. TNS improves from −65.486745 to −42.256623 ns, adding 0.11824 points. That gives about 0.25539 setup points at WC and 0.61574 across WC, BC and TC.

For power, look at the **BC row**. Dynamic power rises from 0.250 to 0.307 W, about 23%. Leakage rises from 24.3 to 46.9 µW, about 93%. Multiply each unrounded fractional increase by the power coefficient of 0.05 and the BC weight of 1/3. The losses are about 0.00380 and 0.01550 points respectively. Leakage costs more points despite the much smaller increase in watts because it nearly doubles relative to its own starting value.

Across all three corners the reference gains 0.6157 points on setup and loses 0.0577 on power. That gives **P<sub>PPA</sub> = 0.6157 − 0.0577 ≈ +0.5580**.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/aes.svg" alt="The AES reference earns about 0.6157 setup points and 0.0333 from reduced electrical violations while losing 0.0577 to power." width="540" height="432">
<figcaption>Figure 29. Using the public reference as candidate X gives Q₀ = 0.591343. Hold is within tolerance, overflow is zero and displacement equals its reference value. The negative ERC penalty adds to the score.</figcaption>
</figure>

The extra 0.0333 points in Figure 29 come from WC. All 79 pins that exceeded the slew limit now pass, bringing the total excess from about 1,565.054 ps to zero. A 100% reduction with an ERC coefficient of 0.1 and a WC weight of 1/3 gives −E ≈ +0.0333. That brings **the reference score before runtime, Q₀(R),** to 0.5580 + 0.0333 ≈ **0.5913**.

Setup, power and ERC all measure changes from the input. If every term used that convention, the input would score zero and the reference score would also be the improvement.

Does that mean the reference beats the input by 0.5913 points? **The gain is 0.953508 points** because the input itself scores below zero. Its setup, power and ERC terms all measure changes from itself and give zero. It has no overflow either. But hold costs it 0.412158 points. Displacement uses the reference as its benchmark, and the input cells have never moved. That makes D negative, so subtracting it adds about 0.049993 points.

<details class="ispd-proof" markdown="1">
<summary>Reproduce 0.591343 and 0.049993 from the unrounded CSV values</summary>

The [scoring formula][scorer] gives the following contributions after scene weighting. Each column is added to the score. The last column is positive because it includes the minus sign on the penalty E.

| Corner | Setup | Power | −E |
|---|---:|---:|---:|
| BC | +0.149153 | −0.019301 | 0 |
| TC | +0.211192 | −0.019088 | 0 |
| WC | +0.255391 | −0.019337 | +0.033333 |
| Sum | +0.615736 | −0.057726 | +0.033333 |
{: .ispd-contributions }

The columns add up to 0.615736 − 0.057726 + 0.033333 ≈ **0.591343 points**. The reference has zero H, D and O.

The input has zero average displacement and the reference `average_displacement_um` is about 0.00724798 µm. This gives the input a contribution of −D(B) = 0.05 × 0.00724798 / (0.00724798 + 0.000001) ≈ **0.049993 points**.

</details>

- Original circuit, Q₀(B) ≈ 0.049993 − 0.412158 = **−0.362165**.
- Gain from B to R, Q₀(R) − Q₀(B) ≈ 0.591343 − (−0.362165) = **0.953508**.

Subtracting the input score already credits the 0.412158 points recovered on hold. Adding them to the reference score as well would count the same improvement twice.

<details class="ispd-proof" markdown="1">
<summary>Does the gap add up if we compare one term at a time?</summary>

Going from the input to the reference changes the score in three ways.

- Setup, power and ERC contribute a net **+0.591343 points**.
- Eliminating the input hold penalty recovers **+0.412158 points**.
- Giving up the input’s displacement advantage costs **0.049993 points**.

The total is 0.591343 + 0.412158 − 0.049993 = **0.953508 points**. Comparing the two scores accounts for both the hold penalty recovered and the displacement advantage lost.

</details>

**Can a negative score still beat the input?** Yes. A hypothetical candidate X scoring −0.262165 is **0.10 points ahead** of the input at −0.362165. Divide the gain by the 0.953508 points separating the input from the reference. That closes about **10.5%** of the gap.

<figure class="ispd-plot" id="reference-gap">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/reference-gap.svg" alt="Before runtime costs, the input scores −0.362165, a hypothetical trial scores −0.262165 and the reference scores +0.591343. The trial is still negative but lies to the right of the input." width="540" height="404">
<figcaption>Figure 29A. The green segment shows how far X has moved from the input B toward the reference R. Reaching R closes 100% of the gap. Beating R takes the fraction above 100%.</figcaption>
</figure>

### What limits each of the six designs?
{: #the-six-cases-tell-different-stories }

On the AES input, WNS accounts for **0.285576 / 0.412158 ≈ 69.3%** of the hold penalty. Fixing one endpoint may recover only part of that amount because another endpoint can set the new WNS. Should we start with the worst path on every design? On JPEG, most of the penalty comes from the accumulated deficit, TNS. On the two scan designs, the first place to look is test mode.

The table compares the [public results][references] across designs. H(B) and H(R) are the points **lost to hold** on the input and reference. G(R) gives the points the reference **gains on setup**, already weighted by scene.
{: #design-costs }

Q₀(R) includes power and all the remaining terms except runtime. For this calculation we set tool time and flow time to their respective reference values so that the runtime term is zero. The last column shows the points lost when one extra second of tool time also adds one second to the flow.

| Case | H(B) | H(R) | G(R) | Q₀(R) | Δcost / s |
|---|---:|---:|---:|---:|---:|
| AES | 0.4122 | 0 | 0.6157 | 0.5913 | 0.0007955 |
| AES scan | 5.2810 | 0.8584 | 0.6223 | −0.2581 | 0.0004834 |
| JPEG | 1.3946 | 0 | 0.7542 | 0.7735 | 0.0004648 |
| JPEG scan | 12.9677 | 0.1754 | 0.7520 | 0.6952 | 0.0001918 |
| Nyuzi | 247.7076 | 6.8010 | 0.5965 | −6.0508 | 0.0000256 |
| Coral NPU | 373.5708 | 1.8767 | 0.6194 | −1.2489 | 0.0000035 |
{: .ispd-rows }

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/six-cases.svg" alt="Hold penalty remaining as a percentage of the input ranges from zero on functional AES and JPEG to 16.25% on AES scan." width="540" height="439">
<figcaption>Figure 30. Divide each reference penalty by its own input penalty. Coral NPU retains only about 0.5%, but that small fraction still costs roughly 1.88 points.</figcaption>
</figure>

On AES, eliminating the input hold penalty would recover 0.4122 points if nothing else changed. On AES scan even the reference loses 0.8584 points to hold. These differences help decide which paths to inspect first.

1. **Compare the two worst slacks on AES and the total deficit on JPEG.** A close second on AES limits the WNS gain from fixing just the worst endpoint. On JPEG the largest BC deficit is about 10.215 ps, barely above the allowance, but the total is about 5.162 ns. Fixing the worst endpoint alone would leave most of the TNS penalty intact.
2. **Diagnose scan by mode.** In the AES and JPEG scan designs, the entire input hold penalty comes from the three test scenes. The BC test scene alone costs JPEG scan about 8.797 points. Improving functional setup can leave scan hold unchanged.
3. **Check the scale of the deficit on Coral NPU.** BC hold TNS is about −814 ns against a 1 ns allowance. Even a gain of hundreds of points can leave Q₀ negative. A handful of paths tells us little about how much of that deficit we can recover. Before examining a large set of paths, estimate memory needs and try reading endpoints one at a time, keeping only promising candidates in memory.

## 8. Reproduce the public results and run AES locally
{: #run }

The table in [Section 7](#public-data) shows 195 BC hold violations in the original AES design. The published summary gives us enough information to calculate the penalty. To see which gates a signal passed through and how early it arrived, we need a path report. Choose how far you want to go.

- **With Python alone**, follow the arithmetic in four worked examples.
- **With Git and Python**, use the six-row exercise below to calculate scores excluding runtime for all six designs from the organizers’ CSV files.
- **With Docker and the public files**, evaluate the original AES design to generate detailed path reports. You can also [practice reading one in Section 9](#path-ledger) without installing any tools.

<details class="ispd-proof" markdown="1">
<summary>Which shell do I use, and where do the results go?</summary>

A terminal is the window where you type. A shell reads and runs the commands. Type `pwd` to print the current directory and `ls` to list its contents. The shell substitutes the full path of the current directory for `$PWD`.

1. After running all the commands in the download step below, type `ls` in `ispd27-work`. You should see `ISPD27-Contest`, `solution` and `runs`.
2. Start `docker run` from there as shown below. A shell inside the container takes over **the same terminal window**. Now `pwd` should print `/work/ISPD27-Contest` and `ls /work` should show those three directories again.
3. If the evaluator writes `/work/runs/session.abc123/input/summary.csv`, you can open `ispd27-work/runs/session.abc123/input/summary.csv` on your computer. Both paths point to one file. Typing `exit` leaves the file in place but ends the shell and discards its variables.

</details>

### Four experiments with Python alone
{: #examples }

Save [worked_examples.py]({{ site.baseurl }}/assets/code/ispd-2027/worked_examples.py) and open a terminal in the directory where you saved it. You'll need Python 3.8 or later and no extra packages.

```bash
python3 worked_examples.py
```

Read `20 10 10 True` in the first example from left to right. Adding 20 ps to the path in [Section 3](#timing) leaves 10 ps of setup slack and 10 ps of hold slack. The final `True` means both checks pass.

The second example uses public AES measurements embedded in the script to compute the original design’s BC hold penalty of about **0.412158 points**. The last two examples preview the path calculation in Section 9 and the comparison of two edits in Section 10. Only the second example uses measured AES values.

### Get the public files

Use Git to fetch the public files. The long string after `checkout` identifies the [revision used in Section 7][snapshot]. Check that `rev-parse` prints the same string. The `-C` option applies only to that Git command, so your shell stays in `ispd27-work`.

Start in a terminal on your computer (the **host**). Set aside `solution` for your own code and `runs` for the results. The Docker instructions later in this section assume a Linux x86-64 host.

```bash
mkdir ispd27-work && cd ispd27-work
git clone https://github.com/ABKGroup/ISPD27-Contest.git
git -C ISPD27-Contest checkout --detach d8c5a39b0ca15f7b7cd516db3e1ab536946695d0
git -C ISPD27-Contest rev-parse HEAD
mkdir solution runs
```

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/local-flow.svg" alt="The host workspace maps to /work in the container. The optional Python script, contest checkout, solution and run directories share that tree." width="540" height="439">
<figcaption>Figure 31. The host and container see the same files. Leave <code>solution/</code> empty for the baseline run. Later it holds your optimizer and the local <code>run.sh</code>. The optional Python check reads the public CSVs. Each evaluation writes to a fresh directory under <code>/work/runs</code>.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>Reproduce the six rows with Python before starting Docker</summary>

With Python 3 installed on the host, save [inspect_reference.py]({{ site.baseurl }}/assets/code/ispd-2027/inspect_reference.py) in `ispd27-work` alongside `ISPD27-Contest`. Run the next line from `ispd27-work`, including the parentheses. They limit the directory change to this one step, leaving your shell ready for Docker.

```bash
(cd ISPD27-Contest && python3 -B ../inspect_reference.py --details)
```

In the AES row, `input-H` should read 0.4122. That is the original hold penalty of 0.412158 rounded to four decimal places. The reference score excluding runtime, `ref-Q0`, should match 0.5913 in Section 7. The detailed output also gives the original score Q₀(B) and the difference Q₀(R) − Q₀(B).

The script’s `ERC` column reports the penalty E. For AES, `ERC` = −0.0333 means the contribution −E in [Section 7](#public-data) is +0.0333.

The script imports `read_summary` and `calculate` from the checked-out `evaluator/score.py`. It scores the original and reference designs in memory against the same baseline, leaving the public files unchanged. This verifies the arithmetic. Measuring a submission score also requires a timed run.

If the values differ, check the Git revision, scoring weights, scene names and units. In particular, `aes` and `aes/scan` have separate reference directories.

</details>

### Run the original AES circuit

A Docker **image** packages the tools and their dependencies. A **container** is a running instance of that environment. In the host terminal, run these commands from `ispd27-work`. The final command opens a shell inside the container.

The `-v` option makes the host’s current directory available at `/work` in the container. The `-w` option starts the shell in `/work/ISPD27-Contest`. On exit, `--rm` removes the container. Files under `/work` persist on the host, including changes to the checkout, so save new results separately in `/work/runs`.

```bash
docker pull udxs/ispd27:v2
docker image inspect udxs/ispd27:v2 --format '{% raw %}{{json .RepoDigests}}{% endraw %}'
docker run --rm -it -v "$PWD:/work" -w /work/ISPD27-Contest udxs/ispd27:v2
```

Record the digest printed by `docker image inspect` with the Git revision. The tag `v2` could point to a different image later. Check the [current repository][contest] before submission. The [container guide][docker] also covers Apptainer and its writable overlay.

**Stay in the container shell from here on.** First check that all four tools resolve to paths, OpenROAD prints a version, and both filesystems have space and free inodes. Each new file needs an inode even when plenty of bytes are free. If the [entrypoint][entry] sets `OPENROAD_EXE` to a missing file, the `if` block selects the installed binary as discussed in [issue 3][issue3].

```bash
cd /work/ISPD27-Contest
command -v openroad yosys kepler-formal python3
if ! test -x "$OPENROAD_EXE"; then
  export OPENROAD_EXE="$(command -v openroad)"
fi
"$OPENROAD_EXE" -version
df -h /work /tmp
df -i /work /tmp
```

Stop here if a tool is missing or space or inodes are running low. Otherwise, `mktemp` creates a fresh results directory and the shell saves its path in `root`. **Keep the path printed by `printf` so you can resume later.** This run of `eval.sh` evaluates the unchanged AES input.

```bash
root=$(mktemp -d /work/runs/session.XXXXXX)
printf 'Session directory: %s\n' "$root"
bash evaluator/eval.sh aes "$root/input"
head -4 "$root/input/summary.csv"
```

After a successful evaluation, `head -4` prints the header and one row for each of the three functional scenes. Match each row by corner to the [published CSV][aesb]. Compare WNS and TNS, including their signs, and the counts of failing endpoints. Check the clock periods in `$root/input/final_timing/clocks.tsv`. The unchanged input tests the environment. A contest submission must change the design.

Read three kinds of files under `$root/input`, in order.

- Start with `summary.csv` to see **which conditions produced violations**. WNS and TNS are in ns.
- Open `final_timing/endpoints.tsv` to find **which pins failed and by how much**. Slack here is in ps. CSV files separate columns with commas, TSV files with tabs.
- Use the `.rpt` files in the same directory to trace **how much time each segment added on the way to a pin**.

Once you see 195 hold violations in the BC row, continue to [Section 9](#optimizer) in the same shell. To resume in a new container, mount the same directory at `/work` and rerun the tool checks above, including the check that sets `OPENROAD_EXE`. Instead of calling `mktemp` again, set `root=/work/runs/session.XXXXXX` using the six characters at the end of your saved path.

So far `eval.sh` has evaluated only the original design. No optimizer has run yet, so the CSV’s `runtime_s` field alone cannot give you a full score. The [launcher in Section 9.3](#timed-run) measures both the time to run the optimizer and the total time through verification.

<details class="ispd-proof" markdown="1">
<summary>What if the inputs end in .gz?</summary>

The functional AES and JPEG inputs are already unpacked. For compressed cases, unpack the two input files once and keep the originals. For example, run `gunzip -k benchmarks/jpeg/scan/input.def.gz benchmarks/jpeg/scan/input.v.gz` for JPEG scan.

</details>

## 9. From an AES timing report to the first cell change
{: #optimizer }

We’ll use the [original AES reports from Section 8](#run) twice. First, verify the [195 BC hold violations](#public-data) and calculate how early the worst path arrives. Then pick a cell to speed up a late WC path. **A short path through the same cell can get faster too.** The original BC hold results give us a baseline for detecting that side effect.

### 9.1 From 195 endpoints to one path

The [final timing reports][tcl] include `endpoints.tsv`, which gives the worst reported slack for each endpoint, scene and check. Keep rows with `BC` in column 1 and `hold` in column 2. Count the negative values in column 5, take their minimum for WNS and sum them for TNS. Divide the two results by 1,000 to convert ps to ns for comparison with the CSV.

Record the two endpoints with the least slack. After a fix at the first, the second can set WNS. Keep the pin names so you can track what changes.

**The same count can hide a different set of failures.** In the small circuit in Figure 31A, G and H initially fail hold. After the edit, H passes, F starts failing and G loses another 1 ps of slack. Two pins still fail, even though WNS and TNS both improve.

<figure class="ispd-plot" id="endpoint-rows">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/endpoint-rows.svg" alt="The failing BC hold pins change from G and H to F and G. WNS rises from −12 to −7 ps and TNS from −18 to −8 ps." width="540" height="448">
<figcaption>Figure 31A. Match the three D pins by name. The worst violation moves from H to G, and WNS improves from −12&nbsp;ps to −7&nbsp;ps. The shortfalls of 1&nbsp;ps at F and 7&nbsp;ps at G give a new TNS of −8&nbsp;ps.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>Python exercise - Find new failures even when the rows change order</summary>

Both dictionaries pair pin names with BC hold slack in ps. The second lists the pins in a different order. Compare the sets of failing pins. `new - old` gives new failures, `old - new` gives fixes and `old & new` gives pins that failed both times.

```python
before = {"F/D": 1, "G/D": -6, "H/D": -12}
after = {"G/D": -7, "F/D": -1, "H/D": 2}
assert before.keys() == after.keys()

def failing(report):
    return {pin for pin, slack in report.items() if slack < 0}

old, new = failing(before), failing(after)
print("New", sorted(new - old))
print("Fixed", sorted(old - new))
print("Still failing", sorted(old & new))
for report in (before, after):
    losses = [min(0, value) for value in report.values()]
    print("WNS", min(losses), "TNS", sum(losses), "ps")
```

```text
New ['F/D']
Fixed ['H/D']
Still failing ['G/D']
WNS -12 TNS -18 ps
WNS -7 TNS -8 ps
```

Delete `H/D` from the second dictionary and the assertion stops the comparison. A missing row gives no evidence that the endpoint now passes. Check that both reports cover the same endpoints, scene and check type.

</details>

Back in AES, collect the original BC hold results. Keep this table to match pins against the modified design in Section 9.3.

<details class="ispd-proof" markdown="1">
<summary>Terminal exercise - Count violations and find the two endpoints with the worst hold slack</summary>

In the container shell from Section 8, make sure `$root` points to the original session directory. The `awk` command reads one tab-separated row at a time. Fields `$3`, `$4` and `$5` give the endpoint, startpoint and slack. It prints the totals and the two rows with the least slack. The last two commands display the first 70 lines of the hold and setup reports, respectively.

```bash
timing="$root/input/final_timing"
cat "$timing/clocks.tsv"
head -n 3 "$timing/endpoints.tsv"
awk -F '\t' '
  $1 == "BC" && $2 == "hold" && $5 < 0 {
    v = $5 + 0
    total += v
    n++
    if (n == 1 || v < worst) {
      second = worst
      row2 = row1
      worst = v
      row1 = $0
    } else if (n == 2 || v < second) {
      second = v
      row2 = $0
    }
  }
  END {
    printf "%d endpoints, WNS %.6f ns, TNS %.6f ns\n", n, worst/1000, total/1000
    if (n >= 1) print row1
    if (n >= 2) print row2
  }
' "$timing/endpoints.tsv"
head -n 70 "$timing/BC_min_paths.rpt"
head -n 70 "$timing/WC_max_paths.rpt"
```

</details>

The [public AES baseline][aesb] gives **195 endpoints, WNS ≈ −0.018568 ns and TNS ≈ −1.379746 ns**. The endpoint report is a cross-check. The evaluator obtains WNS and TNS directly from the timing engine. Its endpoint query has a per-group cap of one million paths. On a large design, check coverage before interpreting a difference in sums.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/timing-report.svg" alt="Filtering columns 1, 2 and 5 for negative BC hold slack gives 195 endpoints. Their minimum and sum convert from ps to ns." width="540" height="434">
<figcaption>Figure 32. The two branches reproduce the public AES figures to the precision shown. Sum the original values before rounding, then compare the result with the evaluator’s summary.</figcaption>
</figure>

The figures above show six decimal places in ns. Convert the BC hold WNS from the [original CSV][aesb] to ps before rounding and you get about **−18.56813 ps**. With clock arrivals and the hold requirement fixed, there are two useful delay targets for this path.

- **To clear this path’s hold violation**, delay its earliest arrival by about 18.56813 ps to reach zero slack.
- **To bring this path within the WNS tolerance**, cover just the excess beyond 10 ps, about **8.56813 ps**. Adding 8.57 ps, for example, leaves about −9.99813 ps of slack. The path still fails hold but lies within the scoring tolerance.

These targets apply to one path. If another path to the same D or to a different endpoint still has slack below −10 ps, the scene still incurs a WNS penalty. For TNS, count only the worst slack at each failing endpoint. Near either limit, decide using the unrounded report values.

Open the two [OpenSTA][sta] reports under `$root/input/final_timing` to locate a segment you could change.

- **`BC_min_paths.rpt`** traces early arrivals under fast conditions. To investigate **where to add delay**, follow a path to one of the 195 hold violations we just counted.
- **`WC_max_paths.rpt`** traces late arrivals under slow conditions. We use this report in [Section 9.2](#vt-step) to choose **where to reduce delay**.

In `BC_min_paths.rpt` compare `Endpoint:` and `Startpoint:` with columns 3 and 4 of the row with the worst slack. The header may name a register, so also check the pins along the path and its final slack. Read past line 70 if necessary. The [evaluator][tcl] requests at most 20 paths per group in the detailed report. Ties and truncation can change which path appears.

Read `Delay` as **time spent on one segment** and `Time` as **arrival time up to that point**. Sum only the increments from the launch register’s clock-to-Q through the receiving D to get the data delay. Add the launch clock arrival once to get the data arrival time. Summing the `Time` column would count earlier segments several times.

The saved `.rpt` files omit the input pins of intermediate cells. Each output’s `Delay` therefore combines the incoming wire and the cell. **You can check their sum in the saved report, but you cannot recover the two terms from that row alone.** The detailed example below shows what an extra input row would tell us. Generating one requires a separate OpenROAD timing session, not just the shell left after `eval.sh`.

Figures 33 and 33A use hand calculations rather than AES measurements. Figure 33 keeps the total delay from [Figure 7](#ispd-slack-window) but uses one buffer and two wires instead of tracing the gates in [Figure 6](#timing). The 80 ps clock-to-Q delay and those three increments give a **data delay of 770 ps**. Adding the 100 ps launch time gives an **arrival time of 870 ps**.

<figure class="ispd-plot" id="path-ledger">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/path-ledger.svg" alt="Clock reaches L at 100 ps. The path reaches L/Q, U/A, U/Y and R/D at 180, 290, 610 and 870 ps." width="540" height="490">
<figcaption>Figure 33. The two blue wires contribute 110 and 260&nbsp;ps. The green gate contributes 320&nbsp;ps. Include the 80&nbsp;ps from the launch clock pin to Q to recover the 770&nbsp;ps data delay.</figcaption>
</figure>

For example, the signal reaches `U/A` at 290 ps. Crossing the cell to `U/Y` takes 320 ps, so the row for `U/Y` reads `Delay` = 320 ps and `Time` = 290 + 320 = 610 ps. The wire to `R/D` adds 260 ps. Without the `U/A` row, the default report gives a `Delay` of 110 + 320 = 430 ps at `U/Y`.

$$
\begin{aligned}
A_D &= 100+(80+110+320+260)\\
    &= 870\ \mathrm{ps},\\
S_{\rm setup} &= 900-870=+30\ \mathrm{ps}.
\end{aligned}
$$

Where does the 900 ps deadline come from? The current clock edge reaches R at 140 ps. The **next edge** arrives one period later at 800 + 140 = 940 ps. With a setup time of 40 ps, D must settle by 900 ps. A signal arriving at 870 ps has 30 ps to spare.

<details class="ispd-proof" markdown="1">
<summary>Rebuild the running total with Python</summary>

```python
arrival = 100
for pin, delay in [("L/Q", 80), ("U/A", 110), ("U/Y", 320), ("R/D", 260)]:
    arrival += delay
    print(pin, delay, arrival)
print("Setup slack", 900 - arrival, "ps")
```

```text
L/Q 80 180
U/A 110 290
U/Y 320 610
R/D 260 870
Setup slack 30 ps
```

Try replacing 320 with 300. If every other increment stays fixed, setup slack rises to 50 ps. A real replacement can also change the load at the input and the edge shape at the output. Both can affect neighboring increments.

</details>

**Hold protects the value sampled on the current edge.** On the [65 ps path in Figure 1D](#first-edge), the left CK rises at 100 ps. Clock-to-Q takes 25 ps and Q to D takes 40 ps, so new data reaches D at **165 ps**. The right CK rises at 140 ps, requiring the old value at D through 140 + 35 = **175 ps**. An early arrival is a failure, so subtract the end of the hold window from the arrival time. Hold slack is 165 − 175 = **−10 ps**.

<figure class="ispd-plot" id="hold-ledger">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/hold-ledger.svg" alt="The data arrives at 100 + 25 + 40 = 165 ps. The hold limit is 140 + 35 = 175 ps. The gap is 10 ps." width="540" height="440">
<figcaption>Figure 33A. Both bars start at the same source edge. The upper bar includes 25&nbsp;ps from the left CK to Q and 40&nbsp;ps from Q to the right D. The lower bar extends 35&nbsp;ps past the arrival of the right CK.</figcaption>
</figure>

Add 20 ps to the data path alone. The new data arrives at 185 ps, giving 185 − 175 = **+10 ps** of hold slack. [Figure 1C](#two-samples) measures time from the rising edge at the left CK, so it shows the same arrival as 185 − 100 = 85 ps.

<details class="ispd-proof" markdown="1">
<summary>Optional: show the input pins in an initialized OpenROAD session</summary>

Run the Tcl commands below **inside an initialized OpenROAD session** with the design, libraries, modes, scenes, SDC, propagated clocks and routed RC loaded. Adding `input_pins` to `-fields` separates the wire and cell increments. If you only have the saved reports, use the combined delay and continue to Section 9.2.

Tcl is the command language used to drive OpenROAD here. The `foreach` loops visit each scene and check, requesting late paths with `max` and early paths with `min`. The [evaluation Tcl][tcl] shows how the evaluator generates its reports.

```tcl
foreach scene {BC TC WC} {
    foreach kind {max min} {
        report_checks -scenes $scene -path_delay $kind \
            -group_path_count 10 -endpoint_path_count 1 \
            -format full_clock_expanded -digits 6 \
            -fields {slew capacitance fanout input_pins}
    }
}
```

On scan inputs, add `BC_test TC_test WC_test` to the list. Use these steps for each endpoint.

1. Check the clock period, the two edge times and the uncertainty. Retain the original report units.
2. Walk the data path. A cell arc moves from an input pin to an output pin on the same instance. A net arc moves to a pin of another instance. Compare incremental delay with cumulative arrival time. Account for clock-to-Q once.
3. Identify the driver and load pin for a large wire increment. Record total fanout and load. For a large cell increment, inspect both the incoming transition and the driven load.
4. Recalculate slack from the final arrival and required times. Repeat in the other corners. The input that determines the earliest or latest arrival can change.

This command requests at most ten paths per group and one per endpoint. To inspect **a second path to the same D** as in [Section 10](#rank-edits), raise `-endpoint_path_count` to at least 2 and allow enough paths with `-group_path_count`. A short list is useful for tracing paths. Computing TNS or counting new violations requires complete endpoint results.

</details>

### 9.2 Try one threshold-voltage change

We can now identify a late path. The next step is to **decide which cell to change**. The Python examples only do arithmetic and the evaluator checks the design it receives, so `solution` is still empty. This section walks through the decisions your own optimizer will need to make.
{: #vt-step }

Pick a path that **fails setup at WC**. Try a faster, lower-VT cell with the same footprint so it fits in the original site. Other paths through that cell may be close to failing hold at BC. Check them before accepting the swap.

Choose a path with negative setup slack in `WC_max_paths.rpt`. Find the combinational cells on that path with eligible replacements. Test them in order of estimated delay savings on this path, largest first. Break ties by full instance name.

The two paths below are **a worked example, not measured AES paths**. Consider two paths to S and H through the NAND in Figure 34. Suppose the swap from [Section 4](#moves) saves 5.34 ps at WC and 2.12 ps at BC, with all other increments fixed. WC setup slack at S becomes **−4 + 5.34 = +1.34 ps**, so S passes. If H starts with just 1 ps of BC hold slack, it ends up at **1 − 2.12 = −1.12 ps**, a new violation.

If H had started with 3 ps, it would have 0.88 ps left. With these rounded delays the crossover is 2.12 ps. A slack of −1.12 ps is within the WNS tolerance on its own but adds 1.12 ps to the total shortfall. Record new violations separately from the hold penalty.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/vt-trial.svg" alt="One NAND swap changes WC setup slack at S from −4 to +1.34 ps and BC hold slack at H from +1 to −1.12 ps." width="540" height="508">
<figcaption>Figure 34. Open circles mark the original slacks and filled circles the new ones. Both signals arrive earlier. S now meets setup but H starts failing hold.</figcaption>
</figure>

Use the following screening rule for this first experiment. **The design must pass legality checks, the overall setup score must improve, and no scene may show an increase in the hold penalty or electrical violations.** Even a swap that passes this screen can lose points on power or runtime. Section 9.3 checks the full score.

**Can the same 1.12 ps violation at H change the decision?** Switch the other endpoints’ BC hold TNS from −900 to −999.50 ps. Including H gives −901.12 and −1,000.62 ps. Only the second crosses the [Section 6](#hold-limits) total tolerance. Now give H 3 ps of initial slack.

{% include interactive/article-lab.html id="ispd-vt-trial" %}

<details class="ispd-proof" markdown="1">
<summary>When can a new −1.12 ps violation change the decision?</summary>

Apply the [two limits in Section 6](#hold-limits) to this swap. Hold the other slacks fixed and suppose the worst existing shortfall in this scene is 8 ps. A new shortfall of 1.12 ps leaves WNS at −8 ps.

- Starting at −900 ps, TNS becomes −901.12 ps. The shortfall remains within 1,000 ps, so the TNS penalty also stays unchanged. The trial can proceed to the other checks.
- Starting at −999.5 ps, TNS becomes −1,000.62 ps, exceeding the limit by 0.62 ps. Our first experiment **rolls back any increase in the hold penalty**, so this trial fails.

Both cases add one failing pin. The difference is **the sum of the existing shortfalls**.

</details>

1. **Find eligible replacements.** Exclude protected objects and prohibited target cells. Check the library entries to confirm that both cells belong to the same approved replacement group. For this first experiment, require identical function, pin interface, site and dimensions.
2. **Estimate delay changes on nearby paths.** Interpolate the original and proposed timing tables at the observed input slew and output load. Estimate the change in load on the preceding driver. Check the hold margin on every downstream branch.
3. **Test one edit in isolation.** Change one instance in a working copy. Update parasitics as needed and propagate timing in every scene. Check whether the critical path or the worst corner changed. If you reject the trial, verify that the parent design and its metrics are intact before trying the next candidate.
4. **Verify the saved design.** Export the trial DEF and Verilog together. In a local experiment, use the evaluator in [Section 9.3](#timed-run) to check placement and logic, route the result and measure all scenes under the same conditions as the parent. The [final timing step][refresh] reloads extracted wire parasitics from SPEF (Standard Parasitic Exchange Format) in a fresh process.
5. **Keep a verified checkpoint.** Store the two files and their hashes in one directory. Record the directory as the new checkpoint only after the checks pass. If a later attempt fails, restore both files together. If no changed design qualifies, report a failed run.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/checkpoint.svg" alt="A verified DEF and Verilog pair A stays intact while a trial pair B is reloaded, routed and verified." width="540" height="407">
<figcaption>Figure 35. Keep each pair together. If the trial times out or fails a check, both files and their hashes still refer to A. Promote B only after verifying its saved files.</figcaption>
</figure>

Keep the rule that selects a candidate separate from the code that edits the circuit and recomputes timing. That makes it easier to explain a disappointing score.

- **Test the prediction.** Compare estimated and measured delay on the same path after routing.
- **Test the choice of cell.** Rank the alternatives by their effect on all endpoints, as in [Section 10](#rank-edits).
- **Account for verification time.** Use the times measured in [Section 9.3](#timed-run) to compute the full score. [Section 11](#compare-methods) shows why a 0.010-point gain on AES pays for about 12.6 extra seconds when tool time and total flow time increase by the same amount.

<details class="ispd-proof" markdown="1">
<summary>A search loop and three invariants to test</summary>

Separate the starting point for the next trial (`parent`) from the design to export (`best`). A candidate can gain 0.01 on setup but lose 0.03 on power, a net loss of 0.02. Even if we explore from that candidate, it should not overwrite a better verified result.

On a hidden design, estimate quality from information available at runtime. Compare both designs on the same basis in `beats`, retaining the incumbent on ties. Time already spent searching is common to both designs, regardless of which one we export. Estimate any design-dependent routing time separately. Reserve public reference tables for offline comparisons.

```text
parent = measure_input(all_scenes)
best = none
while enough_time_for_one_trial_and_export():
    choices = enumerate_legal_moves(parent)
    if choices is empty: break
    move = select(choices, parent.metrics, time_left)
    trial = evaluate_in_scratch(parent, move)
    retire_this_attempt(parent, move)
    if trial.incomplete or unsafe(trial): continue
    if insufficient_time_for_verification_and_export(): break
    checked = reload_route_verify(trial.files, all_scenes)
    if not checked.valid or not acceptable(checked, parent): continue
    # Keep an immutable pair of files plus the verified metrics.
    parent = checkpoint_pair(checked)
    if best is none or beats(parent, best, elapsed_so_far):
        best = parent
return best if best exists else failure
```

- A rejected trial must leave the parent’s hashes and metrics unchanged. Test both a missing timing report and a timeout.
- Base the decision on the edits actually written to the files. Record how many you attempted and how many remain, including after a partial rollback.
- Replaying with a fixed seed, load order, thread count and tie-break key should reproduce the choice order. If wall time can change where the loop stops, log the stopping condition separately.

A stable instance ID is a useful last tie-breaker. Avoid creating a priority rule from a known benchmark's name, size signature or stored endpoint list.

</details>

### 9.3 Validate the output and time the optimizer
{: #timed-run }

If `solution` is still empty, go straight to the [two paths in Section 10](#rank-edits). You can compare them by hand. With a modified DEF and Verilog pair, use the expandable example below to check those files. To obtain a **full score including runtime**, you’ll need to run your optimizer through the launcher.

<details class="ispd-proof" markdown="1">
<summary>Check a saved pair without timing the optimizer</summary>

**To check an existing DEF and Verilog pair**, replace the two example paths below and run `eval.sh`. Skip this command for a timed run. The launcher evaluates the files your optimizer produces.

```bash
# Existing files only
bash evaluator/eval.sh aes "$root/recheck" \
  --def /path/to/aes.def --verilog /path/to/aes.v
```

</details>

**This wrapper is for local evaluation.** Put your optimizer and `run.sh` in `/work/solution` with dependencies already installed. The [launcher][launcher] pinned in [Section 8](#run) supplies the four positional arguments below. The [submission container](#delivery) uses different arguments and output filenames.

```text
run.sh <input_dir> <platform_dir> <output_dir> <top_module>
```

The first three arguments are absolute directory paths. The fourth is the Verilog top module. For AES the module is `aes_cipher_top`, but the output files are `aes.def` and `aes.v`. Use `OUTPUT_DEF` and `OUTPUT_VERILOG` to get their paths. For `jpeg/scan`, the output files are `jpeg_scan.def` and `jpeg_scan.v`, while the **reference directory** retains the slash in `jpeg/scan`.

<details class="ispd-proof" markdown="1">
<summary>A run.sh wrapper for an optimizer with named options</summary>

This interface assumes a binary named `my_optimizer` with the flags below. The wrapper locates it relative to itself because the launcher's current directory can be different. The optimizer must read the technology files, supplied libraries, macros and constraints, and emit both outputs.

```bash
#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 4
here=$(cd "$(dirname "$0")" && pwd)
exec "$here/my_optimizer" \
  --benchmark "$1" --platform "$2" --output-dir "$3" --top "$4" \
  --def "$INPUT_DEF" --netlist "$INPUT_VERILOG" \
  --mcmm "$MCMM_CONFIG" --tech-lef "$TECH_LEF" \
  --out-def "$OUTPUT_DEF" --out-v "$OUTPUT_VERILOG"
```

The child inherits `BENCHMARK_DIR`, `PLATFORM_DIR`, `ADDITIONAL_LEFS` and `ADDITIONAL_LIBS`. The last two are colon-separated lists and may be empty. Honor them for hard macros. Keep scratch reports separate from the final pair. All workers must finish before the parent returns.

</details>

After setup, run the following in `/work/ISPD27-Contest` inside the container. Use the `$root` directory from Section 8. Replace `trial-01` with a fresh directory name on each subsequent run. The `&&` operators ensure that scoring runs only after successful execution and evaluation, and that the last command prints the result only if scoring succeeds.

```bash
# Timed run from the checkout root, after setup
case_id=aes
run="$root/trial-01"
ref="evaluator/reference_results/$case_id"
python3 evaluator/run_submission.py "$case_id" "$run" -- \
  bash /work/solution/run.sh &&
python3 evaluator/score.py \
  --baseline "$ref/baseline.csv" \
  --candidate "$run/evaluation/summary.csv" \
  --reference "$ref/resizer.csv" \
  --runtimes "$run/evaluation/runtimes.json" \
  --output "$run/evaluation/score.json" &&
python3 -m json.tool "$run/evaluation/score.json"
```

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/launcher.svg" alt="Flow time includes the tool and the subsequent evaluation. The score script reads reference files, measured metrics and runtimes." width="540" height="422">
<figcaption>Figure 36. The green interval ends when the optimizer finishes. The flow timer also covers validation and evaluation. A separate call to score.py combines the results with the reference files.</figcaption>
</figure>

The final command prints `score`, the total including runtime. As in [Section 6](#score), compare `ppa` (setup plus power), the hold penalty and the runtime terms under `components`. Use `scenarios` to locate the conditions that changed.

For example, if BC hold changed, select the BC hold rows in the original `$root/input/final_timing/endpoints.tsv` and the trial’s `$run/evaluation/final_timing/endpoints.tsv`. Match pin names as in Figure 31A to identify both the fixes and the new failures.

Check `tool.log` and `evaluation.log` in `$run` and inspect `legality.json`, `summary.csv`, `final_timing/`, `runtimes.json` and `score.json` under `evaluation/`. Preserve the evaluated files. If the [score command][eval] failed only because a reference path was wrong or the output name was taken, correct the path or choose a new filename and rerun just `score.py`. If the validated files changed or the timing record is missing, start a fresh timed run.

<details class="ispd-proof" markdown="1">
<summary>What to inspect when the tool exits successfully but the score is missing</summary>

| Symptom | Inspect first |
|---|---|
| Neither required file appears | Check the local launcher’s `OUTPUT_DEF` and `OUTPUT_VERILOG` paths and try a different working directory. |
| Structure fails | Compare the new masters with the allowlist and blocked patterns. Check new net names, load sets, polarity, protected objects and DEF/Verilog agreement. |
| Geometry fails | Look for overlap, row or site mismatch, blocked regions or a shifted fixed object. |
| Timing looks implausible | Check ps versus ns, fF versus pF, Liberty order, scene-specific SDC, clock propagation and the final parasitic reload. |
| Score is rejected after a good evaluation | Verify successful completion, correct scenario set, untouched artifacts, matching reference times, correct benchmark paths and a new score output path. |

A standalone `eval.sh` run lacks a timed launcher record. The contest’s treatment of invalid outputs depends on other teams’ results. Since those are unavailable locally, mark a failed trial as a failure instead of assigning it a score.

</details>

## 10. Which cell should change next?

Suppose we have verified a NAND swap like the one in Section 9.2. If the path through that NAND still has the least setup slack, advancing its arrival a little further could improve WNS again. But we chose the gate using the report from **before** the swap. Is that path still the slowest relative to its deadline? **First find the path with the least setup slack in the edited circuit.** A different path, one that bypasses the gate, may already be limiting WNS. Speeding up the same gate again would then leave WNS unchanged.
{: #rank-edits }

### Why a 5 ps speedup can improve WNS by just 1 ps
{: #why-a-faster-path-can-leave-wns-unchanged }

Consider two paths A and B that end at the same D, as in [Figure 8A](#one-endpoint). In Figure 37, **B originally arrives just 1 ps before A and becomes the later path when we trim 5 ps from A**. The setup WNS improvement is limited to that original 1 ps gap.

Assume the deadlines are the same and all other paths have more than −39 ps of slack. Before we replace the NAND on A, the slacks are −40 ps on A and −39 ps on B. After the swap A reaches −35 ps while B stays at −39 ps. Taking the smaller slack each time gives **−40 → −39 ps** for WNS.

TNS also improves by just 1 ps because we count the worst slack at this D **once**. Saving another 5 ps on A alone would improve neither WNS nor TNS while B stays where it is. Look at B next.

<figure class="ispd-plot" id="choose-edit">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/path-switch.svg" alt="Path A improves from −40 to −35 ps. The other path through B stays at −39 ps, limiting the WNS gain to 1 ps." width="540" height="457">
<figcaption>Figure 37. Both routes end at the same register. Saving 5&nbsp;ps on A buys only 1&nbsp;ps of WNS because B now determines the latest arrival.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>Did the worst path change, or did the edit save less time than expected?</summary>

Before the swap, record the critical path (the path with the least slack). Keep the scene, clock edges, transitions and **ordered pins and arcs**. Two paths can share both endpoints and still diverge in between.

Afterward, check the original path A alongside the new worst path. If A has −35 ps of slack and B is now worst, A delivered the full 5 ps. If A itself has −38 ps, it gained just 2 ps. Follow A to see where slew, load, routing or clock arrival differed from your prediction.

</details>

**What if one gate feeds several registers?** For a NAND with several destinations, as in [Section 9.2](#vt-step), take the worst slack at each D. One edit can reduce violations at several D pins, and each reduction counts toward TNS. For WNS, check even the pins the edit left untouched. One of them could now have the worst slack.

For TNS, sum the negative endpoint slacks. Unchanged terms cancel when we subtract the old total from the new one. Let A denote the set of affected endpoints, with slack Sᵢ before the edit and estimated slack S′ᵢ afterward. Then

$$
\Delta\mathrm{TNS}=\sum_{i\in A}
\left[\min(0,S'_i)-\min(0,S_i)\right].
$$

Here A denotes a set of endpoints, separate from the path label in Figure 37. Taking the minimum with zero keeps spare margin out of TNS. A change from −5 ps to +3 ps saves 8 ps on a path but contributes only 0 − (−5) = **+5 ps** to TNS.

Now compare **three different endpoints**, D1, D2 and D3, in one scene. Their setup slacks are −40, −38 and −5 ps, so WNS is **−40 ps** and TNS is **−83 ps**. Try two edits separately on the original design. Edit A improves only D1. Edit B improves all three. Here A and B name the edits, not the paths in Figure 37.

| Edit | Slacks at D1, D2, D3 (ps) | WNS gain | TNS gain |
|---|---|---:|---:|
| A: Save 20 ps at D1 | −20, −38, −5 | 2 ps | 20 ps |
| B: Save 8 ps at each endpoint | −32, −30, +3 | 8 ps | 21 ps |
{: .ispd-rows }

**B wins on both metrics.** A saves 20 ps at D1, but D2 stays at −38 ps, limiting the WNS gain to 2 ps. B gains 8 ps on WNS and **8 + 8 + 5 = 21 ps** on TNS. D3 had only 5 ps of deficit to recover. We still have to check hold and power before accepting the edit.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/edit-ranking.svg" alt="For D1, D2 and D3, edit A gains 2 ps on WNS and 20 ps on TNS. Edit B gains 8 ps on WNS and 21 ps on TNS." width="540" height="531">
<figcaption>Figure 38. Compare the two alternatives against the top row. Once the slack at D3 crosses zero, its last 3&nbsp;ps of improvement no longer count toward TNS.</figcaption>
</figure>

**Could A ever win?** Set D2 to **−31 ps**. A gains 9 ps on WNS versus 8 ps for B. B gains 21 ps on TNS versus 20 ps for A. Both leads are 1 ps. Why does the score favor A? Look at the original deficits: 1/40 is larger than 1/76. Now try **−15 ps**. D1 still sets WNS after A, so all 20 ps of improvement count.

{% include interactive/article-lab.html id="ispd-edit-rank" %}

<details class="ispd-proof" markdown="1">
<summary>Try both edits in Python and see when the ranking changes</summary>

The list positions are D1, D2 and D3 in order. The first iteration tests A, the second B. The two lists in the loop give the predicted slack gains in ps. `zip` pairs each original slack with its gain. The output shows the new slacks and the changes in WNS and TNS, all in ps.

```python
def metrics(slacks):
    negative = [min(0, s) for s in slacks]
    return min(negative), sum(negative)

base = [-40, -38, -5]
w0, t0 = metrics(base)

for gains in ([20, 0, 0], [8, 8, 8]):
    after = [s + g for s, g in zip(base, gains)]
    w, t = metrics(after)
    print(after, "ΔWNS", w - w0, "ΔTNS", t - t0)
```

```text
[-20, -38, -5] ΔWNS 2 ΔTNS 20
[-32, -30, 3] ΔWNS 8 ΔTNS 21
```

Change the middle value of `base` from −38 to −15. A now gains the full 20 ps of WNS because −20 is still the worst slack. B wins on TNS by 1 ps, but **A now earns more setup points**. The original WNS and TNS are −40 and −60 ps. Using [Section 6](#score), dropping the tiny epsilon and weighting this scene by 1/3, A earns (20/40 + 20/60) / 3 ≈ **0.278**. B earns (8/40 + 21/60) / 3 ≈ **0.183**.

</details>

When edits affect the same endpoint, adding their individual gains can count the same improvement twice. Two edits that each fix the same 5 ps violation can recover only 5 ps of TNS there **between them**. They may also change the slew at a shared gate or which input determines its delay.

A **conflict graph** helps us choose which edits to try together. Draw a dot for each edit. Join two dots if the edits modify the same instance, split the same net, need the same placement site or affect the same critical endpoint. Choose promising edits with no lines between them. Then **measure the entire batch**. Even edits to unrelated gates can compete for routing resources.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/conflicts.svg" alt="A common trunk edit B conflicts with branch edits A and C. The two branch edits have no edge between them." width="540" height="436">
<figcaption>Figure 39. The top shows wiring. The graph below marks only overlaps in directly affected endpoints. No edge joins A and C, yet changing A’s input capacitance can change the load on their common driver B and hence timing through C.</figcaption>
</figure>

For hold, the same arithmetic tells us where to add delay. Track the two largest deficits in each scene and the sum of all deficits. On AES, where the WNS penalty is large, a near tie could mean we need to fix both of the worst endpoints. On JPEG, where TNS dominates, reducing many small deficits can be worth more.

**How much delay can we add to fix a 3 ps hold violation?** Suppose R/D has −3 ps of hold slack at BC and +10 ps of setup slack at WC. If we delay only the earliest path by 3 ps, a second path at −1 ps could still violate hold. That would leave R/D at −1 ps.

Instead, put a buffer on the **shared wire after the AND** in Figure 39A. Assume it delays every relevant arrival at R/D by the same b ps at both corners, with clocks and other endpoints unchanged. BC hold slack becomes b − 3 and WC setup slack becomes 10 − b. Both are nonnegative for **3 ≤ b ≤ 10 ps**.

<figure class="ispd-plot" id="hold-window-cost">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/hold-window-cost.svg" alt="A buffer between the AND output and R/D delays both paths. Adding 3 ps gives hold and setup slacks of 0 and +7 ps; adding 16 ps gives +13 and −6 ps." width="540" height="616">
<figcaption>Figure 39A. Both paths pass through the dashed buffer. Read each row as a pair of checks at R/D. With 3 ps added, BC hold just passes and WC setup has 7 ps to spare. A dot left of zero means a violation.</figcaption>
</figure>

Adding 16 ps brings hold slack to +13 ps but still recovers only 3 ps of hold TNS at this D. It also creates a setup violation of 10 − 16 = **−6 ps**. A real buffer has different delays at different corners. Check for **at least 3 ps of extra delay at BC and at most 10 ps at WC**, then check the other scenes and branches of the net.

<details class="ispd-proof" markdown="1">
<summary>How to choose buffer sites by dynamic programming, with a worked example</summary>

Fix a routing tree and the sites where we can insert a buffer. For setup, we can solve one branch at a time and reuse the result where branches meet. This is **dynamic programming**. In this simplified version of [van Ginneken's algorithm][vg], we start at the sinks and work back toward the driver.

At each point, record two numbers for each way of buffering the downstream wires. **C** is the load seen from here. **Q** is the latest time a signal can arrive here and still reach every sink on time. At a sink these are the pin capacitance and required time. Here Q is a time in ps, distinct from the contest score.

A prime marks the values one step closer to the driver. A wire segment has resistance R<sub>w</sub> and capacitance C<sub>w</sub>. A buffer has input capacitance C<sub>in</sub> and delay d<sub>b</sub>(C) at load C.

$$
\begin{aligned}
\text{wire}\quad & C'=C+C_w,\\
& Q'=Q-R_w(C+C_w/2),\\
\text{fork}\quad & C'=C_1+C_2,\\
& Q'=\min(Q_1,Q_2),\\
\text{buffer}\quad & C'=C_{\rm in},\\
& Q'=Q-d_b(C).
\end{aligned}
$$

At a fork, both branches load the driver and the earlier deadline wins. Along a wire, subtract the Elmore delay from Section 4. A buffer takes time too, but the upstream driver now sees only its input capacitance.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/tree-dp.svg" alt="The two loads combine to 5 fF and a 90 ps deadline. At the driver input the allowable times are 63 ps without a buffer and 69 ps with one." width="540" height="538">
<figcaption>Figure 40. Work back from the two sinks. The buffer adds 12&nbsp;ps but cuts the driver’s load from 7 to 1&nbsp;fF. At 3&nbsp;ps per fF, that saves 18&nbsp;ps at the driver. The net gain in setup margin is 6&nbsp;ps.</figcaption>
</figure>

Follow Figure 40 from the sinks back to the source. At the fork the loads sum to 2 + 3 = 5 fF and the deadline is the earlier of 100 and 90 ps. The wire adds 2 fF and costs 1 × (5 + 2/2) = 6 ps, since 1 kΩ × 1 fF = 1 ps. That leaves **84 ps** at the start of the wire.

- **Without a buffer**, the driver sees 7 fF. Its input must arrive by 84 − 3 × 7 = **63 ps**.
- **With a buffer**, we spend 12 ps and the driver sees 1 fF. Its input can arrive as late as 84 − 12 − 3 × 1 = **69 ps**.

Consider both inserting a buffer and leaving the wire alone at each site. Assume delay never decreases as load grows. If one solution offers both a load no larger and a deadline no earlier than another, it is at least as good for setup. Drop the other solution. At the root, subtract the driver delay and choose the latest allowed arrival. Record the choices so you can trace back to the buffer sites.

This shortcut can fail for hold because a faster path can deliver data too early. Multiple scenes, input slew, power and competition for legal sites also complicate the comparison. In practice we can use the calculation to suggest a few alternatives for a difficult net, then check timing and placement for each one.

</details>

### When is a full evaluation worth the time?
{: #decide-when-to-spend-a-full-evaluation }

Before adopting a rule, **use full evaluations to find out whether a fast filter discarded better edits**. Routing and scoring every edit during the search could consume the budget after just a few tries. A separate experiment can measure how often the shortcut misleads us.

Build a sample from highly ranked edits, edits near the cutoff and a random subset of rejected edits. Run **every edit in that sample** through all four stages below, including the rejects. This lets us compare the rankings from the fast and full evaluations on exactly the same edits.

| Evaluation step | What to measure | Main blind spot |
|---|---|---|
| Stored paths and library lookups | Estimated change in path delay | New critical paths |
| Updated timing graph with approximate RC | Slack changes at other endpoints | Actual routing and legality |
| Reloaded candidate, full scene reports, placement and routing checks | How much of the predicted gain survives export and routing | Differences from the official flow |
| Official scripts on a clean run | Score change for the complete run, including time costs | Hidden designs and final machine |
{: .ispd-rows }

In Figure 41, **80% top-10 recall means the filter kept eight of the ten best edits according to the full evaluation**. In this sample it kept the winner but missed ranks 2 and 7. The denominator is the top ten. To find the fraction of retained edits that made the top ten, we would also need the total number retained.

**Missing 20% of the top ten need not cost 20% of the gain.** If we fully evaluate every survivor and pick one, we still get the winner here. Miss ranks 1 and 7 instead and recall is still 80%, but the best survivor is now the runner-up. The loss is the measured gap between first and second. Track the gap between the overall winner and the best survivor, the best rejected gain, and how often predicted improvements turn into losses.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/top-recall.svg" alt="A fast filter retains eight of the top ten fully evaluated candidates, missing ranks two and seven." width="540" height="356">
<figcaption>Figure 41. Rank this sample by full evaluation first. The filter misses ranks 2 and 7, so its top-10 recall is 8/10. Inspect the missed candidates to see what the filter overlooks.</figcaption>
</figure>

A filter can find excellent edits yet leave time to verify only a few. It takes two comparisons to separate the quality of its choices from the score it can deliver before the deadline.

## 11. Equal edit counts or equal time?

**Match actual edit counts to compare the choices. Give both methods the same time budget to choose a tool for submission.** Suppose rule A can change 20 cells in a minute and rule B can change 50. A higher score for B could come from choosing better cells or simply from changing 30 more of them.
{: #compare-methods }

Start both rules from the same circuit and allow only the same kind of VT swap. Here is a hypothetical example in which the two comparisons give different winners.

1. **Stop and verify after 20 swaps each.** Suppose the scores before runtime costs, Q₀, are 0.060 for A and 0.040 for B. **A leads by 0.020 points** at the same count.
2. **Allow 60 seconds each.** Suppose A still has 20 swaps and Q₀ of 0.060, while B reaches 50 swaps and Q₀ of 0.090. If each pays 0.010 points for runtime, the full scores Q are 0.050 for A and 0.080 for B. **B now leads by 0.030 points.**

<figure class="ispd-plot" id="matched-trials">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/matched-trials.svg" alt="At 20 edits each, A scores 0.060 and B scores 0.040 before runtime. With 60 seconds each, the full scores are 0.050 for A and 0.080 for B." width="540" height="428">
<figcaption>Figure 41A. A longer bar means a higher score. The top pair compares the first 20 edits under each rule. The bottom pair includes every verified edit that fit in the time budget and deducts the runtime cost.</figcaption>
</figure>

The second comparison assumes equal time costs to keep the arithmetic simple. In practice, one tool might finish early or the evaluator might take longer to reroute one design. Set the **same time limit** for both tools, then calculate the [Section 6](#score) costs from the measured tool time and flow time of each run.

Once we have a winner, we can isolate the choices responsible for the difference. As soon as both tools reliably produce legal designs, I would run the following experiments in order. Decide in advance what to hold fixed and which result would rule out each proposed change.

| Experiment | Keep fixed | Change | Evidence to compare |
|---|---|---|---|
| 1. Explain a setup gain | Same original gate, one legal edit | Lower threshold voltage versus greater drive strength | Net gain after accounting for upstream load and hold |
| 2. Isolate selection quality | Same operators and actual edit counts | Rank by worst-path membership versus predicted gains across endpoints | Setup gain after power and hold costs |
| 3. Test hold repair | Same circuit after setup optimization and same time limit | Buffer the whole net versus one branch as in Figure 15 | Reduction in hold penalty H, setup change, ΔQ₀, new ERC violations and overflow |
| 4. Test update frequency | Same edit cap and wall-clock budget | Rank once, after each small batch or after each edit | Total score change after the cost of timing updates |
| 5. Test generalization | Freeze all settings and stopping rules | Run on untouched circuit families and scan modes | Legal completion on every case and evidence that the same change helps on unfamiliar designs |
{: .ispd-rows }

Count only edits that survive in the output. If one rule finds just 17 eligible edits, report the shortfall of three and compare both rules at 17. Under the time limit, both must finish verification and write their output within the budget.

The score itself also charges for time. Suppose one extra timing update on AES improves Q₀, the score before time costs, by 0.010 points. If tool and flow time increase by the same number of seconds, the [cost in Section 7](#design-costs) puts the break-even point at 0.010 / 0.0007955 ≈ **12.6 extra seconds**. At 15 seconds, the net change is 0.010 − 15 × 0.0007955 ≈ **−0.0019 points**. If routing time also changes, use the two measured time differences separately.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/runtime.svg" alt="With a 0.010 gain before time cost, the net change reaches zero at 12.6 extra seconds and falls to about −0.0019 at 15 seconds." width="540" height="436">
<figcaption>Figure 42. The horizontal axis assumes equal increases in tool and flow time on AES. Past the crossing, the extra time costs more than the timing refresh earns.</figcaption>
</figure>

Hold the **total gain before time costs** at 0.010 points for the whole batch, regardless of the number of updates. Compare two and three timing updates at five seconds each. Then go back to two and add five seconds of routing instead. The full flow takes just as long as with three updates, but the optimizer itself spends less time.

{% include interactive/article-lab.html id="ispd-runtime" %}

The last experiment asks **whether a gain on one design carries over to unfamiliar circuits**. In Figure 43, we set aside one of four public circuit families and develop the rule on the other three. Freeze the rule before testing on the held-out family. Repeat four times, holding out a different family each time.

Keep AES and its scan variant together. Do the same for JPEG. A scan design reuses much of the original logic, so splitting paths at random can put almost identical circuits on both sides. With only four public families, report results for each design and highlight the largest loss. Eight hidden cases will ultimately decide the contest.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/generalization.svg" alt="A four-fold evaluation holds out one design family at a time. AES and JPEG each stay with their scan variant. Eight hidden cases stay separate." width="540" height="474">
<figcaption>Figure 43. Read one column per experiment. Keeping related circuits together prevents the optimizer from seeing most of a test design during development.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>Records to keep for successful and failed runs</summary>

| Record | Minimum useful fields |
|---|---|
| Identity | Code revision and local changes, command, seed, image digest, benchmark, input and configuration hashes |
| Environment | Host architecture, CPU allocation and threads, memory limit, competing load before and after, peak resident memory (RSS), free disk space and remaining file entries (inodes) |
| Decision | Parent hashes, scene summaries, eligible count, proposed and applied edits, predicted deltas, rejection reason, final hashes |
| Measurement | Per-scene setup and hold WNS/TNS, new and resolved endpoints, dynamic and leakage power, ERC sums, overflow, mean displacement, validation logs |
| Cost | Wall and CPU time by load, initial STA, ranking, edit, update, export and verification, then tool time and total flow time |
| Outcome | Difference by score term, full score, uncertainty, failures, next decision |

To see what went wrong, match violations by scene, check type and full endpoint name. Preserve clock and transition information when comparing paths. If an edit fixes five violations and introduces six, a net increase of one hides eleven changes.

For example, suppose the hold violations in one scene change from `{A/D, B/D, C/D}` to `{A/D, X/D, Y/D}`. Both counts are three, but B and C recovered while X and Y started failing. Compare the old and new slack at A separately.

Run the control and candidate sequentially on the same machine. If runtime could decide the winner, repeat the comparison in reverse order. If even the shared loading phase slows down, you cannot attribute the entire difference to the change under test.

Reserve enough time for verification and export based on your slower runs. Measure elapsed time with a monotonic clock, which keeps counting forward when the system clock is reset. Start another trial only if it can finish before you need that reserve.

For a 60-second budget, suppose verification and export need 8 seconds. With 48 seconds gone, we have 60 − 48 − 8 = **4 seconds** left for search. If the next trial needs 6 seconds, stop here and export the DEF and Verilog together from `best`, the verified design with the highest estimated score. The last accepted design (`parent`) need not be the best one.

</details>

### Where I expect the research to go

The [contest description][rules] identifies setup TNS improvement as a central goal. I expect **when to update timing** to become one of the most consequential choices. Another update may change which cell we pick next. In the AES example above, even a gain of 0.010 points from that choice is almost gone after 12.6 extra seconds.

The organizers expect to settle weights after Alpha. As of December 14, 2026, the [discussion of aggregation][weights] leaves open how the eight design scores will determine the final ranking. Keep the raw measurements so you can rescore unchanged outputs if the weights change.

**My prediction** is that the largest early gains will come from finding and fixing the costliest violation. Later gains will depend on anticipating how slack shifts between endpoints. When a new path takes over as in Figure 37, the original ranking can quickly go stale. If that happens only occasionally, updating timing after small batches could beat both ranking once and updating after every edit. Experiment 4 in [Section 11](#compare-methods) tests that prediction. If the critical paths barely change, frequent updates will just consume time.

[LEGO-Size][lego] studies gate sizing and [BUFFALO][buffalo] studies buffering. A useful first question for a learned model here is which legal edit deserves the next expensive timing check. For every trial, record the **state** (for example, path slacks and loads), the **action** (the cell and its replacement) and the **reward** (the measured score change). Keep rejected trials and elapsed time too. Leave unmeasured rewards blank so a failed measurement stays distinct from a measured gain of zero.

Give three methods the same candidates in Figure 44. A **fixed rule** follows the initial ranking. An **adaptive rule** updates the order when slacks change. A **learned model** predicts the gain from past examples. If all three choose the same edit and everything downstream is identical, extra decision time only costs points. If they choose different edits, compare the total scores of the designs they can verify within the same time budget.

Measure where the time goes before deciding whether to use a GPU. Include model loading, feature extraction, data transfers to the GPU and inference. Suppose a 100-second run spends 90 seconds on routing. If that 90% stays unchanged, even eliminating the other 10 seconds gives a speedup of just 100/90 ≈ **1.11×**.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/policy.svg" alt="Fixed, adaptive and learned rules choose from the same legal edits. Each gets the same verification budget." width="540" height="475">
<figcaption>Figure 44. Start the three policies from the same state. Compare the verified changes and charge each policy for its full decision time, including feature extraction and inference.</figcaption>
</figure>

## 12. From a local result to a submission
{: #delivery }

The DEF and Verilog in [Section 1](#contest-task) are **outputs for one design**. Teams submit **the program and its environment** so the organizers can generate both files for unseen designs. The [December 30 revision][submission] requires one Linux container image (Apptainer/Singularity `.sif`). Here is a preparation plan alongside the [official schedule][contest].

| Organizer date | Event | A useful target for the team |
|---|---|---|
| Oct 5 and Nov 7, 2026 | First public release, then the full set | Reproduce input metrics, including scan and a design with macros |
| Dec 5, 2026 | Registration closed | Verify team details and access to official instructions |
| Jan 11, 2027 | Alpha | Run one independent algorithm inside the SIF and verify both outputs |
| Feb 15, 2027 | Beta | Revisit the scoring configuration, test larger cases and compare policies under the same budget |
| Mar 20, 2027 | Final, hard deadline, Anywhere on Earth | Rerun the final image and verify the exact file to upload |
| Apr 2, 2027 | Results announcement | Reconcile the hidden results with the predictions made before submission |
{: .ispd-rows }

The [December 15 README update](https://github.com/ABKGroup/ISPD27-Contest/commit/18ef4478ee634419672158ca2b848cf6133cca28) moved the results announcement from March 31 in the contest description to April 2.

**What does the organizer run?** The [container interface][sif] calls an executable inside the image. Unlike the [local launcher in Section 9](#timed-run), it supplies three named directories.

```text
/opt/run.sh --design <design_dir> --platform <platform_dir> --output <output_dir>
```

The design and platform directories are read-only. Resolve the relative paths in `benchmark.json` from the design directory. Write **`output.def` and `output.v`** in the writable directory passed with `--output`, whether the input is AES or JPEG. A tool can exit successfully and still leave the evaluator with no usable result if it writes the local filenames `aes.def` and `aes.v`.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/delivery.svg" alt="Inside the submitted SIF, /opt/run.sh reads the design and platform and produces output.def and output.v. The team sends the image’s SHA-512 separately." width="540" height="462">
<figcaption>Figure 45. The team submits one SIF. Each time the organizers run it on another input design, the program must produce a fresh pair of outputs.</figcaption>
</figure>

**Practice and final hardware differ.** Under [Sections 3.3.3 and 4 of the contest description][submission], eligible teams with a working Alpha may get practice time on Purdue Anvil with A100 GPUs. Final evaluation runs under Apptainer with **half an H100 NVL partitioned by MIG (40 GB VRAM)**, 16 physical CPU cores/threads, 64 GB of memory and 200 GB of disk including the image. GPU submissions require CUDA 13.1.0 or earlier. The current tool limit is seven hours. Recheck both the tool and full-flow limits after Alpha.

<details class="ispd-proof" markdown="1">
<summary>Preflight checks for registered teams</summary>

1. Start with the [recommended base][sif], `udxs/ispd27:v2`, and include all binaries and dependencies. The image must be at most **64 GiB**. Evaluation has no Internet access and no extra time for installation or compilation.
2. Check that `/opt/run.sh` is executable. Without development files or caches, run the command above for AES, then use a fresh output directory for a different design. If the second result contains AES cell names, look for hard-coded paths or stale temporary files.
3. Verify the top module, clock connections, logical equivalence, placement and all scenes for each pair of files. Force an early timeout to check that a new DEF cannot get paired with stale Verilog. Measure peak memory and disk use during routing.
4. Run `shasum -a 512 team.sif` on the tested image, substituting its actual filename. Under [Section 4][submission], upload those exact bytes to the team’s HTTPS endpoint and email the **SHA-512 checksum** to `ispd2027contest@gmail.com` so the organizers can verify the file. If you rebuild the image, retest it and recompute the checksum.

</details>

### Back to the first clock edge

Our sensor reported `0, 1, 1, 0`. With the current reading on the left and the previous one on the right, the outputs follow [`00 → 10 → 11 → 01`](#arrival-detector). That gives `rose` the sequence **0 → 1 → 0 → 0**, counting one object once. The bit we had to protect was **the old 0 on the right** when the first 1 arrived.

Set time zero when the left side samples the first 1. The right clock edges arrive at 40 and 840 ps. The right D in [Figure 1D](#first-edge) must hold 0 through **40 + 35 = 75 ps** and reach 1 by **840 − 40 = 800 ps**.

In the sensor circuit, delaying the 65 ps arrival by 20 ps protects the old 0. Now return to the **two paths** in [Section 3](#timing). They start at different registers and meet at an AND gate. The buffer after that gate delays the 65 ps arrival on the short path, but it also delays the 770 ps arrival on the long path. With 20 ps added to both, the extremes are **85 and 790 ps**. Both clear their respective limits by **10 ps**.

<details class="ispd-proof" markdown="1">
<summary>Compare a longer period with 50 ps and 55 ps of skew</summary>

Only the second deadline moves when the clock period grows. In the [timing lab](#timing), keep skew at 40 ps and added delay at 20 ps. Increase the period from 800 to 850 ps. Setup slack rises from 10 to 60 ps, but the old 0 still has to last until 75 ps. More skew moves both right CK edges later and consumes hold margin.

Use an 800 ps period and 20 ps of added delay. Increasing skew from 40 to 50 ps brings **hold slack to exactly zero**.

At s = 50 ps, the late data delay is 770 + 20 = 790 ps and the early one is 65 + 20 = 85 ps. Substituting into the two equations from Section 3 gives

- Setup slack = 800 + 50 − 40 − 790 = **20 ps**.
- Hold slack = 85 − 50 − 35 = **0 ps**.

At s = 55 ps, hold slack is 85 − 55 − 35 = −5 ps. Raise the added delay from 20 to 25 ps. Now hold slack is (65 + 25) − 55 − 35 = **0 ps** and setup slack is 800 + 55 − 40 − (770 + 25) = **20 ps**.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/skew-recap.svg" alt="At 20 ps of added delay, increasing skew from 40 to 55 ps raises setup slack from 10 to 25 ps and lowers hold slack from 10 to −5 ps." width="540" height="421">
<figcaption>Figure 46. Keep the added data delay at 20&nbsp;ps and follow both lines to the right. Hold reaches zero at 50&nbsp;ps of skew. At the red point, adding another 5&nbsp;ps of data delay restores hold and leaves 20&nbsp;ps for setup.</figcaption>
</figure>

</details>

The same calculation applies to F/D in [Figure 17](#ispd-ppa-tradeoff) at **800 ps period and 40 ps skew**. The small buffer adds 20 ps and meets both checks. The stronger one adds only 8 ps. The 1 arrives at 65 + 8 = 73 ps, still 2 ps short of the 75 ps hold boundary.

**Does fixing the violation with the small buffer earn points?** Suppose F/D was the only hold failure in this scene and all other paths and scenes are unchanged. **The timing score stays the same.** With just one violation, hold WNS and TNS both started at −10 ps. Under the [scoring formula](#hold-limits), the worst shortfall was exactly at the 10 ps threshold and the total was well below 1,000 ps. Both penalties were already zero. Setup passed both before and after. If the only other change is higher whole-chip dynamic power, the total score falls.

On [AES, where the violation count fell from 195 to seven](#public-data), the input exceeded both thresholds. Bringing both shortfalls within the limits recovered **0.412158 points** on BC hold. The difference between these examples comes from **how far the worst and total shortfalls exceeded their thresholds**. The count alone cannot tell us the gain.

In practice, buffering F/D also changes the load on the driver feeding G/A. That is why we reload the edited DEF and Verilog and check both branches in every scene. **Use the path to calculate how much delay a signal needs. Decide whether to keep the edit by weighing timing, power, placement, routing and runtime for the whole design.**

[power-metrics]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/internal/metrics.py#L98-L103
[clock-skew]: https://ocw.mit.edu/courses/6-004-computation-structures-spring-2009/7a5ce30a411c6b755cc53e6bf9ff0306_MIT6004s09tutor07sol.pdf#page=12
[capture]: https://computationstructures.org/notes/sequential_logic/notes.html
[cts-wire]: https://openroad.readthedocs.io/en/latest/main/openroad/cts/README.html
[ff-timing]: https://cdrdv2-public.intel.com/653636/an042.pdf#page=1
[contest]: https://github.com/ABKGroup/ISPD27-Contest
[symposium]: https://ispd.cc/ispd2027/
[y12]: https://www.ispd.cc/contests/12/ispd2012_contest.html
[y13]: https://www.ispd.cc/contests/13/ispd2013_contest.html
[wire13]: https://www.ispd.cc/contests/13/ACM%20International%20Symposium%20on%20Physical%20Design%202013.pdf
[y25]: https://www.ispd.cc/contests/25/index.html
[y26]: https://vlsicad.ucsd.edu/Publications/Conferences/421/c421.pdf
[rules]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/ISPD27-Contest-Description.pdf
[submission]: https://github.com/ABKGroup/ISPD27-Contest/blob/e35709861578c82c70a35757b739aa72bad774fc/ISPD27-Contest-Description.pdf
[sif]: https://github.com/ABKGroup/ISPD27-Contest/blob/e35709861578c82c70a35757b739aa72bad774fc/docker/README.md#submission-format-sif
[vg]: https://research.ibm.com/publications/buffer-placement-in-distributed-rc-tree-networks-for-minimal-elmore-delay
[trident]: https://vlsicad.ucsd.edu/Publications/Conferences/304/c304.pdf
[lr]: https://www.mdpi.com/2227-7080/9/4/92
[sta]: https://github.com/The-OpenROAD-Project/OpenSTA
[mcmm]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/benchmarks/aes/mcmm.tcl
[legality]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/internal/legality.py
[protected]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/internal/legality.py#L306-L323
[blocked]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/internal/legality.py#L324-L350
[cloning]: https://github.com/ABKGroup/ISPD27-Contest/issues/7#issuecomment-7423585595
[clarify]: https://github.com/ABKGroup/ISPD27-Contest/issues/5#issuecomment-7293650684
[libraries]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/platform/asap7/util/libraries.tcl
[bench]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/benchmarks/README.md
[scan]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/benchmarks/README.md#scan-mode
[units]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/benchmarks/README.md#constraints-and-libraries
[scorer]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/score.py#L143-L229
[config]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/config/scoring_config.json
[times]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/reference_results/aes/runtimes.json
[aesb]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/reference_results/aes/baseline.csv
[aesr]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/reference_results/aes/resizer.csv
[references]: https://github.com/ABKGroup/ISPD27-Contest/tree/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/reference_results
[snapshot]: https://github.com/ABKGroup/ISPD27-Contest/tree/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0
[docker]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/docker/README.md
[entry]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/docker/entrypoint.sh
[issue3]: https://github.com/ABKGroup/ISPD27-Contest/issues/3
[launcher]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/run_submission.py#L51-L96
[eval]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/README.md
[tcl]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/internal/evaluation.tcl
[refresh]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/internal/refresh_timing.py
[weights]: https://github.com/ABKGroup/ISPD27-Contest/issues/4#issuecomment-7293096007
[lego]: https://research.nvidia.com/labs/electronic-design-automation/publication/lu2025ispd/
[buffalo]: https://research.nvidia.com/labs/electronic-design-automation/publication/lu2025buffalo/
[cell-groups]: https://github.com/ABKGroup/ISPD27-Contest/blob/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/evaluator/third_party/displacement/asap7_equivalent_cell_list.csv
[nldm]: https://github.com/ABKGroup/ISPD27-Contest/tree/d8c5a39b0ca15f7b7cd516db3e1ab536946695d0/platform/asap7/lib/NLDM
[road]: https://openroad.readthedocs.io/en/latest/main/README.html
[odb]: https://openroad.readthedocs.io/en/latest/main/openroad/odb/README.html
[rsz]: https://openroad.readthedocs.io/en/latest/main/openroad/rsz/README.html
[asap7]: https://github.com/The-OpenROAD-Project/asap7

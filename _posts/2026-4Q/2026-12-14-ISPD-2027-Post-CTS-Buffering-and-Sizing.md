---
title: "ISPD 2027: Signal Timing Optimization in Chip Design"
description: "Data that arrives too late can violate setup. Data that arrives too early can violate hold. ISPD 2027 teams write software to minimize both kinds of timing violations by placing buffers and sizing gates with the clock tree fixed. The public AES circuit shows how power and runtime affect the value of a timing improvement."
date: 2026-12-12 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, ispd-2027, buffering, eda, gate-sizing, openroad, optimization, static-timing-analysis]
math: true
interactive_labs: [ispd]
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

A sensor reads 1 when an object is present and 0 when it is absent. We want a single pulse **when the object first arrives**. A reading of 1 alone tells us too little. If the previous reading was also 1, the same object might still be there. To detect a new arrival, we need **a previous reading of 0 and a current reading of 1**.

To keep those two readings separate, we may have to slow down a signal. That is one of the problems in the [ISPD 2027 contest][contest].

**Jump to** · [Two readings](#two-bits) · [Why one edge arrives 40 ps later](#clock-routes) · [Correct timing](#two-samples) · [Hold failure](#first-edge) · [Contest task](#contest-task) · [Scoring](#score) · [Lab](#run)

**When does a flip-flop store a bit?**

A **flip-flop** stores one bit, either 0 or 1. **D** is its input. **Q** shows the stored bit. A repeating signal called the **clock** enters at **CK**. The flip-flops here read D whenever CK goes from 0 to 1, an event called a **rising edge**. Once the bit is stored, Q holds its value until the next rising edge, even if D changes.

In Figure 1A, Q starts at 0. Set D to 1 well ahead of the edge. The flip-flop reads 1 at the edge, then Q rises to 1 a little later. The delay from the edge at CK to the resulting change at Q is the **clock-to-Q delay**.

**Why must D stay steady on both sides of the edge?** On a chip, low and high voltages represent 0 and 1. A voltage change at D takes time to reach the internal storage circuit. The clock also takes time to close the input path. A late bit may not reach the storage circuit in time. An early change to the next bit can interfere with the one being stored.

- **Setup time** is the minimum time D must already be stable **before** the edge.
- **Hold time** is the minimum time that same value must remain stable **after** the edge.

Together they define a [timing window in which D must stay constant][capture]. Assume 40 ps of setup and 35 ps of hold. One picosecond (ps) is a trillionth of a second.

<figure class="ispd-plot" id="capture-window">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/capture-window.svg" alt="Relative to the rising clock edge at 0 ps, input D stays high from −40 to +35 ps. Output Q rises after the edge and remains high when D later drops to 0." width="540" height="488">
<figcaption>Figure 1A. Time runs from left to right. A high trace means 1 and a low trace means 0. D stays at 1 across the blue and green intervals. The flip-flop samples 1 at the white circle. At the far right, D falls back to 0 while Q still reads 1.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>Does 35 ps of hold mean Q must wait 35 ps to change?</summary>

**Q can change sooner.** Hold constrains the input D. With a clock-to-Q delay of 25 ps, the 1 sampled at the edge appears at Q after 25 ps. D must still stay high for another 10 ps. That is why Q rises inside the green interval in Figure 1A.

If D violates the input timing requirement, [the output value and the time it becomes valid are no longer guaranteed][ff-timing]. The flip-flop might capture the intended bit or a different one. Its internal voltage can also linger between the two logic levels, delaying the decision. This is **metastability**, one possible outcome of a violation.

</details>

**Why not go straight from `00` to `11`?**
{: #two-bits }

Connect the sensor to the left flip-flop’s D and wire its Q to the right flip-flop’s D. The left side should store **the current reading**. The right side should keep **the previous reading** from the left.

Both outputs start at 0. Suppose the sensor now reads 1 on two consecutive rising edges and meets the left flip-flop’s setup and hold requirements each time. After each edge, let both outputs settle and read them in **left Q, right Q order**.

| When | Outputs | Meaning |
|---|:---:|---|
| Before arrival | `00` | Absent twice |
| First detection | `10` | Just arrived |
| Next detection | `11` | Still present |
{: .ispd-samples }

The intended sequence is **`00 → 10 → 11`**. Raise the detection signal **only for `10`** and the circuit reports a single arrival. If the outputs settle straight to `11` after the first edge, the circuit loses the previous 0. It can no longer distinguish a new arrival from continued presence.

<details class="ispd-proof" markdown="1">
<summary>What if the sensor detects the object just once? Try it in Verilog</summary>

With readings `1, 0, 0` the states are `00 → 10 → 01 → 00`. At `01` the object is gone and only the previous reading remembers it.

Save the code as `sample.v`. The expression `posedge ck` selects rising edges. Both nonblocking assignments (`<=`) read their inputs before either output updates. The right side therefore receives the previous value of the left Q. The signal `rose` is 1 only when the left bit is 1 and the right bit is 0.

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

**Why does the same clock reach the right side 40 ps later?**

In Figure 1B the green wire carries data from the left Q to the right D. The blue wires branch from a single clock source at the bottom. **The edge at the right CK comes from the blue clock path.** It arrives even if the left Q never changes.

Longer wires tend to add delay. **Even wires of equal length can have different delays.** Their resistance can differ. A wire feeding more inputs may need more charge to change its voltage. A **buffer** takes a signal and drives the same logic value onto the next wire. The clock buffers, shown as blue triangles, also affect the delay.

<figure class="ispd-plot" id="clock-routes">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/clock-routes.svg" alt="After a shared 50 ps segment, one buffer and its wires take 50 ps to reach the left CK. The branch with two buffers takes 90 ps to reach the right CK." width="540" height="509">
<figcaption>Figure 1B. The upper schematic shows connections. The bars below show delay to scale. After the split, assume 50 ps on the left branch and 90 ps on the right.</figcaption>
</figure>

The edge takes 50 + 50 = **100 ps** to reach the left CK and 50 + 90 = **140 ps** to reach the right CK. The difference in arrival time for the same edge is [**clock skew**][clock-skew]. The shared 50 ps cancels, leaving just the difference between the branches. Here the right side is **90 − 50 = 40 ps** later. An extra buffer has no fixed 40 ps delay.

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

**The right Q should still be 0 after the first edge on the right.**

Start the stopwatch at the first rising edge on the left CK. Subtract 100 ps from both arrival times and we get 0 ps on the left and 40 ps on the right. **Those are two arrivals of the same first edge.** With a **clock period** of 800 ps between successive rising edges, the second edge reaches the left side at 800 ps and the right side at 840 ps.

Return to the two readings of 1 starting from `00`. Assume a clock-to-Q delay of 25 ps for each flip-flop and a 60 ps trip from the left Q to the right D.

<figure class="ispd-plot" id="two-samples">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/two-samples.svg" alt="Left Q rises at 25 ps, but right D stays low until 85 ps. The right flip-flop reads 0 at 40 ps and 1 at 840 ps. Its Q rises at 865 ps." width="540" height="505">
<figcaption>Figure 1C. The two columns zoom in on successive rising edges of the same circuit. The long interval in between is omitted. The green bands mark when the right D must stay stable. The white circles mark the two sampled values, 0 and 1.</figcaption>
</figure>

- **0 to 25 ps.** The left flip-flop reads 1 at 0 ps. Its Q rises 25 ps later.
- **40 ps.** The right flip-flop reads 0. The left Q is already 1, but the change has yet to reach the right D. The right Q stays at 0, leaving the pair at **`10`**.
- **85 ps.** The right D rises to 1 after 25 + 60 = 85 ps. The first sample is already safely stored. **The right Q is still 0.**
- **800 and 840 ps.** The left side reads 1 again at 800 ps, so its Q stays high. At 840 ps the right side samples 1. Its Q rises at **865 ps**, giving **`11`**.

**What if the data travels 20 ps faster?**

To capture 0 at 40 ps, the right D must stay low for 40 ps before that edge and 35 ps after it, **from 0 through 75 ps**. The 40 ps setup time is a flip-flop requirement. The 40 ps skew comes from two clock paths. They happen to be equal in this example.

<figure class="ispd-plot" id="first-edge">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/intro-edge.svg" alt="The right clock rises at 40 ps. A change at D at 85 ps leaves 10 ps to spare. At 65 ps, D changes 10 ps before the 75 ps hold limit." width="540" height="435">
<figcaption>Figure 1D. The blue trace is the right CK. The next two traces show alternative arrival times at the same input D. Figure 1C shows Q for the case that passes.</figcaption>
</figure>

Shorten the trip from 60 to 40 ps and the 1 arrives at 25 + 40 = **65 ps**. The right D held its 0 for just 25 ps after the 40 ps edge, 10 ps short of the required 35 ps. This is a **hold violation**.

**Did the circuit actually go from `00` to `11`?** The traces cannot tell us. The signal that changed at 65 ps was D. The right Q may have remained at 0. A hold violation means we can no longer guarantee that the outputs settle to `10`.

A buffer on the data path can delay the 1 by 20 ps, restoring the safe 85 ps arrival. There is also a deadline. The 1 must arrive by **800 ps**, 40 ps before the next edge at 840 ps. A later arrival causes a **setup violation**. The same path must be **slow enough to protect this 0 and fast enough to deliver the next 1**.

The [ISPD 2027 contest][contest] asks you to write a program that decides **which signals to speed up or slow down, and by how much**. The judges run it on eight hidden designs and score timing, power, changes to placement and routing, and runtime. A circuit can still fail a timing check even when the contest charges no penalty for it.

> **The organizers’ optimized AES encryption circuit still has seven hold violations at the fast corner (BC). Why is the hold penalty zero?**
>
> **Both the maximum shortfall and the total fall within the [scoring tolerances][config].** The [organizers’ results][aesr] give a maximum of **0.7747 ps** against a 10 ps limit and a total of **2.786 ps** against a 1,000 ps limit. The [provisional December formula][scorer] charges only for excess time. [Section 7](#public-data) compares these seven violations with the original 195 and checks the other two corners as well.
{: .prompt-tip }

**Circuits and timing** · [1. OpenROAD](#openroad) · [2. Clock models](#2-from-ideal-clocks-to-a-fixed-clock-tree) · [3. Timing lab](#timing) · [4. Legal edits](#moves) and [PPA](#ppa) · [5. Operating conditions](#scenes)

**Scoring and experiments** · [6. Scoring](#score) · [7. AES example](#public-data) · [8. Python examples](#examples) and [local setup](#run) · [9. Reading reports](#optimizer)

**Optimization and submission** · [10. Ranking edits](#rank-edits) · [11. Comparing methods](#compare-methods) · [12. Submission](#delivery)

## 1. What the optimizer takes in and hands back

You receive a circuit with the cells placed and the clock network built. Your program edits the data paths and returns **two files describing the revised circuit and its layout**. The choice of cells and the length of the wires affect delays such as the 65 ps trip in [Figure 1D](#first-edge).
{: #contest-task }

The [International Symposium on Physical Design (ISPD)][symposium] brings together researchers who turn logic into chip layouts. A group of flip-flops can store several bits at once in a **register**. Each flip-flop in Figure 1B serves as a one-bit register.

At the **register-transfer level (RTL)**, we can specify that each clock edge copies the old left bit into the right register. A physical implementation also has to choose the logic elements (**gates**) and wires on that path and positions for both registers. Two layouts can implement the same intended sequence, `00` → `10` → `11`, yet give the receiver different amounts of time to capture the 0.

A flip-flop remembers a bit between edges. The **combinational logic** between storage elements computes a result from its current inputs. In the sensor example, the circuit testing the two Q values for `10` is combinational. Once the inputs settle, the result appears after the gate delays, without waiting for a clock.

Yiting Liu at UC San Diego's ABKGroup leads the 2027 contest, **MCMM Post-CTS Buffering and Sizing**. The design passes through three stages before you receive it.

1. **Logic synthesis** implements gates and flip-flops with ready-made building blocks called **standard cells**. The library describes each cell type, or **master**, including its pins, dimensions and timing. Each copy used in the circuit is an **instance**.
2. **Placement** assigns each instance a position. **Legalization** aligns cells to allowed positions called sites, arranged in rows, and removes overlaps.
3. **Clock tree synthesis (CTS)** builds the **clock tree**, a network of cells and wires that delivers clock edges to the registers. The contest begins here, **post-CTS**.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/placement.svg" alt="A netlist with U1, U2 and U3 above the corresponding row of placed cells and a clock branch to both registers." width="540" height="414">
<figcaption>Figure 2. The netlist shows that U2 drives U3. The placement below shows how far apart they are. Blue marks the clock network.</figcaption>
</figure>

U1, U2 and U3 in Figure 2 are instance names. The notation `U1/Q` identifies output pin Q on U1. Follow the signal from that pin along **n1, through the triangular buffer U2 and along n2** to `U3/D`.

- A **net** connects pins that carry one signal. The output pin is the **driver**. Each receiving input pin is a **load**. The number of loads is the **fanout**.
- Inside a cell, a **timing arc** describes how a change at an input propagates to an output. A **path** follows the signal through wires and cells to its destination.

Figure 3 adds a branch to F before the buffer. The inputs connected directly to n1 are `F/D` and the buffer input `U/A`, so **the fanout is two**. The path to `G/D` continues through U onto another net, n2.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/net-path.svg" alt="Net n1 fans out from Q to F/D and to buffer U. A separate net n2 runs from U to G/D." width="540" height="324">
<figcaption>Figure 3. The green net reaches the inputs of F and U. The path to F ends there. The path to G continues through U and along the orange net.</figcaption>
</figure>

Two inputs on the same net eventually see the same bit. Different branches of the wire can deliver it at different times. Suppose only G receives data too early. We could replace U with a slower buffer. The path to F bypasses U, yet the new buffer may change the electrical load seen by the driver of n1. **F can see a different arrival time too.** This is why a local edit needs a wider check.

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

**Your program decides whether to replace U.** The organizers use OpenROAD's automatic optimizer, [Resizer][rsz], to produce a reference design. The [contest rules][clarify] prohibit delegating your edits to it.

Your program returns one design in two files. A **Verilog netlist** (`.v`) identifies the cells and connections. A **Design Exchange Format** file (`.def`) records connectivity and placement. If you add U, the two files must agree on its name and the connections on both sides. The evaluator reads them back, checks logical equivalence and placement legality, plans fresh routes and measures timing and power.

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

Replacing U can change when data arrives, while the clock network feeding F and G must stay fixed. To see why the clock network matters, hold the data arrival at 65 ps as in Figure 1D and compare two models of clock arrival.

## 2. From ideal clocks to a fixed clock tree

Keep the **65 ps data arrival** from the red trace in Figure 1D. An **ideal clock** reaches both sides simultaneously. The right D only needs to stay low through 35 ps, leaving 65 − 35 = **30 ps to spare**. Follow the [two clock paths in Figure 1B](#clock-routes) instead. The right CK rises 40 ps later, so the right D must stay low through 75 ps. Now 65 − 75 = **−10 ps**. The same design passes one check and fails the other.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/ideal-clock.svg" alt="Aligned ideal clock edges above a propagated clock example with 40 ps of positive skew." width="540" height="490">
<figcaption>Figure 5. The 2026 model used ideal clocks. In the 2027 example the clock reaches the receiver 40&nbsp;ps later than the sender. Setup gains 40&nbsp;ps of margin and hold loses 40&nbsp;ps.</figcaption>
</figure>

The [2026 contest][y26] used ideal clocks after detailed placement. It checked only setup at one operating condition, so the hold check we just calculated was outside its scope. In [2027][rules] the evaluator follows the clock tree and checks **the same circuit under several conditions**. Voltage and temperature affect signal speed. A faster gate that rescues setup under slow conditions can break hold under fast ones.

A **corner** describes electrical conditions such as process, voltage and temperature. A **mode** describes how the circuit is used. During a test, for example, two registers normally separated by several gates may become neighbors that shift bits one place at a time. Checking multiple corners and modes together gives us the **MCMM** in the contest title.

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

The right side in [Figure 1C](#two-samples) reads D at 40 and 840 ps. Apply the 40 ps setup and 35 ps hold requirements from [Figure 1A](#capture-window) around each edge. That gives us **two intervals when D must be stable**.

- **0–75 ps** for the first sample, 0.
- **800–875 ps** for the next sample, 1.

The right D can switch from 0 to 1 **between 75 and 800 ps**, in the gap between those two intervals.

Take the unbuffered path shown in red in [Figure 1D](#first-edge). Hold the two clock arrivals fixed and let the data delay vary with operating conditions. Assume the bit arrives at **65 ps under the fastest conditions**, 10 ps too early, and **770 ps under the slowest conditions**, 30 ps before the deadline. These are two checks of the same path under different conditions.

Some reports measure time from the clock source, as in [Figure 1B](#clock-routes). In Figure 6, **Logic + RC** groups the gates and wiring between registers. To put the left CK back at 100 ps, add 100 ps to each timestamp above. D may now switch **from 175 to 900 ps**. The travel times on the path stay the same.

The edge reaches the sender, the **launch register**, at L = 100 ps and the receiver, the **capture register**, at C = 140 ps. Their difference is **clock skew**, here s = C − L = +40 ps. The positive sign means the receiver sees the edge later. A **propagated clock** model computes these arrivals by following the clock cells and wires to each register.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/clock.svg" alt="A common clock reaches the launch pin in 100 ps and the capture pin in 140 ps. Logic and wire RC separate Q and D." width="540" height="392">
<figcaption>Figure 6. The blue paths carry the same source edge. The green path carries data. With data delays fixed, the extra 40&nbsp;ps of clock delay at the receiver adds 40&nbsp;ps to setup slack and subtracts 40&nbsp;ps from hold slack.</figcaption>
</figure>

**Slack** measures the margin to each limit. Both slacks are nonnegative inside the interval. A negative slack tells us how far an arrival falls outside it.

Start with the delay from the clock edge at the left register to the change at its Q (**clock-to-Q**). Add the delays through gates and wires to the right D. The resulting 65 ps minimum is the one to check for hold, and the 770 ps maximum is the one to check for setup.

With a period T of 800 ps, the receiver sees edges at 140 and 940 ps. D must keep its old value for 35 ps **after** the first edge and have the new value ready 40 ps **before** the next one. The 40 ps setup requirement and the 40 ps skew happen to be equal here.

| Check | Timing in Figure 6 |
|---|---|
| Setup | Arrival at 100 + 770 = 870 ps<br>Ready by 800 + 140 − 40 = 900 ps<br>Slack = 900 − 870 = **+30 ps** |
| Hold | Arrival at 100 + 65 = 165 ps<br>Stable through 140 + 35 = 175 ps<br>Slack = 165 − 175 = **−10 ps** |
{: .ispd-slacks }

<figure class="ispd-plot" id="ispd-slack-window">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/slack-window.svg" alt="Setup arrival at 870 ps precedes the 900 ps deadline. Hold arrival at 165 ps precedes the 175 ps lower limit." width="540" height="484">
<figcaption>Figure 7. The latest possible arrival, 870 ps, beats the 900 ps deadline by 30 ps. The earliest, 165 ps, precedes the 175 ps hold limit by 10 ps. Green marks the range that passes each check.</figcaption>
</figure>

This path **passes setup by 30 ps and fails hold by 10 ps**. Subtract 100 ps from both times in the hold row and we are back at the 65 ps arrival and the 75 ps limit in Figure 1D. The lab also starts its stopwatch at the left CK.

<details class="ispd-proof" markdown="1">
<summary>Why do setup and hold subtract in opposite directions?</summary>

For setup, arriving earlier leaves more time before the deadline. For hold, arriving later leaves more time after the protected interval. The subtractions run in opposite directions.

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

Suppose a buffer adds b ps to both the earliest and latest arrivals. Each extra picosecond adds 1 ps to hold slack and subtracts 1 ps from setup slack. With times in ps, both slacks need to stay at or above zero.

$$
\begin{aligned}
S_{\rm setup}&=30-b\ge 0,\\
S_{\rm hold}&=b-10\ge 0.
\end{aligned}
$$

Hold sets the lower bound and setup sets the upper bound. Any added delay in **10 ≤ b ≤ 30** works in this model. Try **Equal slack** below. At b = 20 ps each check has 10 ps to spare.

{% include interactive/article-lab.html id="ispd-timing-window" %}

Select **No overlap**. The period drops to 770 ps and the extra delay is 10 ps. Hold just passes at 0 ps, but setup is −10 ps. Any reduction in delay to help setup immediately breaks hold.

The two slacks add up to **the period T minus 780 ps**. Here any added delay gives hold exactly what it takes from setup, leaving the sum unchanged.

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

At 780 ps the two slacks sum to zero, so both must be exactly zero. Setting the hold slack to zero gives **b = s − 30**. The lab can only add delay, so reaching this bound requires at least 30 ps of skew. With zero skew, for example, setup requires a period of at least 770 + 40 = **810 ps** even with no added delay.

</details>

Keep skew at 40 ps and vary the period. At **800 ps**, the two checks have 20 ps to share. At **780 ps**, only b = 10 ps works, with both slacks exactly zero. At **770 ps**, their sum is −10 ps, so at least one check must fail. The sliders let us vary period and skew to explore the model. Contestants must keep the supplied clock and constraints fixed and edit the data path.

<details class="ispd-proof" markdown="1">
<summary>Python lab · Which added delays pass both checks?</summary>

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

At a period of 770 ps the slacks sum to −10 ps. Delaying both arrivals equally cannot make up that shortfall. In a larger circuit the short path that fails hold and the long path that limits setup may diverge. Putting a buffer after the fork lets us target the short branch. First we need to identify the path that sets each limit.

<details class="ispd-proof" markdown="1">
<summary>When the simple skew equation is insufficient</summary>

A conservative setup check can pair late launch and late data with early capture. Hold can pair early launch and early data with late capture. Use the actual clock edges and timing exceptions specified for each case. The contest's [AES configuration][mcmm] specifies propagated clocks and no additional on-chip variation (OCV) derating. Use the supplied uncertainties as given.

A generated clock, a multicycle exception or a path beginning at an input port can change the edge relationship or the arrival model. A false path for hold can still be timed for setup. Where a timer applies a common-path correction, include it once. Use the required and arrival times in the expanded report to reconcile the slack. A large unexplained mismatch usually deserves attention before any gate is changed.

</details>

### From one path to a timing graph

[STA][sta] compares paths by adding the delay from each input to the output to the arrival time at that input. In Figure 8, A changes at 20 ps and B at 35 ps. **The earlier input, A, can make Y change last.** The trip from A to Y takes 40 ps, giving 20 + 40 = 60 ps. The trip from B takes only 10 ps, giving 35 + 10 = 45 ps. These are candidate arrival times for cases where a change at each input can reach Y. The calculation does not predict two transitions of Y in a single cycle.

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

A pin where a path ends and timing is checked, such as D, is an **endpoint**. Several paths can reach the same endpoint. For each **scene** (one corner and one mode), keep the smallest applicable slack at each endpoint, separately for setup and hold.

**Worst negative slack (WNS)** is the most negative slack at any endpoint. **Total negative slack (TNS)** sums the negative slacks, once per endpoint. Both are zero when all endpoints pass.

At the fast corner (BC) of the [AES reference][aesr], the seven hold violations give **WNS of −0.7747 ps** and **TNS of −2.786 ps**. The opening quoted positive shortfalls. The timing report records them as negative slacks, the convention we use in [Section 7](#public-data).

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

Summing predicted gains over the worst few paths in a report can double-count an endpoint. A path can also drop off that list simply because another path got worse. Match endpoint identities before and after each edit and count newly failing and recovered endpoints separately.

## 4. What can actually be changed?
{: #moves }

Advancing A by 40 ps helped setup in Figure 9. If the same edit also advances the earliest arrival, it consumes hold margin. Decide **which path to speed up or slow down, and by how much**, before choosing a cell.

The [contest rules][rules] allow changes to data-path **repeaters**, gate sizing and equivalent input-pin swaps. A buffer repeats a bit. An **inverter** turns 0 into 1 and 1 into 0. Every destination must still receive the original bit after the edit.

**Gate sizing** selects among cells that compute the same logic function. Inside a cell, a **transistor** acts as a voltage-controlled switch for current. Lowering its **threshold voltage (VT)** usually speeds up the switch but can let more current leak through when it is off. Greater **drive strength** lets a cell supply or remove more charge in a given time, changing the voltage of a large load faster.

| Edit | Why it can help | First thing to recheck |
|---|---|---|
| Change threshold voltage, VT | A lower threshold often reduces delay but increases leakage power. | Fast-corner hold and leakage across all functional scenes |
| Change drive strength | A stronger output stage can charge a large load faster. | Input capacitance seen by the previous driver, cell width and available space |
| Add, remove or replace a data repeater | Divide a long wire or move some receivers onto a separate net. A weak buffer can also delay an early arrival. | Polarity, transition time on each branch, placement and routing space |
| Swap equivalent inputs | Put the late signal on a faster input arc. | Pin capacitances, other arcs, pin access and logical symmetry of every output |

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/cell-choice.svg" alt="An RVT ×1 cell is compared with LVT ×1 and RVT ×2 alternatives driving the same load." width="540" height="545">
<figcaption>Figure 10. At the same output load, switching from regular threshold voltage (RVT) to low threshold voltage (LVT) can increase leakage. Increasing drive strength can add input capacitance for the preceding driver U.</figcaption>
</figure>

An AND gate outputs 1 only when both inputs are 1. A NAND gate inverts that result. For either gate, exchanging the inputs preserves the output for every input pair. The transistors, pin shapes and timing tables can still be asymmetric. Connecting the late signal to the faster arc can therefore advance the output transition. A multiplexer uses a select signal to choose which data input reaches the output. Swapping the selector with a data input changes the function. Check the supplied equivalence information and the [validator][legality] before exchanging pins.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/pin-swap.svg" alt="The late signal moves from AND input A to B. The calculated output arrival drops from 108 to 100 ps." width="540" height="465">
<figcaption>Figure 11. Add the arc delay to each input arrival and take the larger sum. Moving the signal that arrives at 90&nbsp;ps from A to B advances the output arrival from 90 + 18 = 108&nbsp;ps to 90 + 10 = 100&nbsp;ps.</figcaption>
</figure>

### Why placing a buffer can make a wire faster

A buffer splits a long wire. The original driver charges the first segment and the buffer charges the rest. **The signal arrives sooner if the wire delay saved exceeds the buffer delay and any extra delay from the change in load.**

A driver has to charge the wire and the input of each receiving pin j. Their combined capacitance is the **load** C<sub>L</sub>, often measured in femtofarads (fF). The number of receiving pins is the **fanout**. Two nets with the same fanout can have very different loads if one wire is much longer.

Figure 12 shows two ways to measure time. **Delay** measures how long it takes an input change to reach the output. **Slew** measures how long a single waveform takes to rise or fall between two voltage thresholds. In the **Liberty** library, look up the delay of a cell arc using the input slew and output load. A separate table gives the output slew, which becomes the input slew at the next cell after accounting for the wire.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/slew-load.svg" alt="Rising input and output waveforms with a light and a heavy load. Delay spans the two 50% crossings, and slew spans 10% to 90% of the output." width="540" height="583">
<figcaption>Figure 12. The heavier load pushes the output edge back and stretches it out. These thresholds illustrate the two measurements. Use the thresholds in the actual Liberty file for calculations.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>How does the 50% line in Figure 12 differ from transistor VT?</summary>

**50% is a voltage chosen for timing measurements.** On a 0.8 V supply, mark when a signal crosses 0.4 V. If the input crosses at 10 ps and the output at 35 ps, the delay is 25 ps. If that same output takes 30 ps to rise from 0.08 V to 0.72 V, its 10–90% slew is 30 ps.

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

On a long wire, resistance and capacitance both grow with length. In a simple model, doubling the length quadruples the wire’s own delay. A buffer in the middle drives the second half, so each half contributes only a quarter of the original wire delay.

In Figure 13 the two wire segments therefore contribute 1/4 + 1/4 = 1/2 of the original delay. On a wire with 60 ps of delay that saves 30 ps. Even if the buffer and the change in load add 20 ps, the signal still arrives 10 ps earlier.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/wire-rc.svg" alt="Distributed wire RC without a buffer, with a midpoint buffer and with a buffer one quarter of the way along the wire." width="540" height="536">
<figcaption>Figure 13. Square the length of each separately driven segment before adding the wire delays. The midpoint minimizes this sum for one buffer. The drawing omits buffer delay and pin loads.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>Elmore delay · What if the midpoint is blocked?</summary>

If the only free site is a quarter of the way along, **5/8** of the original wire delay remains. The midpoint would leave **1/2**, but the available site still saves 3/8.

Consider a uniform wire of length ℓ with resistance r and capacitance c per unit length. The wire’s own contribution to **Elmore delay**, a first-order estimate of RC delay, is r c ℓ² / 2. A buffer at the midpoint gives two independently driven halves. Each contributes r c ℓ² / 8, for a total of **r c ℓ² / 4**. If the only legal site is a quarter of the way along, the segments have lengths ℓ/4 and 3ℓ/4. Their total becomes **5 r c ℓ² / 16**.

For a quick comparison, square and add the length fractions. The two positions give (1/4)² + (3/4)² = 5/8 and (1/2)² + (1/2)² = 1/2.

</details>

How much can we save by changing the cell alone? Take a two-input NAND gate from the contest’s [ASAP7 library][asap7]. With input slew fixed at 15 ps and output load at 4.32 fF, lowering VT advances the output by **about 5.34 ps under slow conditions and 2.12 ps under fast conditions**. The same swap can add more setup margin than it takes away from hold.

<details class="ispd-proof" markdown="1">
<summary>Lab · How many picoseconds does one ASAP7 NAND swap buy?</summary>

Find `NAND2x2_ASAP7_75t_R` and `NAND2x2_ASAP7_75t_L` in the [equivalent cell list][cell-groups]. Both are two-input NAND gates with the same nominal drive strength. One has regular threshold voltage (RVT), the other low threshold voltage (LVT). A NAND outputs zero only when both inputs are one. Hold B at one and let A fall from one to zero. Output Y rises. Look for **cell_rise** on the timing arc whose `related_pin` is A. The nearby `rise_transition` table describes the slew of the rising output.

Open the [ASAP7 NLDM libraries][nldm] whose names contain `SIMPLE_RVT_SS` and `SIMPLE_LVT_SS`. NLDM stands for nonlinear delay model. In the filenames, `SS` denotes the slow corner and `FF` the fast one. Check the template for the variable order, here input slew in ps followed by output capacitance in fF. Read the indices on the arc itself when they override the template. A 15 ps input slew and 4.32 fF load sit halfway between 10 and 20 ps and halfway between 2.88 and 5.76 fF. Bilinear interpolation at the center amounts to averaging the four corners of the rectangle.

| Input slew | RVT, 2.88 fF | RVT, 5.76 fF | LVT, 2.88 fF | LVT, 5.76 fF |
|---|---:|---:|---:|---:|
| 10 ps | 21.4107 | 30.8339 | 17.2274 | 24.7196 |
| 20 ps | 24.9434 | 34.3372 | 20.3672 | 27.8371 |

All table entries are in ps. At the slow SS corner the estimated delay goes from 27.8813 to 22.5378 ps, a **5.3435 ps** saving. Repeat the calculation at the same slew and load in the files containing `SIMPLE_RVT_FF` and `SIMPLE_LVT_FF`. The estimate goes from about 15.0301 to 12.9096 ps, a **2.1205 ps** saving. The first number suggests a possible setup gain. The second tells us how much hold margin we might lose. Real input slew differs between corners, and a change in input capacitance requires updating the upstream driver first.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/nand-grid.svg" alt="Two NAND2 delay tables bracket the midpoint at 15 ps input slew and 4.32 fF output load, with B held high." width="540" height="580">
<figcaption>Figure 14. With B high, a falling A makes Y rise. The query lies halfway between the rows and the columns of each SS table, so all four entries have equal weight.</figcaption>
</figure>

</details>

Try delaying just one branch as proposed in [Section 3](#timing). Figure 15 uses a different circuit from Figure 3. Here U is the driver, F is a flip-flop and G is a logic gate. The output `U/Y` drives both `F/D` and `G/A`. F/D fails hold, and the path through G/A has little setup margin.

Buffering only F/D **leaves the connection to G/A intact, yet the signal can reach G/A sooner**. The two branches share driver U, which now has a lighter load.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/branch.svg" alt="Before the edit U drives F and G on one net. After the edit a noninverting buffer drives F on a new net, leaving G connected to U." width="540" height="438">
<figcaption>Figure 15. U/Y still drives G/A. F/D now sees the output of the buffer. Even though G has the same driver, its arrival time can change because the load on n₁ changed.</figcaption>
</figure>

Initially U drives 15 fF of wire plus 8 fF for F and 2 fF for G, or 25 fF. After the split, U sees 9 fF of wire, 2 fF for G and 3 fF for the buffer input, or just 14 fF. An earlier arrival at G/A helps setup on that path but could cause a new hold violation downstream of G.

Does the lighter load on U save power? **Switching power on these two nets actually rises by 12%.** The buffer must charge 6 fF of wire and 8 fF at F. Together the two outputs now charge 14 + 6 + 8 = 28 fF. At the same voltage and number of charges per second, **switching power** scales with capacitance. The increase is **28 / 25 − 1 = 12%**.

To get whole-chip power we also need the switching power of the other nets and the energy consumed inside each cell as its transistors switch. Even when a signal stays constant, a small current can flow, producing **leakage power**.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/cell-power.svg" alt="A capacitor charges from VDD during a rising transition. A small current can still reach ground while the output stays high." width="540" height="532">
<figcaption>Figure 16. During a transition the supply charges the load. Once the voltage settles, leakage can continue. The two equivalent circuits isolate these contributions for one output.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>Estimating switching power and leakage</summary>

Let α count the average number of 0-to-1 transitions per cycle, f the clock frequency and V<sub>DD</sub> the supply voltage. Charging the load once draws approximately C<sub>L</sub>V<sub>DD</sub>² of energy from the supply. Multiply by αf charges per second to obtain power. For leakage, multiply the supply voltage by the leakage current I<sub>leak</sub>.

$$
\begin{aligned}
P_{\rm switch}&\simeq \alpha C_L V_{DD}^2 f,\\
P_{\rm leak}&\simeq V_{DD} I_{\rm leak}.
\end{aligned}
$$

</details>

### Which buffer gives the better PPA trade-off?
{: #ppa }

**Choose the small buffer for F/D in Figure 15.** Assume this path starts with the same timing as the [Section 3 lab](#timing). At a period of 800 ps (1.25 GHz) and skew of 40 ps, setup slack is +30 ps and hold slack is −10 ps. The path needs 10 to 30 ps of extra delay. If the small buffer adds 20 ps and the stronger one adds 8 ps, including load and wiring changes, only the small one meets both checks.

Compare the choices in terms of **PPA (power, performance and area)**.

An earlier arrival on one path can raise the chip’s maximum clock rate only if that path limits the clock rate in the first place.

If the circuit does the same work per cycle, a shorter clock period T increases throughput. At fixed voltage, load and activity per cycle, switching power rises in proportion to that throughput. Only the paths with the tightest setup requirements limit the clock rate. Slowing the clock moves the next edge farther away. It leaves the current edge in place, so a hold violation remains.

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

Figure 17 starts at +30 ps of setup slack and −10 ps of hold slack. As in the lab, assume that each buffer shifts the early and late arrivals by the same amount.

<figure class="ispd-plot" id="ispd-ppa-tradeoff">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/ppa-tradeoff.svg" alt="The two-site buffer leaves 10 ps of both setup and hold slack. The four-site buffer leaves 22 ps of setup slack but misses hold by 2 ps. Their combined net loads are 28 and 30 fF respectively." width="540" height="602">
<figcaption>Figure 17. Only the small buffer keeps both slacks at or above zero in the upper plot. The lower bars add the loads on the original and new nets. Brown squares count the sites occupied by each buffer.</figcaption>
</figure>

- **Performance.** The small buffer leaves 10 ps for each check. The stronger one leaves 30 − 8 = 22 ps for setup but fails hold by 2 ps. Here it pays to spend 20 ps of the original 30 ps of setup margin to meet hold.
- **Power.** The small buffer gives the 28 fF total calculated above. If the stronger buffer has 5 fF of input capacitance instead of 3 fF, the total reaches 30 fF. Relative to the original 25 fF, switching power on these connections rises 12% with the small buffer and 20% with the stronger one at the same voltage and activity.
- **Area.** Assume the two buffers have the same height and occupy two and four sites respectively. On a fixed die, the larger one leaves two fewer sites free. When space is tight, moving neighboring cells can change wire lengths and timing on other paths.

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

First look for a place to put the buffer. Stay inside the existing cell placement region (**core**) on the chip (**die**). Leave large predesigned blocks (**macros**) and regions reserved against placement (**blockages**) alone. The die and core boundaries, I/O, power network, routing resources and protected objects are fixed. Preserve the clock tree down to the cell types, locations, connections and receiving pins (**clock sinks**). On a protected register's data input the [checker traces the logical source and polarity][protected]. This distinction lets a legal repeater change the immediate data net without granting permission to modify the register.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/legal-site.svg" alt="A three-site buffer overlaps U4 in row 2 but fits at sites 4 through 6 in row 3, clear of the fixed clock cell and blockage." width="540" height="514">
<figcaption>Figure 19. This separate placement example uses a three-site buffer. It overlaps U4 in the second row but fits in three consecutive sites in the third. Check the row orientation and power rails as well.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>Check a replacement master against the contest restrictions</summary>

The [destination check][blocked] excludes newly inserted or changed masters matching `*x1p*_ASAP7*`, `*xp*_ASAP7*`, `SDF*` or `ICG*`. An approved group alone does not override that test. The input can already contain such cells. Do not treat the list as an instruction to delete them. Gate cloning and general logic restructuring are [outside the allowed transformations][cloning].

</details>

**Decide which edits to make with your own algorithm.** The organizers [allow][clarify] OpenROAD infrastructure such as OpenDB, OpenSTA, global routing, parasitic estimation and detailed placement for legalization. The organizers use **Resizer** to produce a reference design. Contestants may not invoke its optimizer, directly or indirectly, through Tcl, Python bindings or C++ wrappers. That includes calls to `repair_design` and `repair_timing`. Returning the untouched input or replaying a stored solution for each design is also prohibited.

Suppose we have found two adjacent sites for the small buffer in Figure 17 and verified its connections. The next test is whether that same choice still works when temperature or voltage changes.

## 5. One layout, three or six timing scenes
{: #scenes }

The small buffer in [Figure 17](#ispd-ppa-tradeoff) leaves 10 ps of hold slack at F/D. That margin depends on operating conditions. If the new data arrives 12 ps earlier while the clock arrival and hold requirement stay fixed, the slack falls to 10 − 12 = **−2 ps**. The violation is back.

A **corner** specifies the process model, supply voltage and temperature (PVT). A **mode** determines how the chip operates, including which clocks and paths are active. Pair one corner with one mode to get a **scene**. Three corners in normal operation (functional mode) give three scenes. Scan designs add a test mode at each corner, bringing the total to six. The evaluator uses the same DEF and Verilog netlist in every scene.

The [library list][libraries] pairs **BC** (best case) with fast `FF` files, **TC** (typical case) with `TT` and **WC** (worst case) with slow `SS`. In the NAND example in Section 4 the same swap saves 2.12 ps at BC and 5.34 ps at WC. The “best” case for cell speed can be the hardest for hold. Since the clock period can also vary by corner, check setup and hold in each scene.

The [six public cases][bench] use the same standard cell library from [ASAP7][asap7], a research kit that models a 7 nm process. The 7.5-track designation describes cell height in units of routing pitch, the spacing between neighboring wiring tracks. The [contest description, §5][rules] lists the number of cell instances and utilization, the fraction of placement space they occupy. Read the periods in BC / TC / WC order.

| Case | Instances | Utilization | Hold uncertainty (ps) | Periods (ps) |
|---|---:|---:|---:|---|
| `aes` | 15,343 | 50% | 55 | 248 / 308 / 429 |
| `aes/scan` | 15,362 | 50% | 55 | 248 / 308 / 429 |
| `jpeg` | 56,061 | 65% | 35 | 407 / 550 / 770 |
| `jpeg/scan` | 56,199 | 65% | 35 | 407 / 550 / 770 |
| `nyuzi` | 337,874 | 55% | 50 | 787 / 1,012 / 1,444 |
| `coralnpu` | 1,300,007 | 70% | 50 | 1,358 / 1,850 / 2,779 |

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/corners.svg" alt="The public AES clock has periods of 248 ps at BC, 308 ps at TC and 429 ps at WC, plotted to the same scale." width="540" height="348">
<figcaption>Figure 20. The intervals between rising edges come from the public AES constraints. Compare both the cell delays and the clock period when moving across corners.</figcaption>
</figure>

In the first row, AES has 248 ps between rising edges at BC and 429 ps at WC. A faster cell at BC also has less time to deliver the data. The clock edge can arrive slightly earlier or later than expected. The constraints reserve 55 ps for **hold uncertainty** on AES. STA already includes that margin in the required time. The scorer later compares the resulting **hold WNS** with a 10 ps tolerance. Adding that 10 ps to the timing constraint would understate slack by 10 ps.

### What scan changes

To test a manufactured chip, we need to load known bits into internal registers and read back the results. There are too few external pins to access every register directly. **Scan** connects registers into a chain during testing.

1. **Shift in.** A selector (multiplexer) at each register chooses the serial input SI. Each clock advances the test pattern by one position.
2. **Capture.** Select the usual data input D and store the result from the logic under test.
3. **Shift out.** Select SI again and clock the stored bits out for comparison with the expected result.

During shifting, one register feeds its immediate neighbor as in [Figure 1C](#two-samples). The short path bypasses gates used in normal operation. With the same clock skew, fresh data can now arrive too early.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/scan-chain.svg" alt="A scan multiplexer selects a path through logic at D or the short connection from the previous register at SI." width="540" height="538">
<figcaption>Figure 21. Follow the highlighted connection in each mode. In shift mode the new bit can reach the next register after very little data delay, making hold especially sensitive to skew.</figcaption>
</figure>

Each [scan design][scan] has four chains, with 562 scan flip-flops in total on AES and 4,325 on JPEG. The **Synopsys Design Constraints (SDC)** files specify which paths to check in each mode.

- With `scan_enable=0`, timing excludes paths ending at SI.
- With `scan_enable=1`, the test clock shifts the bits and the test SDC excludes functional paths ending at D.

Three corners × two modes give six scenes. Compare `BC` and `BC_test` to see what changes under the same fast corner when the chip switches modes.

Under the current weights, setup, power and **electrical rule checking (ERC)** count in the three functional scenes. ERC checks limits on transition time (slew), load capacitance and fanout. Hold counts in **all six scenes**.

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
| Technology and cell LEF | Tracks, layers, sites, cell outlines, obstructions and pin geometry. Liberty supplies electrical timing, power and logic models. |
| `mcmm.tcl`, `sdc/` | Active scenes, clock definitions, propagated clocks, case analysis, uncertainties and exceptions. |
| `rc.tcl` or platform RC | Per-corner wire parameters. Nyuzi scales capacitance by 0.9 / 1 / 1.1. |
| `macros/` | Additional LEF and Liberty for the hard macros on Nyuzi and Coral NPU. |

Load the standard-cell Liberty files (ps, fF) before the macro files (ns, pF). [The first Liberty file sets OpenSTA's units][units]. An SDC `set_units` cannot repair a reversed order here. Macro slew uses 20–80% thresholds and standard cells use 10–90%. Let the timer convert between them.

Read each exception in its mode. Nyuzi and Coral NPU exclude hold checks starting at input ports or ending at hard-macro inputs. The AES scan test mode excludes hold paths starting at input ports. Do not turn those into blanket setup exceptions. Scan-chain metadata can help with diagnostics, but the evaluator reads the circuit and its constraints.

</details>

## 6. How much is one picosecond worth?
{: #score }

Start with a design that has three functional scenes. Consider **only the hold WNS term in one scene**. Improving WNS from −12 to −11 ps earns **about 0.03333 points**. Moving from −9 to −8 ps earns **zero**, even though the change is still 1 ps.

In the first case the excess over the 10 ps tolerance falls from 2 ps to 1 ps. Divide the 1 ps reduction by the tolerance and apply the [scene weight][config] of 1/3. That gives (1 / 10) × (1 / 3) ≈ 0.03333 points. The scan design above divides the hold weight evenly among six scenes. The same improvement in just one scene earns (1 / 10) × (1 / 6) ≈ **0.01667 points**. Both estimates omit the small correction in the denominator.

In the second case both values fall within the tolerance. There was no penalty to recover.

For setup WNS, the gain depends on the fraction of the original deficit recovered. If the input had −200 ps, recovering 1 ps earns roughly 1 / 200 times the scene weight of 1/3, or **0.00167 points**. The [scoring code][scorer] and its [configuration][config] specify a different comparison for each quantity.

| Quantity | Compared with |
|---|---|
| Setup, dynamic power, leakage, electrical violations | The released unoptimized case, `baseline.csv` |
| Hold and overflow | Absolute tolerance or threshold |
| Average displacement | The organizers’ optimized result, `resizer.csv` |
| Tool and total-flow runtime | The two reference times in `runtimes.json` |

Read the subscripts in the equations as labels on three reports. B is the original design (`baseline.csv`), X is the legal candidate (`summary.csv`) and R is the organizers’ Resizer reference (`resizer.csv`). The [weights][config] are **provisional as of December 14, 2026**.

For one benchmark, start with the setup and power contribution P<sub>PPA</sub>. Subtract the penalties for hold H, electrical violations E, average cell movement D and routing overflow O (demand beyond available capacity). This gives **Q₀**, the score excluding runtime. Subtract the runtime term to get the full score Q. Higher is better.

$$
\begin{aligned}
Q_0 &= P_{\rm PPA}-H-E-D-O,\\
Q &= Q_0-R_{\rm time}.
\end{aligned}
$$

### Setup and power

Look at setup WNS in the same scene before and after an edit. Keep the negative sign and use ns. One nanosecond (ns) is 1,000 ps, so a slack of −50 ps becomes −0.05 ns. With no violation, record zero. Now compare two designs that both recover 50 ps.

- From −0.20 to −0.15 ns, we recover 50 ps out of 200 ps. That earns about 0.25 points before scene weighting.
- From −1.00 to −0.95 ns, we recover the same 50 ps out of 1,000 ps. That earns about 0.05 points.

Repeat the calculation for setup TNS and add the two gains. Each functional scene counts for 1/3. A new violation in a previously clean scene can be very expensive because the scorer divides by just 0.000001 ns in that case.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/normalization.svg" alt="A 50 ps improvement removes one quarter of a 200 ps deficit but only one twentieth of a 1,000 ps deficit." width="540" height="345">
<figcaption>Figure 23. Both green segments have the same length. The original deficit sets the denominator, so the first gain is about five times the second before weighting.</figcaption>
</figure>

The [evaluator][power-metrics] records **switching power across all nets plus internal cell power** in `dynamic_power_w`. The 12% increase on the two nets in [Section 4](#ppa) alone cannot tell us the percentage change in this column.

Power earns points when it falls. Divide the savings in dynamic power and leakage power by their respective input values. Each fraction has a coefficient of 0.05. Cutting either one by 10% in every functional scene earns 0.05 × 0.10 = 0.005 points.

<details class="ispd-proof" markdown="1">
<summary>How the scorer combines setup and power</summary>

Let x be setup WNS or TNS in ns. The gain g compares the candidate value x<sub>X</sub> with the original x<sub>B</sub>. The scorer adds a small constant ε<sub>t</sub> (epsilon) **inside** the absolute value in the denominator. Keep full precision until the end.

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

The stronger buffer leaves a 2 ps hold violation at F/D. If that is the only violation in the scene, **the hold penalty is zero**. In each scene the scorer checks two limits independently. The largest deficit (the magnitude of WNS) has a **10 ps** allowance. The sum of all deficits (the magnitude of TNS) has a **1 ns = 1,000 ps** allowance. In this example both deficits are 2 ps.
{: #hold-limits }

Even the initial −10 ps in the [Section 3 experiment](#timing) falls exactly on the WNS threshold and incurs no WNS charge. Violations at other endpoints add to the total, so check TNS as well.

Suppose hold WNS is −0.012 ns and hold TNS is −0.60 ns. In a three-scene design, here is what this scene costs.

- **WNS.** The worst deficit exceeds 0.010 ns by 0.002 ns. Divide the excess by the tolerance plus 0.000001 ns. That gives 0.002 / 0.010001 ≈ 0.200 points. Apply the scene weight of 1/3 to get about 0.06666 points.
- **TNS.** The total deficit of 0.60 ns stays within 1 ns. This term costs zero.

Improving WNS to −0.009 ns clears the WNS penalty. Improving it again to −0.002 ns reduces the violation without earning more WNS points. The reverse can also happen. If 200 endpoints each have −6 ps of hold slack, WNS is within tolerance but TNS is 200 × (−6 ps) = −1.2 ns. Only TNS exceeds its allowance, by 0.2 ns. With three scenes, this one costs about 0.2 / 3 = **0.06667 points**.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/cost.svg" alt="The hold WNS penalty is zero through 10 ps and increases linearly beyond it. At 12 ps it is approximately 0.2 before weighting." width="540" height="424">
<figcaption>Figure 24. In a three-scene design, each 1&nbsp;ps reduction in the portion of the worst deficit above 10&nbsp;ps earns about 0.03333 points if that endpoint stays worst. Inside the tolerance the slope is zero.</figcaption>
</figure>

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

Speeding up a path can push hold beyond its tolerance and cost more than the setup gain. Consider two legal AES candidates. One earns 0.024 more points for setup, loses 0.003 points on power and incurs an extra ERC penalty of 0.002. Holding everything else fixed, **ΔQ₀ = 0.024 − 0.003 − 0.002 = +0.019**.

Suppose the edit adds 10 seconds to the tool run and nothing else slows down. The whole flow takes 10 seconds longer too, since it includes the tool. Each time term has a coefficient of 0.05. Using the [AES reference times][times], the cost is 0.05 × (10 / 83.357 + 10 / 255.5233) ≈ 0.00796. The candidate still leads by **0.0110 points**.

Now suppose the faster path also pushes hold WNS from −9 to −11 ps in one corner. TNS stays within tolerance. Only 1 ps of that 2 ps regression lies beyond the threshold, but it costs 0.001 / 0.010001 / 3 ≈ 0.03333 points. The net change is **−0.0223**. A single endpoint can reverse the decision.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/score-swing.svg" alt="The example score change shrinks from +0.0190 to +0.0110 with runtime and turns negative at −0.0223 with hold." width="540" height="377">
<figcaption>Figure 27. The top bar shows the gain before runtime costs. The next two bars include the extra runtime and then the hold penalty. Moving from −9 to −11&nbsp;ps puts just 1&nbsp;ps beyond the hold tolerance, enough to erase the gain.</figcaption>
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

The input exceeds both limits and loses **0.412158 points at BC alone**. The worst endpoint accounts for 0.285576 points. The combined deficit across 195 endpoints accounts for 0.126582.

<details class="ispd-proof" markdown="1">
<summary>Convert units and apply the scene weight to get 0.412158 points</summary>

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

**The reference incurs no hold penalty at the other two corners either.** Compare the TC and WC rows of the [input][aesb] and [reference][aesr] files.

- **TC** goes from 109 failing endpoints to 95. In the reference, the largest deficit is 5.0452 ps and the total is 200.604 ps.
- **WC** goes from 47 failing endpoints to 44. The largest deficit is 3.8536 ps and the total is 65.934 ps.

All three corners stay within the 10 ps and 1,000 ps limits. The same pin can fail at several corners, so 7 + 95 + 44 does not count distinct failing pins. With the reference hold penalty at zero, the next step is to compare the setup gain with the power cost.

Start with the **WC row and setup columns** in the same two files. WNS improves from −0.444280 to −0.261485 ns. The circuit recovers 0.182795 ns out of 0.444280 ns, earning roughly 0.13715 points after weighting by 1/3. TNS improves from −65.486745 to −42.256623 ns, adding 0.11824. WC supplies about 0.25539 setup points. Repeating this calculation for BC and TC brings the total to 0.61574.

Power moves the other way. At BC, dynamic power rises from 0.250 to 0.307 W, about 23%. Leakage rises from 24.3 to 46.9 µW, about 93%. Those increases cost about 0.00380 and 0.01550 points respectively after weighting. Leakage rises by far fewer watts, but it nearly doubles relative to its own starting value.

Across all three corners, the 0.6157 points gained on setup outweigh the 0.0577 lost on power. That leaves the AES reference with **P<sub>PPA</sub> ≈ +0.5580**.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/aes.svg" alt="The AES reference earns about 0.6157 setup points and 0.0333 from reduced electrical violations while losing 0.0577 to power." width="540" height="432">
<figcaption>Figure 29. Using the public reference as candidate X gives Q₀ = 0.591343. Hold is within tolerance, overflow is zero and displacement equals its reference value. The negative ERC penalty adds to the score.</figcaption>
</figure>

At WC all 79 slew violations disappear. The total excess falls from about 1,565.054 ps to zero, contributing another 0.0333 points through ERC. That brings the **reference score before runtime** to 0.5580 + 0.0333 ≈ **0.5913**. The reference has H(R) = 0. The original 0.412158-point penalty is already subtracted from Q₀(B), so the difference Q₀(R) − Q₀(B) counts the hold improvement exactly once.

Compared with itself, the input has zero change in setup, power and ERC. Overflow is also zero. Displacement, however, is measured against the reference. The input cells have never moved, so D is negative. Subtracting it adds about 0.049993 points.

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

Compare a new candidate’s gain Q₀(X) − Q₀(B) with that 0.953508 gap. If the gain is 0.10, then 0.10 / 0.953508 ≈ 10.5% of the gap has closed. A candidate that beats the reference passes 100%.

### What limits each of the six designs?
{: #the-six-cases-tell-different-stories }

On the AES input, the WNS term accounts for **0.285576 / 0.412158 ≈ 69.3%** of the hold penalty. Fixing one endpoint may recover only part of that amount because a different endpoint can take over as the worst. On JPEG the accumulated deficits dominate. On the two scan designs, the entire input hold penalty comes from test mode.

In this comparison of the [public results][references], H(B) and H(R) are the hold penalties on the input and reference. G(R) sums the reference’s weighted setup contributions.
{: #design-costs }

Q₀(R) is the reference score excluding runtime. For this table only, setting both runtimes to their respective reference values in memory makes the runtime term zero. The last column gives the cost in points if tool time and flow time each increase by one second.

| Case | H(B) | H(R) | G(R) | Q₀(R) | Δcost / s |
|---|---:|---:|---:|---:|---:|
| AES | 0.4122 | 0 | 0.6157 | 0.5913 | 0.0007955 |
| AES scan | 5.2810 | 0.8584 | 0.6223 | −0.2581 | 0.0004834 |
| JPEG | 1.3946 | 0 | 0.7542 | 0.7735 | 0.0004648 |
| JPEG scan | 12.9677 | 0.1754 | 0.7520 | 0.6952 | 0.0001918 |
| Nyuzi | 247.7076 | 6.8010 | 0.5965 | −6.0508 | 0.0000256 |
| Coral NPU | 373.5708 | 1.8767 | 0.6194 | −1.2489 | 0.0000035 |

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/six-cases.svg" alt="Hold penalty remaining as a percentage of the input ranges from zero on functional AES and JPEG to 16.25% on AES scan." width="540" height="439">
<figcaption>Figure 30. Divide each reference penalty by its own input penalty. Coral NPU retains only about 0.5%, but that small fraction still costs roughly 1.88 points.</figcaption>
</figure>

Eliminating the input hold penalty on AES would recover 0.4122 points if nothing else changed. On AES scan even the reference loses 0.8584 points to hold. To choose a specific edit, trace the largest penalties back to the paths responsible.

1. **Compare WNS and TNS on AES and JPEG.** On AES, start by comparing the two worst hold slacks. On JPEG the worst BC miss is only about 10.215 ps, but the total is about 5.162 ns. Fixing the single worst endpoint would leave most of JPEG's penalty intact.
2. **Diagnose scan by mode.** In the AES and JPEG scan designs, the entire input hold penalty comes from the three test scenes. The BC test scene alone costs JPEG scan about 8.797 points. Improving functional setup can leave scan hold unchanged.
3. **Estimate memory needs before scaling up.** Coral NPU has about −814 ns of BC hold TNS against a 1 ns tolerance. Even a gain of hundreds of points can leave Q₀ negative. Try processing endpoints as a stream and keeping only the most promising candidates in memory before attempting to store every path.

## 8. Reproduce the public results and run AES locally
{: #run }

The published reports and Python are enough to check the scores in [Section 7](#public-data). Choosing a path to fix among the 195 failing AES endpoints takes more detail. Running the evaluator in Docker produces the path reports.

- **To check the arithmetic**, run the four Python examples. To check all six scores excluding runtime, also get the public files with Git and expand the six-row calculation below.
- **To generate the reports**, get the public files and run the original AES design. You can [practice reading a path in Section 9](#path-ledger) without installing Git or Docker.

### Four experiments with Python alone
{: #examples }

Save [worked_examples.py]({{ site.baseurl }}/assets/code/ispd-2027/worked_examples.py) and open a terminal in the directory where you saved it. You'll need Python 3.8 or later and no extra packages.

```bash
python3 worked_examples.py
```

Look for the line `20 10 10 True`. Adding 20 ps leaves 10 ps for setup and 10 ps for hold in the [timing experiment](#timing). The file also calculates the public AES hold penalty, traces one example path and compares two edits. Only the penalty uses measured AES values.

The example calculates the AES input BC hold penalty of about **0.412158 points** using numbers embedded in the code. Get the public repository to read the CSV values directly and repeat the calculation on the other five designs.

### Get the public files

Git retrieves the public files. The long string in `checkout` identifies the [exact revision][snapshot] used in Section 7. Check that `rev-parse` prints that same string.

Start in a terminal on your computer (the **host**). Set aside `solution` for your own code and `runs` for the results. The Docker instructions later in this section assume a Linux x86-64 host.

```bash
mkdir ispd27-work && cd ispd27-work
git clone https://github.com/ABKGroup/ISPD27-Contest.git
git -C ISPD27-Contest checkout --detach d8c5a39b0ca15f7b7cd516db3e1ab536946695d0
git -C ISPD27-Contest rev-parse HEAD
mkdir solution runs
```

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/local-flow.svg" alt="The host folder is mounted at /work. The reference script, public repository, solution and runs sit side by side." width="540" height="439">
<figcaption>Figure 31. The Python script reads the released files on the host. Inside the container the evaluator writes a new session under /work/runs. Both paths point to the same directory tree.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>Reproduce the six rows with Python before starting Docker</summary>

With Python 3 installed on the host, save [inspect_reference.py]({{ site.baseurl }}/assets/code/ispd-2027/inspect_reference.py) in `ispd27-work` beside the cloned repository. From that directory, run the command below. The parentheses keep your shell in the working directory for the Docker commands that follow.

```bash
(cd ISPD27-Contest && python3 -B ../inspect_reference.py --details)
```

Compare the AES row with Section 7. Expect `input-H` = 0.4122 and `ref-Q0` = 0.5913. The detailed output also gives Q₀(B) and Q₀(R) − Q₀(B).

The script’s `ERC` column reports the penalty E. For AES, `ERC` = −0.0333 means the contribution −E in [Section 7](#public-data) is +0.0333.

The script imports `read_summary` and `calculate` from the checked-out `evaluator/score.py`. It scores the original and reference designs in memory against the same baseline, leaving the public files unchanged. This verifies the arithmetic. Measuring a submission score also requires a timed run.

If the values differ, check the Git revision, scoring weights, scene names and units. In particular, `aes` and `aes/scan` have separate reference directories.

</details>

### Run the original AES circuit

A Docker **image** packages the tools and their dependencies. A **container** is a running instance of that environment. In the host terminal, run these commands from `ispd27-work`. The final command opens a shell inside the container.

The `-v` option makes your current directory available as `/work` inside the container. Files written there survive when `--rm` removes the container on exit. Changes to the mounted checkout also persist, so direct new results to `/work/runs`.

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

If a tool is missing or either resource is exhausted, stop here. Otherwise create a fresh results directory. `$root` expands to its path. The next command runs the evaluator on the **unchanged input**.

```bash
root=$(mktemp -d /work/runs/session.XXXXXX)
printf 'Session directory: %s\n' "$root"
bash evaluator/eval.sh aes "$root/input"
head -4 "$root/input/summary.csv"
```

A successful run prints a header and three rows, one per functional scene. Match the rows to the [released CSV][aesb] by corner. Compare WNS and TNS, including their signs, and the counts of violating endpoints. Check the periods in `$root/input/final_timing/clocks.tsv`. The summary expresses slack in ns, while the endpoint report uses ps. Running the original circuit tests the environment. A contest submission must change the design.

Once you see 195 hold violations in the BC row, continue to [Section 9](#optimizer) in the same shell. To resume in a new container, mount the same directory at `/work` and rerun the tool checks above, including the check that sets `OPENROAD_EXE`. Instead of calling `mktemp` again, set `root=/work/runs/session.XXXXXX` using the six characters at the end of your saved path.

This `eval.sh` run checks the design files. The single `runtime_s` column in a CSV is insufficient to compute the full score. The [launcher in Section 9.3](#timed-run) measures the optimizer and the whole flow separately.

<details class="ispd-proof" markdown="1">
<summary>What if the inputs end in .gz?</summary>

The functional AES and JPEG inputs are already unpacked. For compressed cases, unpack the two input files once and keep the originals. For example, run `gunzip -k benchmarks/jpeg/scan/input.def.gz benchmarks/jpeg/scan/input.v.gz` for JPEG scan.

</details>

## 9. From an AES timing report to the first cell change
{: #optimizer }

The [original AES run in Section 8](#run) produced two views of the same circuit. Use the **endpoint table** to reproduce the 195 BC hold violations and the two slack metrics from [Section 7](#public-data). Use the **path reports** to trace a signal through the gates and wires. The violation count alone cannot identify a cell to change.

### 9.1 From 195 endpoints to one path

The [final timing reports][tcl] include `endpoints.tsv`, which gives the worst reported slack for each endpoint, scene and check. Keep rows with `BC` in column 1 and `hold` in column 2. Count the negative values in column 5, take their minimum for WNS and sum them for TNS. Divide the two results by 1,000 to convert ps to ns for comparison with the CSV.

Check the two endpoints with the least slack. Fixing the worst one can leave the other setting WNS.

<details class="ispd-proof" markdown="1">
<summary>Terminal exercise · Count violations and find the two endpoints with the worst hold slack</summary>

The `awk` command reads the tab-separated rows. Column `$3` is the endpoint, `$4` the startpoint and `$5` the slack. While computing the totals, keep the two rows with the least slack.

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

Convert the BC hold WNS in the [original CSV][aesb] to ps and you get about **−18.56813 ps**. With the clock arrivals and hold requirement fixed, how much delay does this endpoint need? It depends on the target.

- **To clear this path’s hold violation**, delay its earliest arrival by about 18.56813 ps to reach zero slack.
- **To bring this path within the WNS tolerance**, cover just the excess beyond 10 ps, about **8.56813 ps**. Adding 8.57 ps, for example, leaves about −9.99813 ps of slack. The path still fails hold but lies within the scoring tolerance.

If another endpoint has less than −10 ps of slack, WNS still incurs a penalty. TNS depends on the sum across all failing endpoints. Near a threshold, use the full precision of the report to make the decision.

Now open the two [OpenSTA][sta] reports to locate a segment you could change.

- **`BC_min_paths.rpt`** traces early arrivals under fast conditions. To investigate **where to add delay**, follow a path to one of the 195 hold violations we just counted.
- **`WC_max_paths.rpt`** traces late arrivals under slow conditions. We use this report in [Section 9.2](#vt-step) to choose **where to reduce delay**.

In `BC_min_paths.rpt` compare `Endpoint:` and `Startpoint:` with columns 3 and 4 of the row with the worst slack. The header may name a register, so also check the pins along the path and its final slack. Read past line 70 if necessary. The [evaluator][tcl] requests at most 20 paths per group in the detailed report. Ties and truncation can change which path appears.

For the **data delay**, sum the increments (`Incr`) from the launch register’s clock-to-Q through the receiving D. For the **arrival time**, add the launch clock arrival once. The capture clock and setup or hold requirement belong on the required-time side.

Apply the same method to the late path in [Figure 7](#ispd-slack-window). Figure 1C used a 25 ps clock-to-Q delay to illustrate correct sampling. Figure 33 uses the slow case from [Section 3](#timing). It breaks the **770 ps data delay** into an 80 ps clock-to-Q delay and three more segments. Adding the 100 ps launch time gives an **arrival time of 870 ps**. The `Path` column contains running totals. Summing them would count earlier segments several times.

<figure class="ispd-plot" id="path-ledger">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/path-ledger.svg" alt="Clock reaches L at 100 ps. The path reaches L/Q, U/A, U/Y and R/D at 180, 290, 610 and 870 ps." width="540" height="490">
<figcaption>Figure 33. The two blue wires contribute 110 and 260&nbsp;ps. The green gate contributes 320&nbsp;ps. Include the 80&nbsp;ps from the launch clock pin to Q to recover the 770&nbsp;ps data delay.</figcaption>
</figure>

For example, the signal reaches `U/A` at 290 ps. Crossing the cell to `U/Y` takes 320 ps, so the row for `U/Y` reads `Incr` = 320 ps and `Path` = 290 + 320 = 610 ps. The wire to `R/D` adds 260 ps.

$$
\begin{aligned}
A_D &= 100+(80+110+320+260)\\
    &= 870\ \mathrm{ps},\\
S_{\rm setup} &= 900-870=+30\ \mathrm{ps}.
\end{aligned}
$$

The 100 ps is the clock arrival at L. The 80 ps is the time from that edge to Q. Count each once. The 900 ps deadline comes from 800 + 140 − 40. For a hold report, reverse the subtraction and take arrival minus required time.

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

<details class="ispd-proof" markdown="1">
<summary>Reading a path in the contest version of OpenROAD</summary>

Tcl is the command language used here to drive OpenROAD. `foreach` loops over scenes and checks. `max` requests late paths, `min` early ones. Use this **inside an initialized OpenROAD session**. The shell that ran `eval.sh` cannot see the circuit after that process exits.

Run these commands in an analysis session with the design, libraries, modes, scenes, SDC, propagated clocks and routed RC already loaded. The [evaluation Tcl][tcl] shows how the evaluator generates the reports.

```tcl
foreach scene {BC TC WC} {
    foreach kind {max min} {
        report_checks -scenes $scene -path_delay $kind \
            -group_path_count 10 -endpoint_path_count 1 \
            -format full_clock_expanded -digits 6 \
            -fields {slew capacitance fanout}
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

So far the organizers’ tools have analyzed the input. **Choosing a cell, making the replacement and deciding whether to keep it are tasks for your own program.** The earlier Python examples do calculations only, so they leave `solution` empty.
{: #vt-step }

**Why start with WC setup after studying BC hold?** Fixing early BC arrivals would mean delaying those branches. For a first edit, try a VT swap that fits the existing site. Its purpose here is to speed up a late WC path. A short BC path through that cell can get faster too, so the **BC report checks for side effects**.

In the actual `WC_max_paths.rpt`, pick a path with negative setup slack. Look for a combinational cell with a faster, lower-VT variant that fits the same site and footprint. Test cells in order of estimated delay savings on this path, largest first. Break ties by full instance name.

Suppose the NAND swap in [Section 4](#moves) saves 5.34 ps at WC and 2.12 ps at BC. Hold all other increments fixed. A path with −4 ps of WC setup slack reaches **−4 + 5.34 = +1.34 ps**. A different path through the same NAND with +1 ps of BC hold slack reaches **1 − 2.12 = −1.12 ps**. The swap fixes one setup violation and creates a hold violation.

Log new violations separately from the hold penalty. A −1.12 ps slack alone falls inside the WNS tolerance but contributes to TNS. With more initial hold margin at H, as in Figure 34, the same swap can leave both paths passing.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/vt-trial.svg" alt="The same NAND drives a long path to S and a short path to H. Both arrivals move earlier after a faster cell replaces it." width="540" height="484">
<figcaption>Figure 34. Replacing U advances both arrivals. S gains setup margin and H loses hold margin. In this drawing H starts with enough slack to keep passing hold after the change.</figcaption>
</figure>

Two paths alone cannot tell us whether to keep the swap. For the first experiment, keep an edit for further verification only if it **passes legality checks, improves the overall setup score and increases neither the hold penalty nor electrical violations in any scene**.

1. **Build a legal move set.** Exclude protected objects and prohibited target cells. Require identical function, pin interface, site and dimensions for this experiment. Verify the actual library entries and approved group for each replacement.
2. **Estimate the local benefit.** Interpolate the original and proposed timing arcs at the observed input slew and output load. Estimate the change in load on the preceding driver. Check every affected downstream branch for lost hold margin.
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

In this pseudocode `parent` is the last accepted design, initially the original input. `best` holds only a verified, changed design. An optimizer running on a hidden case must estimate the effects of its edits using information available at runtime. Use the public reference tables for offline comparisons.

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
    if checked.valid and acceptable(checked, parent):
        parent = checked
        best = checkpoint_pair(checked)
return best if best exists else failure
```

- A rejected trial must leave the parent’s hashes and metrics unchanged. Test both a missing timing report and a timeout.
- Base the decision on the edits actually written to the files. Record how many you attempted and how many remain, including after a partial rollback.
- Replaying with a fixed seed, load order, thread count and tie-break key should reproduce the choice order. If wall time can change where the loop stops, log the stopping condition separately.

A stable instance ID is a useful last tie-breaker. Avoid creating a priority rule from a known benchmark's name, size signature or stored endpoint list.

</details>

### 9.3 Validate the output and time the optimizer
{: #timed-run }

If you already have a modified DEF and Verilog pair, the expandable example checks those files. If your optimizer is ready, the commands that follow measure runtime and the full score. If `solution` is still empty, skip to the [two paths in Section 10](#rank-edits). You can work through them by hand.

<details class="ispd-proof" markdown="1">
<summary>Check a saved pair without timing the optimizer</summary>

**To check an existing DEF and Verilog pair**, replace the two example paths below and run `eval.sh`. Skip this command for a timed run. The launcher evaluates the files your optimizer produces.

```bash
# Existing files only
bash evaluator/eval.sh aes "$root/recheck" \
  --def /path/to/aes.def --verilog /path/to/aes.v
```

</details>

For a timed run, put your own optimizer, `setup.sh` and `run.sh` in `/work/solution`. Run `(cd /work/solution && bash setup.sh)` once in the container. The parentheses keep the directory change local to the installation step. The [launcher][launcher] assumes setup is complete. It sets environment variables and appends four arguments to your command.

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

After setup, run the following from the repository root inside the container. Replace `trial-01` with a fresh directory name on each subsequent run.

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

In the final command’s output, `score` is the total including runtime. To diagnose a loss as in [Section 6](#score), compare `ppa` (setup plus power), the hold penalty and runtime terms under `components`. Open `scenarios` to find the conditions responsible.

Read `tool.log` and `evaluation.log` in the trial directory. Under `evaluation/`, inspect `legality.json`, `summary.csv`, `final_timing/`, `runtimes.json` and the resulting `score.json`. Preserve the evaluated files. If the [score command][eval] fails because the reference path is wrong or the output name is taken, correct the path or choose a new score filename and rerun just `score.py`. If validated files changed or the timing record is missing, start a fresh timed run.

<details class="ispd-proof" markdown="1">
<summary>What to inspect when the tool exits successfully but the score is missing</summary>

| Symptom | Inspect first |
|---|---|
| Neither required file appears | Use `OUTPUT_DEF` and `OUTPUT_VERILOG`. Check whether the wrapper assumed it was launched from the ZIP directory. |
| Structure fails | Compare the new masters with the allowlist and blocked patterns. Check new net names, load sets, polarity, protected objects and DEF/Verilog agreement. |
| Geometry fails | Look for overlap, row or site mismatch, blocked regions or a shifted fixed object. |
| Timing looks implausible | Check ps versus ns, fF versus pF, Liberty order, scene-specific SDC, clock propagation and the final parasitic reload. |
| Score is rejected after a good evaluation | Verify successful completion, correct scenario set, untouched artifacts, matching reference times, correct benchmark paths and a new score output path. |

A standalone `eval.sh` run lacks a timed launcher record. The contest’s treatment of invalid outputs depends on other teams’ results. Since those are unavailable locally, mark a failed trial as a failure instead of assigning it a score.

</details>

## 10. Which cell should change next?

Start with the legal edit that promises the largest net gain across all affected endpoints. A large speedup on one path can have surprisingly little effect on the score.
{: #rank-edits }

### Why a 5 ps speedup can improve WNS by just 1 ps
{: #why-a-faster-path-can-leave-wns-unchanged }

Section 9.2 ranked cells by how much faster they could make one critical path. Suppose a VT swap on a NAND gate saves 5 ps on path A. In Figure 37, setup WNS improves by **only 1 ps** because path B takes over as the worst path.

A and B feed the same D with the same deadline. Assume every other path has slack better than −39 ps. Before the swap A sets WNS at −40 ps and B has −39 ps. After the swap A reaches −35 ps, so B sets WNS at −39 ps. Even saving another 5 ps on A would leave WNS unchanged.

To spot this switch in a report, record the original critical path (the one with the least slack). Keep the scene, clock edges, transitions and **ordered pins and arcs**. Two paths can share both endpoints and still diverge in between. After the swap, check that exact path alongside the new worst path. If A itself gains less than 5 ps, look for changes in slew, load, routing and clock arrival along the way.

<figure class="ispd-plot" id="choose-edit">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/path-switch.svg" alt="Path A improves from −40 to −35 ps. The other path through B stays at −39 ps, limiting the WNS gain to 1 ps." width="540" height="457">
<figcaption>Figure 37. Both routes end at the same register. Saving 5&nbsp;ps on A buys only 1&nbsp;ps of WNS because B now determines the latest arrival.</figcaption>
</figure>

Now compare edits that affect several endpoints. For each endpoint, take the smallest slack among its paths. The smallest of those values, capped at zero, gives WNS. Remember to include the worst **unaffected** endpoint. It could take over after the edit.

For TNS, sum the negative endpoint slacks. Unchanged terms cancel when we subtract the old total from the new one. Let A denote the set of affected endpoints, with slack Sᵢ before the edit and estimated slack S′ᵢ afterward. Then

$$
\Delta\mathrm{TNS}=\sum_{i\in A}
\left[\min(0,S'_i)-\min(0,S_i)\right].
$$

Consider a new example. Three endpoints in one scene have negative setup slack, at −40, −38 and −5 ps. The original WNS is **−40 ps** and TNS is **−83 ps**. Try each edit on a fresh copy of that circuit.

| Edit | New slacks (ps) | WNS gain | TNS gain |
|---|---|---:|---:|
| Save 20 ps on the worst path | −20, −38, −5 | 2 ps | 20 ps |
| Save 8 ps at all three endpoints | −32, −30, +3 | 8 ps | 21 ps |

The first edit cuts 20 ps from the original worst path, so the rule in Section 9.2 would try it first. But the second endpoint, still at −38 ps, limits the WNS gain to 2 ps. The other edit gains 8 ps of WNS and **8 + 8 + 5 = 21 ps** of TNS. The third endpoint had only 5 ps to recover. That makes the second edit better on both setup terms. We still need to check hold and power.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/edit-ranking.svg" alt="One edit gains 2 ps of WNS and 20 ps of TNS. A second edit applied to the original gains 8 ps and 21 ps respectively." width="540" height="531">
<figcaption>Figure 38. Compare the two alternatives against the top row. Once the third slack crosses zero, its last 3&nbsp;ps of improvement no longer count toward TNS.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>Try both edits in Python and see when the ranking changes</summary>

Each list position represents one endpoint. The two lists in the loop give the predicted slack gains in ps. `zip` pairs each original slack with its gain. The output shows the new slacks and the changes in WNS and TNS, all in ps.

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

Change the middle value of `base` from −38 to −15. The first edit now gains the full 20 ps of WNS because −20 is still the worst slack. The second edit wins on TNS by 1 ps, but **the first edit now earns more setup points**. The original WNS and TNS are −40 and −60 ps. Using [Section 6](#score), dropping the tiny epsilon and weighting this scene by 1/3, the first earns (20/40 + 20/60) / 3 ≈ **0.278**. The second earns (8/40 + 21/60) / 3 ≈ **0.183**.

</details>

When edits affect the same endpoint, adding their individual gains can count the same improvement twice. Two edits that each fix the same 5 ps violation can recover only 5 ps of TNS there **between them**. They may also change the slew at a shared gate or which input determines its delay.

A **conflict graph** helps us choose which edits to try together. Draw a dot for each edit. Join two dots if the edits modify the same instance, split the same net, need the same placement site or affect the same critical endpoint. Choose promising edits with no lines between them. Then **measure the entire batch**. Even edits to unrelated gates can compete for routing resources.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/conflicts.svg" alt="A common trunk edit B conflicts with branch edits A and C. The two branch edits have no edge between them." width="540" height="436">
<figcaption>Figure 39. The upper drawing shows wires. A line in the lower graph means two edits compete. A and C can enter the same trial, but their combined result still needs verification.</figcaption>
</figure>

For hold, the same arithmetic tells us where to add delay. Track the two largest deficits in each scene and the sum of all deficits. On AES, where the WNS penalty is large, a near tie could mean we need to fix both of the worst endpoints. On JPEG, where TNS dominates, reducing many small deficits can be worth more.

At an endpoint with −3 ps of hold slack, an extra **3 ps** of early data delay would bring hold slack to zero if everything else stayed fixed. A buffer that adds 16 ps still recovers only 3 ps of hold TNS there. If it also delays the late arrival by 16 ps, we lose the full 16 ps of setup margin.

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

Run the full evaluation before adopting a new rule and when checking whether a fast filter overlooks good candidates. Evaluating every edit during the search can use up the entire budget on just a few cells.

For a test sample, take highly ranked edits, some near the cutoff and a random subset of rejects. Run **every edit in the sample** through all four checks below, even the ones the fast filter would have dropped. Otherwise we will never find out how good the rejects were.

| Evaluation step | What to measure | Main blind spot |
|---|---|---|
| Stored paths and library lookups | Estimated change in path delay | New critical paths |
| Updated timing graph with approximate RC | Slack changes at other endpoints | Actual routing and legality |
| Reloaded candidate, full scene reports, placement and routing checks | How much of the predicted gain survives export and routing | Differences from the official flow |
| Official scripts on a clean run | Score change for the complete run, including time costs | Hidden designs and final machine |

In Figure 41 the filter keeps the best candidate but misses ranks 2 and 7. It keeps eight of the top ten, so **top-10 recall is 80%** on this sample.

The ranks alone cannot tell us how much the best rejected edit would have improved the score or how often a predicted gain turned into a loss. For the first quantity, read the measured score change for rank 2, the better of the two rejects. For the second, divide the number of predicted gains that became losses by the number of predicted gains evaluated. A high correlation can hide both problems.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/top-recall.svg" alt="A fast filter retains eight of the top ten fully evaluated candidates, missing ranks two and seven." width="540" height="356">
<figcaption>Figure 41. Rank this sample by full evaluation first. The filter misses ranks 2 and 7, so its top-10 recall is 8/10. Inspect the missed candidates to see what the filter overlooks.</figcaption>
</figure>

Even a filter that keeps excellent candidates may leave too little time to verify and apply them. Evaluating the selection rule and evaluating the finished tool therefore take two different tests.

## 11. Equal edit counts or equal time?

**Match edit counts to compare selection quality. Give both tools the same time budget to choose one for submission.** Suppose one rule changes 20 cells in a minute and another changes 50. A higher score for the second rule could reflect better choices or simply more applied edits. Start both from the same circuit. Compare **Q₀, the score before runtime costs, after 20 edits each**. Then compare **Q, the full score, after a minute each**.
{: #compare-methods }

Once the optimizer consistently writes legal files, I would run the following experiments in order. Pick a control, vary one thing at a time and decide in advance what outcome would make you drop the idea.

| Experiment | Keep fixed | Change | Evidence to compare |
|---|---|---|---|
| 1. Explain a setup gain | Same original gate, one legal edit | Lower threshold voltage versus greater drive strength | Net gain after accounting for upstream load and hold |
| 2. Isolate selection quality | Same operators and actual edit counts | Rank by worst-path membership versus predicted gains across endpoints | Setup gain after power and hold costs |
| 3. Test hold repair | Same circuit after setup optimization and same time limit | Buffer the whole net versus one branch as in Figure 15 | Reduction in hold penalty H, setup change, ΔQ₀, new ERC violations and overflow |
| 4. Test update frequency | Same edit cap and wall-clock budget | Rank once, after each small batch or after each edit | Total score change after the cost of timing updates |
| 5. Test generalization | Freeze all settings and stopping rules | Run on untouched circuit families and scan modes | Legal completion on every case and evidence that the same change helps on unfamiliar designs |

For the selection test, count the edits that actually reach the output. If a rule runs out of candidates, report the shortfall and compare both at a count they can reach. For the time test, give both the same elapsed time, including the time needed to check and write the final design. These tests can have different winners.

The score itself also charges for time. Suppose one extra timing update on AES improves Q₀, the score before time costs, by 0.010 points. If tool and flow time increase by the same number of seconds, the [cost in Section 7](#design-costs) puts the break-even point at 0.010 / 0.0007955 ≈ **12.6 extra seconds**. At 15 seconds, the net change is 0.010 − 15 × 0.0007955 ≈ **−0.0019 points**. If routing time also changes, use the two measured time differences separately.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/runtime.svg" alt="With a 0.010 gain before time cost, the net change reaches zero at 12.6 extra seconds and falls to about −0.0019 at 15 seconds." width="540" height="436">
<figcaption>Figure 42. The horizontal axis assumes equal increases in tool and flow time on AES. Past the crossing, the extra time costs more than the timing refresh earns.</figcaption>
</figure>

A rule can win both tests on AES and still fail on an unfamiliar circuit. In Figure 43, set one design family aside, develop the rule on the other three, then freeze it before testing on the family you set aside. Repeat with each family in turn.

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

Run the control and candidate sequentially on the same machine. If runtime could decide the winner, repeat the comparison in reverse order. If even the shared loading phase slows down, you cannot attribute the entire difference to the change under test.

Reserve enough time for verification and export based on your slower runs. Measure elapsed time with a monotonic clock, which keeps counting forward when the system clock is reset. Start another trial only if it can finish before you need that reserve.

</details>

### Where I expect the research to go

The [contest description][rules] emphasizes improving setup TNS. I expect the trade-off between better candidate selection and the time needed to refresh timing to matter most as the search progresses.

The organizers expect to settle weights after Alpha. As of December 14, 2026, the [discussion of aggregation][weights] leaves open how the eight design scores will determine the final ranking. Keep the raw measurements so you can rescore unchanged outputs if the weights change.

**My prediction** is that the largest early gains will come from finding and fixing the costliest violation. Later gains will depend on anticipating how slack shifts between endpoints. When a new path takes over as in Figure 37, the original ranking can quickly go stale. If that happens only occasionally, updating timing after small batches could beat both ranking once and updating after every edit. Experiment 4 in [Section 11](#compare-methods) tests that prediction. If the critical paths barely change, frequent updates will just consume time.

[LEGO-Size][lego] studies gate sizing and [BUFFALO][buffalo] studies buffering. A useful first question for a learned model here is which legal edit deserves the next expensive timing check. For every trial, record the **state** (for example, path slacks and loads), the **action** (the cell and its replacement) and the **reward** (the measured score change). Keep rejected trials and elapsed time too. Leave unmeasured rewards blank so a failed measurement stays distinct from a measured gain of zero.

Compare a fixed rule that follows the initial ranking, an adaptive rule that updates it as slack changes and a model trained to rank edits. Each rule sends its highest-ranked edit for verification. If all three choose the same edit in Figure 44, only their decision costs can distinguish them under identical conditions. If they choose different edits, give each the same verification budget and compare measured gains.

Measure where the time goes before deciding whether to use a GPU. Include model loading, feature extraction, data transfers to the GPU and inference. Suppose a 100-second run spends 90 seconds on routing. If that 90% stays unchanged, even eliminating the other 10 seconds gives a speedup of just 100/90 ≈ **1.11×**.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/policy.svg" alt="Fixed, adaptive and learned rules choose from the same legal edits. Each gets the same verification budget." width="540" height="475">
<figcaption>Figure 44. Start the three policies from the same state. Compare the verified changes and charge each policy for its full decision time, including feature extraction and inference.</figcaption>
</figure>

## 12. From a local result to a submission
{: #delivery }

A submission must run on a machine without your development files. As of December 14, 2026, registration had closed. The next milestone on the [public schedule][contest] was Alpha, the first chance to check that the tool runs to completion in the organizers’ environment.

| Organizer date | Event | A useful target for the team |
|---|---|---|
| Oct 5 and Nov 7, 2026 | First public release, then the full set | Reproduce input metrics, including scan and a design with macros |
| Dec 5, 2026 | Registration closed | Verify team details and access to official instructions |
| Jan 11, 2027 | Alpha | One independent algorithm that finishes legally from a fresh install |
| Feb 15, 2027 | Beta | Revisit the scoring configuration, test larger cases and compare policies under the same budget |
| Mar 20, 2027 | Final, hard deadline, Anywhere on Earth | Freeze a tested archive early enough to repeat installation and check the exact bytes |
| Mar 31, 2027 | Results announcement | Reconcile the hidden results with the predictions made before submission |

The [submission guidelines][rules] specify the supplied environment. For the final evaluation, the organizers will use **Apptainer**, a container runtime that starts the tool inside a packaged software environment. Plan around **16 physical CPU cores/threads, 64 GB memory, one 40 GB NVIDIA A100 and 200 GB disk**. Additional setup must finish in under two hours. The stated tool limit is seven hours. After Alpha, check the revised limits for both tool time and total flow time.

Eligible participants with university email addresses may get limited access to the Purdue Anvil computing cluster after submitting a working Alpha, with possible additional access after a working Beta. Availability and allocation can change.

For the final rehearsal, start from the ZIP itself. A **checksum** is a number computed from the bytes of a file. Calculate it on the archive you tested so the organizers can check the uploaded copy.

<figure class="ispd-plot">
<img src="{{ site.baseurl }}/assets/img/posts/ispd-2027/delivery.svg" alt="A tested ZIP contains setup.sh and run.sh at the root. The uploaded file and the checksum sent by email come from those same bytes." width="540" height="457">
<figcaption>Figure 45. Upload the exact ZIP you tested in a clean environment and calculate its checksum from that same file. Repacking can change the checksum even if the code stays the same.</figcaption>
</figure>

<details class="ispd-proof" markdown="1">
<summary>Final rehearsal for a registered team</summary>

1. Recheck the [current repository][contest], contest description, issue clarifications and team communications. Confirm submission access and any rules for intermediate rounds. Verify dependency licenses and the installation conditions. Avoid assuming a live network or a writable source directory.
2. Put `setup.sh` and `run.sh` at the root of `TeamID_solution.zip` with all required code and data that setup cannot retrieve. Use the team's assigned ID. Check executable permissions after extracting into a new directory. Keep local evaluation results, credentials and absolute development paths out of the archive.
3. Start in the supplied environment without a development cache. Run `setup.sh` once. From the contest repository, use [the timed command](#timed-run) with the path to the extracted `run.sh`. The launcher supplies both the four arguments and the environment variables used by the example wrapper. Check naming, top module, clock network, equivalence, placement and all scenes. Try a slow case with a shortened internal budget.
4. Measure peak disk use **during** routing and temporary extraction. Check memory, temporary directories, child processes and exit status. Verify that a failed stage cannot leave a fresh DEF beside a stale Verilog file.
5. List the tested archive with `unzip -l TeamID_solution.zip`. Run `cksum TeamID_solution.zip` on that exact file. The guidelines call for uploading the ZIP via the official submission link and emailing the checksum to `ispd2027contest@gmail.com`. Repacking can change the bytes. Keep the submitted copy, checksum and receipt together.

</details>

### Back to the first clock edge

The sensor needs [the state `10` in Figure 1C](#two-samples) when an object first arrives. The left Q shows the current 1 while the right Q remembers the previous 0. That is how the circuit distinguishes an arrival from continued presence, `11`.

Add 20 ps to both delays from [Section 3](#timing), 65 ps and 770 ps. The earliest arrival is **85 ps**, 10 ps past the 75 ps hold limit for the current 0 in [Figure 1D](#first-edge). The latest is **790 ps**, 10 ps before the 800 ps deadline for the next 1.

More skew delays the right CK and consumes hold margin. Try increasing the period in the [timing lab](#timing). The hold deadline for the current edge stays put.

<details class="ispd-proof" markdown="1">
<summary>Check the arithmetic at 50 and 55 ps of skew</summary>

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

Return to the original settings in [Figure 17](#ispd-ppa-tradeoff), **800 ps period and 40 ps skew**. To meet both timing checks at F/D, choose the small buffer. Its 20 ps delay moves hold slack from −10 to +10 ps and setup slack from +30 to +10 ps. The stronger buffer adds just 8 ps and leaves hold 2 ps short.

**Does that earn any contest points?** Suppose F/D was the only hold failure in this scene and all other paths and scenes are unchanged. **The timing score stays the same.** The initial −10 ps was already within the [WNS tolerance](#hold-limits). With just one failure, TNS was also −10 ps, well within its allowance. Setup passed before and after. If the only other change is an increase in whole-chip dynamic power, the total score falls.

In the actual branch circuit, buffering F/D also changes the load on the driver feeding G/A. That is why we reload the edited DEF and Verilog and check both branches in every scene. On [AES, where the BC count fell from 195 to seven](#public-data), the input exceeded both limits, so removing those excesses recovered 0.412158 hold points. **Use the path to calculate how much delay a signal needs. Use the whole-chip score to decide whether to keep the edit.**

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

---
title: "DTCO 16 · Why smaller gates may need the same size chip"
description: "Follow a logic expression into a routed layout, test a wiring bottleneck and read area, timing and power from an OpenROAD design."
date: 2026-12-16 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, openroad, rtl]
topic: dtco
math: true
lang: en
translation_key: dtco-16
series: dtco-from-scratch
series_order: 16
dtco_id: "16"
dtco_part: V
image:
  path: /assets/img/posts/dtco/16-cover.png
  alt: "NAND, inverter and D flip-flop in a netlist and in a routed row"
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/16-mobile-cover.png
  mobile_width: 1280
  mobile_height: 972
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

The same logic can meet a clock deadline in one layout and miss it in another. Moving the gates closer together shortens some wires, but can leave others without a path. Suppose a team cuts total gate area by 10%. Could a few wires crossing the middle of the design still keep the chip from getting any smaller?

Start with a single path from two input pins to a register. On every rising clock edge, store a one if both inputs are high, and a zero otherwise. In Verilog:

```verilog
module sample(input wire clk, a, b, output reg q);
  always @(posedge clk) q <= a & b;
endmodule
```

This is **register-transfer level** (RTL) design. It says what value to store and when. It does not say which gates implement the AND, where they sit or how far the data and clock travel to reach the register.

Read `posedge clk` as “at the low-to-high edge of the clock.” The expression `a & b` computes the AND of two single bits. The `<=` here is a **nonblocking assignment**, not a less-than comparison. At the edge the simulator evaluates the right-hand side and schedules the stored value to update later in the same simulation time step. This lets several registers sample the old values together. It does not specify the physical clock-to-Q delay.

Try an edge with a high and b low. The stored result is low. Let b rise while a stays high. The AND expression now evaluates to high, but q does not change until the next rising edge. Without a reset or initial value in this example, we cannot infer the starting value of q before the first successful sample.

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## From an expression to instances

**Logic synthesis** rewrites the computation and **technology mapping** implements it using available cells. A NAND followed by an inverter produces the AND because the two inversions cancel. Its result feeds the D input of the flip-flop. A library with a suitable AND gate may give another. The **netlist** names each use of a cell, called an instance, and the connections between its pins.

Give the NAND the instance name U1 and the inverter U2. With both inputs high, U1/Y is low after settling; that low propagates to U2/A and U2/Y becomes high. Now change only the position of U2. Every line in the logical description of that connection can stay the same, but the wire to U2/A might become long enough for the register to miss the result. This is why checking the logic again does not answer a timing question.

A **process design kit** (PDK) supplies process-specific models, layers and rules. The standard-cell library supplies the implementations. Their views must agree. If instance U1 uses a particular NAND, its pin Y in the netlist must refer to the same output in the Liberty timing data and the LEF pin geometry. An SDC constraints file supplies the clock and other timing requirements so synthesis has a reason to choose a faster, larger cell.

## When does distance enter the design?

A **floorplan** sets the core boundary, large blocks such as memories, external pin locations and regions available for rows of cells. Power must reach those rows. **Placement** first looks for useful neighborhoods, balancing distance, timing and crowding. Legalization assigns cells to allowed sites without overlap. Nearby connected cells are attractive, but too many pins in one neighborhood can overwhelm its wires.

**Clock tree synthesis** (CTS) adds branches and drivers to distribute the clock. Even if the Verilog uses a single `clk` name, thousands of physical destinations cannot all sit at one point. The difference in delay between two branches gives the clock skew for that register pair. Timing checks can now use propagated clock delays instead of an idealized arrival.

{% include dtco/diagram.html panel="2" %}

[Global routing](https://openroad.readthedocs.io/en/latest/main/openroad/grt/README.html) allocates approximate corridors through regions of finite capacity. [Detailed routing](https://openroad.readthedocs.io/en/latest/main/openroad/drt/README.html) chooses actual tracks, vias and pin connections. A region can have spare capacity in aggregate yet have no legal way to reach one particular pin.

## A cut through the floorplan

Draw a vertical line through the entire core. Every net joining opposite sides must cross it at least once. Assume one horizontal routing layer, one independent track per crossing, no escape around the boundary, and two tracks reserved. For a square core of height $H$ and a deliberately coarse 2 µm pitch, count only full pitch intervals. The cut has $\lfloor H/2\rfloor-2$ usable crossings, with $H$ in µm.

Define **utilization** here as total placed-cell area divided by square core area. There are no fixed macros. With 960 µm² of cells at 60% utilization, the core area is 1,600 µm² and its side is 40 µm. Eighteen tracks are available. Seventeen independent nets fit the count.

There are two different divisions here. Divide cell area by the target utilization to get **continuous** core area. Then divide the side length by the pitch and discard the fractional part to count **whole** crossings. A spare fraction is no help if it cannot accommodate the next track. Also notice why the height is a square root: shrinking both dimensions by the same percentage would reduce the area by more than that percentage.

Shrink the cells to 864 µm². The same utilization gives 1,440 µm² of core, with side about 37.95 µm. Only sixteen tracks remain. There is room for every cell, but a seventeenth wire has nowhere to cross.

Try seventeen nets at the smaller cell area first. Then raise the number of required nets to eighteen. To make every crossing fit, how much of the original height can we give up?

{% include dtco/experiment.html %}

The cut gives a necessary condition: a deficit rules out this layout. A surplus does not prove routability. A real implementation could move endpoints, add another eligible layer, change the aspect ratio or free a blocked track.

<details markdown="1">
<summary>How much of the 10% saving can survive this particular cut?</summary>

Seventeen signals plus two reservations require at least 38 µm of side length. The smallest square satisfying both this cut and a maximum utilization of 60% has area 1,444 µm². The 10% cell saving becomes at most 9.75% here. At eighteen signals the lower bound jumps to 1,600 µm²: the original outline.

```python
from math import floor, sqrt

def capacity(area, utilization):
    side = sqrt(area/utilization)
    return floor(side/2) - 2

def minimum_square(area, demand, max_utilization=0.60):
    return max(area/max_utilization, (2*(demand+2))**2)

assert capacity(960, 0.60) == 18
assert capacity(864, 0.60) == 16
for demand in (17, 18):
    core = minimum_square(864, demand)
    print(demand, core, 100*(1-core/1600))
assert minimum_square(864, 18) == 1600
```

</details>

## What is in the final files?

A **DEF** file can describe instance placements and routes using the cells and layers defined by LEF. Extract the routed geometry and a **SPEF** file can assign resistors and capacitors to named nets. The timing engine now has both the cell responses and the electrical cost of reaching the next gate. The full cell layouts and top-level geometry are combined into the layout stream, commonly **GDSII**.

Two checks answer different questions. **Design rule checking** (DRC) checks geometries such as wire widths and spacing against rules. **Layout versus schematic** (LVS) compares connectivity and devices extracted from the layout against the intended circuit. Two well-spaced wires attached to the wrong pins can pass a spacing check and fail LVS. Neither check establishes that the clock period is feasible.

{% include dtco/diagram.html panel="3" %}

Try tracing one name across the files. The netlist tells us that U1/Y drives U2/A. LEF tells the router where those pins are relative to each cell origin. DEF places the instances and records the route. SPEF describes the electrical network in between. Liberty supplies the gate timing models; SDC tells us when a result is needed. A plausible delay from the wrong net is still the wrong delay.

## Inspect a real block: Ibex on SKY130 HD

The [OpenROAD Flow Scripts tutorial](https://openroad-flow-scripts.readthedocs.io/en/latest/tutorials/FlowTutorial.html) provides a public processor example. The scripts are often called ORFS. In a configured checkout with the tools available, start at the repository root. Record the revision and retain the [Ibex configuration](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/master/flow/designs/sky130hd/ibex/config.mk) along with the tool versions.

Before running anything, read two small files. In [this revision of the configuration](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/e678204a75ca9935bc466dc7c4488b853e5e019f/flow/designs/sky130hd/ibex/config.mk), `DESIGN_NAME` is `ibex_core` and `CORE_UTILIZATION` is 50. That is a floorplanning target in percent, not a measurement after clock buffers and timing repairs have been added. Follow `SDC_FILE` to the [matching constraints](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/e678204a75ca9935bc466dc7c4488b853e5e019f/flow/designs/sky130hd/ibex/constraint.sdc). The clock period is 8.0 ns, and the I/O fraction is 0.2. What does that reserve?

{% include dtco/diagram.html panel="4" %}

The script creates a clock on `clk_i` and a **virtual clock** with no physical pin. The second clock describes the timing of the world outside the block. It needs no clock tree inside the layout. The input delay models an arrival at the block boundary $8.0\times0.2=1.6$ ns after that reference. The output delay asks the block to produce a value 1.6 ns before the receiving reference edge.

On a simple one-cycle input-to-register path with aligned clock references, 6.4 ns remain for the internal path and setup. On a register-to-output path the same 6.4 ns include clock-to-Q. A path between two internal registers crosses neither boundary. Neither external allowance applies to it. The diagram leaves out differences in clock arrival, uncertainty and path-specific exceptions. An actual timing report tells you which adjustments apply.

<details markdown="1">
<summary>Before comparing two runs, change just one assumption on paper</summary>

Suppose a second configuration keeps the fraction at 0.2 but changes the period to 7 ns. The allowance is now 1.4 ns and the nominal internal budget 5.6 ns. If an external device still needs the original 1.6 ns, the budget would be 5.4 ns instead. A frequency sweep can silently change the assumed performance of a neighboring block. Decide whether the external requirement is a fixed time or a fraction before you compare the runs.

</details>

```bash
git rev-parse HEAD
cd flow
make DESIGN_CONFIG=./designs/sky130hd/ibex/config.mk
make gui_final DESIGN_CONFIG=./designs/sky130hd/ibex/config.mk
```

In the GUI's Tcl console, ask for the area, timing and power reports:

```tcl
report_design_area
report_worst_slack
report_tns
report_power
```

<details markdown="1">
<summary>Where to look when two runs disagree</summary>

Under `results/sky130hd/ibex/base/`, compare the synthesized netlist `1_2_yosys.v` with the final netlist `6_final.v`. The [Makefile for the revision above](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/e678204a75ca9935bc466dc7c4488b853e5e019f/flow/Makefile#L399) shows how ORFS reads `1_2_yosys.v` to build the synthesis database `1_synth.odb`. Did optimization insert drivers or resize gates? Inspect `3_place.odb`, `4_cts.odb` and `5_route.odb` as snapshots of the physical database. For final timing, check that the intended constraints and parasitics from `6_final.spef` are actually loaded. A file existing on disk is not evidence of annotation.

Under `reports/sky130hd/ibex/base/`, inspect `congestion.rpt` and `5_route_drc.rpt` when generated. Distinguish an empty report after a successful check from a stage that never ran. Use the [flow variables](https://openroad-flow-scripts.readthedocs.io/en/latest/user/FlowVariables.html) to identify which floorplan dimensions or utilization targets were fixed.

Separate leakage, cell internal power and net switching power. A **VCD** records signal changes over time; a **SAIF** can summarize activity such as switching counts and time spent high. Check the workload, simulation interval and coverage of matching signal names. If default activity was used, a power estimate represents that assumption, not a measured workload.

</details>

## Is it fair to resynthesize after a technology change?

<details markdown="1">
<summary>Ask which comparison you want</summary>

Keeping a compatible mapped netlist, placement and routing fixed helps isolate the effect of a new electrical model. The old layout must still be legal. Repeating synthesis, placement and routing under matched constraints instead asks what the new library lets the tools build. Report both when possible. A different netlist can change the number of crossings in the very cut that had limited the outline.

</details>

Suppose that after clock tree synthesis the timing report flags a setup violation and a hold violation at the same register. If the clock tree must stay fixed, can we repair both by changing only the data paths?

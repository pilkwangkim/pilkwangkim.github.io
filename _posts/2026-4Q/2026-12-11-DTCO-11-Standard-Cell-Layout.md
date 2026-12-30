---
title: "DTCO 11 · Why four transistors can fit where two used to be"
description: "An inverter and a NAND gate in the same SKY130 library occupy exactly the same rectangle. Their pin shapes reveal what a transistor count misses."
date: 2026-12-11 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, sky130, standard-cell]
topic: dtco
math: true
lang: en
translation_key: dtco-11
series: dtco-from-scratch
series_order: 11
dtco_id: "11"
dtco_part: IV
image:
  path: /assets/img/posts/dtco/11-cover.png
  alt: "Inverter and NAND2 outlines with distinct A, B and Y pins"
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/11-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1104
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

A model card tells us how a transistor of a given geometry behaves. To find out how much room a circuit needs, we also need to know which parts of neighboring transistors can share space and where their wires can connect.

Suppose we add an enable input to an inverter. With enable high it should still invert the signal. With enable low it should hold the output high. A two-input NAND does exactly that. We have doubled the transistor count in a conventional CMOS implementation. Why might the placement report show **no change in cell area**?

In the public SKY130 high-density library, [this inverter](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_sc_hd/main/cells/inv/sky130_fd_sc_hd__inv_1.lef) and [this NAND](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_sc_hd/main/cells/nand2/sky130_fd_sc_hd__nand2_1.lef) both declare a width of 1.38 µm and a height of 2.72 µm. Look first at the two shapes called A. They are inputs in both cells. They are not in the same place.

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## A pin is a place to land

Imagine a wire arriving near the left edge of input A on the inverter. Keep the same origin and orientation when placing the NAND. The wire now approaches **B**, not A. Can we use that pin?

Give the original signal the name `data`. One possible wiring is `A = data` and `B = enable`. When enable is high, the lower branch of the NAND conducts to ground only if data is high. When enable is low, its NMOS breaks that branch and its PMOS pulls the output high. Reversing the pin assignment gives the same truth table. If the layout makes B easier to reach, we have an alternative to moving the old wire: connect data to B **and move enable to A**. The logic is unchanged, but the wire lengths and switching delays can change.

A **standard cell** is a reusable circuit with a specified outline, legal placement orientations, electrical behavior and connection points. Cells in a row normally share a height and line up on a grid of placement sites. A different drive strength may consume several more sites horizontally. A **net** is a set of terminals that should be electrically connected. A **pin** names one connection on the cell; several rectangles can represent that same pin.

In the drawing the tall Y shape is an output. The router needs only one legal way to reach it, not a wire to every rectangle. A geometric overlap alone may be insufficient: the connecting metal must have room for a **via**, a conducting link between layers, with enough surrounding metal and adequate clearance from its neighbors. This is the [pin-access problem in detailed routing](https://openroad.readthedocs.io/en/latest/main/openroad/drt/README.html).

## Follow A down to the channels

On a schematic a single line can fork into several branches. Give every point along those ideal branches the same name; the list of devices attached to each name is the **netlist**. A transistor-level netlist includes terminals hidden behind the logic symbol. This is a useful way to check a drawing: start on one terminal, trace the conductor, and compare the terminals you reach with the list.

The [transistor netlist of the inverter](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_sc_hd/main/cells/inv/sky130_fd_sc_hd__inv_1.spice) connects A to both gates. Y touches one diffusion terminal of each device. The remaining conduction terminals go to the supply and ground. The two body connections matter electrically even if they are omitted from a logic symbol.

{% include dtco/diagram.html panel="2" %}

In the simplified planar top view, a gate crossing an active strip defines a channel. The active regions on either side provide source and drain. A contact connects one such region to local wiring. Crossing a conductor in a drawing does **not** make an electrical connection unless the relevant process layers connect there.

Now put two NMOS devices in series. The source of the device nearest the output and the drain of the device nearest ground can be one continuous diffusion region between two gates if their geometry and connectivity allow it. That internal node needs no externally accessible pin.

The two parallel PMOS devices in a NAND can share a single drain diffusion between their gates. Connecting it to Y and the two outer regions to the supply leaves just one PMOS drain region on the output. The upper part of the NAND's Y pin in the first drawing is centered, consistent with this arrangement. To estimate cell area, count the required **regions and contacts** as well as the devices.

{% include dtco/diagram.html panel="3" %}

Read the bottom strip from left to right. There are three pieces of diffusion: Y, an internal node X and ground. Gate A controls the channel between Y and X; gate B controls the one between X and ground. With A high and B low, X is connected through a conducting NMOS to the output side, but has no conducting path to ground through B. X can charge through A. Now reverse the order: with B high and A low, X is held near ground. In both cases the last input to rise completes the path from Y to ground, but the charge that must leave X can differ. Even without external wiring, the two inputs need not give the same delay.

This reasoning explains how compact layouts are possible. To identify the exact polygons responsible for the two published footprints, inspect the [SKY130 inverter layouts](https://skywater-pdk.readthedocs.io/en/main/contents/libraries/sky130_fd_sc_hd/cells/inv/README.html) alongside the [NAND layouts](https://skywater-pdk.readthedocs.io/en/main/contents/libraries/sky130_fd_sc_hd/cells/nand2/README.html). The pin drawings alone cannot tell us where the active regions stop.

## What the placement tool actually sees

**GDSII** stores hierarchical layout geometry. **LEF** gives the physical-design tools an abstraction: outlines, pins, blocked routing regions and, in the technology description, layer and routing rules. A placeable rectangle can contain space that looks empty in a single layer. Another layer may need it for isolation, contact enclosure, power or access from the next cell.

Open the inverter LEF linked above and search for `PIN A`. Under `PORT`, `LAYER li1` selects the local interconnect layer. The four numbers following `RECT` specify the lower-left and upper-right corners. They are **not** an origin followed by width and height. On this layer the width of A is 0.650 − 0.320 = 0.330 µm. Its height is 1.315 − 1.075 = 0.240 µm. These measurements describe a patch of conductor accessible from outside the cell, not the MOSFET's channel dimensions.

Try tracing `PIN Y` the same way. Its port has three rectangles. At the narrow waist of the shape fewer horizontal positions are available for a connection than at the top. Drawing a single bounding box around the three would invent access to metal that isn't there.

Try landing a small square entirely inside one input rectangle. The experiment requires clearance to all four edges of that rectangle; it checks only this geometric condition. A manufactured connection would need the actual process rules and surrounding geometry as well.

{% include dtco/experiment.html %}

<details markdown="1">
<summary>Exercise: where could the center of a 0.08 µm square go?</summary>

At y = 1.200 µm the square fits vertically in both INV.A and NAND.B. Its edges extend 0.040 µm to either side of its center. Add this to each left edge and subtract it from each right edge. For INV.A the resulting interval is [0.360, 0.610] µm. For NAND.B it is [0.135, 0.390] µm. Their intersection, [0.360, 0.390] µm, is only 0.030 µm wide. A router restricted to a grid could have no candidate in that interval even though the shapes overlap. In the experiment, try x = 0.375 µm and then move just beyond the common interval.

</details>

<details markdown="1">
<summary>Reproduce the dimensions and the switch from A to B</summary>

LEF coordinates below are in micrometers, measured from a common origin at the lower left. For a square with half-width h, all four sides must lie within the selected rectangle. This test is intentionally stricter than checking whether its center is inside.

```python
from math import isclose

pins = {"INV.A": (0.320, 1.075, 0.650, 1.315),
        "NAND.A": (0.940, 1.075, 1.275, 1.325),
        "NAND.B": (0.095, 1.055, 0.430, 1.325)}

def fits(pin, x, y, h):
    x0, y0, x1, y1 = pins[pin]
    return x0 <= x-h and x+h <= x1 and y0 <= y-h and y+h <= y1

print(1.38 * 2.72, "square micrometers")
assert isclose(1.38 * 2.72, 3.7536)
print([p for p in pins if fits(p, 0.375, 1.2, 0.04)])
assert [p for p in pins if fits(p, 0.375, 1.2, 0.04)] == ["INV.A", "NAND.B"]
```

The smallest distance from that center to an edge of either matching rectangle is 0.055 µm. Increasing the square's side beyond 0.11 µm loses both fits at this location.

</details>

## How much of a row can you recover?

Suppose a layout change eliminates one transistor but leaves every pin, supply rail and boundary constraint in place. Can the designer promise an area reduction? And if the width really does fall by one placement site, must the block shrink?

<details markdown="1">
<summary>Two different reasons the answer can be no</summary>

Removing a transistor saves placement area only if the cell boundary can move to an earlier legal site. A **diffusion break**, which isolates neighboring active regions, can still set that boundary. At block level the saved site can become whitespace in a row whose length is fixed by another row, a memory macro or routing demand. The design now has more room to maneuver, which is valuable even if the die outline stays put.

</details>

For these two SKY130 cells the answer is already in the physical abstracts: the placer gains no space. The router, however, has to find a home for another input. That difference is why reducing a row's height is as much a wiring problem as a transistor problem.

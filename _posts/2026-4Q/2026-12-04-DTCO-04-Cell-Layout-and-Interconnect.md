---
title: "DTCO 04 - Will a smaller cell still deliver the signal on time?"
description: "Trace a write request from a NAND pin to a distant receiver. A shorter cell can take more space or require a longer wire."
date: 2026-11-30 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, sky130, standard-cell, cmos, interconnect]
topic: dtco
math: true
lang: en
translation_key: dtco-04
series: dtco-from-scratch
series_order: 4
dtco_id: "04"
dtco_units: ["11-Standard-Cell-Layout","12-Cell-Height","13-Interconnect-RC"]
image:
  path: /assets/img/posts/dtco/11-cover.png
  alt: "Inverter and NAND2 outlines with distinct A, B and Y pins"
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/11-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1296
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

A memory controller has a line called *write request*. A low voltage on this line tells the memory to write. Until now, an inverter has taken care of it: raise the data signal and the request goes low. Now we need an enable signal. During reset, even a high data signal must not trigger a write.

We can replace the inverter with a two-input NAND. If enable is low, the output is high regardless of data. If enable is high, the output is the inverse of data, just as before. In ordinary static CMOS the change takes us from two transistors to four. Each extra transistor needs a channel and room to reach its terminals. It sounds as if we should start by moving the neighbors aside. **How much space does the replacement actually need?**

A **standard cell** is a reusable circuit with a ready-made layout. Picture a row divided into slots called **placement sites**. A cell can occupy several adjacent sites. The heights of neighboring cells normally match, and their power rails line up. The **placer** chooses a position and orientation for each copy of a cell. Two cells with the same outline may fit in the same slots. Check the allowed orientation and rail alignment before counting on it.

If the outlines and rails match, no neighboring cell needs to move. The old data wire ends at a particular spot *inside* that outline. Does it still meet an input terminal, or **pin**, of the new cell? The **router**, which connects the pins, needs their exact locations.

Look at the physical descriptions of [this inverter](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_sc_hd/main/cells/inv/sky130_fd_sc_hd__inv_1.lef) and [this NAND](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_sc_hd/main/cells/nand2/sky130_fd_sc_hd__nand2_1.lef) in the public SKY130 high-density library. Both are 1.38 µm wide and 2.72 µm high. Each takes 3.7536 µm² of placement area. Now imagine sliding the drawing of one cell over the other. The outlines coincide. Do the input pins?

{% include dtco/notebook.html %}

## From a NAND circuit to its physical layout
{: #unit-11 }

{% include dtco/diagram.html unit="11" %}

### Can the old wire stay where it is?

Line up the lower-left corners without rotating or mirroring either cell. A contact near the left side of the inverter's A pin can land on the NAND's **B** pin. Does that put the data on the wrong input?

Give the original signal the name `data`. One possible wiring is `A = data` and `B = enable`. When enable is high, the NAND has a conducting path from the output to ground only if data is also high. When enable is low, its NMOS breaks that branch and its PMOS pulls the output high. Reversing the pin assignment gives the same truth table. If the layout makes B easier to reach, we have an alternative to moving the old wire: connect data to B **and move enable to A**. The logic is unchanged, but the wire lengths and switching delays can change.

Call the wire and all terminals that must be electrically connected to it a **net**. In the new circuit we have two separate input nets. The same data net can end at a different pin, but the two nets cannot share a piece of conductor. Short them together and enable can no longer override data. A pin, on the other hand, can consist of several connected rectangles.

Look at the tall output pin Y. We need just one place where a wire can reach its metal without violating a layout rule. Finding such a connection is the **pin access** problem. A **via** is a conducting link between wiring layers. To connect through a via, there must be room for the via itself and for the surrounding metal on both layers, with adequate clearance to neighboring conductors. This is why a design can have plenty of unused wiring space and still fail [pin-access analysis in detailed routing](https://openroad.readthedocs.io/en/latest/main/openroad/drt/README.html).

### Why swapping two equivalent inputs can change the timing

The wire lengths can change. For another reason, look **inside** the NAND. On a schematic we treat an entire net of ideal wire as one **node**: at any instant all its terminals have the same voltage. A **netlist** tells us which terminals belong together. Later, when we account for wire resistance, we will represent one long net by several nodes with resistors between them.

The [inverter netlist](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_sc_hd/main/cells/inv/sky130_fd_sc_hd__inv_1.spice) connects A to both gates. Y joins one diffusion terminal of each transistor. The other diffusion terminal connects to ground on the NMOS and to the positive supply on the PMOS. In the drawing, **S and D describe the usual operating bias**: the NMOS pulls Y down toward its source at ground, and the PMOS pulls Y up toward its source at the supply.

{% include dtco/diagram.html unit="11" panel="2" %}

The gate crosses two active strips. Source and drain lie on opposite sides of the gate in each strip. With the right gate bias, a conducting channel forms between them. A contact connects a gate or diffusion region to local wiring. Two shapes on different layers can overlap in this view **without making electrical contact**.

<details markdown="1">
<summary>Why does the SKY130 file put Y in the source position?</summary>

Read the node lists in the inverter file: `X0 VGND A Y VNB` and `X1 VPWR A Y VPB`. The [NMOS](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_pr/main/cells/nfet_01v8/sky130_fd_pr__nfet_01v8.pm3.spice) and [PMOS](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_pr/main/cells/pfet_01v8_hvt/sky130_fd_pr__pfet_01v8_hvt.pm3.spice) subcircuits both declare their pins in the order `d g s b`. The supply rails connect to `d` and Y connects to `s` in both instances. The body connections are `VNB` for the NMOS and `VPB` for the PMOS.

The file fixes the order of the pins. The bias determines which end of the conducting channel supplies carriers. With Y between the rails, the conducting NMOS draws electrons from ground during discharge. During charging the conducting PMOS draws holes from the positive supply. That is the convention used for S in the drawing. When reproducing the simulation, keep the original pin order: the two ends need not have identical parasitics.

</details>

Now put two NMOS devices in series. The source of the device nearest the output and the drain of the device nearest ground can be one continuous diffusion region between two gates if their geometry and connectivity allow it. That internal node needs no externally accessible pin.

For the parallel PMOS pair, put the two drains together in the middle and connect them to Y. Connect both outer regions to the supply. One drain region now serves both devices. Sharing is possible because the circuit calls for an electrical connection **and** the physical arrangement puts compatible regions next to each other. We cannot share the corresponding regions of two unrelated nets just because they would fit.

{% include dtco/diagram.html unit="11" panel="3" %}

Read the lower strip from left to right: output Y, internal node X, ground. A controls the channel between Y and X. B controls the channel between X and ground. In both trials start with Y high and finish with both inputs high. Allow the initial state to settle.

- **Enable on A is already high.** While data on B is low, X can charge through the upper NMOS from Y. As the voltage at X rises, the gate-to-source voltage of that NMOS falls. The device can become a weak conductor well before X reaches the supply voltage. When B rises, charge must leave both X and Y.
- **Enable on B is already high.** With data on A low, X is connected to ground. When A rises, Y starts discharging into a circuit in which X was already low.

The truth table gives the same final Y. It says nothing about the initial charge at X. Even with equal input ramps and identical external wiring, the delays from the two pins can differ. Predicting which is faster also needs the transistor sizes and parasitic capacitances. A pin swap is a timing decision as well as a routing decision.

Sharing diffusion at X saves space; swapping the signals on A and B changes how X charges. These are two different consequences of the same layout. To identify the exact polygons responsible for the two published footprints, inspect the [SKY130 inverter layouts](https://skywater-pdk.readthedocs.io/en/main/contents/libraries/sky130_fd_sc_hd/cells/inv/README.html) alongside the [NAND layouts](https://skywater-pdk.readthedocs.io/en/main/contents/libraries/sky130_fd_sc_hd/cells/nand2/README.html). The pin drawings alone cannot tell us where the active regions stop.

### Read pin shapes and coordinates in LEF

**GDSII** stores hierarchical layout geometry. **LEF** gives the physical-design tools an abstraction: outlines, pins, blocked routing regions and, in the technology description, layer and routing rules. A placeable rectangle can contain space that looks empty in a single layer. Another layer may need it for isolation, contact enclosure, power or access from the next cell.

Open the inverter LEF linked above and search for `PIN A`. Under `PORT`, `LAYER li1` selects the local interconnect layer. The four numbers following `RECT` specify the lower-left and upper-right corners. They are **not** an origin followed by width and height. On this layer the width of A is 0.650 − 0.320 = 0.330 µm. Its height is 1.315 − 1.075 = 0.240 µm. These measurements describe a patch of conductor accessible from outside the cell, not the MOSFET's channel dimensions.

Try tracing `PIN Y` the same way. Its port has three rectangles. At the narrow waist of the shape fewer horizontal positions are available for a connection than at the top. Drawing a single bounding box around the three would invent access to metal that isn't there.

Now find `VGND` and `VPWR` in **both** cell files. Select the `met1` rectangles, not the smaller shapes on `li1`. The ground rail extends from −0.240 to 0.240 µm in y, the supply rail from 2.480 to 2.960 µm. Their centerlines lie on the cell boundaries at 0 and 2.720 µm. With the same orientation the rails line up even though the signal pins differ.

The [SKY130 HD technology LEF](https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/e678204a75ca9935bc466dc7c4488b853e5e019f/flow/platforms/sky130hd/lef/sky130_fd_sc_hd.tlef) answers two different questions. Under `SITE unithd`, a width of 0.46 µm means the cell uses $1.38/0.46=3$ sites. Under `LAYER met1`, horizontal tracks have a pitch of 0.34 µm. The height spans $2.72/0.34=8$ pitch intervals. That does not give us eight free signal wires: the supply rails already occupy part of that layer.

In the experiment, the square represents a hypothetical connection footprint. To reuse a connection, the square must fit entirely inside the old input pin and, at the same coordinates, entirely inside one of the new input pins. We are testing containment, not applying the process's via rules. Keep the side at 0.08 µm and move the center from 0.350 to 0.375 and then 0.450 µm. At which position can the old connection survive the replacement?

{% include dtco/experiment.html lab="11" %}

<details markdown="1">
<summary>Exercise: where could the center of a 0.08 µm square go?</summary>

At y = 1.200 µm the square fits vertically in both INV.A and NAND.B. Its edges extend 0.040 µm to either side of its center. Add this to each left edge and subtract it from each right edge. For INV.A the resulting interval is [0.360, 0.610] µm. For NAND.B it is [0.135, 0.390] µm. Their intersection, [0.360, 0.390] µm, is only 0.030 µm wide. A router restricted to a grid could have no candidate in that interval even though the shapes overlap. In the experiment, try x = 0.375 µm and then move just beyond the common interval.

Now insist on a routing grid with x coordinates 0.300, 0.350, 0.400 µm and so on. The interval is nonempty, but there is **no** grid point inside it. The nearest candidates fail for opposite reasons. At 0.350 µm the square crosses the inverter pin's left edge. At 0.400 µm it crosses the NAND pin's right edge. The grid here is hypothetical; the distinction between overlap and a usable connection is general.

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

### When does one fewer transistor save area?

Suppose a layout change eliminates one transistor but leaves every pin, supply rail and boundary constraint in place. Can the designer promise an area reduction? And if the width really does fall by one placement site, must the block shrink?

<details markdown="1">
<summary>Two different reasons the answer can be no</summary>

Removing a transistor saves placement area only if the cell boundary can move to an earlier legal site. A **diffusion break**, which isolates neighboring active regions, can still set that boundary. At block level the saved site can become whitespace in a row whose length is fixed by another row, a memory macro or routing demand. The design now has more room to maneuver, which is valuable even if the die outline stays put.

</details>

For the write request, the replacement fits the **same site allocation**. If the two pins overlap enough to fit a legal connection, the end of the data wire can stay put. We still need to bring in enable and connect Y to the memory. Suppose the next process proposal reduces the height of every cell row. The first place to look for trouble is precisely where those wires have to enter and leave.

## How much area does a shorter cell save?
{: #unit-12 }

Can we redesign the write-request gate for a shorter row **and** keep room for all three signal pins? Set the SKY130 dimensions aside. For a prospective process, suppose the current cell occupies four columns and its row is six wiring pitches high. A proposed row is only five pitches high. Keep the four columns and each copy of the gate saves a strip one pitch high. But the shorter row also leaves fewer places for wires to pass each other. Can we keep the width unchanged?

Consider two layouts with the same logic. In one, every pin remains reachable within four columns. In the other, the only legal route past an input requires moving the output one column to the right. The extra width is the violet strip in the drawing. Before calculating the areas, compare the fraction of height saved with the fraction of width added.

{% include dtco/diagram.html unit="12" %}

### Read the two scales on a cell outline

A **routing track** is a possible centerline for a wire on a particular metal layer. Draw a family of horizontal lines spaced 24 nm apart. That spacing is the **metal pitch** on this grid. In this example each row spans six pitch intervals vertically, so the row height is 144 nm. A five-track row spans 120 nm. The label counts a height in pitch units, not the number of free wires. Power rails, the position of the grid relative to the boundary and connections inside a cell all affect what remains available.

Now look across the page. Neighboring gates need room for the gate itself, separation and a contact to reach the diffusion in between. **Contacted gate pitch**, also called **CPP** for contacted poly pitch, describes the repeat distance for that arrangement. It is not the channel length. Four columns at a CPP of 48 nm occupy 192 nm.

Here a column spans one CPP. This is a model for the internal cell layout, not a rule that a placement site always equals one CPP. Let $N_{\rm new}$ be the new column count. If neither the metal pitch nor CPP changes, both pitches cancel in the area ratio:

$$
\frac{A_{\rm new}}{A_{\rm old}}
=\frac{5}{6}\times\frac{N_{\rm new}}{4}.
$$

Keeping four columns saves a sixth. Adding one column increases the width by a quarter. The shorter cell occupies $240\times120=28{,}800$ nm² instead of $192\times144=27{,}648$ nm². It is **4.17% larger**. We have assumed whole columns at the stated pitches. A real cell must also satisfy placement-site and boundary rules.

Why should a wire cost a whole column? Suppose an input via and the space we must leave around it block the track we need for Y. We could route around the blockage by changing layers twice, but that requires space for two more vias. In (b) we leave the input in place and move the access point for **output Y** one column to the right. The extra width makes room for wiring, not another transistor.

Try 5 tracks with 4 columns, then change only the column count to 5. Finally set the gate pitch to 46 nm. The two outlines now have nearly equal areas. The controls may be equally easy to move, but the decisions belong to different people. A layout designer might find a legal four-column route by rearranging devices. If 48 nm is already the minimum permitted pitch, the designer cannot simply put the gates closer. That change requires a different process rule.

{% include dtco/experiment.html lab="12" %}

Tightening CPP instead would save width at fixed column count. How was that pitch achieved? Keeping gate length fixed but making less room for a contact can increase resistance. Bringing a conductor closer to a gate can increase parasitic capacitance. Changing the contact material or the geometry may change the outcome. There is no universal delay correction per nanometer of CPP.

<details markdown="1">
<summary>Why a small change in gate pitch might be a large change for a contact</summary>

Imagine a slice from one gate center to the next. Two half gates together take 16 nm, and all the required gaps together take 16 nm. At a pitch of 48 nm, the contact has 16 nm left. At 46 nm, it has 14 nm. A change of about 4% in the pitch takes away 12.5% of the contact width.

Suppose current crosses a uniform, ohmic interface of area $A$ with specific contact resistivity $\rho_c$ (resistance times area). At a voltage drop $V$, the current density in this model is $V/\rho_c$. Multiplying by area gives the current, so the interface resistance is $R_c=\rho_c/A$. If only that width changes, the ratio of the two resistances is $16/14\approx1.14$. Current crowding, access resistance in the semiconductor and a different contact process can all invalidate that estimate. Even here the ratio applies to **one interface**, not the entire transistor or its delay. For a contrasting example, see the [distributed contact model in Figure 5a](https://iopscience.iop.org/article/10.1149/2.0131611jss).

</details>

### What has to move when the row gets shorter?

Suppose the wires fit. A second problem remains: the row contains the PMOS and NMOS that must supply the current. If we give each device less room in the plane of the wafer, can we keep the same amount of channel under the gate?

Cut through the channel perpendicular to current flow. A FinFET gate wraps the top and two sides of a fin. Adding a fin increases the perimeter controlled by the gate but takes another lateral slot. In a **gate-all-around nanosheet** transistor, several channels sit one above another within the same lateral footprint. The gate surrounds each sheet. Compare how the gate wraps the channel in (a) and (b). Then look at the nFET and pFET in (c) and (d): side by side or stacked vertically.

{% include dtco/diagram.html unit="12" panel="2" %}

Consider **one transistor in (b)**. Its gate surrounds all four faces of each rectangular sheet. With $N$ sheets of width $w$ and thickness $t$, the total gated perimeter is approximately

$$
W_{\rm geom}=2N(w+t).
$$

In the forksheet shown in (c), one face touches the insulating wall instead of facing a gate, so the full perimeter would overcount the gated surface.

For the gate-all-around device, three 24 nm wide, 5 nm thick sheets give 174 nm of perimeter. If the layout allows only 18 nm width, three sheets give 138 nm and four give 184 nm. These lengths count gated surfaces. They do not predict that the four-sheet device drives more current. Mobility can differ across surfaces, current must reach all four sheets through the contacts, and more gate area also needs more charge.

There is a practical catch: the stack count is usually set by the fabrication scheme, not freely chosen for each cell by the layout designer. A wider sheet can fit only if it leaves room for the opposite transistor, isolation, contacts and wiring. [Imec's nanosheet process description](https://www.imec-int.com/en/articles/entering-nanosheet-transistor-era-0) illustrates the fabrication steps behind that deceptively simple perimeter.

### Where did the missing 24 nm come from?

Cell height and stack height point in different directions. In the top view, the distance across a placement row runs up the page. In the cross-section that same distance runs left to right. The vertical direction of the cross-section points out of the wafer. Stacking sheets in that direction does not make the placement row taller.

{% include dtco/diagram.html unit="12" panel="3" %}

Try to fit the two transistor types into the shorter row. In this example we reserve 36 nm at either edge for everything outside the channels and their central separation. Two 24 nm channels and a 24 nm separation fit exactly in 144 nm. At 120 nm we have only 48 nm left after the edge allowances. Keeping both channels at their original width would leave **no separation at all**.

One arithmetic solution is to reduce the separation to 12 nm and use 18 nm for each channel. We have saved 12 nm in the middle and 6 nm on each side of it. This is the origin of the second sheet width in the perimeter example. The drawing is a request to the process team: can you actually isolate these devices at that spacing and still form the gate and contacts? If not, another design choice has to change. The numbers are space allocations, not process specifications.

### Which part of the layout does each technology change?

Suppose the two 18 nm channels fit, but 12 nm is not enough separation. An inner-wall **forksheet** inserts an insulating wall between the two device types. The face against the wall is no longer wrapped by the gate. The attraction is that the devices can sit closer together. Any room recovered can go toward wider channels, a shorter row, or a combination of the two. We cannot count it in full twice. Compare [the original forksheet and CFET layouts](https://www.imec-int.com/en/imec-magazine/imec-magazine-december-2019/scaling-cmos-beyond-finfets-from-nanosheets-and-forksheets-to-cfets).

A **complementary FET**, or **CFET**, instead places opposite transistor types one above the other. Even at unchanged transistor current, replacing two lateral device footprints by their overlap can save area. A contact to the lower device still needs a way around or through the stack. Gate connections, isolation between tiers and alignment can consume some of the saving. [Imec's monolithic CFET flow](https://www.imec-int.com/en/articles/towards-process-flow-monolithic-cfet-transistor-architectures) shows why drawing one rectangle above another is the easy part.

What if the channels already fit, but a supply wire blocks access to Y? [Backside power delivery](https://www.imec-int.com/en/articles/backside-power-delivery-options-dtco-study) brings power from the back of the wafer through dedicated vertical connections. Moving supply routes away from frontside signals can free wiring space without changing the channels. Those connections still need landing space and have finite resistance.

Imagine two rejected layouts. In the first, even **without signal wires** there is no room for the required isolation. In the second, both devices fit but there is no way to reach Y. Moving a supply line could solve the second problem while doing nothing about the first. This is why the useful question for a process proposal is “which shape prevented the previous layout from working?”

<details markdown="1">
<summary>Calculate the maximum number of columns that still saves area</summary>

At equal pitches, the area ratio is the product of the track-count ratio and the column-count ratio. To save any area at five tracks, the new column count must be strictly less than $4\times6/5=4.8$. That leaves room for at most four whole columns.

```python
from math import isclose

def area(tracks, columns, mp=24, cpp=48):
    return tracks * mp * columns * cpp  # nm²

ref = area(6, 4)
for cols in (4, 5):
    candidate = area(5, cols)
    print(candidate, f"{100*(candidate/ref-1):+.2f}%")
assert isclose(area(5, 5) / ref, 25/24)
assert [2*n*(w+5) for n, w in [(3,24), (3,18), (4,18)]] == [174,138,184]
```

</details>

### What if five columns are unavoidable?

At the original metal pitch, how small must CPP become to break even? What should the device team supply before you accept the change?

<details markdown="1">
<summary>Find the pitch, then identify the missing experiment</summary>

Divide 27,648 nm² by the new height of 120 nm and by five columns. The tie is at 46.08 nm CPP. A smaller CPP wins this area comparison **if** the five-column cell remains legal. Ask for a layout with accessible pins, extracted contact and wiring parasitics and a timing comparison at the same input waveform and output load. Run representative rows through routing before counting the saving at block level.

</details>

There is one more option for the write request. Keep the four-column cell and connect Y through a different track outside the cell. This saves the column, but now the signal to the memory takes a longer route. Can a faster transistor compensate for the detour?

## Where a wire adds delay
{: #unit-13 }

Consider the wire from Y to the memory input. Suppose the direct route is 100 µm long and contributes 20 fF. The memory input adds 5 fF. If the four-column layout forces a detour to 120 µm, how much better would the driver have to be to make up for it? These are lengths across the **block**. An extra column inside a cell does not by itself tell us how long a detour the surrounding layout will require.

The request is **active low**: a falling edge asserts it, and a rising edge releases it. The circuit below models the rising edge on the direct route. A falling edge would discharge the line through the pull-down network, whose resistance can differ from that of the pull-up network.

{% include dtco/diagram.html unit="13" panel="4" %}

We call the circuit at Y the **driver** and the input at the far end the **receiver**. At a 5 fF input, a 1 V increase requires 5 fC of charge in this model. The wire and the surrounding conductors also form a capacitor. After a full 1 V rise, the driver has supplied 25 fC in all. A single 25 fF capacitor connected to Y would give exactly the right total charge. On an ideal wire with no resistance, the two ends would have the same voltage throughout the transition and this replacement would work for timing too. What changes when the wire has resistance?

Imagine cutting the wire halfway along. Current charging the near half never has to cross the cut. Current charging the receiver always does. Replacing the wire by a capacitor deletes the resistance at the cut **and** every other resistance between Y and the receiver.

{% include dtco/diagram.html unit="13" %}

### Where does the resistance belong?

Start at the device. The **front end of line** (FEOL) forms the transistors. The **middle of line** (MOL) connects their terminals to local wiring. The **back end of line** (BEOL) provides the stack of metals and vias for longer connections. These process labels help locate a problem. They do not specify the terminal where a particular transistor model ends.

Suppose an on-state measurement includes a 40 Ω drain contact. Fitting the entire measured resistance into a transistor model and then adding a second 40 Ω from the layout would count the same voltage drop twice. Put the model boundary on one side of the contact and assign the resistance accordingly. Do the same for gate overlap and the electric fields that fringe from a gate toward nearby conductors.

Device simulation can include selected contacts and conductors. **Parasitic extraction** (PEX) estimates resistance and capacitance from layout and material information, often using rules calibrated against an electromagnetic field solver. [OpenRCX](https://openroad.readthedocs.io/en/latest/main/openroad/rcx/README.html) uses geometry and nearby wires to estimate grounded and coupling capacitance and wire resistance. Check which shapes each model includes before joining the networks.

{% include dtco/diagram.html unit="13" panel="5" %}

Suppose a TCAD simulation includes the contact up to terminal T. A compact model fitted directly to that terminal includes the drop. If the model instead ends at B, remove the contact drop from the fitting target and include it in the extracted network. For a lumped contact at 100 µA, the two descriptions must each account for $100\,\mu\mathrm A\times40\,\Omega=4\,\mathrm{mV}$, once.

### Why the same resistance matters more near the driver

Replace the conducting transistor by an ideal voltage step behind a constant resistance $R_d$. Fold any lumped series contact resistance at the driver end of the wire into $R_d$. Take a uniform line of length $L$, resistance per length $r$, capacitance to ground per length $c$, and receiver capacitance $C_L$. Start with all capacitors discharged. Ignore inductance, branching and neighboring signals for the moment.

The write request is active low, so a rising edge at Y **ends** the request. We will model that edge. It takes time for the receiver to charge. Finding the instant it reaches half the final voltage requires its waveform. For a simpler comparison, measure the entire rise against a reference that jumps straight to the final voltage at the start.

Divide the receiver voltage $v(t)$ by its final value $V$. The gap between the reference and $v(t)/V$ starts at 1 and gradually disappears. Imagine a second receiver that waits 10 ps at zero and then jumps to its final voltage. Its gap is a rectangle of height 1 and width 10 ps. **What wait would give the same area as the gradual rise?**

Because the rectangle has height 1, the answer is the area between the reference and the normalized waveform. It has units of time. For this RC line it is the [Elmore first moment](https://doi.org/10.1063/1.1697872):

$$
\begin{aligned}
\tau_E&=R_d(C_L+cL)\\
&\quad+rLC_L+\tfrac12rcL^2.
\end{aligned}
$$

Reading the terms from left to right gives a rule for this circuit: **multiply each resistance by the capacitance it must charge**. The driver supplies every capacitor. Every segment of wire carries the receiver’s charge, but only the first segment carries the charge for the entire wire. On average, the charge stored along the wire travels half its length. That accounts for the factor of one half.

Doubling the length doubles both the wire resistance and the wire capacitance. Only the last term, which contains their product, grows with the square of length. And none of the terms specifies a voltage threshold: the moment measures area, not the time of a logic transition.

<details markdown="1">
<summary>Why an integral of voltage gives the charge rule</summary>

At every instant, the difference between the source step and the far-end voltage is the sum of the resistive voltage drops along the path. Integrate each drop $R i(t)$ over time. The integral of current is the charge that passed through that resistor. With all capacitors initially uncharged, this equals the downstream capacitance times the final step height. Divide by the step height to obtain a time.

At position $x$, a segment $r\,dx$ supplies $C_L+c(L-x)$. Its contribution integrated along the line is

$$
\begin{aligned}
&\int_0^L r[C_L+c(L-x)]\,dx\\
&\quad=rLC_L+\frac{rcL^2}{2}.
\end{aligned}
$$

For a single exponential the halfway crossing is $\ln(2)\tau_E$. A distributed wire has several decay rates, so the same factor no longer works in general.

[Gupta et al.](https://www.cecs.uci.edu/~papers/compendium94-03/papers/1995/dac95/pdffiles/21_2.pdf) explain the distinction in terms of the mean and the median. Treat the normalized impulse response of an RC tree as a probability density over time. The Elmore delay is its mean. The step response integrates the impulse response, so the output reaches 50% of its final voltage when half the area has accumulated, at the median. For this step input, the Elmore delay is an upper bound on the 50% crossing time.

</details>

### Check the units on a real length of wire

Use $R_d=400$ Ω, $r=2$ Ω/µm, $c=0.2$ fF/µm and $C_L=5$ fF. At 100 µm the wire contributes 200 Ω and 20 fF. One ohm times one femtofarad is one femtosecond, so divide by 1,000 to get picoseconds.

| Resistance | Capacitance it charges | Moment |
|:--|:--|--:|
| Driver: 400 Ω | All 25 fF | 10 ps |
| Wire: 200 Ω | Receiver: 5 fF | 1 ps |
| Half the wire resistance: 100 Ω | Distributed 20 fF | 2 ps |

The last two rows separate **where the charge goes**. They do not represent two extra resistors in series. The total is 13 ps. Doubling the length gives 18, 2 and 8 ps: 28 ps in all, not four times the original moment.

Check the distributed contribution without calculus using the four-section circuit above. Each section is 25 µm long, contributes 50 Ω, and has 5 fF placed at its far end. To the right of the first resistor there are four such capacitors **and** the 5 fF receiver. To the right of the second there are only three plus the receiver. Continue the count: 25, 20, 15 and 10 fF. The wire contribution in that circuit is

$$
\frac{50(25+20+15+10)}{1000}
=3.5\ \mathrm{ps}.
$$

The divisor converts Ω times fF to ps. Add the driver's 10 ps. Why do we get 13.5 ps instead of 13 ps?

{% include dtco/diagram.html unit="13" panel="2" %}

The stepped approximation asks the current for each slice to travel all the way to its far edge. In the actual uniform line, the charge for that slice accumulates all along it. At the middle of each slice the downstream values are 22.5, 17.5, 12.5 and 7.5 fF. The sum is 60 fF, giving $50\times60/1000=3$ ps for the wire. The midpoint rule happens to be exact here because the straight line cuts equal triangles off opposite sides of each midpoint rectangle. It gives the exact **moment** of this uniform model; four lumped capacitors do not reproduce its entire waveform.

<details markdown="1">
<summary>What if we put all 25 fF at the far end instead?</summary>

Now the full wire resistance of 200 Ω carries the charge for everything. We predict $(400+200)\times25/1000=15$ ps. The two extreme placements give 10 ps and 15 ps. Their arithmetic mean, 12.5 ps, is still wrong: it would move the receiver to the middle as well. Only the distributed 20 fF belongs halfway along the wire for this calculation.

</details>

### Can the faster driver pay for the detour?

Run the direct route at 100 µm with the original 400 Ω driver and 2 Ω/µm wire. Note the total above the first bar. Keep the driver and the wire resistance **per unit length** fixed and increase the length to 120 µm. Now reduce the driver resistance to 320 Ω. Did that 20% improvement recover the lost time?

{% include dtco/experiment.html lab="13" %}

At 120 µm the load is 29 fF. Before the driver change, the first bar has two segments: 11.60 ps from the driver (blue) and 4.08 ps from the wire (orange). Reducing the driver resistance lowers only the blue segment to 9.28 ps. The total is **13.36 ps**. Even with the faster driver the moment still exceeds the original 13 ps by 0.36 ps.

Compare the same two NANDs at a footprint limit of 27,648 nm². Keep four columns, the receiver, voltage and ideal step fixed. Assume the stronger device reduces the pull-up resistance from 400 to 320 Ω, with all other cell parasitics unchanged. These resistances are inputs, not predictions from the sheet widths.

| Release test | Six tracks | Five tracks |
|:--|--:|--:|
| Area (nm²) | 27,648 | 23,040 |
| Moment with just the 5 fF receiver (ps) | 2.00 | 1.60 |
| Accessible route (µm) | 100 | 120 |
| Routed moment (ps) | 13.00 | 13.36 |

The smaller cell wins on its own and loses after routing. The detour is a separate layout assumption. If no legal route reaches Y, reject that layout even before comparing delays.

To match the original moment, the driver may contribute at most 8.92 ps. Divide by 29 fF: its resistance must be no more than about 307.6 Ω. Alternatively, leave the driver at 320 Ω and try 115 µm. We get 12.755 ps. Saving just 5 µm recovers more than the remaining deficit.

Reset the experiment. The lower plot asks a different question at **each fixed length**: would it help more to reduce the driver resistance or the wire resistance by 20%? Look at 100 µm, then 600 µm. The wire itself becomes the larger opportunity because its capacitance and resistance both grow with length.

<details markdown="1">
<summary>Locate the crossover and verify the moment with a segmented line</summary>

```python
from math import isclose

def moments(L, rd=400, r=2, c=0.2, load=5, n=100):
    # Ω × fF = 0.001 ps. Place each slice's capacitance at its midpoint.
    driver = rd * (load + c*L)
    wire = r*L*load + 0.5*r*c*L**2
    dx = L/n
    total = (rd + r*L)*load
    total += sum((rd + r*(i+0.5)*dx)*c*dx for i in range(n))
    assert isclose(driver + wire, total)
    return driver/1000, wire/1000

assert sum(moments(100)) == 13
assert sum(moments(200)) == 28
for L in range(1, 601):
    driver, wire = moments(L)
    if wire > driver:
        print(L, "µm: wire saving first exceeds driver saving")
        break
assert L == 377
```

At the default settings, the first whole-micrometer length beyond the crossover is 377 µm. The wire term grows faster, so on the long side of the crossing it is the wire resistance we would cut.

The comparison is between equal fractional changes in two **resistances**. For the same voltage drop in this resistor model, resistance varies inversely with current. A 20% increase in effective current is not a 20% resistance reduction, and a real device change may also change input capacitance. To compare process options, replace the model and remeasure under matched input and wiring conditions.

</details>

### What if the neighboring wire switches too?

A capacitor between two wires responds to their voltage **difference**. The current from A into that capacitance is $C_c\,d(V_A-V_B)/dt$. If both move together with identical slopes, that current vanishes. Hold B fixed and the load looks like $C_c$. Reverse B's slope with the same magnitude and A must supply twice that current.

{% include dtco/diagram.html unit="13" panel="3" %}

These are three waveforms, not permanent multipliers. An offset in switching times changes the result. A neighbor can even disturb an otherwise quiet wire through the shared field, an example of **crosstalk**.

Supply wires pose another problem. A sustained current creates an $IR$ drop that reduces the voltage available to the circuit. Shrinking a metal cross-section raises current density at fixed current; scattering at boundaries can also raise resistivity. Temperature and current density matter for **electromigration**, the gradual redistribution of metal atoms under current stress. [Imec's interconnect study](https://www.imec-int.com/en/articles/mitigating-thermal-bottleneck-advanced-interconnects) connects the thermal and electrical constraints.

### Design review: which route should carry the write request?

Before accepting the 115 µm proposal, check the layer changes. Start with the 100 µm reference. Put one additional 40 Ω via before the wire or immediately before the receiver. Does the position matter?

<details markdown="1">
<summary>Charge the capacitors on the far side of the via</summary>

At the beginning it adds $40\times25/1000=1$ ps. At the end it adds $40\times5/1000=0.2$ ps. The via has the same resistance in both layouts. It carries five times the charge in the first. This calculation neglects the via's own capacitance.

</details>

**Decision.** The proposed layout of 5 tracks and four columns saves area. Its 115 µm route with a 320 Ω driver also beats the original 13 ps by 0.245 ps. Now suppose that route needs one extra 40 Ω via. Is the advantage still there?

<details markdown="1">
<summary>Place the same via at opposite ends of the proposed route</summary>

The wire contributes 23 fF and the receiver 5 fF. At the driver end the via adds 1.12 ps, giving 13.875 ps. At the receiver it adds just 0.2 ps, giving 12.955 ps. Only the latter beats 13 ps in this model. We assumed the rest of the wire stayed on layers with the same resistance and capacitance per length, and ignored the via capacitance. A 0.045 ps difference is a good reason to extract both layouts and compare their waveforms before choosing one.

</details>

**Test the via next to the receiver first.** Now check the criterion that actually matters to the next gate: when does the far end cross half supply? Split each wire into 32 equal resistors and place half of each section's capacitance at each end. The ranking reverses.

| Release at the receiver | Moment (ps) | 50% crossing (ps) |
|:--|--:|--:|
| Original 100 µm | 13.000 | 9.288 |
| 115 µm, via at driver | 13.875 | 9.970 |
| 115 µm, via at receiver | 12.955 | 9.383 |

The via near the receiver is still the better of the two new routes, but **both cross later than the original**. The area between the step and the waveform can shrink even as the halfway point moves to the right.

<details markdown="1">
<summary>Reproduce the reversal and check the section count</summary>

Let $u$ be the vector of normalized voltage deficits, initially 1 at every node. With diagonal capacitance matrix $C$ and conductance matrix $G$, current balance gives $C\dot u=-Gu$. Each resistor contributes its conductance to the diagonal at each unknown end and its negative to the off-diagonal pair between unknowns. Scaling the deficits by $\sqrt{C}$ gives a symmetric matrix $C^{-1/2}GC^{-1/2}$. Its eigenvalues are the decay rates. The receiver deficit is the sum of the decaying exponentials weighted by `w`. Integrate each exponential to get the moment, or bisect the time interval to locate the half crossing.

```python
import numpy as np

def line_response(length, rd, n, via=0):
    r = np.r_[rd/1000, np.full(n, 0.002*length/n)]  # kΩ
    c = np.full(n+1, 0.2*length/n)  # fF
    c[[0, -1]] /= 2
    if via:
        r = np.append(r, via / 1000)
        c = np.append(c, 5)
    else:
        c[-1] += 5
    g = 1 / r
    G = np.diag(g) + np.diag(np.r_[g[1:], 0])
    G -= np.diag(g[1:], 1) + np.diag(g[1:], -1)
    rate, q = np.linalg.eigh(G / np.sqrt(np.outer(c, c)))
    w = q[-1] * (q.T @ np.sqrt(c)) / np.sqrt(c[-1])
    lo, hi = 0.0, 100.0
    assert w @ np.exp(-rate*hi) < 0.5
    for _ in range(50):
        t = (lo + hi) / 2
        if w @ np.exp(-rate*t) > 0.5:
            lo = t
        else:
            hi = t
    return w @ (1/rate), t

for n in (4, 16, 32):
    for length, rd, via in [(100,400,0), (120,320,0), (115,360,0), (115,320,40)]:
        moment, t50 = line_response(length, rd, n, via)
        if length == 100:
            reference = moment, t50
        if via:
            assert moment < reference[0] and t50 > reference[1]
        print(n, length, rd, via, round(moment, 5), round(t50, 5))
```

A driver-side via adds to the 320 Ω driver. A receiver-side via needs a separate node before the 5 fF load. Going from 16 to 32 sections changes each crossing by less than 0.001 ps. This checks discretization within the linear model, not the transistor current.

Try a **separate assumption** for assertion. Start with the line charged and switch the source to ground. In a linear circuit the remaining voltage falls like the deficit in the rising calculation. Suppose the two NMOS devices together present 500 Ω in the original cell and 400 Ω in the smaller one. With 32 sections, `line_response(100, 500, 32)` gives a 50% crossing at 11.023 ps. For the smaller cell, `line_response(115, 400, 32, 40)` gives 10.939 ps with the via near the receiver. Under this assumption the smaller cell would assert earlier but release later.

</details>

For the actual falling edge that **starts** the write, we still need the current through the two series NMOS devices and the input waveform. The pull-up measurement alone cannot tell us when the request arrives. For release we need the rising-output arc; for assertion we need the falling-output arc. How can we get both delays and the waveform information the next gate needs without simulating every transistor in the block?

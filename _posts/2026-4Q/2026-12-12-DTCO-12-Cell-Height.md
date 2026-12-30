---
title: "DTCO 12 · When a five-track cell is bigger than a six-track cell"
description: "A shorter row saves area only if the wires still fit. A two-dimensional budget explains what nanosheets, forksheets and CFETs can change."
date: 2026-12-12 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, cmos, standard-cell]
topic: dtco
math: true
lang: en
translation_key: dtco-12
series: dtco-from-scratch
series_order: 12
dtco_id: "12"
dtco_part: IV
image:
  path: /assets/img/posts/dtco/12-cover.png
  alt: "6 tracks by 4 columns and 5 tracks by 5 columns at equal pitches"
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/12-mobile-cover.png
  mobile_width: 1280
  mobile_height: 918
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

Suppose a new inverter design spans six routing tracks. If we take one track out of the row height, do we save a sixth of the area? That depends on a single wire: will there still be space to bring the output past the input?

Suppose the only way to reach the output is to add a column. The dashed lines in the drawing run along the tracks; the violet strip is the extra width.

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## Which way does a track run?

A **routing track** is a possible centerline for a wire on a particular metal layer. Draw a family of horizontal lines spaced 24 nm apart. That spacing is the **metal pitch** on this grid. In this example each row spans six pitch intervals vertically, so the row height is 144 nm. A five-track row spans 120 nm. The label counts a height in pitch units, not the number of free wires. Power rails, the position of the grid relative to the boundary and connections inside a cell all affect what remains available.

Now look across the page. Neighboring gates need room for the gate itself, separation and a contact to reach the diffusion in between. **Contacted gate pitch**, also called **CPP** for contacted poly pitch, describes the repeat distance for that arrangement. It is not the channel length. Four columns at a CPP of 48 nm occupy 192 nm.

At fixed width, the change saves the promised sixth. But five columns in the shorter row give an area of $240\times120=28{,}800$ nm², compared with $192\times144=27{,}648$ nm² originally. The shorter cell is **4.17% larger**. All pitches here are illustrative. Actual widths must satisfy placement-site and cell-edge rules as well.

Why should a wire cost a whole column? Pick a horizontal track near the output. It may be available over most of the cell, yet blocked at exactly the point where the input needs a connection to another layer. A wire cannot end just short of that point and resume on the other side. One solution is to change layers twice. If neither vertical connection fits, we might have to move the input over and widen the cell. The added column pays for a detour, not an extra transistor.

Try 5 tracks with 4 columns first. Change the column count to 5 without changing any pitch. Then keep the column count fixed and decrease the gate pitch to 46 nm. The two outlines now have almost equal areas but very different shapes. Which of those changes can a layout designer make without a new fabrication process? The designer might reroute the cell to save a column. A smaller pitch than the process allows is a different proposal: the fabrication rules themselves would need to change.

{% include dtco/experiment.html %}

Tightening CPP instead would save width at fixed column count. How was that pitch achieved? Keeping gate length fixed but making less room for a contact can increase resistance. Bringing a conductor closer to a gate can increase parasitic capacitance. Changing the contact material or the geometry may change the outcome. There is no universal delay correction per nanometer of CPP.

<details markdown="1">
<summary>Why a small change in gate pitch might be a large change for a contact</summary>

Imagine a slice from one gate center to the next. Two half gates together take 16 nm, and all the required gaps together take 16 nm. At a pitch of 48 nm, the contact has 16 nm left. At 46 nm, it has 14 nm. A change of about 4% in the pitch takes away 12.5% of the contact width.

Suppose current crosses a uniform, ohmic interface of area $A$ with specific contact resistivity $\rho_c$ (resistance times area). At a voltage drop $V$, the current density in this model is $V/\rho_c$. Multiplying by area gives the current, so the interface resistance is $R_c=\rho_c/A$. If only that width changes, the ratio of the two resistances is $16/14\approx1.14$. Current crowding, access resistance in the semiconductor and a different contact process can all invalidate that estimate. Even here the ratio applies to **one interface**, not the entire transistor or its delay. For a contrasting example, see the [distributed contact model in Figure 5a](https://iopscience.iop.org/article/10.1149/2.0131611jss).

</details>

## What must fit between the rails?

Cut through the channel perpendicular to current flow. In a FinFET the gate wraps the top and two sides of each fin. Adding another fin buys more gated perimeter but consumes another lateral slot. A **gate-all-around nanosheet** folds more of that perimeter into the vertical direction by stacking channels of the same transistor. The gate surrounds each sheet.

{% include dtco/diagram.html panel="2" %}

For an ideal rectangular stack of $N$ sheets of width $w$ and thickness $t$, the perimeter available to the gate is approximately

$$
W_{\rm geom}=2N(w+t).
$$

Three 24 nm wide, 5 nm thick sheets give 174 nm of perimeter. If the layout allows only 18 nm width, three sheets give 138 nm and four give 184 nm. These lengths count gated surfaces. They do not predict that the four-sheet device drives more current. Mobility can differ across surfaces, current must reach all four sheets through the contacts, and more gate area also needs more charge.

There is a practical catch: the stack count is usually set by the fabrication scheme, not freely chosen for each cell by the layout designer. A wider sheet can fit only if it leaves room for the opposite transistor, isolation, contacts and wiring. [Imec's nanosheet process description](https://www.imec-int.com/en/articles/entering-nanosheet-transistor-era-0) illustrates the fabrication steps behind that deceptively simple perimeter.

## Where did the missing 24 nm come from?

Cell height and stack height point in different directions. In the top view, the distance across a placement row runs up the page. In the cross-section that same distance runs left to right. The vertical direction of the cross-section points out of the wafer. Stacking sheets in that direction does not make the placement row taller.

{% include dtco/diagram.html panel="3" %}

Try to fit the two transistor types into the shorter row. In this example we reserve 36 nm at either edge for everything outside the channels and their central separation. Two 24 nm channels and a 24 nm separation fit exactly in 144 nm. At 120 nm we have only 48 nm left after the edge allowances. Keeping both channels at their original width would leave **no separation at all**.

One arithmetic solution is to reduce the separation to 12 nm and use 18 nm for each channel. We have saved 12 nm in the middle and 6 nm on each side of it. This is the origin of the second sheet width in the perimeter example. The drawing is a request to the process team: can you actually isolate these devices at that spacing and still form the gate and contacts? If not, another design choice has to change. The numbers are space allocations, not process specifications.

## Buy space between devices, or stack the devices?

In the side-by-side cross-section, the p-type and n-type transistors each consume part of the cell height. The conventional **inner-wall forksheet** puts an insulating wall between them. Unlike a fully wrapped sheet, the side against the wall is not surrounded by the gate. The attraction is the smaller separation between device types. A designer can use the recovered room to widen a channel or to reduce the row height. Counting the full saving toward both improvements would overstate the benefit. See [the original forksheet and CFET layouts](https://www.imec-int.com/en/imec-magazine/imec-magazine-december-2019/scaling-cmos-beyond-finfets-from-nanosheets-and-forksheets-to-cfets).

A **complementary FET**, or **CFET**, instead places opposite transistor types one above the other. Even at unchanged transistor current, replacing two lateral device footprints by their overlap can save area. A contact to the lower device still needs a way around or through the stack. Gate connections, isolation between tiers and alignment can consume some of the saving. [Imec's monolithic CFET flow](https://www.imec-int.com/en/articles/towards-process-flow-monolithic-cfet-transistor-architectures) shows why drawing one rectangle above another is the easy part.

There is a separate option for the wiring. [Backside power delivery](https://www.imec-int.com/en/articles/backside-power-delivery-options-dtco-study) brings power from the back of the wafer through dedicated vertical connections. Routing supplies away from frontside signals can free space, even with no change in channel structure. Those connections still need landing space and have finite resistance. Whether a signal can reach the newly available track is a layout question.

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

## What if five columns are unavoidable?

At the original metal pitch, how small must CPP become to break even? What should the device team supply before you accept the change?

<details markdown="1">
<summary>Find the pitch, then identify the missing experiment</summary>

Divide 27,648 nm² by the new height of 120 nm and by five columns. The tie is at 46.08 nm CPP. A smaller CPP wins this area comparison **if** the five-column cell remains legal. Ask for a layout with accessible pins, extracted contact and wiring parasitics and a timing comparison at the same input waveform and output load. Run representative rows through routing before counting the saving at block level.

</details>

A detour can cost us a column of area. Even if we find room for it, the extra length can also cost us time. How much wire resistance must the charging current traverse, and how much charge must it deliver along the way?

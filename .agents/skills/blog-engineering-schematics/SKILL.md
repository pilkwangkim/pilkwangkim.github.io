---
name: blog-engineering-schematics
description: Draw and audit explanatory vector diagrams for this blog's semiconductor and circuit articles, especially layout, process cross-sections, wiring, timing paths, and physical design comparisons. Use for redraws of a full series as well as individual schematics. Not for general illustration or purely numerical chart styling.
---

# Engineering diagrams

Start with the reader's question, the adjacent text, and the *actual* figure, not its filename. For a series, inventory the rendered figure numbers and source keys in both languages. Separate explanatory schematics, hybrid drawings (including colored bars that stand for geometry), and pure plots. Follow every reuse into covers and interactive views.

## Prove the drawing first

- Sketch the shortest visual proof. Decide what stays fixed, what changes and what the reader should be able to point to as a consequence. If deleting the headings leaves two indistinguishable pictures, change the construction.
- Plan view: use area for real metal and pins, thin guides for tracks, and a distinct pattern for excluded space. Derive offsets from the metal **edge**, not the centerline. Check pin areas, bend corners and full wire widths against the obstacle. Show the legal route and distinguish any rejected candidate. Mark a via or layer change explicitly. Never assume arbitrary turns on a unidirectional layer.
- Cross-section: choose the cut direction. Keep source/drain, gate, dielectric, substrate and contacts consistent with that cut. Separate spatial density from actual material thickness. Do not introduce layers for visual texture.
- Circuit and signal flow: write down the net endpoints, then draw the symbols and attach wires to their terminals. Trace each path in both directions. Crossing lines, connected junctions, open switches, inversion bubbles, and grounded terminals must read differently. Mark reference current arrows separately from a simulated state.
- Comparison: hold registration, scale, palette and landmark locations constant. Show the actual edit in place, with a dimension, an old footprint, or a traced path. When geometry carries a number, calculate both from the same inputs and check independently with a small known case. A colored rectangle with a sentence in it is not an explanation.
- Give one layer strong visual weight. Use sparse direct labels, leaders that stop at the object, and aligned units. Reserve patterned fill, dashing or shape for distinctions that must survive grayscale. Split crowded panels by task before shrinking type. Don't add shadows, card borders, imitation CAD chrome or decorative nodes.

## Blog integration

For a DTCO redesign, save a copy of the old SVGs outside the checkout before regeneration. After the build, create a standalone side-by-side proof in the **temporary preview**, not the published tree:

```sh
node .agents/skills/blog-engineering-schematics/scripts/compare.cjs OLD_SVG_FOLDER TEMP_SITE/dtco-review.html
```

Use this only when unit IDs and panel indices are stable. It compares the numbered article diagrams, excluding lab previews and covers. Check those separately.

For DTCO use the native SVG source in `tools/dtco`. The unit/panel key in the include is **not** the article figure number. Check `_data/dtco.json` after `node tools/dtco/build.cjs`. Maintain the 560-unit viewBox, inspect a raster proof at article width and phone width, then rebuild covers and check their intrinsic dimensions. Compare at equal scale before and after. Local generators, never hand edits to emitted SVGs or the JS bundle, are the source of truth.

Use bilingual alt text to describe the geometry; use the caption to say what to notice and which assumptions matter. Check prose, references to colors and symbols, and quantities against the resulting drawing. Run `node tools/dtco/test.cjs` and the repository's built-site checks. Read the final in-page diagrams in both languages, including at least one small phone width. For every changed interactive illustration, test the controls at meaningful extremes and check the geometry, not just labels. Separate verified traces and measurements from visual assessments; don't claim the checks constitute fabrication signoff.

# DTCO article sources and verification

The 23 English/Korean pairs in `_posts/2026-4Q/2026-12-??-DTCO-*.md` are the
editable articles. Match them by `translation_key` and `dtco_id`. The last three
have series positions 21–23 and are labeled A–C. Each article is also available
as an offline notebook. The notebook contains diagrams, every initial experiment plot,
executable Python cells with saved outputs and a link to the interactive page.

- `graphics.cjs` defines SVG primitives. The four subject modules define the
  figures, captions, slider ranges and lab models. `details.cjs` adds close-up
  views. The `deepen-*.cjs` files extend those definitions. Load `scenarios.cjs`
  last; each preset supplies values in control order and restores omitted controls
  to their defaults. Keep caption pairs together. Use orange for high, blue for
  low and neutral vertical transitions in digital waveforms. In-page behavior lives in
  `assets/js/dtco-lab.js` and layout in `assets/css/dtco.css`.
- Run `node tools/dtco/build.cjs` from the root to regenerate `_data/dtco.json`,
  `assets/img/posts/dtco/` and `assets/js/dtco-models.js`. Requires Node.js and
  librsvg's `rsvg-convert`. Use the same fonts for consistent cover rasterization.
  If changing a first diagram, keep both post cover alt texts and image dimensions
  in sync with the figure. Do not hand-edit generated files.
- Run `node tools/dtco/test.cjs` for numerical regressions and all slider stops
  individually, with the other controls at defaults. This checks chart equality
  between languages, all preset positions, distinct geometry and the static
  fallbacks. It does not measure browser layout or solve a PDK.
- After **reviewing the Python code** in the posts, run
  `python tools/dtco/notebooks.py` with Python 3.10+, nbformat, NumPy and librsvg.
  This executes the trusted Python examples in document order in a fresh namespace
  per article. Pass optional two-digit IDs to regenerate a subset. SPICE, Verilog,
  shell and Tcl examples are text, not Python cells. Reproduce SPICE with the
  included decks; the compact models are instructional, not process cards.
- Run the translation skill's compare.rb on every pair. Run metadata checks,
  production build and HTML-Proofer as in [post metadata](../../docs/post-metadata.md).
  After building, `bundle exec ruby tools/dtco/check.rb _site` checks dates, links,
  table/fold counts and equation preservation. Use the actual build folder instead
  of `_site` for a custom destination. Test narrow and desktop layouts, MathJax,
  pin/reset and the plotted response in a browser before release.

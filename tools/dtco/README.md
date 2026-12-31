# DTCO article sources and verification

Seven English/Korean pairs in `_posts/2026-4Q/2026-12-??-DTCO-*.md` contain
23 chapters. Match volumes by `translation_key` and `dtco_id` (01-07).
The ordered `dtco_units` list preserves the former slugs. Its first two digits
identify each chapter (01-23), **not** its volume. Each H2 is followed by
`{: #unit-01 }` with the matching chapter number. Diagrams specify `unit`;
experiments specify `lab` (including 04b, 22b and 23b). The first chapter supplies
the volume's cover filenames. The build assigns figure numbers in reading
order, restarting at 1 per volume. Keep the two languages in sync.

The contents menu links to each chapter and its independent downloadable
notebook. The original 46 notebook URLs remain valid. The Jekyll generator
`_plugins/dtco-redirects.rb` redirects former article URLs to the corresponding
chapter in the same language, preserving experiment and figure bookmarks.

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
  fallbacks. It also checks fixed plot scales and stroke clearances at combinations
  of minimum, default and maximum settings. Only the reader can switch the current
  scale in 02, for both panels together. The tests do not measure browser layout or solve a PDK.
- After **reviewing the Python code** in the posts, run
  `python tools/dtco/notebooks.py` with Python 3.10+, nbformat, NumPy and librsvg.
  This runs each trusted Python example both in isolation and in document order
  and compares the output. Pass optional two-digit volume IDs to regenerate a subset. SPICE, Verilog,
  shell and Tcl examples are text, not Python cells. Reproduce SPICE with the
  included decks. Unit 10's independent BSIM-CMG experiment needs the exact
  public card adaptation, compiler and OSDI setup in the article. The Python
  example scores the supplied readings; it does not compile or run the model.
  Unit 16 distinguishes archived OpenROAD results from the runnable recipe.
- Run the translation skill's compare.rb on every pair. Run metadata checks,
  production build and HTML-Proofer as in [post metadata](../../docs/post-metadata.md).
  After building, `bundle exec ruby tools/dtco/check.rb _site` checks dates, links,
  table/fold counts and equation preservation. Use the actual build folder instead
  of `_site` for a custom destination. Test narrow and desktop layouts, MathJax,
  pin/reset and the plotted response in a browser before release.

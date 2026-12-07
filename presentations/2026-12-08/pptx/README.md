# 20261208_DDF.pptx

The PowerPoint version of `20261208_DDF.html`, built from the browser's rendered layout. Every slide uses native
PowerPoint objects: text boxes, shapes, freeform paths and the deck's own images. Nothing is a screenshot.

## Requirements

- The Hanken Grotesk fonts in `fonts/`, installed on any machine that opens the deck (double-click each `.ttf`).
  PowerPoint cannot use the variable web font, so `make_fonts.py` cuts one static font per weight the deck uses.
  Without them, PowerPoint substitutes another font and the layout breaks. To present on a machine without them,
  turn on PowerPoint > Preferences > Save > Embed fonts in the file, then save the deck there.
- Microsoft PowerPoint for Mac, for `calibrate.py` only.

## Build

Run from the repository root, in this order. Steps 2 and 4 are needed only when fonts or PowerPoint change.

1. `uv run python presentations/2026-12-08/build_deck.py` builds the HTML deck.
2. `uv run --with fonttools --with brotli python presentations/2026-12-08/pptx/make_fonts.py` cuts the fonts.
   Install them and restart PowerPoint.
3. In omp's JavaScript eval, run `capture.js`. It writes `tmp/ddf/layout.json` and reference screenshots in `tmp/ddf/ref/`.
4. `uv run --with python-pptx --with fonttools --with pymupdf --with pillow --with numpy --with shapely python presentations/2026-12-08/pptx/calibrate.py baselines`
   measures where PowerPoint puts each text box's first baseline and writes `baseline_offsets.json`.
   Then run the same command with `wraps`. It finds the few text blocks PowerPoint wraps differently from the browser
   and lists them in `wrap_overrides.json`, which gives them explicit line breaks.
5. `uv run --with python-pptx --with fonttools --with pillow --with shapely python presentations/2026-12-08/pptx/build_pptx.py`
   writes `20261208_DDF.pptx`.
6. `uv run --with python-pptx --with fonttools --with pymupdf --with pillow --with numpy --with shapely python presentations/2026-12-08/pptx/calibrate.py verify`
   exports the deck through PowerPoint and checks it against the HTML. It compares every character's position and
   writes side-by-side difference images to `tmp/ddf/pptx_diff/`.

## How it matches the HTML

- **Text.** Each paragraph block is one wrapping text box, so it can be edited like normal PowerPoint text.
  Centred or right-aligned text keeps one box per line. Line spacing is exact, but PowerPoint snaps it to steps of
  about 1 pt, so lines in long blocks can sit up to about 2 px off the browser's. PowerPoint ignores the font's kerning and ligatures and rounds each
  glyph advance to 1/8 pt. To make up for this, every character carries a character-spacing value that puts the next
  character where the browser put it. The f-ligatures use their Unicode code points, which `make_fonts.py` maps to
  the ligature glyphs.
- **Fallback glyphs.** Characters missing from Hanken Grotesk use the same fallback font the browser used: Helvetica
  Neue for the non-breaking hyphen, Arial for arrows. PowerPoint draws the non-breaking hyphen with the ordinary
  hyphen glyph, so that character stays in the text but is transparent, and the browser's glyph is drawn over it as a
  rectangle.
- **Shapes.** Shapes reproduce CSS backgrounds, borders, corner radii and rounded clipping.
- **SVG.** SVG elements become freeform paths, including the clipped arrowhead markers.

What still differs: anti-aliasing of glyph and shape edges, the scaling filter applied to images, and up to about 2 px of line drift in long blocks.

Backup slides (`class="backup"` in the template) are hidden in the show. Every slide shows only its own number.

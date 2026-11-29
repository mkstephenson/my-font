# Vibe Handwriting — font built from scanned handwriting grid pages

`VibeHandwriting.ttf` was generated automatically from the 5 scanned grid pages in
`scans/` (printed with `template/handwriting-grid.pdf`, filled in by hand).

## Contents
- `VibeHandwriting.ttf` — the font (TrueType, UPM 1000, 130 glyphs)
- `preview.png` — sample text rendered with the font
- `scans/` — the 5 source page photos
- `template/` — the printable A4 grid (PDF) used to capture the handwriting
- `src/gen2.py` — the generator for grid pages; `src/pipeline.py`/`src/seg.py`/`src/mapping.json` — the v1 single-page generator

## Coverage
`A–Z`, `a–z`, `0–9`, space,
German `ä ö ü ß Ä Ö Ü „ “ ‚ ‘`,
French `à â ç é è ê ë î ï ô ù û ü œ æ` + capitals + `« »`,
Italian `à è é ì ò ù` + capitals,
punctuation `. , : ; ! ? " ' ( ) - … @ & % * + = / # $ | \ € £`

## How the grid pipeline works (`src/gen2.py`)
1. Deskew each page; threshold dark ink; find row bands and the 8-column grid
   from the printed boxes' edge positions
2. Slice each cell interior; drop box-edge contours; trace each handwritten
   letter to smooth vector outlines (multi-part glyphs kept intact)
3. Baselines from contour bottoms per grid row; descenders get the row's
   median descender depth; letters snap to the baseline
4. Advance widths from glyph width + consistent side bearing (grid pitch as
   cap); space width from word gaps in the sentence rows
5. Assemble the TTF with fontTools

Missing accented letters are composed from a base letter + accent donor
(e.g. `ì` = `i` + grave from `à`). Rebuild: `python3 src/gen2.py`
(needs `scan2/` page images in scope — adjust `SCAN_DIR`/`PAGES`).

## Notes
- A few cells were left empty on the grid and were composed or taken from v1
- Handwriting is inherently uneven; the grid keeps spacing consistent

## Install
Copy `VibeHandwriting.ttf` to your system fonts folder
(e.g. `~/.local/share/fonts/` on Linux, then `fc-cache -f`).

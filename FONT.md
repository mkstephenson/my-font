# Vibe Handwriting — font built from a scanned handwriting page

`VibeHandwriting.ttf` was generated automatically from `scan_original.jpg`
(a single scanned page containing A–Z, a–z, 0–9, German/French accented
letters and a punctuation/symbol row).

## Contents
- `VibeHandwriting.ttf` — the font (TrueType, UPM 1000, 103 glyphs)
- `preview.png` — sample text rendered with the font
- `scan_original.jpg` — the source scan
- `src/pipeline.py`, `src/seg.py`, `src/mapping.json` — the generator
  (run `python3 src/seg.py && python3 src/pipeline.py` from a dir containing the scan to rebuild)

## Coverage
A–Z, a–z, 0–9, space, and:
`ä ö ü ß é` (German) · `à á â è é ê ò ó ô ù ú û` (French) ·
`. , : ; ! ? " ' ( ) - … @ & % * + = / # $ | \ € £`

## Notes
- Advance widths come from the letter spacing on the page; the space width
  was measured from the word gaps in the sentence lines.
- Baselines were auto-aligned per line (letters snap to the baseline).
- The punctuation row mapping is best-effort from the scan; if a symbol looks
  swapped, edit `src/mapping.json` (line "5") and re-run the pipeline.

## Install
Copy `VibeHandwriting.ttf` to your system fonts folder
(e.g. `~/.local/share/fonts/` on Linux, then `fc-cache -f`),
or use the file directly in any app.

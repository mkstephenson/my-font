import cv2
import json
import numpy as np

img = cv2.imread('scan.jpg', cv2.IMREAD_GRAYSCALE)
h, w = img.shape
bw = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                           cv2.THRESH_BINARY_INV, 51, 15)

proj = bw.sum(axis=1) / 255
thr = proj.max() * 0.02
inline = proj > thr
bands = []
start = None
for y, v in enumerate(inline):
    if v and start is None:
        start = y
    if not v and start is not None:
        if y - start > 30:
            bands.append((start, y))
        start = None
if start is not None:
    bands.append((start, h))

a10, b10 = bands[10]
proj10 = bw[a10:b10].sum(axis=1) / 255
mid = int(np.argmin(proj10[150:450])) + 150
bands[10] = (a10, a10 + mid)
bands.insert(11, (a10 + mid, b10))

glyphs = []
for li, (a, b) in enumerate(bands):
    pad = 50
    y0, y1 = max(0, a - pad), min(h, b + pad)
    sub = bw[y0:y1]
    colproj = sub.sum(axis=0) / 255
    inkmask = colproj > 3
    runs = []
    start = None
    for x, v in enumerate(inkmask):
        if v and start is None:
            start = x
        if not v and start is not None:
            runs.append((start, x))
            start = None
    if start is not None:
        runs.append((start, w))
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < 28:
            merged[-1] = (merged[-1][0], r[1])
        else:
            merged.append((r[0], r[1]))
    for (x0, x1) in merged:
        if x1 - x0 < 12:
            continue
        # expand vertically up to 45px into the gaps, never into neighboring bands
        lo = max(0, a - 45) if li == 0 else max(0, bands[li - 1][1] + 3, a - 45)
        hi = min(h, b + 45) if li == len(bands) - 1 else min(h, bands[li + 1][0] - 3, b + 45)
        g = bw[lo:hi, x0:x1]
        rows = np.nonzero(g.sum(axis=1) / 255 > 0)[0]
        if len(rows) == 0:
            continue
        glyphs.append((li, int(x0), int(x1), int(lo + rows[0]), int(lo + rows[-1] + 1)))

print('bands:', bands)
print('total glyph boxes:', len(glyphs))
json.dump(glyphs, open('glyph_boxes.json', 'w'))
from collections import Counter
print(Counter(g[0] for g in glyphs))

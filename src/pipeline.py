import cv2
import json
import math
import numpy as np
from skimage.measure import find_contours
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.pens.boundsPen import BoundsPen

UPM = 1000
CAP_TARGET = 700
IMG = cv2.imread('scan.jpg', cv2.IMREAD_GRAYSCALE)
H, W = IMG.shape
BW = cv2.adaptiveThreshold(IMG, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                           cv2.THRESH_BINARY_INV, 51, 15)

boxes = [tuple(g) for g in json.load(open('glyph_boxes.json'))]
MAPPING = json.load(open('mapping.json'))

BANDS = sorted(set(b[0] for b in boxes))


def split_wide_cell(li, cells, expected):
    if len(cells) == expected:
        return cells
    if len(cells) == expected - 1:
        widths = [x1 - x0 for (_, x0, x1, _, _) in cells]
        med = np.median(widths)
        cand = max(range(len(cells)), key=lambda i: widths[i])
        if widths[cand] > 1.45 * med:
            (_, x0, x1, y0, y1) = cells[cand]
            sub = BW[y0:y1, x0:x1]
            colproj = sub.sum(axis=0) / 255
            split_at = int(np.argmin(colproj)) + x0
            left = (li, x0, split_at, y0, y1)
            right = (li, split_at, x1, y0, y1)
            out = cells[:cand] + [left, right] + cells[cand + 1:]
            print(f'line {li}: split wide cell {cand} at x={split_at}')
            return out
    raise RuntimeError(f'line {li}: {len(cells)} cells, expected {expected}')


def line_baseline(li, cells, chars=None):
    desc = set('gjpqy')
    if chars:
        bottoms = np.array([y1 for (_, _, _, _, y1), ch in zip(cells, chars) if ch not in desc])
        if len(bottoms) == 0:
            bottoms = np.array([y1 for (_, _, _, _, y1) in cells])
    else:
        bottoms = np.array([y1 for (_, _, _, _, y1) in cells])
    return int(np.median(bottoms))


def chaikin(pts, iterations=2):
    for _ in range(iterations):
        if len(pts) < 4:
            break
        out = []
        n = len(pts)
        for i in range(n):
            p, q = pts[i], pts[(i + 1) % n]
            out.append(0.75 * p + 0.25 * q)
            out.append(0.25 * p + 0.75 * q)
        pts = np.array(out)
    return pts


def rdp(pts, eps):
    if len(pts) < 3:
        return pts
    p0, p1 = pts[0], pts[-1]
    v = p1 - p0
    denom = max(np.linalg.norm(v), 1e-9)
    dmax, idx = 0, 0
    for i in range(1, len(pts) - 1):
        w = pts[i] - p0
        d = abs(v[0] * w[1] - v[1] * w[0]) / denom
        if d > dmax:
            dmax, idx = d, i
    if dmax > eps:
        a = rdp(pts[:idx + 1], eps)
        b = rdp(pts[idx:], eps)
        return np.vstack([a[:-1], b])
    return np.array([p0, p1])


def point_in_poly(pt, poly):
    x, y = pt
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def signed_area(pts):
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def trace_glyph(x0, x1, y0, y1, margin=12):
    gx0, gx1 = max(0, x0 - margin), min(W, x1 + margin)
    gy0, gy1 = max(0, y0 - margin), min(H, y1 + margin)
    crop = BW[gy0:gy1, gx0:gx1].astype(np.float32)
    crop = cv2.GaussianBlur(crop, (3, 3), 0)
    contours = find_contours(crop, 127.5)
    keep = []
    for c in contours:
        if len(c) < 4:
            continue
        area = abs(signed_area(c))
        if area < 30:
            continue
        keep.append(c)
    if not keep:
        return None, (0, 0)
    outer_idx = []
    hole_idx = []
    for i, c in enumerate(keep):
        contained = any(j != i and point_in_poly(c[0], keep[j]) for j in range(len(keep)))
        (hole_idx if contained else outer_idx).append(i)
    if outer_idx:
        max_outer = max(abs(signed_area(keep[i])) for i in outer_idx)
        big_outers = {i for i in outer_idx if abs(signed_area(keep[i])) >= 0.025 * max_outer}
        keep_idx = sorted(big_outers | set(hole_idx))
        keep = [keep[i] for i in keep_idx]
        outer_idx = [keep_idx.index(i) for i in sorted(big_outers)]
        hole_idx = [keep_idx.index(i) for i in hole_idx]
    max_area = max(abs(signed_area(c)) for c in keep)
    eps = max(1.2, 0.008 * math.sqrt(max_area))

    def simplify_closed(c, eps):
        c = chaikin(c, 2)
        d = np.linalg.norm(c - c[0], axis=1)
        i_far = int(np.argmax(d))
        a = rdp(c[:i_far + 1], eps)
        b = rdp(np.vstack([c[i_far:], c[:1]]), eps)
        return np.vstack([a[:-1], b[:-1]])

    result = []
    for i in outer_idx:
        result.append(('outer', simplify_closed(keep[i], eps), gx0, gy0))
    for i in hole_idx:
        result.append(('hole', simplify_closed(keep[i], eps), gx0, gy0))
    return result, (gx0, gy0)


def contour_to_font(pts, ox, oy, ref_x, baseline, scale):
    p = np.empty_like(pts)
    p[:, 0] = (pts[:, 1] + ox - ref_x) * scale
    p[:, 1] = (baseline - (pts[:, 0] + oy)) * scale
    return p


def draw_contour(pen, pts):
    n = len(pts)
    if n < 3:
        return
    mids = [(pts[i] + pts[(i + 1) % n]) / 2 for i in range(n)]
    pen.moveTo(tuple(mids[-1]))
    for i in range(n):
        pen.qCurveTo(tuple(pts[i]), tuple(mids[i]))
    pen.closePath()


def main():
    lines = {}
    for li in BANDS:
        cells = sorted([b for b in boxes if b[0] == li], key=lambda b: b[1])
        lines[li] = cells

    char_lines = sorted(int(k) for k in MAPPING.keys())
    glyph_specs = []
    for li in char_lines:
        chars = MAPPING[str(li)]
        cells = split_wide_cell(li, lines[li], len(chars))
        assert len(cells) == len(chars), f'line {li}: {len(cells)} vs {len(chars)}'
        baseline = line_baseline(li, cells, chars)
        pitches = []
        for a, b in zip(cells, cells[1:]):
            pitches.append(((a[1] + a[2]) / 2 + (b[1] + b[2]) / 2) - ((a[1] + a[2]) / 2))
        for ch, cell in zip(chars, cells):
            glyph_specs.append({'char': ch, 'cell': cell, 'baseline': baseline, 'line': li})
        lines[li] = cells

    cap_cells = lines[0]
    cap_base = line_baseline(0, cap_cells)
    cap_top = min(c[3] for c in cap_cells)
    cap_px = cap_base - cap_top
    scale = CAP_TARGET / cap_px
    print(f'cap_px={cap_px} scale={scale:.5f}')

    xcells = lines[2]
    x_base = line_baseline(2, xcells)
    xchars = MAPPING['2']
    if len(xcells) == len(xchars):
        for c, ch in zip(xcells, xchars):
            print(f'  line2 {ch!r} x0={c[1]} x1={c[2]} top={c[3]} bot={c[4]}')
    x_tops = [c[3] for c, ch in zip(xcells, xchars) if ch in 'acemnorsuvwxz']
    xheight_px = x_base - int(np.median(x_tops))
    asc_px = x_base - min(c[3] for c in xcells)
    desc_cells = [c[4] for c, ch in zip(xcells, xchars) if ch in 'gjpqy']
    desc_px = max(desc_cells) - x_base
    print(f'xheight={xheight_px*scale:.0f} asc={asc_px*scale:.0f} desc={desc_px*scale:.0f}')

    space_px = 0.30 * cap_px
    for li in range(6, 14):
        if li not in lines:
            continue
        cells = lines[li]
        gaps = [cells[i + 1][1] - cells[i][2] for i in range(len(cells) - 1)]
        gaps = [g for g in gaps if g > 0.35 * cap_px]
        if gaps:
            space_px = max(space_px, float(np.median(gaps)) * 0.8)
    print(f'space_px={space_px:.0f} -> {space_px*scale:.0f} units')

    glyphs = {}
    advances = {}
    for spec in glyph_specs:
        li = spec['line']
        cells = lines[li]
        idx = cells.index(spec['cell'])
        cell = spec['cell']
        pitch = None
        if idx + 1 < len(cells):
            pitch = ((cells[idx + 1][1] + cells[idx + 1][2]) / 2) - ((cell[1] + cell[2]) / 2)
        elif idx - 1 >= 0:
            pitch = ((cell[1] + cell[2]) / 2) - ((cells[idx - 1][1] + cells[idx - 1][2]) / 2)
        else:
            pitch = (cell[2] - cell[1]) * 1.3
        traced, (ox, oy) = trace_glyph(cell[1], cell[2], cell[3], cell[4])
        if traced is None:
            print('WARN empty glyph', repr(spec['char']))
            continue
        pen = TTGlyphPen(None)
        snap = 0.0
        cb = max(c[:, 0].max() + gy0 for kind, c, gx0, gy0 in traced if kind == 'outer')
        if spec['char'].isalnum() and spec['char'] not in 'gjpqy' and abs(spec['baseline'] - cb) <= 80:
            snap = (cb - spec['baseline']) * scale
        for kind, c, gx0, gy0 in traced:
            p = contour_to_font(c, gx0, gy0, cell[1], spec['baseline'], scale)
            p[:, 1] += snap
            if kind == 'outer':
                if signed_area(p) > 0:
                    p = p[::-1]
            else:
                if signed_area(p) < 0:
                    p = p[::-1]
            draw_contour(pen, p)
        g = pen.glyph()
        glyphs[spec['char']] = g
        advances[spec['char']] = int(round(pitch * scale))

    fb = FontBuilder(UPM, isTTF=True)
    names = sorted(glyphs.keys(), key=lambda c: ord(c))
    glyph_order = ['.notdef', 'space'] + [f'g{ord(c):04X}' for c in names]
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap({ord(c): f'g{ord(c):04X}' for c in names})

    pen = TTGlyphPen(None)
    pen.moveTo((50, 0)); pen.lineTo((50, CAP_TARGET)); pen.lineTo((CAP_TARGET - 200, CAP_TARGET)); pen.lineTo((CAP_TARGET - 200, 0)); pen.closePath()
    metrics = {'.notdef': (500, 0), 'space': (int(round(space_px * scale)), 0)}
    for c in names:
        metrics[f'g{ord(c):04X}'] = (advances[c], 0)
    glyf = {f'g{ord(c):04X}': g for c, g in glyphs.items()}
    glyf['.notdef'] = pen.glyph()
    glyf['space'] = TTGlyphPen(None).glyph()
    fb.setupGlyf(glyf)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=int(asc_px * scale), descent=-int(desc_px * scale))
    fb.setupNameTable({'familyName': 'Vibe Handwriting', 'styleName': 'Regular',
                       'uniqueFontIdentifier': 'Vibe Handwriting Regular',
                       'fullName': 'Vibe Handwriting Regular', 'psName': 'VibeHandwriting-Regular'})
    fb.setupOS2(sTypoAscender=int(asc_px * scale), sTypoDescender=-int(desc_px * scale),
                sTypoLineGap=200, usWeightClass=400, usWidthClass=5, sxHeight=int(xheight_px * scale),
                sCapHeight=int(CAP_TARGET))
    fb.font['OS/2'].usWinAscent = int(asc_px * scale)
    fb.font['OS/2'].usWinDescent = int(desc_px * scale)
    fb.setupPost()
    fb.setupMaxp()
    fb.save('VibeHandwriting.ttf')
    print('saved VibeHandwriting.ttf with', len(names), 'glyphs')

    from PIL import ImageFont, Image, ImageDraw
    font = ImageFont.truetype('VibeHandwriting.ttf', 72)
    test = 'The quick brown fox jumps over the lazy dog 0123456789'
    im = Image.new('RGB', (2400, 400), 'white')
    d = ImageDraw.Draw(im)
    d.text((20, 20), test, font=font, fill='black')
    d.text((20, 140), 'äöü éß àáâ èéê òóô ùúû', font=font, fill='black')
    d.text((20, 260), '"\':;!?()-…@&%*+=/ szá$|\\€£', font=font, fill='black')
    im.save('render_test.png')
    print('saved render_test.png')

    sheet_chars = names
    cols = 13
    cell = 110
    rows = math.ceil(len(sheet_chars) / cols)
    sheet = Image.new('RGB', (cols * cell, rows * cell), 'white')
    d = ImageDraw.Draw(sheet)
    f2 = ImageFont.truetype('VibeHandwriting.ttf', 64)
    for i, c in enumerate(sheet_chars):
        x = (i % cols) * cell
        y = (i // cols) * cell
        d.text((x + 30, y + 20), c, font=f2, fill='black')
    sheet.save('font_sheet.png')
    print('saved font_sheet.png')


if __name__ == '__main__':
    main()

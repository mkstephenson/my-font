import cv2
import json
import math
import os
import numpy as np
from skimage.measure import find_contours
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.pens.boundsPen import BoundsPen

UPM = 1000
CAP_TARGET = 700
OUT = '/workspace/handfont/out2'
os.makedirs(OUT, exist_ok=True)

PAGES = ['HntqiEJO-sample.1.png', 'hnIJctn1-sample.2.png', 'eQCw8bjB-sample.3.png',
         'OLNL9whd-sample.4.png', 'Uky5UtpZ-sample.5.png']
SCAN_DIR = '/workspace/handfont/scan2'

PUNCT = list('.,:;!?"\'()-…@&%*+=/#$|\\€£')
SECTIONS = [
    list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'),
    list('abcdefghijklmnopqrstuvwxyz'),
    list('0123456789'),
    PUNCT,
    list('ä ö ü ß Ä Ö Ü „ “ ‚ ‘'),
    list('à â ç é è ê ë î ï ô ù û ü œ æ À Â Ç É È Ê Ë Î Ï Ô Ù Û Ü Œ Æ « »'),
    list('à è é ì ò ù À È É Ì Ò Ù'),
]
TEMPLATE_CHARS = [c for sec in SECTIONS for c in sec]


def deskew(gray):
    ink = (gray < 150).astype(np.uint8)
    ys, xs = np.nonzero(ink)
    if len(xs) < 100:
        return gray
    pts = np.column_stack([xs, ys]).astype(np.float32)
    rect = cv2.minAreaRect(pts)
    angle = rect[2]
    if angle > 45:
        angle -= 90
    if angle < -45:
        angle += 90
    if abs(angle) < 0.05:
        return gray
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)


def detect_boxes(dark):
    H, W = dark.shape
    horiz = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (W // 10, 3)))
    vert = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, H // 20)))
    lines = cv2.dilate((horiz | vert), np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        x, y, w, h = x + 8, y + 8, w - 16, h - 16  # undo dilation growth
        if not (0.06 * W < w < 0.18 * W):
            continue
        if not (0.07 * H < h < 0.20 * H):
            continue
        if not (0.45 < w / h < 1.15):
            continue
        boxes.append({'x0': x, 'y0': y, 'x1': x + w, 'y1': y + h})
    med_h = np.median([b['y1'] - b['y0'] for b in boxes]) if boxes else 0
    boxes.sort(key=lambda b: (round(b['y0'] / (0.6 * med_h)) if med_h else 0, b['x0']))
    return boxes, lines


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


def trace_region(dark, x0, y0, x1, y1, margin=8):
    H, W = dark.shape
    gx0, gx1 = max(0, x0 - margin), min(W, x1 + margin)
    gy0, gy1 = max(0, y0 - margin), min(H, y1 + margin)
    crop = dark[gy0:gy1, gx0:gx1].astype(np.float32)
    crop = cv2.GaussianBlur(crop, (3, 3), 0)
    contours = find_contours(crop, 127.5)
    crop_area = crop.shape[0] * crop.shape[1]
    keep = []
    for c in contours:
        if len(c) < 4 or abs(signed_area(c)) < 30:
            continue
        # drop the printed box outline: contour covering most of the crop with high fill
        xs = c[:, 1]; ys = c[:, 0]
        bw_ = xs.max() - xs.min(); bh_ = ys.max() - ys.min()
        # drop printed box edges: contours spanning nearly the full crop width or height
        if bw_ > 0.9 * crop.shape[1] or bh_ > 0.9 * crop.shape[0]:
            continue
        # drop edge fragments hugging the crop border (box edges clipped at the boundary)
        if xs.min() < 12 or xs.max() > crop.shape[1] - 12 or ys.min() < 12 or ys.max() > crop.shape[0] - 12:
            continue
        keep.append(c)
    if not keep:
        return None
    outer_idx, hole_idx = [], []
    for i, c in enumerate(keep):
        contained = any(j != i and point_in_poly(c[0], keep[j]) for j in range(len(keep)))
        (hole_idx if contained else outer_idx).append(i)
    if outer_idx:
        max_outer = max(abs(signed_area(keep[i])) for i in outer_idx)
        big = {i for i in outer_idx if abs(signed_area(keep[i])) >= 0.025 * max_outer}
        keep_idx = sorted(big | set(hole_idx))
        keep = [keep[i] for i in keep_idx]
        outer_idx = [keep_idx.index(i) for i in sorted(big)]
        hole_idx = [keep_idx.index(i) for i in hole_idx]
    max_area = max(abs(signed_area(c)) for c in keep)
    eps = max(1.2, 0.008 * math.sqrt(max_area))

    def simplify_closed(c):
        c = chaikin(c, 2)
        d = np.linalg.norm(c - c[0], axis=1)
        i_far = int(np.argmax(d))
        a = rdp(c[:i_far + 1], eps)
        b = rdp(np.vstack([c[i_far:], c[:1]]), eps)
        return np.vstack([a[:-1], b[:-1]])

    result = [('outer', simplify_closed(keep[i])) for i in outer_idx]
    result += [('hole', simplify_closed(keep[i])) for i in hole_idx]
    return result, (gx0, gy0)


def main():
    from scipy.signal import find_peaks
    TEMPLATE_ROWS = []
    for sec in SECTIONS:
        for i in range(0, len(sec), 8):
            TEMPLATE_ROWS.append(sec[i:i + 8])
    assert len(TEMPLATE_ROWS) == 28

    page_data = []
    for pi, pf in enumerate(PAGES):
        gray = deskew(cv2.imread(os.path.join(SCAN_DIR, pf), cv2.IMREAD_GRAYSCALE))
        dark = ((gray < 150) * 255).astype(np.uint8)
        H, W = dark.shape
        colproj = dark.sum(axis=0) / 255.0
        peaks, _ = find_peaks(colproj, distance=350, prominence=colproj.max() * 0.05)
        centers = [int(c) for c in peaks[:8]]
        pitch = float(np.median(np.diff(centers)))
        rowproj = dark.sum(axis=1) / 255.0
        bands = []
        s = None
        for y, v in enumerate(rowproj > 4):
            if v and s is None:
                s = y
            if not v and s is not None:
                if y - s > 40:
                    bands.append((s, y))
                s = None
        if s is not None:
            bands.append((s, H))
        glyph_bands = [b for b in bands if b[1] - b[0] > 500]
        text_bands = [b for b in bands if b[1] - b[0] <= 500]
        H, W = dark.shape
        horiz = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (W // 8, 2)))
        vert = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, H // 8)))
        lines_full = cv2.dilate(horiz | vert, np.ones((11, 11), np.uint8))
        clean = cv2.bitwise_and(dark, cv2.bitwise_not(lines_full))
        page_data.append({'gray': gray, 'dark': dark, 'clean': clean, 'centers': centers, 'pitch': pitch,
                          'glyph_bands': glyph_bands, 'text_bands': text_bands})
        print(f'{pf}: centers={centers} pitch={pitch:.0f} glyph_bands={len(glyph_bands)} text_bands={len(text_bands)}')

    # assign template rows to glyph bands in order
    from scipy.signal import find_peaks as _fp
    glyph_cells = []
    band_idx = 0
    for pi, pd in enumerate(page_data):
        dark = pd['dark']
        for (a, b) in pd['glyph_bands']:
            row = TEMPLATE_ROWS[band_idx]
            band_idx += 1
            from scipy.signal import find_peaks as _fp
            band_ink = dark[a:b]
            bh, bw = band_ink.shape
            rowfrac = band_ink.sum(axis=1) / 255.0 / bw
            y0t, y1t = a, b
            colfrac = band_ink.sum(axis=0) / 255.0 / bh
            ep, _ = _fp(colfrac, height=0.45, distance=100)
            ep = sorted(int(e) for e in ep)
            interiors = []
            if len(ep) >= 3:
                pitch = float(np.median(np.diff(ep)))
                grid = []
                for k in range(9):
                    target = ep[0] + k * pitch
                    near = [e for e in ep if abs(e - target) < 50]
                    if near:
                        grid.append(min(near, key=lambda e: abs(e - target)))
                for i in range(len(grid) - 1):
                    l, r = grid[i], grid[i + 1]
                    if 350 < r - l < 600:
                        interiors.append((l, r))
            if not interiors:
                interiors = [(c - 210, c + 210) for c in pd['centers']]
            for j, c in enumerate(row):
                if c == ' ' or j >= len(interiors):
                    continue
                l, r = interiors[j]
                x0, x1 = l, r
                slice_ink = dark[y0t:y1t, x0:x1]
                ys, xs = np.nonzero(slice_ink)
                if len(xs) < 15:
                    print('EMPTY', repr(c), 'page', pi, 'band', band_idx - 1)
                    continue
                g = {'char': c, 'page': pi, 'band': (a, b),
                     'x0': int(x0 + xs.min()), 'x1': int(x0 + xs.max() + 1),
                     'y0': int(y0t + ys.min()), 'y1': int(y0t + ys.max() + 1),
                     'col': j, 'row': band_idx - 1}
                glyph_cells.append(g)
    print('glyph bands consumed:', band_idx, '| glyph cells:', len(glyph_cells))
    json.dump(glyph_cells, open(f'{OUT}/glyph_cells.json', 'w'), indent=1)

    # baselines per (page,row)
    rows = {}
    for g in glyph_cells:
        rows.setdefault((g['page'], g['row']), []).append(g)
    baselines = {}
    for rk, lst in rows.items():
        desc = set('gjpqy,;()')
        bottoms = [g['y1'] for g in lst if g['char'] not in desc] or [g['y1'] for g in lst]
        baselines[rk] = int(np.median(bottoms))

    upper = [g for g in glyph_cells if g['char'] in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ']
    cap_px = float(np.median([baselines[(g['page'], g['row'])] - g['y0'] for g in upper]))
    scale = CAP_TARGET / cap_px
    advance_px = float(np.median([pd['pitch'] for pd in page_data]))
    print(f'cap_px={cap_px:.1f} scale={scale:.4f} advance_px={advance_px:.1f} -> {advance_px*scale:.0f} units')

    # space width from sentence bands (last page): word gaps
    space_px = 0.26 * cap_px
    pd = page_data[-1]
    for (a, b) in pd['text_bands']:
        band = pd['dark'][a:b]
        colproj = band.sum(axis=0) / 255.0
        maskc = colproj > 2
        runs = []
        s = None
        for x, v in enumerate(maskc):
            if v and s is None:
                s = x
            if not v and s is not None:
                runs.append((s, x)); s = None
        if s is not None:
            runs.append((s, len(maskc)))
        merged = []
        for r in runs:
            if merged and r[0] - merged[-1][1] < 60:
                merged[-1] = (merged[-1][0], r[1])
            else:
                merged.append((r[0], r[1]))
        if len(merged) < 5:
            continue
        cs = [(m[0] + m[1]) / 2 for m in merged]
        gaps = [y - x for x, y in zip(cs, cs[1:])]
        med = np.median(gaps)
        words = [g for g in gaps if g > 1.8 * med]
        if words:
            space_px = max(space_px, float(np.median(words)) * 0.85)
    print(f'space_px={space_px:.1f} -> {space_px*scale:.0f} units')

    # trace + build (two passes: contour extents -> scale -> centered placement)
    glyphs = {}
    widths = {}
    advances_u = {}
    traced_font = {}
    pre = []
    for g in glyph_cells:
        darkp = page_data[g['page']]['dark']
        res = trace_region(darkp, g['x0'], g['y0'], g['x1'], g['y1'], margin=0)
        if res is None:
            print('WARN trace empty', repr(g['char']))
            continue
        traced, (ox, oy) = res
        cb = max(cc[:, 0].max() + oy for kind, cc in traced if kind == 'outer')
        ct = min(cc[:, 0].min() + oy for kind, cc in traced if kind == 'outer')
        pre.append((g, traced, ox, oy, cb, ct))

    # true cap height from traced uppercase contour tops/bottoms
    caps = [cb - ct for g, traced, ox, oy, cb, ct in pre if g['char'] in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ']
    cap_px = float(np.median(caps)) if caps else 500.0
    scale = CAP_TARGET / cap_px
    pitch_u = advance_px * scale
    print(f'cap_px={cap_px:.1f} scale={scale:.4f} pitch={pitch_u:.0f} units')

    rows2 = {}
    for g, traced, ox, oy, cb, ct in pre:
        rows2.setdefault((g['page'], g['row']), []).append((g, cb))
    baselines2 = {}
    desc_off = {}
    for rk, lst in rows2.items():
        nondesc = [cb for g, cb in lst if g['char'] not in 'gjpqy']
        base_cb = float(np.median(nondesc)) if nondesc else float(np.median([cb for _, cb in lst]))
        baselines2[rk] = base_cb
        d = [cb - base_cb for g, cb in lst if g['char'] in 'gjpqy']
        desc_off[rk] = float(np.median(d)) if d else 0.0

    for g, traced, ox, oy, cb, ct in pre:
        rk = (g['page'], g['row'])
        base = baselines2[rk]
        c = g['char']
        if c.isalnum() and c not in 'gjpqy':
            snap = (cb - base) * scale
        elif c in 'gjpqy':
            snap = (cb - base - desc_off[rk]) * scale
        else:
            snap = 0.0
        drawn = []
        for kind, cc in traced:
            p = np.empty_like(cc)
            p[:, 0] = (cc[:, 1] + ox - g['x0']) * scale
            p[:, 1] = (base - (cc[:, 0] + oy)) * scale + snap
            if kind == 'outer' and signed_area(p) > 0:
                p = p[::-1]
            if kind == 'hole' and signed_area(p) < 0:
                p = p[::-1]
            if len(p) >= 3:
                drawn.append((kind, p))
        if not drawn:
            continue
        xs_all = [p[:, 0].max() for _, p in drawn] + [p[:, 0].min() for _, p in drawn]
        w = max(xs_all) - min(xs_all)
        adv = max(min(w + 0.45 * CAP_TARGET, 1.15 * CAP_TARGET), 0.42 * CAP_TARGET)
        # center the glyph horizontally within its advance width
        shift = adv / 2 - (max(xs_all) + min(xs_all)) / 2
        for kind, p in drawn:
            p[:, 0] += shift
        pen = TTGlyphPen(None)
        for kind, p in drawn:
            n = len(p)
            mids = [(p[i] + p[(i + 1) % n]) / 2 for i in range(n)]
            pen.moveTo(tuple(mids[-1]))
            for i in range(n):
                pen.qCurveTo(tuple(p[i]), tuple(mids[i]))
            pen.closePath()
        glyphs[c] = pen.glyph()
        traced_font[c] = drawn
        widths[c] = w
        advances_u[c] = adv
    print('traced glyphs:', len(glyphs))

    missing = [c for c in TEMPLATE_CHARS if c != ' ' and c not in glyphs]
    if missing:
        from fontTools.ttLib import TTFont
        old = TTFont('/workspace/handfont/VibeHandwriting.ttf')
        oldmap = old.getBestCmap()
        for c in missing:
            if ord(c) in oldmap:
                glyphs[c] = old['glyf'][oldmap[ord(c)]]
                print('fallback v1 for', repr(c))
            else:
                print('MISSING no source:', repr(c))

    # compose missing accented chars from base + accent donor (font-unit contours)
    import unicodedata
    DONORS = {'\u0300': 'à', '\u0301': 'é', '\u0302': 'â', '\u0308': 'ü', '\u0303': 'ã'}
    xh_u = None
    xcells0 = [g for g in glyph_cells if g['char'] in 'acemnorsuvwxz']
    if xcells0:
        xh_u = int(np.median([baselines[(g['page'], g['row'])] - g['y0'] for g in xcells0]) * scale)
    for c in [c for c in TEMPLATE_CHARS if c != ' ' and c not in glyphs]:
        decomp = unicodedata.normalize('NFD', c)
        if len(decomp) < 2 or decomp[0] not in traced_font:
            continue
        base_char = decomp[0]
        accent = decomp[1]
        donor = DONORS.get(accent)
        if donor is None or donor not in traced_font:
            continue
        base_conts = traced_font[base_char]
        base_outers = [(k, p) for k, p in base_conts if k == 'outer']
        max_base = max(abs(signed_area(p)) for _, p in base_outers) if base_outers else 1
        body = [(k, p) for k, p in base_conts if k == 'hole' or abs(signed_area(p)) >= 0.3 * max_base]
        if not body:
            body = base_conts
        donor_outers = [(k, p) for k, p in traced_font[donor] if k == 'outer']
        max_don = max(abs(signed_area(p)) for _, p in donor_outers) if donor_outers else 1
        accents = [(k, p) for k, p in donor_outers if abs(signed_area(p)) < 0.3 * max_don]
        print('  n accents:', len(accents))
        if not accents:
            continue
        base_cx = np.mean([p[:, 0].min() + p[:, 0].max() for k, p in body]) / 2
        is_cap = base_char.isupper()
        target_bottom = (CAP_TARGET if is_cap else (xh_u or 350)) + (60 if is_cap else 30)
        combined = list(body)
        for k, p in accents:
            p2 = p.copy()
            acx = (p[:, 0].min() + p[:, 0].max()) / 2
            p2[:, 0] += base_cx - acx
            p2[:, 1] += target_bottom - p[:, 1].min()
            combined.append(('outer', p2))
        pen = TTGlyphPen(None)
        for kind, p in combined:
            n = len(p)
            mids = [(p[i] + p[(i + 1) % n]) / 2 for i in range(n)]
            pen.moveTo(tuple(mids[-1]))
            for i in range(n):
                pen.qCurveTo(tuple(p[i]), tuple(mids[i]))
            pen.closePath()
        glyphs[c] = pen.glyph()
        traced_font[c] = combined
        widths[c] = max(p[:, 0].max() for _, p in combined) - min(p[:, 0].min() for _, p in combined)
        print('composed', repr(c), 'from', repr(base_char), '+', repr(donor))

    fb = FontBuilder(UPM, isTTF=True)
    names = sorted(glyphs.keys(), key=lambda c: ord(c))
    glyph_order = ['.notdef', 'space'] + [f'g{ord(c):04X}' for c in names]
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap({**{ord(c): f'g{ord(c):04X}' for c in names}, 32: 'space'})
    pen = TTGlyphPen(None)
    pen.moveTo((50, 0)); pen.lineTo((50, CAP_TARGET)); pen.lineTo((CAP_TARGET - 200, CAP_TARGET)); pen.lineTo((CAP_TARGET - 200, 0)); pen.closePath()
    glyf = {f'g{ord(c):04X}': g for c, g in glyphs.items()}
    glyf['.notdef'] = pen.glyph()
    glyf['space'] = TTGlyphPen(None).glyph()
    fb.setupGlyf(glyf)
    metrics = {'.notdef': (500, 0), 'space': (int(round(space_px * scale)), 0)}
    from fontTools.pens.boundsPen import BoundsPen as _BP
    for c in names:
        metrics[f'g{ord(c):04X}'] = (int(round(advances_u.get(c, advance_px * scale))), 0)
    fb.setupHorizontalMetrics(metrics)
    asc = int(1.18 * CAP_TARGET)
    desc = -int(0.30 * CAP_TARGET)
    fb.setupHorizontalHeader(ascent=asc, descent=desc)
    fb.setupNameTable({'familyName': 'Vibe Handwriting', 'styleName': 'Regular',
                       'uniqueFontIdentifier': 'Vibe Handwriting Regular',
                       'fullName': 'Vibe Handwriting Regular', 'psName': 'VibeHandwriting-Regular'})
    xcells = [g for g in glyph_cells if g['char'] in 'acemnorsuvwxz']
    xh = int(np.median([baselines[(g['page'], g['row'])] - g['y0'] for g in xcells]) * scale) if xcells else int(0.5 * CAP_TARGET)
    fb.setupOS2(sTypoAscender=asc, sTypoDescender=desc, sTypoLineGap=200, usWeightClass=400,
                usWidthClass=5, sxHeight=xh, sCapHeight=CAP_TARGET)
    fb.font['OS/2'].usWinAscent = asc
    fb.font['OS/2'].usWinDescent = -desc
    fb.setupPost()
    fb.setupMaxp()
    fb.save(f'{OUT}/VibeHandwriting.ttf')
    print('saved', f'{OUT}/VibeHandwriting.ttf', 'glyphs:', len(names))

    from fontTools.ttLib import TTFont
    f = TTFont(f'{OUT}/VibeHandwriting.ttf')
    gs = f.getGlyphSet(); cmap = f.getBestCmap()
    bad = []
    for cp, name in sorted(cmap.items()):
        ch = chr(cp)
        if ch == ' ':
            continue
        bp = BoundsPen(gs); gs[name].draw(bp)
        if bp.bounds is None:
            bad.append((ch, 'EMPTY')); continue
        if ch.isalnum() and ch not in 'gjpqy' and not (-60 <= bp.bounds[1] <= 60):
            bad.append((ch, f'y0={bp.bounds[1]:.0f}'))
    print('bottom anomalies:', bad)

    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(f'{OUT}/VibeHandwriting.ttf', 72)
    im = Image.new('L', (2600, 900), 255)
    d = ImageDraw.Draw(im)
    d.text((40, 60), 'The quick brown fox jumps over the lazy dog', font=font, fill=0)
    d.text((40, 200), 'Franz jagt im verwahrlosten Taxi quer durch Bayern. 0123456789', font=font, fill=0)
    d.text((40, 340), 'DE: äöüß ÄÖÜ   FR: àâç éèê ë îï ô ùû ü œ æ «»   IT: à è é ì ò ù', font=font, fill=0)
    d.text((40, 480), "Symbols: . , : ; ! ? \" ' ( ) - … @ & % * + = / # $ | \\ € £", font=font, fill=0)
    d.text((40, 620), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz', font=font, fill=0)
    im.save(f'{OUT}/preview.png')
    print('saved preview.png')


if __name__ == '__main__':
    main()

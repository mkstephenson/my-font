import cv2
import json
import math
import os
import unicodedata
import numpy as np
from skimage.measure import find_contours
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.transformPen import TransformPen

UPM = 1000
CAP_TARGET = 700
ASC = int(1.20 * CAP_TARGET)
DESC = -int(0.32 * CAP_TARGET)
OUT = '/workspace/handfont/out2'
os.makedirs(OUT, exist_ok=True)

PAGES = ['HntqiEJO-sample.1.png', 'hnIJctn1-sample.2.png', 'eQCw8bjB-sample.3.png',
         'OLNL9whd-sample.4.png', 'Uky5UtpZ-sample.5.png']
SCAN_DIR = '/workspace/handfont/scan2'

PUNCT = list('.,:;!?"\'()-\u2026@&%*+=/#$|\\\u20ac\u00a3')
SECTIONS = [
    list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'),
    list('abcdefghijklmnopqrstuvwxyz'),
    list('0123456789'),
    PUNCT,
    list('\u00e4 \u00f6 \u00fc \u00df \u00c4 \u00d6 \u00dc \u201e \u201c \u201a \u2018'),
    list('\u00e0 \u00e2 \u00e7 \u00e9 \u00e8 \u00ea \u00eb \u00ee \u00ef \u00f4 \u00f9 \u00fb \u00fc \u0153 \u00e6 \u00c0 \u00c2 \u00c7 \u00c9 \u00c8 \u00ca \u00cb \u00ce \u00cf \u00d4 \u00d9 \u00db \u00dc \u0152 \u00c6 \u00ab \u00bb'),
    list('\u00e0 \u00e8 \u00e9 \u00ec \u00f2 \u00f9 \u00c0 \u00c8 \u00c9 \u00cc \u00d2 \u00d9'),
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


def simplify_closed(c, eps):
    c = chaikin(c, 2)
    d = np.linalg.norm(c - c[0], axis=1)
    i_far = int(np.argmax(d))
    a = rdp(c[:i_far + 1], eps)
    b = rdp(np.vstack([c[i_far:], c[:1]]), eps)
    return np.vstack([a[:-1], b[:-1]])


def cell_bounds(centers, pitch, j, W):
    ext = int(0.07 * pitch)
    if j == 0:
        l = max(0, int(centers[0] - pitch / 2) - ext)
    else:
        l = int((centers[j - 1] + centers[j]) / 2) - ext
    if j == len(centers) - 1:
        r = min(W, int(centers[j] + pitch / 2) + ext)
    else:
        r = int((centers[j] + centers[j + 1]) / 2) + ext
    return l, r


def clean_slice(ink):
    sl = ink.copy()
    h, w = sl.shape
    off = 0
    lmask = np.zeros_like(sl)
    hmask = np.zeros_like(sl)
    lines = cv2.HoughLinesP(sl, 1, np.pi / 360, threshold=40,
                            minLineLength=max(60, int(0.45 * min(h, w))), maxLineGap=25)
    if lines is not None:
        for L in lines.reshape(-1, 4):
            x1, y1, x2, y2 = [int(v) for v in L]
            ang = math.atan2(y2 - y1, x2 - x1)
            if abs(ang) < 0.2 or abs(abs(ang) - math.pi / 2) < 0.2:
                cv2.line(lmask, (x1, y1), (x2, y2), 255, 13)
                if abs(ang) < 0.2:
                    cv2.line(hmask, (x1, y1), (x2, y2), 255, 13)
    sl = cv2.bitwise_and(sl, cv2.bitwise_not(cv2.dilate(lmask | hmask, np.ones((9, 9), np.uint8))))
    hr = hmask.sum(axis=1) / 255.0
    erows = hr > 0.5 * w
    clusters = []
    s = None
    prev = None
    for i, v in enumerate(erows):
        if v and s is None:
            s = i
            prev = i
        elif v:
            prev = i
        elif s is not None:
            clusters.append((s, prev))
            s = None
    if s is not None:
        clusters.append((s, prev))
    if len(clusters) >= 2:
        y_lo, y_hi = clusters[0][1] + 4, clusters[-1][0] - 4
    elif len(clusters) == 1:
        c0, c1 = clusters[0]
        mid = (c0 + c1) / 2
        if mid > 0.7 * h:
            y_lo, y_hi = 0, c0 - 4
        elif mid < 0.3 * h:
            y_lo, y_hi = c1 + 4, h
        else:
            y_lo, y_hi = 0, h
    else:
        y_lo, y_hi = 0, h
    if y_hi - y_lo > 120:
        sl = sl[y_lo:y_hi]
        off = y_lo
    return sl, off


def trace_cell(gray, a, b, l, r, M=16, adaptive=False):
    sl = gray[a:b, l:r]
    ink = (sl < 150).astype(np.uint8) * 255
    if adaptive or ink.mean() > 0.18 * 255:
        ink = cv2.adaptiveThreshold(sl, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 151, 12)
    ink, off = clean_slice(ink)
    H0, W0 = ink.shape
    ys, xs = np.nonzero(ink)
    if len(xs) < 15:
        return None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    sub = ink[y0:y1, x0:x1]
    n, lab, stats, cent = cv2.connectedComponentsWithStats((sub > 0).astype(np.uint8), 8)
    if n <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    imax = int(np.argmax(areas)) + 1
    border = int(0.07 * (r - l)) + 4
    keep = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        sx0, sy0, sx1, sy1 = x0 + x, y0 + y, x0 + x + w, y0 + y + h
        if i == imax:
            keep.append(i)
            continue
        if sx0 <= border or sx1 >= W0 - border:
            continue
        if off == 0 and (sy0 <= 4 or sy1 >= H0 - 4):
            continue
        if area >= 0.03 * areas.max():
            keep.append(i)
    mask = np.isin(lab, keep).astype(np.uint8) * 255
    H, W = mask.shape
    canvas = np.zeros((H + 2 * M, W + 2 * M), np.uint8)
    canvas[M:M + H, M:M + W] = mask
    crop = cv2.GaussianBlur(canvas.astype(np.float32), (3, 3), 0)
    raw = [c for c in find_contours(crop, 127.5) if len(c) >= 4 and abs(signed_area(c)) >= 30]
    if not raw:
        return None
    outer_idx, hole_idx = [], []
    for i, c in enumerate(raw):
        contained = any(j != i and point_in_poly(c[0], raw[j]) for j in range(len(raw)))
        (hole_idx if contained else outer_idx).append(i)
    if not outer_idx:
        return None
    max_outer = max(abs(signed_area(raw[i])) for i in outer_idx)
    big_o = {i for i in outer_idx if abs(signed_area(raw[i])) >= 0.025 * max_outer}
    keep_idx = sorted(big_o | set(hole_idx))
    raws = [raw[i] for i in keep_idx]
    outer_idx = [keep_idx.index(i) for i in sorted(big_o)]
    hole_idx = [keep_idx.index(i) for i in hole_idx]
    max_area = max(abs(signed_area(c)) for c in raws)
    eps = max(1.2, 0.008 * math.sqrt(max_area))
    ox, oy = l + x0, a + off + y0
    result = []
    for i in outer_idx:
        c = simplify_closed(raws[i] - [M, M], eps)
        c[:, 1] += ox
        c[:, 0] += oy
        result.append(('outer', c))
    for i in hole_idx:
        c = simplify_closed(raws[i] - [M, M], eps)
        c[:, 1] += ox
        c[:, 0] += oy
        result.append(('hole', c))
    return result


def build_glyph(drawn):
    drawn = [(k, p.copy()) for k, p in drawn]
    for k, p in drawn:
        p[:, 1] = np.clip(p[:, 1], DESC, ASC)
    xs_all = [p[:, 0].max() for _, p in drawn] + [p[:, 0].min() for _, p in drawn]
    w = max(xs_all) - min(xs_all)
    adv = max(min(w + 0.45 * CAP_TARGET, 1.15 * CAP_TARGET), 0.42 * CAP_TARGET)
    outers = [(k, p) for k, p in drawn if k == 'outer']
    base = max(outers, key=lambda t: abs(signed_area(t[1])))[1]
    base_cx = (base[:, 0].min() + base[:, 0].max()) / 2
    shift = adv / 2 - base_cx
    for k, p in drawn:
        p[:, 0] += shift
        if k == 'outer' and signed_area(p) > 0:
            p[:] = p[::-1]
        if k == 'hole' and signed_area(p) < 0:
            p[:] = p[::-1]
    pen = TTGlyphPen(None)
    for k, p in drawn:
        n = len(p)
        mids = [(p[i] + p[(i + 1) % n]) / 2 for i in range(n)]
        pen.moveTo(tuple(mids[-1]))
        for i in range(n):
            pen.qCurveTo(tuple(p[i]), tuple(mids[i]))
        pen.closePath()
    return pen.glyph(), drawn, adv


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
        page_data.append({'gray': gray, 'dark': dark, 'centers': centers, 'pitch': pitch,
                          'glyph_bands': glyph_bands, 'text_bands': text_bands})
        print(f'{pf}: centers={centers} pitch={pitch:.0f} glyph_bands={len(glyph_bands)} text_bands={len(text_bands)}')

    glyph_cells = []
    band_idx = 0
    for pi, pd in enumerate(page_data):
        for (a, b) in pd['glyph_bands']:
            row = TEMPLATE_ROWS[band_idx]
            band_idx += 1
            for j, c in enumerate(row):
                if c == ' ':
                    continue
                l, r = cell_bounds(pd['centers'], pd['pitch'], j, pd['dark'].shape[1])
                g = {'char': c, 'page': pi, 'band': (a, b), 'col': j, 'row': band_idx - 1, 'l': l, 'r': r}
                glyph_cells.append(g)
    print('glyph bands consumed:', band_idx, '| glyph cells:', len(glyph_cells))
    json.dump(glyph_cells, open(f'{OUT}/glyph_cells.json', 'w'), indent=1)

    pre = []
    for g in glyph_cells:
        pd = page_data[g['page']]
        a, b = g['band']
        traced = trace_cell(pd['gray'], a, b, g['l'], g['r'])
        if traced is None:
            print('EMPTY', repr(g['char']), 'page', g['page'], 'band', g['row'])
            continue
        cb = max(cc[:, 0].max() for kind, cc in traced if kind == 'outer')
        ct = min(cc[:, 0].min() for kind, cc in traced if kind == 'outer')
        pre.append((g, traced, cb, ct))
    print('traced cells:', len(pre))

    letter_areas = [max(abs(signed_area(cc)) for k, cc in t if k == 'outer')
                    for g, t, cb, ct in pre if g['char'].isalnum()]
    cap_heights = [cb - ct for g, t, cb, ct in pre if g['char'] in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789']
    med_area = float(np.median(letter_areas)) if letter_areas else 1.0
    med_cap = float(np.median(cap_heights)) if cap_heights else 1.0
    pre2 = []
    for g, traced, cb, ct in pre:
        if g['char'].isalnum():
            mx = max(abs(signed_area(cc)) for k, cc in traced if k == 'outer')
            frag = mx < 0.3 * med_area
            if g['char'] in '0123456789YZ' and (cb - ct) < 0.6 * med_cap:
                frag = True
            if frag:
                print('FRAGMENT, will fall back:', repr(g['char']), 'area', round(mx), 'h', round(cb - ct), 'vs median', round(med_area), round(med_cap))
                continue
        pre2.append((g, traced, cb, ct))
    pre = pre2

    caps = [cb - ct for g, traced, cb, ct in pre if g['char'] in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ']
    cap_px = float(np.median(caps)) if caps else 500.0
    scale = CAP_TARGET / cap_px
    print(f'cap_px={cap_px:.1f} scale={scale:.4f}')

    rows2 = {}
    for g, traced, cb, ct in pre:
        rows2.setdefault((g['page'], g['row']), []).append((g, cb))
    baselines2 = {}
    desc_off = {}
    for rk, lst in rows2.items():
        nondesc = [cb for g, cb in lst if g['char'] not in 'gjpqy']
        base_cb = float(np.median(nondesc)) if nondesc else float(np.median([cb for _, cb in lst]))
        baselines2[rk] = base_cb
        d = [cb - base_cb for g, cb in lst if g['char'] in 'gjpqy']
        desc_off[rk] = float(np.median(d)) if d else 0.0

    glyphs = {}
    traced_font = {}
    advances_u = {}
    for g, traced, cb, ct in pre:
        rk = (g['page'], g['row'])
        base = baselines2[rk]
        c = g['char']
        if c.isalnum() and c not in 'gjpqy':
            snap = (cb - base) * scale
        elif c in 'gjpqy':
            snap = (cb - base - desc_off[rk]) * scale
        elif c in '\u201e\u201a':
            snap = (cb - base) * scale
        else:
            snap = 0.0
        drawn = []
        for kind, cc in traced:
            p = np.empty_like(cc)
            p[:, 0] = cc[:, 1] * scale
            p[:, 1] = (base - cc[:, 0]) * scale + snap
            drawn.append((kind, p))
        if not drawn:
            continue
        glyph, drawn, adv = build_glyph(drawn)
        glyphs[c] = glyph
        traced_font[c] = drawn
        advances_u[c] = adv
    print('traced glyphs:', len(glyphs))

    missing = [c for c in TEMPLATE_CHARS if c != ' ' and c not in glyphs]
    if missing:
        from fontTools.ttLib import TTFont
        old = TTFont('/workspace/handfont/VibeHandwriting.ttf')
        oldmap = old.getBestCmap()
        oldgs = old.getGlyphSet()
        for c in missing:
            if ord(c) in oldmap:
                name = oldmap[ord(c)]
                bp = BoundsPen(oldgs)
                oldgs[name].draw(bp)
                if bp.bounds is None:
                    print('MISSING empty v1:', repr(c))
                    continue
                x0, y0, x1, y1 = bp.bounds
                w = x1 - x0
                adv = max(min(w + 0.45 * CAP_TARGET, 1.15 * CAP_TARGET), 0.42 * CAP_TARGET)
                base_cx = (x0 + x1) / 2
                shift = adv / 2 - base_cx
                sy = 1.0
                if y1 > ASC:
                    sy = min(sy, ASC / y1)
                if y0 < DESC:
                    sy = min(sy, DESC / y0)
                pen = TTGlyphPen(None)
                tp = TransformPen(pen, (1, 0, 0, sy, shift, 0))
                oldgs[name].draw(tp)
                glyphs[c] = pen.glyph()
                advances_u[c] = adv
                print('fallback v1 for', repr(c))
            else:
                print('MISSING no source:', repr(c))

    xcells = [c for c in 'acemnorsuvwxz' if c in traced_font]
    xh_u = int(np.median([max(p[:, 1].max() for k, p in traced_font[c] if k == 'outer') for c in xcells])) if xcells else int(0.5 * CAP_TARGET)

    char_cell = {}
    for g, traced, cb, ct in pre:
        char_cell.setdefault(g['char'], g)
    accents_lib = {}
    for c, conts in traced_font.items():
        d = unicodedata.normalize('NFD', c)
        if len(d) >= 2:
            outers = [p for k, p in conts if k == 'outer']
            if not outers:
                continue
            mx = max(abs(signed_area(p)) for p in outers)
            acc = [p for p in outers if abs(signed_area(p)) < 0.3 * mx]
            if acc:
                accents_lib.setdefault(d[1], []).append(acc)
            g = char_cell.get(c)
            if g is not None and not acc:
                pd = page_data[g['page']]
                a2, b2 = g['band']
                traced_ad = trace_cell(pd['gray'], a2, b2, g['l'], g['r'], adaptive=True)
                if traced_ad is not None:
                    outers2 = [p for k, p in traced_ad if k == 'outer']
                    if outers2:
                        mx2 = max(abs(signed_area(p)) for p in outers2)
                        cand = [p for p in outers2 if abs(signed_area(p)) >= 0.15 * mx2]
                        if cand:
                            top = min(cand, key=lambda p: p[:, 0].min())
                            rk = (g['page'], g['row'])
                            base = baselines2[rk]
                            cb2 = max(p[:, 0].max() for k, p in traced_ad if k == 'outer')
                            if c.isalnum() and c not in 'gjpqy':
                                snap = (cb2 - base) * scale
                            elif c in 'gjpqy':
                                snap = (cb2 - base - desc_off[rk]) * scale
                            else:
                                snap = 0.0
                            q = np.empty_like(top)
                            q[:, 0] = top[:, 1] * scale
                            q[:, 1] = (base - top[:, 0]) * scale + snap
                            accents_lib.setdefault(d[1], []).append([q])
    print('accent library:', {repr(k): [len(g) for g in v] for k, v in accents_lib.items()})

    def add_accents(combined, base_cx, target_bottom, accent):
        group = max(accents_lib[accent], key=len)
        for p in group:
            p2 = p.copy()
            acx = (p[:, 0].min() + p[:, 0].max()) / 2
            p2[:, 0] += base_cx - acx
            p2[:, 1] += target_bottom - p[:, 1].min()
            combined.append(('outer', p2))
        if accent == '\u0308' and len(group) < 2:
            p = group[0]
            p2 = p.copy()
            acx = (p[:, 0].min() + p[:, 0].max()) / 2
            p2[:, 0] += base_cx - acx
            p2[:, 1] += target_bottom - p[:, 1].min()
            p2[:, 0] = 2 * base_cx - p2[:, 0]
            combined.append(('outer', p2))

    def compose_accented(c):
        d = unicodedata.normalize('NFD', c)
        if len(d) < 2 or d[0] not in traced_font or d[1] not in accents_lib:
            return False
        base_char, accent = d
        base_conts = traced_font[base_char]
        base_outers = [(k, p) for k, p in base_conts if k == 'outer']
        max_base = max(abs(signed_area(p)) for _, p in base_outers) if base_outers else 1
        body = [(k, p) for k, p in base_conts if k == 'hole' or abs(signed_area(p)) >= 0.3 * max_base]
        if not body:
            body = base_conts
        base_cx = np.mean([p[:, 0].min() + p[:, 0].max() for k, p in body]) / 2
        is_cap = base_char.isupper()
        target_bottom = (CAP_TARGET if is_cap else xh_u) + (60 if is_cap else 30)
        combined = list(body)
        add_accents(combined, base_cx, target_bottom, accent)
        glyph, drawn, adv = build_glyph(combined)
        glyphs[c] = glyph
        traced_font[c] = drawn
        advances_u[c] = adv
        print('recomposed', repr(c), 'from', repr(base_char), '+', repr(accent))
        return True

    for c in [c for c in traced_font if c != ' ']:
        d = unicodedata.normalize('NFD', c)
        if len(d) >= 2 and d[1] in accents_lib:
            conts = traced_font[c]
            outers = [p for k, p in conts if k == 'outer']
            if not outers:
                continue
            mx = max(abs(signed_area(p)) for p in outers)
            n_small = sum(1 for p in outers if abs(signed_area(p)) < 0.3 * mx)
            expected = 2 if d[1] == '\u0308' else 1
            expected = max(expected, max((len(gr) for gr in accents_lib[d[1]]), default=0))
            if n_small < expected:
                compose_accented(c)

    for c in [c for c in TEMPLATE_CHARS if c != ' ' and c not in glyphs]:
        decomp = unicodedata.normalize('NFD', c)
        combined = None
        if len(decomp) >= 2 and decomp[0] in traced_font and decomp[1] in accents_lib:
            base_char, accent = decomp
            base_conts = traced_font[base_char]
            base_outers = [(k, p) for k, p in base_conts if k == 'outer']
            max_base = max(abs(signed_area(p)) for _, p in base_outers) if base_outers else 1
            body = [(k, p) for k, p in base_conts if k == 'hole' or abs(signed_area(p)) >= 0.3 * max_base]
            if not body:
                body = base_conts
            base_cx = np.mean([p[:, 0].min() + p[:, 0].max() for k, p in body]) / 2
            is_cap = base_char.isupper()
            target_bottom = (CAP_TARGET if is_cap else xh_u) + (60 if is_cap else 30)
            combined = list(body)
            add_accents(combined, base_cx, target_bottom, accent)
            print('composed', repr(c), 'from', repr(base_char), '+', repr(accent))
        elif c in '\u201e\u201a' and ('\u201c' if c == '\u201e' else '\u2018') in traced_font:
            donor = '\u201c' if c == '\u201e' else '\u2018'
            combined = []
            for k, p in traced_font[donor]:
                p2 = p.copy()
                p2[:, 1] -= p[:, 1].max()
                combined.append((k, p2))
            print('composed', repr(c), 'from', repr(donor), 'shifted to baseline')
        if combined is None:
            print('STILL MISSING:', repr(c))
            continue
        glyph, drawn, adv = build_glyph(combined)
        glyphs[c] = glyph
        traced_font[c] = drawn
        advances_u[c] = adv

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
    print(f'space_px={space_px:.1f} -> {space_px * scale:.0f} units')

    metrics = {'.notdef': (500, 0), 'space': (int(round(space_px * scale)), 0)}
    for c in names:
        gname = f'g{ord(c):04X}'
        gg = fb.font['glyf'][gname]
        lsb = gg.xMin if gg.numberOfContours > 0 else 0
        metrics[gname] = (int(round(advances_u[c])), int(lsb))
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=ASC, descent=DESC)
    FONT_VERSION = '2.4'
    fb.setupNameTable({'familyName': 'Vibe Handwriting', 'styleName': 'Regular',
                       'uniqueFontIdentifier': f'Vibe Handwriting v{FONT_VERSION} {OUT}',
                       'fullName': f'Vibe Handwriting v{FONT_VERSION}',
                       'psName': f'VibeHandwriting-v{FONT_VERSION}'})
    fb.font['name'].setName(f'Version {FONT_VERSION}', 5, 3, 1, 0x409)
    fb.font['head'].fontRevision = float(FONT_VERSION)
    fb.setupOS2(sTypoAscender=ASC, sTypoDescender=DESC, sTypoLineGap=200, usWeightClass=400,
                usWidthClass=5, sxHeight=xh_u, sCapHeight=CAP_TARGET)
    fb.font['OS/2'].usWinAscent = ASC
    fb.font['OS/2'].usWinDescent = -DESC
    fb.setupPost()
    fb.setupMaxp()
    fb.save(f'{OUT}/VibeHandwriting.ttf')
    print('saved', f'{OUT}/VibeHandwriting.ttf', 'glyphs:', len(names))

    from fontTools.ttLib import TTFont
    f = TTFont(f'{OUT}/VibeHandwriting.ttf')
    gs = f.getGlyphSet(); cmap = f.getBestCmap()
    print('head yMax/yMin:', f['head'].yMax, f['head'].yMin, '| asc/desc:', f['hhea'].ascent, f['hhea'].descent)
    for ch in ['0', '1', '7', 'Y', 'Z', '\u00c4', '\u00d6', '\u00dc', '\u201e', '\u00ee', '\u00eb', '\u00a3', 'A', 'g']:
        if ord(ch) not in cmap:
            print(repr(ch), 'MISSING from cmap')
            continue
        name = cmap[ord(ch)]
        adv, _ = f['hmtx'][name]
        bp = BoundsPen(gs); gs[name].draw(bp)
        b = bp.bounds
        if b is None:
            print(repr(ch), 'EMPTY glyph')
            continue
        print(f'{ch!r}: adv={adv} bbox=({b[0]:.0f},{b[1]:.0f})-({b[2]:.0f},{b[3]:.0f}) centerx={(b[0]+b[2])/2:.0f} adv/2={adv/2:.0f}')

    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(f'{OUT}/VibeHandwriting.ttf', 72)
    im = Image.new('L', (2600, 1100), 255)
    d = ImageDraw.Draw(im)
    d.text((40, 40), 'The quick brown fox jumps over the lazy dog', font=font, fill=0)
    d.text((40, 170), 'Franz jagt im verwahrlosten Taxi quer durch Bayern. 0123456789', font=font, fill=0)
    d.text((40, 300), 'DE: \u00e4\u00f6\u00fc\u00df \u00c4\u00d6\u00dc \u201eQuotes\u201c \u201a\u2018   FR: \u00e0\u00e2\u00e7 \u00e9\u00e8\u00ea \u00eb \u00ee\u00ef \u00f4 \u00f9\u00fb \u00fc \u0153 \u00e6 \u00ab\u00bb', font=font, fill=0)
    d.text((40, 430), "Symbols: . , : ; ! ? \" ' ( ) - \u2026 @ & % * + = / # $ | \\ \u20ac \u00a3", font=font, fill=0)
    d.text((40, 560), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz', font=font, fill=0)
    d.text((40, 690), 'IT: \u00e0 \u00e8 \u00e9 \u00ec \u00f2 \u00f9 \u00c0 \u00c8 \u00c9 \u00cc \u00d2 \u00d9   YZ yz 0123456789', font=font, fill=0)
    im.save(f'{OUT}/preview.png')
    print('saved preview.png')


if __name__ == '__main__':
    main()

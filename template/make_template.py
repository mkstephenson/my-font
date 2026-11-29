import os
import matplotlib
from PIL import Image, ImageDraw, ImageFont

FDIR = os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf')
F_REG = os.path.join(FDIR, 'DejaVuSans.ttf')
F_BOLD = os.path.join(FDIR, 'DejaVuSans-Bold.ttf')

DPI = 300
PAGE_W, PAGE_H = 2480, 3508  # A4 portrait @300dpi
MARGIN = 130
COLS = 8
CELL_W = (PAGE_W - 2 * MARGIN) // COLS
CELL_H = 430
HEADER_H = 100
TITLE_H = 260
SENT_H = 300

GRAY = 165
BOX = 205
INK = 60

SECTIONS = [
    ('Uppercase letters', list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')),
    ('Lowercase letters', list('abcdefghijklmnopqrstuvwxyz')),
    ('Digits', list('0123456789')),
    ('Punctuation & symbols', list('.,:;!?"\'()-…@&%*+=/#$|\\€£')),
    ('German', list('ä ö ü ß Ä Ö Ü „ “ ‚ ‘')),
    ('French', list('à â ç é è ê ë î ï ô ù û ü œ æ À Â Ç É È Ê Ë Î Ï Ô Ù Û Ü Œ Æ « »')),
    ('Italian', list('à è é ì ò ù À È É Ì Ò Ù')),
]
SENTENCES = [
    'The quick brown fox jumps over the lazy dog',
    'Pack my box with five dozen liquor jugs',
    'Franz jagt im komplett verwahrlosten Taxi quer durch Bayern',
    'Zwölf Boxkämpfer jagen Viktor quer über den großen Sylter Deich',
    'Portez ce vieux whisky au juge blond qui fume',
    'Le cœur d’Élodie a mangé des huîtres chez Noël',
    'Il gatto nero attraversa la strada bagnata al mattino',
    'La mucca grassa pascola nel prato verde della fattoria',
]

f_reg = ImageFont.truetype(F_REG, 56)
f_bold = ImageFont.truetype(F_BOLD, 46)
f_title = ImageFont.truetype(F_BOLD, 72)
f_small = ImageFont.truetype(F_REG, 40)
f_sent = ImageFont.truetype(F_REG, 42)

pages = []
cur = None
d = None
y = 0


def new_page(first=False):
    global cur, d, y
    cur = Image.new('RGB', (PAGE_W, PAGE_H), 'white')
    d = ImageDraw.Draw(cur)
    y = MARGIN
    if first:
        d.text((MARGIN, y), 'Handwriting capture template', font=f_title, fill=INK)
        y += 110
        d.text((MARGIN, y), 'Write each letter in the box below the printed letter. Keep gaps between letters — do not let them touch.',
               font=f_small, fill=GRAY)
        y += 70
        d.line([(MARGIN, y), (PAGE_W - MARGIN, y)], fill=BOX, width=3)
        y += 40
    pages.append(cur)


def ensure(space):
    global y
    if y + space > PAGE_H - MARGIN:
        new_page()


new_page(first=True)

for title, chars in SECTIONS:
    ensure(HEADER_H + CELL_H)
    d.rectangle([MARGIN, y, PAGE_W - MARGIN, y + HEADER_H - 16], fill=(238, 238, 238))
    d.text((MARGIN + 10, y + 18), title, font=f_bold, fill=INK)
    y += HEADER_H
    for i, ch in enumerate(chars):
        if i % COLS == 0:
            ensure(CELL_H)
        cx = MARGIN + (i % COLS) * CELL_W
        d.text((cx + 14, y + 8), ch, font=f_reg, fill=GRAY)
        d.rectangle([cx + 8, y + 92, cx + CELL_W - 8, y + CELL_H - 12], outline=BOX, width=3)
        if (i + 1) % COLS == 0:
            y += CELL_H
    if len(chars) % COLS != 0:
        y += CELL_H

ensure(HEADER_H + SENT_H)
d.rectangle([MARGIN, y, PAGE_W - MARGIN, y + HEADER_H - 16], fill=(238, 238, 238))
d.text((MARGIN + 10, y + 18), 'Sentences — write at your normal pace, normal word gaps', font=f_bold, fill=INK)
y += HEADER_H
for s in SENTENCES:
    ensure(SENT_H)
    d.text((MARGIN + 6, y + 10), s, font=f_sent, fill=GRAY)
    d.rectangle([MARGIN, y + 74, PAGE_W - MARGIN, y + SENT_H - 14], outline=BOX, width=3)
    y += SENT_H

out = '/workspace/handfont/template'
os.makedirs(out, exist_ok=True)
for i, p in enumerate(pages):
    p.save(f'{out}/page-{i+1}.png')
pages[0].save(f'{out}/handwriting-grid.pdf', save_all=True, append_images=pages[1:], resolution=DPI)
print('pages:', len(pages))
print('files:', os.listdir(out))

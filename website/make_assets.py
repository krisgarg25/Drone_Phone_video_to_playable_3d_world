#!/usr/bin/env python3
"""Make the site's pictures once, locally, into website/static/ (needs Pillow).

    .venv\\Scripts\\python.exe website/make_assets.py

- icons: favicon.ico (16/32/48), PNG icons, a maskable icon; drawn from the same
  three-face cube as static/icon.svg.
- img/: every picture in content.IMAGES as <slug>-<w>.webp at two widths plus <slug>.jpg.
- cards/: a 1200x630 share card per page, from its title and a frame of the film.
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import content as C  # noqa: E402

STATIC = HERE / "static"
FONT = str(STATIC / "fonts" / "Geist-Variable.woff2")
MONO = str(STATIC / "fonts" / "GeistMono-Variable.woff2")
BG = (11, 12, 16)
INK = (240, 243, 248)
DIM = (184, 192, 204)
MUTED = (140, 148, 160)
LINE = (42, 47, 56)
AMBER = (255, 165, 38)
TOP, LEFT, RIGHT = (255, 165, 38), (238, 241, 246), (111, 120, 136)


def font(path, size, weight):
    f = ImageFont.truetype(path, size)
    try:
        f.set_variation_by_axes([weight])
    except Exception:  # FreeType without variation support: default instance
        pass
    return f


def cube(draw, ox, oy, s):
    """The 64-unit cube from icon.svg, scaled by s and offset."""
    def P(pts):
        return [(ox + x * s, oy + y * s) for x, y in pts]
    draw.polygon(P([(32, 12), (50, 22.5), (32, 33), (14, 22.5)]), fill=TOP)
    draw.polygon(P([(14, 22.5), (32, 33), (32, 53.5), (14, 43)]), fill=LEFT)
    draw.polygon(P([(50, 22.5), (32, 33), (32, 53.5), (50, 43)]), fill=RIGHT)


def icon(size, maskable=False):
    big = 1024
    im = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    if maskable:
        d.rectangle([0, 0, big, big], fill=BG)
        s = big / 64 * 0.72
        off = (big - 64 * s) / 2
        cube(d, off, off + 1.0 * s, s)
    else:
        d.rounded_rectangle([0, 0, big - 1, big - 1], radius=big * 14 / 64, fill=BG)
        cube(d, 0, 0, big / 64)
    return im.resize((size, size), Image.LANCZOS)


def make_icons():
    icon(48).save(STATIC / "favicon.ico", sizes=[(16, 16), (32, 32), (48, 48)])
    for n in (32, 180, 192, 512):
        icon(n).save(STATIC / f"icon-{n}.png", optimize=True)
    icon(512, maskable=True).save(STATIC / "icon-maskable-512.png", optimize=True)


def make_images():
    out = STATIC / "img"
    out.mkdir(exist_ok=True)
    for key, (rel, slug, w, h) in C.IMAGES.items():
        im = Image.open(ROOT / rel).convert("RGB")
        assert im.size == (w, h), f"{rel} is {im.size}, content.py says {(w, h)}"
        big, bh = C.dims(key)
        base = im.resize((big, bh), Image.LANCZOS) if big != w else im
        base.save(out / f"{slug}.jpg", quality=84, optimize=True, progressive=True)
        for x in C.widths(key):
            v = base if x == big else base.resize((x, round(bh * x / big)), Image.LANCZOS)
            v.save(out / f"{slug}-{x}.webp", quality=80, method=6)


def wrap(draw, text, f, width):
    words, lines, cur = text.split(" "), [], ""
    for wd in words:
        t = (cur + " " + wd).strip()
        if draw.textlength(t, font=f) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = wd
    lines.append(cur)
    return lines


def card(p):
    W, H, SPLIT = 1200, 630, 590
    im = Image.new("RGB", (W, H), BG)
    pic = Image.open(ROOT / C.IMAGES[p["card_img"]][0]).convert("RGB")
    pw, ph = W - SPLIT, H
    r = max(pw / pic.width, ph / pic.height)
    pic = pic.resize((round(pic.width * r), round(pic.height * r)), Image.LANCZOS)
    left = (pic.width - pw) // 2
    top = (pic.height - ph) // 2
    im.paste(pic.crop((left, top, left + pw, top + ph)), (SPLIT, 0))
    d = ImageDraw.Draw(im)
    d.line([(SPLIT, 0), (SPLIT, H)], fill=LINE, width=2)
    cube(d, 56, 50, 44 / 64)
    d.text((110, 62), C.SITE_NAME, font=font(FONT, 28, 650), fill=INK)
    size = 56
    while True:
        f = font(FONT, size, 760)
        lines = wrap(d, p["card_title"], f, SPLIT - 120)
        if len(lines) <= 4 or size <= 38:
            break
        size -= 4
    y = 158
    for ln in lines:
        d.text((60, y), ln, font=f, fill=INK)
        y += round(size * 1.14)
    sub = font(MONO, 22, 500)
    sub_lines = wrap(d, p["card_sub"], sub, SPLIT - 120)
    y = max(y + 22, 470 - 30 * (len(sub_lines) - 1))
    for ln in sub_lines:
        d.text((60, y), ln, font=sub, fill=AMBER)
        y += 30
    d.text((60, 560), "videoto3d.krisgarg.in", font=font(MONO, 20, 450), fill=MUTED)
    return im


def make_cards():
    out = STATIC / "cards"
    out.mkdir(exist_ok=True)
    pages = C.pages()
    for p in pages:
        card(p).save(out / f"{p['card']}.jpg", quality=86, optimize=True, progressive=True)
    return len(pages)


if __name__ == "__main__":
    make_icons()
    make_images()
    n = make_cards()
    print(f"icons, {len(C.IMAGES)} pictures and {n} share cards written to {STATIC}")

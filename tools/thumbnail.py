"""YouTube thumbnails (1280x720) from the AI-generated scene images."""
import os, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter, ImageChops
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONT = os.path.join(ROOT, "assets", "NotoSansArabic-Bold.ttf")
W, H = 1280, 720
GOLD_TOP, GOLD_BOT = (255, 246, 176), (255, 158, 20)
_f = {}
def F(s):
    if s not in _f: _f[s] = ImageFont.truetype(FONT, int(s))
    return _f[s]
def img(name):
    return Image.open(os.path.join(ROOT, "images", name)).convert("RGB")
def cover(im):
    s = max(W / im.width, H / im.height)
    im = im.resize((int(im.width * s) + 1, int(im.height * s) + 1), Image.LANCZOS)
    x, y = (im.width - W) // 2, (im.height - H) // 2
    return im.crop((x, y, x + W, y + H)).filter(ImageFilter.UnsharpMask(2, 90, 2))
def punch(im, c=1.3, s=1.35, b=0.97):
    im = ImageEnhance.Contrast(im).enhance(c)
    im = ImageEnhance.Color(im).enhance(s)
    return ImageEnhance.Brightness(im).enhance(b)
def glow(color, cx, cy, r, k=1.0):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
    a = np.clip(1 - d, 0, 1) ** 2 * k
    arr = (np.array(color, np.float32)[None, None, :] * a[..., None]).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr)
def screen(base, layer):
    return ImageChops.screen(base, layer)
def darken(base, alpha_arr):
    a = np.asarray(base).astype(np.float32) * (1 - alpha_arr[..., None])
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))
def vignette(base, k=0.55):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    return darken(base, np.clip((r - 0.5) / 0.9, 0, 1) ** 1.5 * k)
def fit(text, maxw, size):
    d = ImageDraw.Draw(Image.new("L", (10, 10)))
    while d.textlength(text, font=F(size), direction="rtl", language="ar") > maxw and size > 20:
        size -= 4
    return size
def draw_text(base, text, size, xy, anchor, fill, stroke=8, gold=False, dirn='rtl'):
    sh = Image.new("RGBA", base.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).text((xy[0] + 6, xy[1] + 9), text, font=F(size), fill=(0, 0, 0, 230), anchor=anchor,
                            direction=dirn, language="ar", stroke_width=stroke, stroke_fill=(0, 0, 0, 230))
    base.alpha_composite(sh.filter(ImageFilter.GaussianBlur(6)))
    st = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(st)
    d.text(xy, text, font=F(size), fill=(0, 0, 0, 255), anchor=anchor, direction=dirn, language="ar",
           stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
    base.alpha_composite(st)
    mask = Image.new("L", base.size, 0)
    ImageDraw.Draw(mask).text(xy, text, font=F(size), fill=255, anchor=anchor, direction=dirn, language="ar")
    if gold:
        bb = mask.getbbox()
        y0, y1 = bb[1], bb[3]
        t = np.clip((np.arange(H) - y0) / max(1, y1 - y0), 0, 1)[:, None, None]
        g = (np.array(GOLD_TOP) * (1 - t) + np.array(GOLD_BOT) * t) * np.ones((H, W, 3))
        layer = Image.fromarray(g.astype(np.uint8)).convert("RGBA")
    else:
        layer = Image.new("RGBA", base.size, fill + (255,))
    layer.putalpha(mask)
    base.alpha_composite(layer)
    return mask.getbbox()
def chip(base, text, size, right, top, bg, fg, pad=(26, 10), outline=None):
    d = ImageDraw.Draw(base)
    w = d.textlength(text, font=F(size), direction="rtl", language="ar")
    box = [right - w - pad[0] * 2, top, right, top + size * 1.45 + pad[1]]
    d.rounded_rectangle(box, radius=14, fill=bg, outline=outline, width=4 if outline else 0)
    d.text(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), text, font=F(size), fill=fg, anchor="mm",
           direction="rtl", language="ar")
    return box

def variant_a():
    bg = punch(cover(img("08_0.jpg")))
    bg = screen(bg, glow((255, 110, 20), 330, 330, 520, 0.9))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    bg = darken(bg, np.clip((xx / W - 0.36) / 0.5, 0, 1) ** 1.1 * 0.9)
    bg = vignette(bg)
    base = bg.convert("RGBA")
    R = 1235
    chip(base, "ملحمة تاريخية", 46, R, 34, (205, 22, 22), (255, 255, 255))
    s1 = fit("الحرب العالمية", 640, 150)
    draw_text(base, "الحرب العالمية", s1, (R, 150), "ra", (255, 255, 255), stroke=9)
    draw_text(base, "الثانية", 205, (R, 292), "ra", None, stroke=12, gold=True)
    chip(base, "7 دقائق", 50, R, 598, (15, 15, 15), (255, 255, 255), outline=(255, 190, 40))
    draw_text(base, "1939 - 1945", 56, (R - 262, 612), "ra", (255, 200, 70), stroke=6, dirn="ltr")
    return base.convert("RGB")

def variant_b():
    a = punch(cover(img("09_0.jpg")), 1.3, 1.25, 0.9)
    b = punch(cover(img("10_1.jpg")), 1.35, 1.2, 0.95)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    m = np.clip(1 - np.sqrt(((xx - 340) / 520) ** 2 + ((yy - 260) / 330) ** 2), 0, 1) ** 0.8
    mask = Image.fromarray((m * 255).astype(np.uint8))
    comp = Image.composite(b, a, mask)
    comp = screen(comp, glow((255, 80, 10), 340, 300, 420, 0.8))
    comp = darken(comp, np.clip((yy / H - 0.42) / 0.5, 0, 1) ** 1.1 * 0.92)
    comp = vignette(comp, 0.6)
    base = comp.convert("RGBA")
    CX = W // 2
    chip(base, "ملحمة تاريخية", 44, 330, 34, (205, 22, 22), (255, 255, 255))
    s = fit("الحرب العالمية الثانية", 1180, 200)
    draw_text(base, "الحرب العالمية الثانية", s, (CX, 385), "ma", (255, 255, 255), stroke=10)
    s2 = fit("من الشرارة إلى القنبلة في 7 دقائق", 1050, 66)
    draw_text(base, "من الشرارة إلى القنبلة في 7 دقائق", s2, (CX, 575), "ma", None, stroke=7, gold=True)
    draw_text(base, "1939 - 1945", 54, (W - 40, 40), "ra", (255, 200, 70), stroke=6, dirn="ltr")
    return base.convert("RGB")

if __name__ == "__main__":
    out = os.path.join(ROOT, "thumbnails"); os.makedirs(out, exist_ok=True)
    for n, fn in (("thumb_a.jpg", variant_a), ("thumb_b.jpg", variant_b)):
        im = fn(); im.save(os.path.join(out, n), quality=93, optimize=True)
        print(n, im.size, os.path.getsize(os.path.join(out, n)) // 1024, "KB")

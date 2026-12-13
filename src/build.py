"""Build the WWII epic video.
   python src/build.py --out out/ww2_epic.mp4
   debug: --fake (silent voice) --placeholder (gradient images) --max-scenes N --stills DIR
"""
import os, sys, json, math, argparse, asyncio, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageChops, ImageFilter
from scipy.io import wavfile
from scipy import signal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(ROOT, "build_tmp")
W, H, FPS = 1280, 720, 24
BAR = 60
AH = H - 2 * BAR            # active picture height (2.13:1)
SR = 44100
LEAD, GAP, TAIL = 2.4, 0.45, 1.4
VOICE = os.environ.get("TTS_VOICE", "ar-SA-HamedNeural")
RATE = os.environ.get("TTS_RATE", "-8%")
PITCH = os.environ.get("TTS_PITCH", "-8Hz")
FONT = os.path.join(ROOT, "assets", "NotoSansArabic-Bold.ttf")
GOLD = (222, 184, 108)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(r.stderr[-2500:]); raise SystemExit("command failed: " + " ".join(cmd[:4]))
    return r.stdout


def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def smooth(p):
    p = clamp(p)
    return p * p * (3 - 2 * p)


# ----------------------------------------------------------------- text
_fc = {}


def F(sz):
    if sz not in _fc:
        _fc[sz] = ImageFont.truetype(FONT, sz)
    return _fc[sz]


def tw(d, t, f):
    return d.textlength(t, font=f, direction="rtl", language="ar")


def wrap(d, text, f, maxw):
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if tw(d, t, f) <= maxw:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def text_layer(text, size, fill, stroke=3, maxw=1100, gap=1.3):
    """RGBA layer W wide, text centered, supersampled x2."""
    probe = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    lines = wrap(probe, text, F(size * 2), maxw * 2)
    h = int(len(lines) * size * gap * 2 + size * 2.6)
    big = Image.new("RGBA", (W * 2, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    y = size * 0.5
    for ln in lines:
        d.text((W, y), ln, font=F(size * 2), fill=fill + (255,), stroke_width=stroke * 2,
               stroke_fill=(0, 0, 0, 255), anchor="ma", direction="rtl", language="ar")
        y += size * gap * 2
    return big.resize((W, h // 2), Image.LANCZOS)


def shadow(layer, blur=7, strength=0.85):
    a = layer.split()[3].filter(ImageFilter.GaussianBlur(blur)).point(lambda v: int(v * strength))
    sh = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    sh.putalpha(a)
    return Image.alpha_composite(sh, layer)


def paste_layer(canvas, layer, y, f):
    if f <= 0.003:
        return
    r, g, b, a = layer.split()
    if f < 0.997:
        a = a.point(lambda v: int(v * f))
    canvas.paste(Image.merge("RGB", (r, g, b)), (0, int(y)), a)


def title_layer(date, title):
    d = text_layer(date, 42, GOLD, stroke=2)
    t = text_layer(title, 88, (255, 255, 255), stroke=4)
    gap = 22
    total = d.height + gap * 2 + 4 + t.height
    lay = Image.new("RGBA", (W, total), (0, 0, 0, 0))
    lay.alpha_composite(d, (0, 0))
    ImageDraw.Draw(lay).rectangle([W // 2 - 110, d.height + gap, W // 2 + 110, d.height + gap + 3], fill=GOLD + (255,))
    lay.alpha_composite(t, (0, d.height + gap * 2 + 4))
    return shadow(lay)


# ----------------------------------------------------------------- voice
async def _tts(text, out):
    import edge_tts
    last = None
    for a in range(5):
        try:
            await edge_tts.Communicate(text, VOICE, rate=RATE, pitch=PITCH).save(out)
            return
        except Exception as e:
            last = e
            await asyncio.sleep(2 + a * 2)
    raise last


def make_voice(scenes, fake):
    os.makedirs(TMP, exist_ok=True)
    for si, sc in enumerate(scenes):
        sc["wavs"] = []
        for j, s in enumerate(sc["sentences"]):
            if fake:
                dur = max(1.5, len(s.split()) * 0.40)
                sc["wavs"].append(np.zeros(int(dur * SR), dtype=np.float32))
                continue
            mp3 = os.path.join(TMP, f"s{si:02d}_{j}.mp3")
            wav = os.path.join(TMP, f"s{si:02d}_{j}.wav")
            if not os.path.exists(mp3):
                asyncio.run(_tts(s, mp3))
            run(["ffmpeg", "-y", "-i", mp3, "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", wav])
            sr, x = wavfile.read(wav)
            sc["wavs"].append(x.astype(np.float32) / 32768.0)
        t = LEAD
        sc["sent_t"] = []
        for w in sc["wavs"]:
            d = len(w) / SR
            sc["sent_t"].append((t, t + d))
            t += d + GAP
        sc["D"] = t - GAP + TAIL
        print(f"scene {si:02d} {sc['id']:<14} {sc['D']:6.1f}s", flush=True)
    cum = 0.0
    for sc in scenes:
        sc["t0"] = cum
        cum += sc["D"]
    total = cum
    raw = np.zeros(int(total * SR) + SR, dtype=np.float32)
    for sc in scenes:
        for w, (a, b) in zip(sc["wavs"], sc["sent_t"]):
            i = int((sc["t0"] + a) * SR)
            raw[i:i + len(w)] += w
    p = os.path.join(TMP, "voice_raw.wav")
    wavfile.write(p, SR, (np.clip(raw, -1, 1) * 32767).astype(np.int16))
    fx = os.path.join(TMP, "voice_fx.wav")
    run(["ffmpeg", "-y", "-i", p, "-af",
         "highpass=f=70,equalizer=f=120:t=h:w=100:g=4,equalizer=f=2800:t=q:w=1.2:g=2.5,"
         "acompressor=threshold=0.12:ratio=3:attack=5:release=80:makeup=2,"
         "aecho=0.8:0.6:70|150:0.22|0.12", "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", fx])
    _, v = wavfile.read(fx)
    v = v.astype(np.float32) / 32768.0
    pk = np.abs(v).max()
    if pk > 0:
        v *= 0.85 / pk
    return total, v


# ----------------------------------------------------------------- music
def bandpass(x, lo, hi):
    sos = signal.butter(2, [lo, hi], "band", fs=SR, output="sos")
    return signal.sosfilt(sos, x).astype(np.float32)


def lowpass(x, fc, order=2):
    sos = signal.butter(order, fc, "low", fs=SR, output="sos")
    return signal.sosfilt(sos, x).astype(np.float32)


def place(buf, snd, start_s, gain=1.0):
    i = int(start_s * SR)
    if i >= len(buf) or i + len(snd) <= 0:
        return
    a = max(0, -i)
    j = min(len(buf), i + len(snd))
    buf[i + a:j] += snd[a:j - i] * gain


def make_music(scenes, total):
    rng = np.random.default_rng(7)
    n = int(total * SR) + SR
    t = np.arange(n) / SR
    xs, ys = [], []
    for sc in scenes:
        xs += [sc["t0"] + 1.0, sc["t0"] + sc["D"] - 1.0]
        ys += [sc["intensity"]] * 2
    I = np.interp(t, xs, ys).astype(np.float32)

    bpm = 76.0
    beat = 60.0 / bpm
    clen = beat * 8                      # one chord = 2 bars
    chords = [  # Dm, Bb, F, C
        ([146.83, 174.61, 220.00], 73.42),
        ([116.54, 146.83, 174.61], 58.27),
        ([174.61, 220.00, 261.63], 87.31),
        ([130.81, 164.81, 196.00], 65.41)]
    nch = int(total / clen) + 2
    pad = np.zeros(n, np.float32)
    bass = np.zeros(n, np.float32)
    ost = np.zeros(n, np.float32)
    for c in range(nch):
        notes, root = chords[c % 4]
        s0 = c * clen
        seg = clen + 1.6
        ns = int(seg * SR)
        tt = np.arange(ns) / SR
        env = np.minimum(1.0, tt / 1.2) * np.clip((seg - tt) / 1.6, 0, 1)
        acc = np.zeros(ns)
        for f in notes:
            for dtn in (-0.004, 0.0, 0.004):
                acc += signal.sawtooth(2 * np.pi * f * (1 + dtn) * tt)
        place(pad, (acc * env / 9.0).astype(np.float32), s0)
        place(bass, (np.sin(2 * np.pi * root * tt) * env).astype(np.float32), s0)
        place(ost, (signal.sawtooth(2 * np.pi * root * 2 * tt) * env).astype(np.float32), s0)
    pad = lowpass(pad, 1800)
    ost = lowpass(ost, 1300)
    eighth = beat / 2
    ph = (t % eighth) / eighth
    ost *= np.exp(-ph * 4.5).astype(np.float32)
    w_ost = np.clip((I - 0.35) / 0.4, 0, 1)
    music = pad * (0.10 + 0.14 * I) + bass * (0.20 + 0.22 * I) + ost * (0.16 * w_ost)

    # taiko drums
    td = np.arange(int(0.9 * SR)) / SR
    fr = 48 + 72 * np.exp(-td * 9)
    hit = np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-td * 4.5)
    hit += rng.standard_normal(len(td)) * np.exp(-td * 30) * 0.25
    hit = hit.astype(np.float32)
    nb = int(total / beat) + 1
    for b in range(nb):
        tb = b * beat
        ib = I[min(int(tb * SR), n - 1)]
        if ib < 0.45:
            continue
        if b % 4 == 0:
            g = 0.9
        elif b % 4 == 2:
            g = 0.6
        elif ib > 0.75:
            g = 0.35
        else:
            continue
        place(music, hit, tb, g * 0.55 * ib)

    # impacts, risers, rolls, whooshes
    bt = np.arange(int(2.6 * SR)) / SR
    boom = (np.sin(2 * np.pi * np.cumsum(30 + 60 * np.exp(-bt * 5)) / SR) * np.exp(-bt * 1.5)).astype(np.float32)
    boom += lowpass(rng.standard_normal(len(bt)).astype(np.float32), 900) * np.exp(-bt * 3.0) * 0.5
    rt = int(2.4 * SR)
    riser_noise = bandpass(rng.standard_normal(rt).astype(np.float32), 500, 6000)
    ramp = (np.arange(rt) / rt) ** 2
    wl = int(0.9 * SR)
    whoosh_noise = bandpass(rng.standard_normal(wl).astype(np.float32), 400, 3500)
    whoosh = whoosh_noise * (np.sin(np.pi * np.arange(wl) / wl) ** 2)
    sn = int(0.12 * SR)
    snare = bandpass(rng.standard_normal(sn).astype(np.float32), 900, 6000) * np.exp(-np.arange(sn) / SR * 40)
    for si, sc in enumerate(scenes):
        t0 = sc["t0"]
        g = 0.5 + 0.5 * sc["intensity"]
        place(music, boom, t0, 0.9 * g)
        if sc["intensity"] > 0.3 and si > 0:
            place(music, riser_noise * ramp, t0 - 2.4, 0.22 * sc["intensity"])
        if si > 0 and sc["intensity"] >= 0.6:
            k = 0
            while True:
                tr = t0 - 3.0 + k * (beat / 4)
                if tr >= t0 - 0.05:
                    break
                place(music, snare, tr, 0.05 + 0.40 * (k / 30.0))
                k += 1
        L = sc["D"] / 3
        for b in (1, 2):
            place(music, whoosh, t0 + b * L - 0.45, 0.14)

    music = music[:n]
    st = np.stack([music, np.roll(music, int(0.013 * SR)) * 0.97], 1)
    pk = np.abs(st).max()
    st *= 0.9 / (pk + 1e-9)
    raw = os.path.join(TMP, "music_raw.wav")
    wavfile.write(raw, SR, (st * 32767).astype(np.int16))
    fxp = os.path.join(TMP, "music_fx.wav")
    run(["ffmpeg", "-y", "-i", raw, "-af", "aecho=0.8:0.88:45|110|210|380:0.32|0.28|0.22|0.16",
         "-ar", str(SR), "-ac", "2", "-c:a", "pcm_s16le", fxp])
    _, m = wavfile.read(fxp)
    m = m.astype(np.float32) / 32768.0
    return m


def mix_audio(total, voice, music):
    n = int(total * SR) + SR
    v = np.zeros(n, np.float32)
    v[:min(n, len(voice))] = voice[:n]
    m = np.zeros((n, 2), np.float32)
    m[:min(n, len(music))] = music[:n]
    env = np.abs(v)
    env = signal.sosfilt(signal.butter(2, 6, "low", fs=SR, output="sos"), env)
    env = np.clip(env / (np.percentile(env, 98) + 1e-9), 0, 1)
    duck = (1.0 - 0.62 * env).astype(np.float32)
    out = m * duck[:, None] * 0.62 + np.stack([v, v], 1)
    out = np.clip(out, -1, 1)
    p = os.path.join(TMP, "mix.wav")
    wavfile.write(p, SR, (out * 32767).astype(np.int16))
    return p


# ----------------------------------------------------------------- images / frames
def grade(im, sat):
    a = np.asarray(im.convert("RGB")).astype(np.float32) / 255.0
    g = (a * np.array([0.299, 0.587, 0.114], np.float32)).sum(2, keepdims=True)
    a = g + (a - g) * sat
    a = np.clip((a - 0.5) * 1.12 + 0.5, 0, 1) ** 1.08
    lum = g[..., 0] - 0.4
    a[..., 0] += lum * 0.06
    a[..., 2] -= lum * 0.06
    im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    return im.resize((2048, 1152), Image.LANCZOS)


def placeholder(si, k):
    rng = np.random.default_rng(si * 10 + k)
    base = rng.integers(40, 200, 3)
    y = np.linspace(0, 1, 576)[:, None, None]
    x = np.linspace(0, 1, 1024)[None, :, None]
    a = (base[None, None, :] * (0.4 + 0.6 * y) * (0.7 + 0.3 * x)).astype(np.uint8)
    im = Image.fromarray(np.broadcast_to(a, (576, 1024, 3)).copy())
    d = ImageDraw.Draw(im)
    for _ in range(14):
        cx, cy, r = rng.integers(0, 1024), rng.integers(0, 576), rng.integers(20, 120)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 255, 255), width=3)
    return im


def load_images(scenes, use_placeholder):
    for si, sc in enumerate(scenes):
        sc["imgs"] = []
        for k in range(len(sc["prompts"])):
            p = os.path.join(ROOT, "images", f"{si:02d}_{k}.jpg")
            if os.path.exists(p):
                im = Image.open(p)
            elif use_placeholder:
                im = placeholder(si, k)
            else:
                raise SystemExit(f"missing image {p}")
            sc["imgs"].append(grade(im, sc["sat"]))


def make_overlays(scenes):
    yy, xx = np.mgrid[0:AH, 0:W].astype(np.float32)
    r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - AH / 2) / (AH / 2)) ** 2)
    v = 1.0 - 0.55 * np.clip((r - 0.55) / 0.85, 0, 1) ** 1.6
    bot = np.clip((yy / AH - 0.62) / 0.38, 0, 1)
    v *= 1.0 - 0.38 * bot ** 1.3
    vig = Image.fromarray((np.clip(v, 0, 1)[..., None].repeat(3, 2) * 255).astype(np.uint8))
    rng = np.random.default_rng(3)
    noise = [(rng.standard_normal((AH, W, 1)) * 3.5).astype(np.int16) for _ in range(8)]
    for sc in scenes:
        sc["title"] = title_layer(sc["date"], sc["title"])
        sc["subs"] = [text_layer(s, 36, (255, 255, 255), stroke=3, maxw=1120, gap=1.28) for s in sc["sentences"]]
    return vig, noise


def crop(img, k, p, dx, dy):
    z0, z1 = [(1.0, 1.18), (1.22, 1.02), (1.05, 1.22)][k % 3]
    cx0, cx1 = [(0.5, 0.44), (0.56, 0.5), (0.42, 0.58)][k % 3]
    cy0, cy1 = [(0.5, 0.46), (0.5, 0.5), (0.53, 0.48)][k % 3]
    e = smooth(p)
    z = z0 + (z1 - z0) * e
    cx = cx0 + (cx1 - cx0) * e
    cy = cy0 + (cy1 - cy0) * e
    w = 2048 / z
    h = w * AH / W
    x0 = clamp(cx * 2048 - w / 2 + dx, 0, 2048 - w)
    y0 = clamp(cy * 1152 - h / 2 + dy, 0, 1152 - h)
    return img.resize((W, AH), Image.BICUBIC, box=(x0, y0, x0 + w, y0 + h))


def scene_frame(sc, lt, fidx, vig, noise, is_last):
    D = sc["D"]
    L = D / 3
    xf = 0.9
    n = len(sc["imgs"])
    L = D / n
    amp = sc["shake"] * math.exp(-lt * 2.6) if lt < 3 else 0.0
    dx = amp * (math.sin(lt * 47.1) + 0.6 * math.sin(lt * 91.7 + 1.3))
    dy = amp * (math.sin(lt * 53.3 + 0.7) + 0.6 * math.sin(lt * 83.1))

    def view(i):
        p = clamp((lt - (i * L - xf / 2)) / (L + xf))
        return crop(sc["imgs"][i], i, p, dx, dy)

    prim = min(int(lt / L), n - 1)
    act = None
    for b in range(1, n):
        c = b * L
        if abs(lt - c) < xf / 2:
            a = smooth((lt - (c - xf / 2)) / xf)
            act = Image.blend(view(b - 1), view(b), a)
            break
    if act is None:
        act = view(prim)
    act = ImageChops.multiply(act, vig)
    arr = np.asarray(act).astype(np.int16) + noise[fidx % len(noise)]
    act = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    canvas = Image.new("RGB", (W, H), (0, 0, 0))
    canvas.paste(act, (0, BAR))

    # title card
    tl = sc["title"]
    ty = (H - tl.height) / 2 - 24
    f = smooth((lt - 0.5) / 0.7) * (1 - smooth((lt - 3.9) / 0.7))
    paste_layer(canvas, tl, ty, f)
    # subtitles
    for lay, (a, b) in zip(sc["subs"], sc["sent_t"]):
        if a - 0.05 <= lt <= b + 0.35:
            fa = smooth((lt - (a - 0.05)) / 0.2) * (1 - smooth((lt - (b + 0.1)) / 0.25))
            paste_layer(canvas, lay, H - BAR - lay.height + 26, fa)
    # flash / fades
    if sc["flash"] and lt < 0.9:
        wv = 0.85 * math.exp(-lt * 5.5)
        canvas = Image.blend(canvas, Image.new("RGB", (W, H), (255, 245, 225)), wv)
    elif not sc["flash"] and lt < 0.8:
        canvas = Image.blend(Image.new("RGB", (W, H), (0, 0, 0)), canvas, smooth(lt / 0.8))
    tail = 1.2 if is_last else 0.5
    if lt > D - tail:
        canvas = Image.blend(canvas, Image.new("RGB", (W, H), (0, 0, 0)), smooth((lt - (D - tail)) / tail))
    return canvas


def render(scenes, audio, total, out):
    vig, noise = make_overlays(scenes)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", audio, "-c:v", "libx264", "-preset", "medium", "-crf", "22", "-maxrate", "9M", "-bufsize", "18M", "-pix_fmt", "yuv420p",
           "-af", f"afade=t=out:st={total - 2.5:.2f}:d=2.5,loudnorm=I=-14:TP=-1.5:LRA=11",
           "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    fidx = 0
    for si, sc in enumerate(scenes):
        nfr = int(round(sc["D"] * FPS))
        for f in range(nfr):
            fr = scene_frame(sc, f / FPS, fidx, vig, noise, si == len(scenes) - 1)
            pr.stdin.write(fr.tobytes())
            fidx += 1
        print(f"rendered scene {si:02d} ({nfr} frames)", flush=True)
    pr.stdin.close()
    if pr.wait():
        raise SystemExit("ffmpeg encode failed")


def stills(scenes, d):
    os.makedirs(d, exist_ok=True)
    vig, noise = make_overlays(scenes)
    for si, sc in enumerate(scenes):
        for tag, lt in (("title", 1.6), ("sub", min(sc["D"] - 3, sc["sent_t"][1][0] + 1.5))):
            scene_frame(sc, lt, si, vig, noise, False).save(os.path.join(d, f"{si:02d}_{tag}.jpg"), quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/ww2_epic.mp4")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--placeholder", action="store_true")
    ap.add_argument("--max-scenes", type=int, default=0)
    ap.add_argument("--stills", default="")
    a = ap.parse_args()
    scenes = json.load(open(os.path.join(ROOT, "data", "scenes.json"), encoding="utf-8"))
    if a.max_scenes:
        scenes = scenes[:a.max_scenes]
    total, voice = make_voice(scenes, a.fake)
    print(f"total {total:.1f}s ({total / 60:.1f} min)", flush=True)
    load_images(scenes, a.placeholder)
    if a.stills:
        stills(scenes, a.stills)
        return
    music = make_music(scenes, total)
    audio = mix_audio(total, voice, music)
    render(scenes, audio, total, a.out)
    print("done", a.out)


if __name__ == "__main__":
    main()

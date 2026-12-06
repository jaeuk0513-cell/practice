"""주짓수 그라운드 — procedural promo video (stylized grapplers + kinetic type)."""
import math, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import imageio_ffmpeg

W, H, FPS, SS = 1280, 720, 30, 2
OUT = sys.argv[1]
FF = imageio_ffmpeg.get_ffmpeg_exe()

KR = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
EN = "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf"
def kr(sz, w=6): return ImageFont.truetype(KR, sz, index=w)
def en(sz): return ImageFont.truetype(EN, sz)

RED = (215, 38, 61)
OFF = (242, 239, 233)

# ---------- background ----------
def make_bg():
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((x - W * 0.5) / W) ** 2 + ((y - H * 0.62) / H) ** 2)
    base = np.clip(1.0 - d * 1.5, 0, 1) ** 1.6
    img = np.zeros((H, W, 3), np.float32)
    img[..., 0] = 12 + 34 * base
    img[..., 1] = 12 + 30 * base
    img[..., 2] = 15 + 32 * base
    # mat floor below ground line with tatami seams
    G = 600
    floor = y > G
    img[floor] *= 0.78
    for sx in range(-2000, 3000, 180):  # perspective seams
        xs = W / 2 + (sx - W / 2) * (1 + (y - G) / 140)
        img[floor & (np.abs(x - xs) < 0.8)] += 10
    img[(np.abs(y - G) < 1.2)] += 22
    rng = np.random.default_rng(3)
    img += rng.normal(0, 2.2, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)

BG = make_bg()

# ---------- skeleton ----------
T, UA, FA, TH, SH, HR = 105, 55, 50, 72, 70, 21
KEYS = ["hx", "hy", "torso", "head", "ua_f", "fa_f", "ua_b", "fa_b", "th_f", "sh_f", "th_b", "sh_b"]

def P(hx, hy, torso, head, ua_f, fa_f, ua_b, fa_b, th_f, sh_f, th_b, sh_b):
    return dict(zip(KEYS, [hx, hy, torso, head, ua_f, fa_f, ua_b, fa_b, th_f, sh_f, th_b, sh_b]))

def stand(hx): return P(hx, 465, 168, 170, 50, 150, 25, 160, 18, -2, -18, -8)
def grip(hx): return P(hx, 463, 160, 162, 75, 95, 55, 100, 24, 0, -22, -10)

# (time, A pose facing right, B pose facing left)
FRAMES = [
    (0.0, stand(470), stand(810)),
    (0.8, grip(525), grip(760)),
    (1.4, P(565, 520, 130, 115, 60, 85, 50, 80, 80, 5, -35, -75), grip(760)),
    (1.9, P(640, 530, 100, 95, 10, 70, 20, 80, 40, -80, -60, -70),
          P(770, 455, 205, 200, 140, 170, 200, 220, 10, 0, -10, 0)),
    (2.6, P(718, 525, 150, 140, 40, 20, 30, 15, 20, -95, 5, -95),
          P(800, 578, 265, 250, 150, 120, 160, 110, 135, 40, 125, 30)),
    (3.5, P(770, 500, 125, 110, 20, 0, 35, 10, 50, -10, -40, -60),
          P(800, 578, 268, 255, 135, 165, 150, 175, 100, 70, 110, 80)),
    (4.3, P(805, 530, 172, 175, 55, 15, 45, 10, 35, -90, 25, -90),
          P(800, 580, 270, 262, 150, 175, 165, 190, 85, 95, 80, 90)),
    (5.2, P(805, 528, 168, 172, 58, 18, 48, 12, 35, -90, 25, -90),
          P(800, 580, 270, 260, 155, 180, 168, 192, 85, 95, 80, 90)),
]
FIG_LEN = FRAMES[-1][0]

def ease(u): return u * u * (3 - 2 * u)

def pose_at(t, which):
    t = max(0, min(FIG_LEN, t))
    for (t0, a0, b0), (t1, a1, b1) in zip(FRAMES, FRAMES[1:]):
        if t <= t1:
            u = ease((t - t0) / (t1 - t0))
            p0, p1 = (a0, a1) if which == 0 else (b0, b1)
            return {k: p0[k] + (p1[k] - p0[k]) * u for k in KEYS}
    return FRAMES[-1][1 + which]

def draw_fig(d, p, facing, front, back, belt, zoom, breath=0.0):
    cx, cy = W / 2, 480
    def X(pt): return ((cx + (pt[0] - cx) * zoom) * SS, (cy + (pt[1] - cy) * zoom) * SS)
    def dr(a): r = math.radians(a); return (facing * math.sin(r), math.cos(r))
    def add(o, a, L): v = dr(a); return (o[0] + v[0] * L, o[1] + v[1] * L)
    def seg(a, b, w, col):
        A, B = X(a), X(b); w = w * zoom * SS
        d.line([A, B], fill=col, width=int(w))
        for q in (A, B):
            d.ellipse([q[0] - w / 2, q[1] - w / 2, q[0] + w / 2, q[1] + w / 2], fill=col)
    hip = (p["hx"], p["hy"] + breath)
    neck = add(hip, p["torso"], T)
    sh = add(hip, p["torso"], T * 0.9)
    head = add(neck, p["head"], HR + 8)
    def limb(base, a1, l1, a2, l2, w1, w2, col):
        k = add(base, a1, l1); e = add(k, a2, l2)
        seg(base, k, w1, col); seg(k, e, w2, col)
    limb(sh, p["ua_b"], UA, p["fa_b"], FA, 20, 17, back)
    limb(hip, p["th_b"], TH, p["sh_b"], SH, 26, 21, back)
    seg(hip, neck, 38, front)
    # belt
    bc = add(hip, p["torso"], 10)
    perp = p["torso"] + 90
    seg(add(bc, perp, 17), add(bc, perp + 180, 17), 8, belt)
    hc = X(head); r = HR * zoom * SS
    d.ellipse([hc[0] - r, hc[1] - r, hc[0] + r, hc[1] + r], fill=front)
    limb(hip, p["th_f"], TH, p["sh_f"], SH, 26, 21, front)
    limb(sh, p["ua_f"], UA, p["fa_f"], FA, 20, 17, front)

def figure_layer(t, alpha=1.0, zoom=1.0):
    big = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    br = math.sin(t * 5) * 1.5
    pa, pb = pose_at(t, 0), pose_at(t, 1)
    # shadows
    for p in (pa, pb):
        sx = (W / 2 + (p["hx"] - W / 2) * zoom) * SS
        d.ellipse([sx - 95 * SS, 598 * SS, sx + 95 * SS, 612 * SS], fill=(0, 0, 0, 90))
    # draw whoever is underneath first (B is on the bottom after the takedown)
    draw_fig(d, pb, -1, RED + (255,), (142, 22, 38, 255), (20, 20, 20, 255), zoom, br)
    draw_fig(d, pa, 1, OFF + (255,), (180, 175, 166, 255), (15, 15, 15, 255), zoom, -br)
    img = big.resize((W, H), Image.LANCZOS)
    if alpha < 1:
        a = img.getchannel("A").point(lambda v: int(v * alpha)); img.putalpha(a)
    return img

# ---------- text helpers ----------
def text_c(img, xy, s, font, fill, anchor="mm", alpha=1.0, spacing=0):
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    if spacing:
        widths = [d.textlength(ch, font=font) for ch in s]
        total = sum(widths) + spacing * (len(s) - 1)
        x = xy[0] - total / 2
        for ch, w in zip(s, widths):
            d.text((x, xy[1]), ch, font=font, fill=fill + (int(255 * alpha),), anchor="lm")
            x += w + spacing
    else:
        d.text(xy, s, font=font, fill=fill + (int(255 * alpha),), anchor=anchor)
    img.alpha_composite(layer)

def clamp01(v): return max(0.0, min(1.0, v))
def ramp(t, a, b): return clamp01((t - a) / (b - a))

BELTS = [(240, 240, 236), (36, 92, 196), (112, 52, 160), (120, 72, 38), (46, 46, 48)]

# ---------- timeline ----------
S1, S2, S3, S4 = 2.4, 2.4 + FIG_LEN + 0.2, 0, 0
S3 = S2 + 3.6
END = S3 + 2.4
WORDS = [("BREATHE", "호흡"), ("ADAPT", "적응"), ("CONTROL", "제압")]
CAPS = [(1.2, 2.6, "TAKEDOWN", "테이크다운"), (2.6, 3.5, "GUARD", "가드"),
        (3.5, 4.3, "PASS", "가드 패스"), (4.3, FIG_LEN + 0.2, "MOUNT", "마운트")]

trail = []

def frame(t, mode):
    img = Image.fromarray(BG).convert("RGBA")
    if mode == "loop":
        ft = t
        zoom = 1.0 + 0.06 * (ft / FIG_LEN)
        fig = figure_layer(ft, zoom=zoom)
        for i, g in enumerate(trail[-2:][::-1]):
            gg = g.copy(); gg.putalpha(g.getchannel("A").point(lambda v, k=i: int(v * (0.22 if k == 0 else 0.1))))
            img.alpha_composite(gg)
        img.alpha_composite(fig); trail.append(fig)
        fade = min(ramp(t, 0, 0.4), 1 - ramp(t, FIG_LEN + 0.1, FIG_LEN + 0.6))
        return Image.blend(Image.new("RGBA", img.size, (0, 0, 0, 255)), img, fade)

    if t < S1:  # kinetic words
        i = min(2, int(t / 0.8)); lt = t - i * 0.8
        a = min(ramp(lt, 0, 0.12), 1 - ramp(lt, 0.66, 0.8)) if i < 2 else ramp(lt, 0, 0.12) * (1 - ramp(t, S1 - 0.15, S1))
        sc = 1.12 - 0.12 * ease(ramp(lt, 0, 0.35))
        word, kw = WORDS[i]
        text_c(img, (W / 2, 330), word, en(int(170 * sc)), OFF, alpha=a, spacing=int(10 * sc))
        text_c(img, (W / 2, 440), kw, kr(34, 4), RED, alpha=a)
        wl = 260 * ease(ramp(lt, 0.05, 0.4))
        d = ImageDraw.Draw(img)
        d.rectangle([W / 2 - wl, 478, W / 2 + wl, 482], fill=RED + (int(255 * a),))
        return img

    if t < S2:  # grappling sequence
        ft = t - S1
        zoom = 1.0 + 0.07 * ease(ramp(ft, 0, FIG_LEN))
        fig = figure_layer(ft, zoom=zoom)
        for i, g in enumerate(trail[-2:][::-1]):
            gg = g.copy(); gg.putalpha(g.getchannel("A").point(lambda v, k=i: int(v * (0.22 if k == 0 else 0.1))))
            img.alpha_composite(gg)
        img.alpha_composite(fig); trail.append(fig)
        for a0, a1, e, k in CAPS:
            if a0 <= ft < a1:
                a = min(ramp(ft, a0, a0 + 0.15), 1 - ramp(ft, a1 - 0.12, a1)) if a1 < FIG_LEN else ramp(ft, a0, a0 + 0.15)
                slide = 30 * (1 - ease(ramp(ft, a0, a0 + 0.25)))
                d = ImageDraw.Draw(img)
                d.rectangle([60, 92 + slide, 66, 160 + slide], fill=RED + (int(255 * a),))
                text_c(img, (84, 112 + slide), e, en(58), OFF, anchor="lm", alpha=a)
                text_c(img, (86, 150 + slide), k, kr(22, 2), (190, 186, 178), anchor="lm", alpha=a)
        # top-right brand bug
        text_c(img, (W - 60, 70), "JIU-JITSU GROUND", en(26), (150, 146, 140), anchor="rm", alpha=0.9)
        a = ramp(t, S1, S1 + 0.3)
        return Image.blend(Image.new("RGBA", img.size, (0, 0, 0, 255)), img, a)

    if t < S3:  # logo reveal
        lt = t - S2
        fig = figure_layer(FIG_LEN, alpha=0.1 * (1 - ramp(lt, 2.8, 3.6)), zoom=1.07).filter(ImageFilter.GaussianBlur(6))
        img.alpha_composite(fig)
        d = ImageDraw.Draw(img)
        # emblem ring
        ra = ease(ramp(lt, 0.0, 0.6))
        cx, cy, r = W / 2, 215, 58
        d.arc([cx - r, cy - r, cx + r, cy + r], -90, -90 + 360 * ra, fill=RED, width=7)
        text_c(img, (cx, cy + 4), "JG", en(62), OFF, alpha=ramp(lt, 0.3, 0.7))
        a = ramp(lt, 0.45, 0.9); up = 24 * (1 - ease(a))
        text_c(img, (W / 2, 360 + up), "주짓수 그라운드", kr(104, 6), OFF, alpha=a)
        a2 = ramp(lt, 0.8, 1.2)
        text_c(img, (W / 2, 448), "JIU-JITSU GROUND", en(40), RED, alpha=a2, spacing=14)
        # belt bar wipe
        bw, bh, by = 560, 14, 500
        prog = ease(ramp(lt, 1.1, 2.0))
        seg = bw / 5
        for i, c in enumerate(BELTS):
            x0 = W / 2 - bw / 2 + i * seg
            x1 = min(x0 + seg, W / 2 - bw / 2 + bw * prog)
            if x1 > x0:
                d.rectangle([x0, by, x1 - 2, by + bh], fill=c)
        if prog > 0.95:
            d.rectangle([W / 2 + bw / 2 - 60, by, W / 2 + bw / 2 - 30, by + bh], fill=RED)
        text_c(img, (W / 2, 565), "화이트부터 블랙까지, 함께 성장하는 도장", kr(26, 2), (190, 186, 178), alpha=ramp(lt, 1.8, 2.3))
        return img

    lt = t - S3  # closing CTA
    a = min(ramp(lt, 0, 0.3), 1 - ramp(lt, 1.8, 2.4))
    text_c(img, (W / 2, 320), "매트 위에서 만나요", kr(76, 6), OFF, alpha=a)
    text_c(img, (W / 2, 410), "KIDS  ·  ADULTS  ·  ALL LEVELS", en(36), RED, alpha=a, spacing=4)
    return img

def render(mode, path):
    trail.clear()
    dur = FIG_LEN + 0.6 if mode == "loop" else END
    n = int(dur * FPS)
    p = subprocess.Popen([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                          "-pix_fmt", "yuv420p", "-crf", "21", "-preset", "slow",
                          "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    for i in range(n):
        im = frame(i / FPS, mode).convert("RGB")
        p.stdin.write(im.tobytes())
        if mode == "promo" and i == int(round((S2 + 2.6) * FPS)):
            im.save(path.replace(".mp4", "-poster.jpg"), quality=88)
        if mode == "loop" and i == int(4.6 * FPS):
            im.save(path.replace(".mp4", "-poster.jpg"), quality=88)
    p.stdin.close(); p.wait()
    print(mode, n, "frames ->", path)

if __name__ == "__main__":
    import os
    os.makedirs(OUT, exist_ok=True)
    render("promo", os.path.join(OUT, "ground-promo.mp4"))
    render("loop", os.path.join(OUT, "ground-loop.mp4"))

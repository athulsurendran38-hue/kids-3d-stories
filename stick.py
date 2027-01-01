"""Flat 2D stick-figure explainer engine: characters, backgrounds, props, text (OpenCV + Pillow)."""
import math, functools
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 30
AA = cv2.LINE_AA
import os as _os, glob as _glob
def _pick_font(names):
    here = _os.path.dirname(_os.path.abspath(__file__))
    for n in names:
        for h in sorted(_glob.glob(n if n.startswith("/") else _os.path.join(here, n), recursive=True)):
            if _os.path.isfile(h): return h
    raise SystemExit("no usable font found")
FB = _pick_font(["fonts/Poppins-Bold.ttf", "/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf",
                 "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "/usr/share/fonts/**/NotoSans-Bold.ttf", "/usr/share/fonts/**/*Sans*Bold*.ttf"])
FM = _pick_font(["fonts/Poppins-Medium.ttf", "/usr/share/fonts/truetype/google-fonts/Poppins-Medium.ttf",
                 "/usr/share/fonts/truetype/noto/NotoSans-Medium.ttf", "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/**/*Sans*.ttf", FB])
INK = (34, 34, 40)


def P(x, y): return (int(round(x * 4)), int(round(y * 4)))     # 2-bit sub-pixel coords
SH = 2


def circle(img, c, r, col, th=-1): cv2.circle(img, P(*c), int(r * 4), col, th if th < 0 else max(1, int(th)), AA, SH)
def line(img, a, b, col, th): cv2.line(img, P(*a), P(*b), col, max(1, int(th)), AA, SH)
def ellipse(img, c, ax, ang, a0, a1, col, th=-1):
    cv2.ellipse(img, P(*c), (int(ax[0] * 4), int(ax[1] * 4)), ang, a0, a1, col, th if th < 0 else max(1, int(th)), AA, SH)
def poly(img, pts, col): cv2.fillPoly(img, [np.array([P(*p) for p in pts], np.int32)], col, AA, SH)
def rect(img, x0, y0, x1, y1, col, r=0):
    if r <= 0: cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), col, -1); return
    r = min(r, (x1 - x0) / 2, (y1 - y0) / 2)
    cv2.rectangle(img, (int(x0 + r), int(y0)), (int(x1 - r), int(y1)), col, -1)
    cv2.rectangle(img, (int(x0), int(y0 + r)), (int(x1), int(y1 - r)), col, -1)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)): circle(img, (cx, cy), r, col)


def ease(x): x = min(1, max(0, x)); return x * x * (3 - 2 * x)
def pop(x):                                    # back-out: 0 -> overshoot -> 1
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    c = 1.9; x -= 1
    return 1 + (c + 1) * x ** 3 + c * x ** 2


# ------------------------------------------------------------------ text
ML = None
for _pat in ["fonts/*Malayalam*Bold*.ttf", "/usr/share/fonts/truetype/noto/NotoSansMalayalam-Bold.ttf",
             "/usr/share/fonts/truetype/noto/NotoSansMalayalam*Bold*.ttf", "/usr/share/fonts/**/*Malayalam*Bold*.ttf",
             "/usr/share/fonts/**/*Malayalam*.ttf", "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf"]:
    try: ML = _pick_font([_pat]); break
    except SystemExit: pass
SYM = None
for _pat in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
             "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf", "/usr/share/fonts/**/DejaVuSans-Bold.ttf"]:
    try: SYM = _pick_font([_pat]); break
    except SystemExit: pass
_SYMCH = set("→←↑↓↗↘⇒•✓✔✗✘×÷≈≠≤≥▶▲▼★")      # not in Poppins: drawn with a symbol font instead of showing a box
_MLCH = lambda c: "\u0d00" <= c <= "\u0d7f" or c in "\u200c\u200d"


@functools.lru_cache(4096)
def _font(path, size): return ImageFont.truetype(path, size)


def runs(txt, base=FB):
    """Split text into (piece, font) runs: Malayalam letters use the Malayalam font, the rest the base font."""
    out = []
    for c in txt:
        if c.isspace() and out: out[-1][0].append(c); continue
        f = ML if (ML and _MLCH(c)) else (SYM if (SYM and c in _SYMCH) else base)
        if out and out[-1][1] == f: out[-1][0].append(c)
        else: out.append([[c], f])
    return [("".join(p), f) for p, f in out]


def mixed_len(txt, size, base=FB, stroke=0):
    return sum(_font(f, size).getlength(p) for p, f in runs(txt, base)) + 2 * stroke


def mixed_metrics(txt, size, base=FB):
    fs = {f for _, f in runs(txt, base)} | {base}
    return max(_font(f, size).getmetrics()[0] for f in fs), max(_font(f, size).getmetrics()[1] for f in fs)


def draw_mixed(d, x, baseline, txt, size, base=FB, **kw):
    """Draw mixed Malayalam/English text left-to-right on one baseline (no boxes for missing letters)."""
    for p, f in runs(txt, base):
        ft = _font(f, size); d.text((x, baseline), p, font=ft, anchor="ls", **kw); x += ft.getlength(p)
    return x


@functools.lru_cache(None)
def text_img(txt, size, col=(255, 255, 255), font=FB, stroke=0, scol=INK, box=None, pad=(26, 12), radius=14, maxw=None):
    txt = str(txt)
    if ML and font == ML: font = FB          # Malayalam font is picked per letter now
    lines = [txt]
    if maxw:
        words, lines, cur = txt.split(), [], ""
        for w_ in words:
            test = (cur + " " + w_).strip()
            if mixed_len(test, size, font) > maxw and cur: lines.append(cur); cur = w_
            else: cur = test
        lines.append(cur)
    asc, desc = mixed_metrics(txt, size, font); lh = asc + desc
    tw = int(max(mixed_len(l, size, font) for l in lines)) + 2 * stroke
    th = lh * len(lines) + 2 * stroke
    bw, bh = (tw + 2 * pad[0], th + 2 * pad[1]) if box else (tw, th)
    im = Image.new("RGBA", (bw + 4, bh + 4), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    if box: d.rounded_rectangle([0, 0, bw, bh], radius=radius, fill=box)
    ox, oy = (pad[0], pad[1]) if box else (0, 0)
    for i, l in enumerate(lines):
        lw = mixed_len(l, size, font)
        draw_mixed(d, ox + stroke + (tw - 2 * stroke - lw) / 2, oy + stroke + i * lh + asc, l, size, font,
                   fill=col, stroke_width=stroke, stroke_fill=scol)
    a = np.asarray(im)
    return a[..., :3].copy(), a[..., 3].copy()



@functools.lru_cache(512)
def glow_img(txt, size, col=(255, 196, 40), glow=(255, 140, 0), edge=(150, 70, 0)):
    """premium glowing word/number: metallic vertical gradient, soft wide glow, tight drop shadow (reference '₹50 CR' look)."""
    from PIL import ImageFilter
    txt = str(txt); asc, desc = mixed_metrics(txt, size); pad = int(size * 0.6)
    w = int(mixed_len(txt, size)) + 2 * pad; h = asc + desc + 2 * pad
    by = pad + asc
    M = Image.new("L", (w, h), 0); draw_mixed(ImageDraw.Draw(M), pad, by, txt, size, fill=255)
    E = Image.new("L", (w, h), 0); draw_mixed(ImageDraw.Draw(E), pad, by, txt, size, fill=255, stroke_width=max(2, size // 34), stroke_fill=255)
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    g = Image.new("RGBA", (w, h), glow + (0,)); g.putalpha(E.filter(ImageFilter.GaussianBlur(size / 5)).point(lambda v: int(v * 0.75)))
    out.alpha_composite(g)
    sh = Image.new("RGBA", (w, h), (0, 0, 0, 0)); sh.putalpha(E.filter(ImageFilter.GaussianBlur(3)).point(lambda v: int(v * 0.55)))
    out.alpha_composite(sh, (0, max(2, size // 22)))
    e = Image.new("RGBA", (w, h), edge + (0,)); e.putalpha(E); out.alpha_composite(e)
    top = tuple(min(255, int(c + (255 - c) * 0.72)) for c in col); bot = tuple(int(c * 0.78) for c in col)
    y0, y1 = by - asc * 0.78, by + desc * 0.2
    t = np.clip((np.arange(h, dtype=np.float32) - y0) / max(1, y1 - y0), 0, 1)[:, None]
    grad = (np.array(top, np.float32) * (1 - t) + np.array(bot, np.float32) * t)
    gr = np.repeat(grad[:, None, :], w, 1).reshape(h, w, 3)
    band = np.exp(-((np.arange(h) - (by - asc * 0.42)) / (asc * 0.09)) ** 2)[:, None, None] * 60   # thin highlight sheen
    gr = np.clip(gr + band, 0, 255).astype(np.uint8)
    f = Image.fromarray(gr, "RGB").convert("RGBA"); f.putalpha(M); out.alpha_composite(f)
    a = np.asarray(out); return a[..., :3].copy(), a[..., 3].copy()


def reveal(frame, ov, cx, cy, age, dur=0.55, rise=26):
    """premium entrance: fade + slide up + tiny settle (instead of a bouncy pop)."""
    if age <= 0: return
    k = ease(min(1, age / dur))
    blit(frame, ov, cx, cy + (1 - k) * rise, 0.96 + 0.04 * k, k)


def pill(txt, size=24, dot=(255, 196, 40), fg=(225, 230, 240), bg=(16, 22, 38), border=(255, 196, 40, 110)):
    """small dark chapter tag with a coloured dot (top-left of the reference videos)."""
    txt = str(txt); asc, desc = mixed_metrics(txt, size); tw = int(mixed_len(txt, size))
    h = asc + desc + 16; w = tw + (54 if dot else 36)
    im = Image.new("RGBA", (w + 2, h + 2), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, w, h], radius=h // 2, fill=bg + (215,), outline=border, width=2 if border else 0)
    x = 18
    if dot: c = h // 2; d.ellipse([16, c - 6, 28, c + 6], fill=dot); x = 38
    draw_mixed(d, x, 8 + asc, txt, size, fill=fg)
    a = np.asarray(im); return a[..., :3].copy(), a[..., 3].copy()

def blit(frame, ov, cx, cy, scale=1.0, alpha=1.0, anchor="c"):
    rgb, a = ov
    if scale <= 0.02 or alpha <= 0.01: return
    if abs(scale - 1) > 0.01:
        sz = (max(1, int(rgb.shape[1] * scale)), max(1, int(rgb.shape[0] * scale)))
        rgb = cv2.resize(rgb, sz, interpolation=cv2.INTER_LINEAR); a = cv2.resize(a, sz, interpolation=cv2.INTER_LINEAR)
    h, w = a.shape
    x0 = int(cx - w / 2) if anchor == "c" else int(cx); y0 = int(cy - h / 2)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if xa >= xb or ya >= yb: return
    sub_a = a[ya - y0:yb - y0, xa - x0:xb - x0].astype(np.uint16)
    if alpha < 1: sub_a = (sub_a * alpha).astype(np.uint16)
    sub_a = sub_a[..., None]
    reg = frame[ya:yb, xa:xb].astype(np.uint16)
    frame[ya:yb, xa:xb] = ((reg * (255 - sub_a) + rgb[ya - y0:yb - y0, xa - x0:xb - x0].astype(np.uint16) * sub_a) // 255).astype(np.uint8)


# ------------------------------------------------------------------ characters
ARMS = {  # (upper, fore) degrees from straight-down, outward positive; per side (L, R)
    "idle": ((10, 6), (10, 6)), "wave": ((10, 6), (150, 175)), "point": ((10, 6), (82, 88)),
    "shrug": ((55, 135), (55, 135)), "cheer": ((150, 170), (150, 170)), "hips": ((40, -40), (40, -40)),
    "think": ((10, 6), (35, 165)), "explain": ((20, 60), (60, 110)), "hold": ((25, 70), (25, 70)),
    "scared": ((70, 160), (70, 160)), "facepalm": ((10, 6), (40, 170)),
}


_FACES = {}
_FACE_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "host")


def _face_sprite(name, h=150):
    """the user's own comic face (cut from his picture), scaled to a head height of h px. None if not available."""
    k = (name, h)
    if k in _FACES: return _FACES[k]
    p = _os.path.join(_FACE_DIR, f"face_{name}.png")
    if not _os.path.exists(p): p = _os.path.join(_FACE_DIR, "face_calm.png")
    if not _os.path.exists(p): _FACES[k] = None; return None
    a = cv2.imread(p, cv2.IMREAD_UNCHANGED); sc = h / a.shape[0]
    a = cv2.resize(a, (max(1, int(a.shape[1] * sc)), h), interpolation=cv2.INTER_AREA)
    _FACES[k] = (cv2.cvtColor(a[..., :3], cv2.COLOR_BGR2RGB), a[..., 3].copy()); return _FACES[k]


class Guy:
    def __init__(self, shirt, pants, hair=True, suit=None, glasses=False, tie=None, skin=(214, 160, 120), hair_col=INK, female=False, mustache=False, white_hair=False, beard=False, polo=False, host=False, photo_face=False):
        self.shirt, self.pants, self.hair, self.suit, self.glasses, self.tie = shirt, pants, hair, suit, glasses, tie
        self.skin, self.female, self.mustache, self.white_hair = skin, female, mustache, white_hair
        self.beard, self.polo, self.hair_col, self.host, self.photo_face = beard, polo, hair_col, host, photo_face

    def draw(self, img, x, y, s, t, mood="happy", arms="idle", walk=0.0, face=1, talk=False, look=None, blink_seed=0, run=False):
        k = INK
        ph = t * (11 if run else 7.5)
        bob = (abs(math.sin(ph)) * 6 * s if walk else math.sin(t * 2.2 + blink_seed) * 2 * s)
        yb = y - bob
        lean = (10 if run else 0) * face
        # shadow
        shadow(img, x, y + 4, s)
        # legs
        amp = (38 if run else 24) if walk else 0
        for side, sgn in ((-1, 1), (1, -1)):
            hip = (x + side * 7 * s, yb - 64 * s)
            a = math.radians(amp * math.sin(ph) * sgn) if walk else math.radians(side * 4)
            foot = (hip[0] + math.sin(a) * 62 * s, hip[1] + math.cos(a) * 62 * s + bob)
            line(img, hip, foot, k, 7 * s)
            ellipse(img, (foot[0] + face * 5 * s, foot[1] - 1), (11 * s, 5 * s), 0, 0, 360, k)
        # pants / long dress
        if self.female:
            poly(img, [(x - 16 * s, yb - 98 * s), (x + 16 * s, yb - 98 * s), (x + 34 * s, yb - 22 * s), (x - 34 * s, yb - 22 * s)], self.pants)
        else:
            poly(img, [(x - 16 * s, yb - 92 * s), (x + 16 * s, yb - 92 * s), (x + 15 * s, yb - 60 * s), (x - 15 * s, yb - 60 * s)], self.pants)
        # torso
        sx = lean * 0.4 * s
        torso = [(x - 19 * s + sx, yb - 160 * s), (x + 19 * s + sx, yb - 160 * s), (x + 16 * s, yb - 90 * s), (x - 16 * s, yb - 90 * s)]
        poly(img, torso, self.suit or self.shirt)
        if self.suit:
            poly(img, [(x - 7 * s + sx, yb - 160 * s), (x + 7 * s + sx, yb - 160 * s), (x + sx * .5, yb - 128 * s)], (245, 245, 245))
            if self.tie: poly(img, [(x - 3 * s + sx, yb - 156 * s), (x + 3 * s + sx, yb - 156 * s), (x + 4 * s + sx * .5, yb - 122 * s), (x + sx * .5, yb - 116 * s), (x - 4 * s + sx * .5, yb - 122 * s)], self.tie)
        if self.polo and not self.suit:                         # polo collar + placket
            dk = tuple(int(c * 0.72) for c in self.shirt)
            poly(img, [(x - 13 * s + sx, yb - 161 * s), (x - 1 * s + sx, yb - 161 * s), (x - 2 * s + sx, yb - 147 * s), (x - 15 * s + sx, yb - 151 * s)], dk)
            poly(img, [(x + 13 * s + sx, yb - 161 * s), (x + 1 * s + sx, yb - 161 * s), (x + 2 * s + sx, yb - 147 * s), (x + 15 * s + sx, yb - 151 * s)], dk)
            line(img, (x + sx, yb - 150 * s), (x + sx * .8, yb - 132 * s), dk, 2.2 * s)
            for by_ in (-145, -137): circle(img, (x + sx * .9 + 2 * s, yb + by_ * s), 1.8 * s, (235, 225, 225))
        # arms
        if run: pose = ((10 + 45 * math.sin(ph), 60 + 30 * math.sin(ph)), (10 - 45 * math.sin(ph), 60 - 30 * math.sin(ph)))
        else: pose = ARMS.get(arms, ARMS["idle"])
        for side, (u, f) in zip((-1, 1), pose):
            if arms == "wave" and side == 1 and not run: f = f + 18 * math.sin(t * 9)
            if arms == "explain" and not run: u += 8 * math.sin(t * 3 + side); f += 14 * math.sin(t * 3.4 + side)
            sh = (x + side * 18 * s + sx, yb - 152 * s)
            ua, fa = math.radians(u), math.radians(f)
            el = (sh[0] + side * math.sin(ua) * 36 * s, sh[1] + math.cos(ua) * 36 * s)
            hd = (el[0] + side * math.sin(fa) * 34 * s, el[1] + math.cos(fa) * 34 * s)
            line(img, sh, el, self.suit or self.shirt, 9 * s) if self.suit else None
            line(img, sh, el, k, 6.5 * s) if not self.suit else None
            line(img, el, hd, k, 6.5 * s)
            circle(img, hd, 7.5 * s, self.skin)
        # neck + head
        hx, hy = x + sx * 1.3, yb - 202 * s
        line(img, (hx, hy + 30 * s), (x + sx, yb - 160 * s), self.skin, 9 * s)
        if self.photo_face and _face_sprite("calm") is not None:
            line(img, (hx, hy + 34 * s), (x + sx, yb - 160 * s), self.skin, 14 * s)
            name = {"shock": "love", "worried": "hmm", "sad": "hmm", "angry": "hmm", "think": "hmm", "laugh": "haha"}.get(mood, "calm")
            if mood == "shock" and int(t * 0.5 + blink_seed) % 2: name = "yeah"
            if name == "calm":                                                      # lip-sync + blinking on the real face
                if talk:
                    o = (0.35 + 0.65 * abs(math.sin(t * 13))) * (0.6 + 0.4 * abs(math.sin(t * 5.3)))
                    name = "calm_m1" if o < 0.4 else ("calm_m2" if o < 0.7 else "calm_m3")
                elif (t * 0.37 + blink_seed * 0.13) % 1 < 0.035: name = "calm_blink"
            spr = _face_sprite(name, int(round(150 * s)))
            bobk = (1 + 0.025 * abs(math.sin(t * 9))) if talk else 1.0           # tiny 'speaking' bounce
            tilt = math.sin(t * 1.7 + blink_seed) * 2.5
            rgb, al = spr
            if face < 0: rgb, al = rgb[:, ::-1].copy(), al[:, ::-1].copy()
            if abs(tilt) > 0.3:
                M_ = cv2.getRotationMatrix2D((rgb.shape[1] / 2, rgb.shape[0] / 2), tilt, 1.0)
                rgb = cv2.warpAffine(rgb, M_, (rgb.shape[1], rgb.shape[0]), flags=cv2.INTER_LINEAR)
                al = cv2.warpAffine(al, M_, (al.shape[1], al.shape[0]), flags=cv2.INTER_LINEAR)
            blit(img, (rgb, al), hx, hy - 8 * s, bobk)
            return
        if self.host:
            line(img, (hx, hy + 34 * s), (x + sx, yb - 160 * s), self.skin, 14 * s)
            self._host_head(img, hx, hy, s, t, mood, talk, face, look, blink_seed); return
        if self.female:
            circle(img, (hx - face * 30 * s, hy - 30 * s), 20 * s, INK)          # bun
            ellipse(img, (hx, hy - 14 * s), (46 * s, 34 * s), 0, 180, 360, INK)
            circle(img, (hx - face * 40 * s, hy - 40 * s), 6 * s, (240, 90, 120))  # flower
        elif self.white_hair:
            for i, ang in enumerate((-70, -40, 40, 70)):
                a = math.radians(ang - 90)
                circle(img, (hx + math.cos(a) * 38 * s, hy + math.sin(a) * 38 * s), 12 * s, (235, 235, 235))
        elif self.hair and self.hair != "curly":
            for i, ang in enumerate((-58, -32, -8, 16, 40, 62)):
                a = math.radians(ang - 90); l = (60 + (i % 2) * 7) * s
                b1, b2 = math.radians(ang - 90 - 12), math.radians(ang - 90 + 12)
                poly(img, [(hx + math.cos(b1) * 36 * s, hy + math.sin(b1) * 36 * s), (hx + math.cos(a) * l, hy + math.sin(a) * l),
                           (hx + math.cos(b2) * 36 * s, hy + math.sin(b2) * 36 * s)], k)
        for side in (-1, 1):                                   # ears
            circle(img, (hx + side * 41 * s, hy + 2 * s), 9 * s, tuple(max(0, c - 18) for c in self.skin))
        circle(img, (hx, hy), 42 * s, self.skin)
        if self.hair == "curly":                               # faded sides + big curly top (the user's own look)
            hc = self.hair_col if self.hair_col != INK else (32, 26, 24)
            fade = tuple(int(c * 0.55 + v * 0.45) for c, v in zip(hc, self.skin))
            ellipse(img, (hx, hy - 2 * s), (43 * s, 43 * s), 0, 188, 352, fade)
            ellipse(img, (hx + face * 2 * s, hy + 4 * s), (35 * s, 31 * s), 0, 180, 360, self.skin)
            rng = np.random.default_rng(11)
            for ring, (rad, a0, a1, n, r0) in enumerate(((41, 224, 316, 8, 12), (50, 240, 300, 5, 13), (56, 258, 282, 2, 11))):
                for i in range(n):
                    a = math.radians(a0 + (a1 - a0) * i / max(1, n - 1) + face * 4)
                    rr = (r0 + rng.integers(0, 4)) * s
                    cx_, cy_ = hx + math.cos(a) * rad * s, hy - 6 * s + math.sin(a) * rad * s
                    circle(img, (cx_, cy_), rr, hc)
            for i in range(8):                                # curl highlights
                a = math.radians(232 + 11 * i + face * 4); rad = (42 if i % 2 else 52) * s
                ellipse(img, (hx + math.cos(a) * rad, hy - 8 * s + math.sin(a) * rad), (5 * s, 3 * s), (i * 37) % 180, 200, 340, tuple(min(255, c + 38) for c in hc), 1.8 * s)
        if self.beard:                                         # full, neat beard along the jaw
            bcol = self.hair_col if self.hair_col != INK else (32, 26, 24)
            ellipse(img, (hx, hy + 4 * s), (42 * s, 41 * s), 0, 12, 168, bcol)
            ellipse(img, (hx + face * 3 * s, hy + 30 * s), (19 * s, 18 * s), 0, 0, 180, bcol)
            ellipse(img, (hx + face * 3 * s, hy + 5 * s), (33 * s, 19 * s), 0, 0, 180, self.skin)    # cheeks stay clear
        # eyes
        lx = (look if look is not None else face) * 4 * s
        blink = (t * 0.37 + blink_seed * 0.13) % 1 < 0.035
        ex = [hx - 15 * s + face * 3 * s, hx + 15 * s + face * 3 * s]; ey = hy - 6 * s
        big = 1.25 if mood == "shock" else 1.0
        for e in ex:
            if blink: line(img, (e - 10 * s, ey), (e + 10 * s, ey), k, 3 * s)
            else:
                ellipse(img, (e, ey), (12 * s * big, 15 * s * big), 0, 0, 360, (252, 252, 252))
                circle(img, (e + lx, ey + 2 * s), 6.2 * s, k)
                circle(img, (e + lx + 2 * s, ey - 1 * s), 1.8 * s, (255, 255, 255))
        if self.glasses:
            for e in ex: circle(img, (e, ey), 17 * s, (250, 200, 40), 3.2 * s)
            line(img, (ex[0] + 16 * s, ey), (ex[1] - 16 * s, ey), (250, 200, 40), 3 * s)
        # brows
        bc = k
        if True:
            mood_b = mood if mood in ("shock", "sad", "angry", "sly", "worried") else "calm"
            for i, e in enumerate(ex):
                side = -1 if i == 0 else 1
                if mood == "shock": a, b = (e - 9 * s, ey - 25 * s), (e + 9 * s, ey - 27 * s)
                elif mood in ("sad", "worried"): a, b = (e - 9 * s, ey - 20 * s + side * 4 * s), (e + 9 * s, ey - 20 * s - side * 4 * s)
                elif mood == "sly": a, b = (e - 9 * s, ey - 20 * s - (4 * s if i else -2 * s)), (e + 9 * s, ey - 20 * s + (4 * s if i else -2 * s))
                elif mood_b == "calm": a, b = (e - 9 * s, ey - 21 * s), (e + 9 * s, ey - 22 * s)
                else: a, b = (e - 9 * s, ey - 22 * s - side * 4 * s), (e + 9 * s, ey - 22 * s + side * 4 * s)
                line(img, a, b, bc, (4.6 if self.beard else 3.2) * s)
        ellipse(img, (hx + face * 6 * s, hy + 6 * s), (4 * s, 3 * s), 0, 0, 180, tuple(max(0, c - 45) for c in self.skin), 2.5 * s)  # nose
        for side in ((-1, 1) if not self.beard else ()):        # cheeks
            circle(img, (hx + side * 26 * s + face * 3 * s, hy + 12 * s), 6 * s, tuple(min(255, int(c * 0.6 + v * 0.4)) for c, v in zip(self.skin, (240, 110, 110))))
        if self.beard:
            bcol = self.hair_col if self.hair_col != INK else (32, 26, 24)
            ellipse(img, (hx + face * 3 * s, hy + 15 * s), (16 * s, 5 * s), 0, 180, 360, bcol)
        if self.mustache:
            ellipse(img, (hx + face * 3 * s, hy + 13 * s), (17 * s, 5 * s), 0, 180, 360, (235, 235, 235) if self.white_hair else (90, 60, 40))
        # mouth
        mx, my = hx + face * 3 * s, hy + 20 * s
        red, inner = (226, 64, 78), (120, 20, 30)
        if talk:
            o = (0.35 + 0.65 * abs(math.sin(t * 13))) * (0.6 + 0.4 * abs(math.sin(t * 5.3)))
            ellipse(img, (mx, my), (10 * s, 3 * s + 7 * s * o), 0, 0, 360, red)
            ellipse(img, (mx, my + 1 * s), (6 * s, 1 * s + 4 * s * o), 0, 0, 360, inner)
        elif mood == "shock": ellipse(img, (mx, my + 2 * s), (8 * s, 10 * s), 0, 0, 360, red)
        elif mood in ("sad", "worried"): ellipse(img, (mx, my + 6 * s), (10 * s, 5 * s), 0, 180, 360, red, 3.5 * s)
        elif mood == "sly":
            ellipse(img, (mx + 3 * s, my), (12 * s, 6 * s), -12, 0, 180, red)
        else:
            ellipse(img, (mx, my - 2 * s), (14 * s, 10 * s), 0, 0, 180, red)
            ellipse(img, (mx, my + 2 * s), (8 * s, 4 * s), 0, 0, 180, (255, 140, 150))

    def _host_head(self, img, hx, hy, s, t, mood, talk, face, look, blink_seed):
        """detailed flat portrait head for the channel host (built from the user's photo):
        oval face, curly top with faded sides, neat full beard with a cheek line, thick brows, almond eyes."""
        sk = self.skin; hc = (30, 24, 22); dk = tuple(max(0, int(c * 0.78)) for c in sk)
        fade = tuple(int(c * 0.72 + v * 0.28) for c, v in zip(hc, sk))
        f = face; P = lambda dx, dy: (hx + dx * s * f if False else hx + dx * s, hy + dy * s)
        for side in (-1, 1):                                                      # ears
            ellipse(img, (hx + side * 35 * s, hy + 2 * s), (7 * s, 11 * s), 0, 0, 360, dk)
            ellipse(img, (hx + side * 35 * s, hy + 2 * s), (3.5 * s, 6 * s), 0, 0, 360, tuple(int(c * 0.66) for c in sk))
        ellipse(img, (hx, hy), (35 * s, 44 * s), 0, 0, 360, sk)                   # face
        ellipse(img, (hx, hy - 6 * s), (36 * s, 40 * s), 0, 182, 358, fade)         # faded sides
        ellipse(img, (hx, hy - 2 * s), (30 * s, 34 * s), 0, 180, 360, sk)                                       # forehead / soft hairline
        rng = np.random.default_rng(5)
        curls = [(-27, -33, 11), (-17, -40, 13), (-4, -44, 14), (10, -45, 14), (22, -41, 13), (31, -33, 11),
                 (-22, -51, 12), (-8, -57, 13), (7, -59, 13), (21, -53, 12), (0, -68, 12), (-15, -65, 10), (15, -67, 10),
                 (32, -45, 10), (-32, -43, 9), (-27, -60, 8), (28, -61, 8), (6, -76, 8)]
        for cx_, cy_, r in curls: circle(img, P(cx_ + 3, cy_), r * s, hc)                # curly top, a little swept up
        for cx_, cy_, r in curls[:12]:
            ellipse(img, P(cx_ + 3 + 1, cy_ - 2), (r * 0.5 * s, r * 0.3 * s), int(rng.integers(0, 180)), 200, 340, (78, 66, 60), 1.6 * s)
        # beard: jaw + chin, cheek line, moustache
        bd = (38, 30, 28)
        ellipse(img, (hx, hy + 2 * s), (36 * s, 43 * s), 0, 6, 174, bd)
        ellipse(img, (hx, hy + 38 * s), (15 * s, 9 * s), 0, 0, 180, bd)
        poly(img, [P(-34, 2), P(-30, 12), P(-18, 16), P(-9, 18), P(0, 16), P(9, 18), P(18, 16), P(30, 12), P(34, 2), P(34, -4), P(-34, -4)], sk)
        poly(img, [P(-15, 22), P(-8, 18), P(0, 19), P(8, 18), P(15, 22), P(10, 23), P(0, 21), P(-10, 23)], (24, 18, 16))   # moustache
        # eyes (almond), lids, iris looking a bit sideways
        blink = (t * 0.37 + blink_seed * 0.13) % 1 < 0.035
        lx = (look if look is not None else face) * 1.6 * s
        big = 1.35 if mood == "shock" else 1.0
        for side in (-1, 1):
            ex, ey = hx + side * 13 * s, hy - 4 * s
            if blink: line(img, (ex - 8 * s, ey), (ex + 8 * s, ey), hc, 2.6 * s); continue
            ellipse(img, (ex, ey), (8.5 * s, 4.6 * s * big), 0, 0, 360, (250, 248, 245))
            circle(img, (ex + lx, ey + 0.3 * s), 4.2 * s, (70, 42, 28)); circle(img, (ex + lx, ey + 0.3 * s), 2.2 * s, (15, 10, 10))
            circle(img, (ex + lx + 1.4 * s, ey - 1.2 * s), 1.0 * s, (255, 255, 255))
            ellipse(img, (ex, ey + 0.5 * s), (9 * s, 5.2 * s * big), 0, 190, 350, hc, 2.4 * s)           # upper lid
        # brows (thick)
        lift = {"shock": -5, "worried": -2, "sad": -2, "angry": 2}.get(mood, 0)
        for side in (-1, 1):
            inner = 2 if mood == "angry" else (-3 if mood in ("worried", "sad") else 0)
            a = P(side * 6, -14 + lift + inner); b = P(side * 22, -16 + lift - (1 if mood == "sly" and side > 0 else 0))
            line(img, a, b, hc, 5.2 * s)
        # nose
        line(img, P(1, -3), P(3, 9), dk, 2.4 * s)
        ellipse(img, P(1, 11), (6 * s, 3.2 * s), 0, 0, 180, dk, 2.4 * s)
        # mouth inside the beard
        mx, my = hx + 1 * s, hy + 28 * s
        if talk:
            o = (0.35 + 0.65 * abs(math.sin(t * 13))) * (0.6 + 0.4 * abs(math.sin(t * 5.3)))
            ellipse(img, (mx, my), (8 * s, 2 * s + 5 * s * o), 0, 0, 360, (150, 60, 62))
            ellipse(img, (mx, my + 0.5 * s), (5 * s, 1 * s + 3 * s * o), 0, 0, 360, (70, 20, 24))
        elif mood == "shock": ellipse(img, (mx, my + 1 * s), (5.5 * s, 7 * s), 0, 0, 360, (90, 30, 34))
        elif mood in ("sad", "worried"): ellipse(img, (mx, my + 4 * s), (8 * s, 3.5 * s), 0, 190, 350, (170, 80, 80), 2.6 * s)
        else:
            ellipse(img, (mx, my - 1 * s), (9 * s, 4.5 * s), 0, 10, 170, (175, 82, 82), 2.8 * s)

    @staticmethod
    def _shadow(img): return (0, 0, 0)


def shadow(img, x, y, s):
    sub = img[int(y - 10 * s):int(y + 12 * s), int(x - 40 * s):int(x + 40 * s)]
    if sub.size == 0: return
    m = np.zeros(sub.shape[:2], np.uint8)
    cv2.ellipse(m, (sub.shape[1] // 2, sub.shape[0] // 2), (int(34 * s), int(7 * s)), 0, 0, 360, 255, -1, AA)
    sub[:] = (sub.astype(np.float32) * (1 - 0.18 * m[..., None] / 255)).astype(np.uint8)


# ------------------------------------------------------------------ backgrounds
def grad(top, bot):
    t = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    return np.broadcast_to((np.array(top) * (1 - t) + np.array(bot) * t), (H, W, 3)).astype(np.uint8).copy()


def bg_city(night=False):
    img = grad((70, 170, 240), (150, 215, 250)) if not night else grad((14, 22, 48), (34, 44, 82))
    rng = np.random.default_rng(4)
    pal = [(250, 215, 120), (250, 180, 160), (240, 240, 245), (250, 200, 215), (190, 220, 250), (250, 230, 150)]
    x = -20
    while x < W:
        w = rng.integers(110, 200); h = rng.integers(180, 480); c = pal[rng.integers(len(pal))]
        if night: c = tuple(int(v * 0.25) + 10 for v in c)
        rect(img, x, 780 - h, x + w, 780, c)
        for wy in range(780 - h + 30, 760, 56):
            for wx in range(x + 18, x + w - 30, 42):
                lit = rng.random() < (0.35 if night else 0.0)
                rect(img, wx, wy, wx + 20, wy + 26, (255, 220, 120) if lit else tuple(max(0, v - 25) for v in c))
        x += w + rng.integers(4, 30)
    rect(img, 0, 780, W, 800, (210, 210, 215) if not night else (60, 64, 80))
    rect(img, 0, 800, W, H, (150, 150, 160) if not night else (40, 42, 56))
    for xx in range(40, W, 220): rect(img, xx, 930, xx + 110, 942, (235, 235, 235) if not night else (90, 90, 100))
    if night: circle(img, (1640, 150), 60, (245, 240, 220))
    return img


def bg_office():
    img = grad((245, 242, 235), (238, 234, 226))
    rect(img, 0, 520, W, 820, (250, 250, 250))
    for x in range(0, W, 64): line(img, (x, 520), (x, 820), (225, 228, 232), 2)
    for y in range(520, 820, 64): line(img, (0, y), (W, y), (225, 228, 232), 2)
    rect(img, 0, 820, W, H, (205, 200, 195))
    for x in (260, 560, 860): rect(img, x, 120, x + 220, 360, (180, 220, 245)); rect(img, x, 120, x + 220, 360, (180, 220, 245))
    return img


def bg_spot(cx=960):
    img = grad((22, 28, 48), (30, 38, 62))
    cone = np.zeros((H, W), np.float32)
    pts = np.array([[cx - 100, 0], [cx + 100, 0], [cx + 290, 900], [cx - 290, 900]], np.int32)
    cv2.fillPoly(cone, [pts], 1.0, AA)
    cone = cv2.GaussianBlur(cone, (0, 0), 18)
    img = (img + cone[..., None] * np.array([70, 62, 30], np.float32) * 0.9).clip(0, 255).astype(np.uint8)
    rect(img, 0, 900, W, H, (26, 32, 52))
    m = np.zeros((H, W), np.float32); cv2.ellipse(m, (cx, 905), (330, 40), 0, 0, 360, 1.0, -1, AA)
    m = cv2.GaussianBlur(m, (0, 0), 12)
    return (img + m[..., None] * np.array([60, 55, 30], np.float32)).clip(0, 255).astype(np.uint8)


def bg_home():
    img = grad((250, 228, 196), (244, 214, 178))
    rect(img, 0, 820, W, H, (170, 120, 80))
    for x in range(0, W, 160): line(img, (x, 820), (x, H), (150, 100, 66), 3)
    rect(img, 1240, 170, 1640, 520, (120, 80, 50), r=8); rect(img, 1258, 188, 1622, 502, (150, 210, 240))
    line(img, (1440, 188), (1440, 502), (120, 80, 50), 10); line(img, (1258, 345), (1622, 345), (120, 80, 50), 10)
    rect(img, 200, 600, 640, 820, (200, 90, 70), r=26); rect(img, 180, 560, 260, 820, (180, 75, 60), r=20); rect(img, 580, 560, 660, 820, (180, 75, 60), r=20)
    rect(img, 820, 160, 1000, 380, (255, 250, 240), r=6); rect(img, 836, 176, 984, 300, (240, 200, 120))
    return img


def bg_shop():
    img = grad((100, 190, 245), (170, 220, 250))
    rect(img, 0, 800, W, H, (160, 160, 168)); rect(img, 0, 780, W, 800, (210, 210, 215))
    rect(img, 260, 250, 1660, 790, (252, 240, 215))
    for i in range(14):
        rect(img, 240 + i * 103, 210, 240 + (i + 1) * 103, 300, (214, 48, 49) if i % 2 == 0 else (255, 255, 255))
    for i in range(14): circle(img, (291 + i * 103, 300), 51, (214, 48, 49) if i % 2 == 0 else (255, 255, 255))
    for yy in (400, 520):
        rect(img, 340, yy, 1580, yy + 14, (150, 110, 70))
        for i in range(18):
            c = [(240, 120, 60), (90, 170, 90), (240, 200, 60), (120, 150, 230)][i % 4]
            rect(img, 360 + i * 68, yy - 56, 400 + i * 68, yy, c, r=6)
    rect(img, 300, 620, 1620, 790, (150, 105, 65)); rect(img, 290, 600, 1630, 630, (120, 80, 45))
    return img


def bg_board():
    img = grad((246, 246, 248), (236, 236, 240))
    rect(img, 0, 860, W, H, (200, 204, 212))
    line(img, (0, 860), (W, 860), (180, 40, 50), 6)
    rect(img, 230, 110, 1690, 760, (60, 70, 80), r=16); rect(img, 246, 126, 1674, 744, (40, 74, 62), r=10)
    return img


# ------------------------------------------------------------------ props
def money(img, x, y, n=1, s=1.0):
    """stack of n bundles, base at (x,y)."""
    for i in range(n):
        yy = y - i * 13 * s; dx = ((i * 37) % 9 - 4) * s
        rect(img, x - 44 * s + dx, yy - 13 * s, x + 44 * s + dx, yy, (60, 170, 80), r=3 * s)
        rect(img, x - 12 * s + dx, yy - 13 * s, x + 12 * s + dx, yy, (230, 215, 140))
        line(img, (x - 44 * s + dx, yy - 13 * s), (x + 44 * s + dx, yy - 13 * s), (120, 210, 130), 2)


def bag(img, x, y, s=1.0):
    ellipse(img, (x, y - 34 * s), (40 * s, 36 * s), 0, 0, 360, (160, 120, 70))
    poly(img, [(x - 14 * s, y - 66 * s), (x + 14 * s, y - 66 * s), (x + 20 * s, y - 80 * s), (x - 20 * s, y - 80 * s)], (140, 100, 55))
    t_ = text_img("₹", int(44 * s), (255, 230, 120))
    blit(img, t_, x, y - 34 * s)


def coin(img, x, y, r=16):
    circle(img, (x, y), r, (240, 190, 40)); circle(img, (x, y), r * 0.72, (250, 215, 80))
    blit(img, text_img("₹", int(r * 1.3), (190, 130, 20)), x, y - 1)


def arrow(img, a, b, col, th=8, t=0.0, dashed=True):
    if dashed:
        L = math.dist(a, b); n = int(L / 34)
        for i in range(n):
            u0 = ((i + t * 2) % n) / n; u1 = u0 + 18 / L
            if u1 > 0.94: continue
            line(img, (a[0] + (b[0] - a[0]) * u0, a[1] + (b[1] - a[1]) * u0), (a[0] + (b[0] - a[0]) * u1, a[1] + (b[1] - a[1]) * u1), col, th)
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    tip = b
    poly(img, [tip, (tip[0] - 30 * math.cos(ang - .45), tip[1] - 30 * math.sin(ang - .45)),
               (tip[0] - 30 * math.cos(ang + .45), tip[1] - 30 * math.sin(ang + .45))], col)


# ------------------------------------------------------------------ detailed props
def _txt(img, s, size, col, x, y, anchor="c", font=FB):
    blit(img, text_img(str(s), int(size), col, font=font), x, y, anchor=anchor)


def phone(img, x, y, t, title="FOOD APP", rows=(), head=(214, 48, 49), s=1.0, button="ORDER NOW"):
    w, h = 330 * s, 620 * s; x0, y0 = x - w / 2, y - h / 2
    rect(img, x0 - 4, y0 - 4, x0 + w + 4, y0 + h + 4, (20, 20, 24), r=44 * s)
    rect(img, x0 + 14 * s, y0 + 40 * s, x0 + w - 14 * s, y0 + h - 40 * s, (250, 250, 252), r=14 * s)
    rect(img, x0 + 14 * s, y0 + 40 * s, x0 + w - 14 * s, y0 + 120 * s, head, r=14 * s)
    rect(img, x0 + 14 * s, y0 + 100 * s, x0 + w - 14 * s, y0 + 120 * s, head)
    _txt(img, title, 30 * s, (255, 255, 255), x, y0 + 82 * s)
    rect(img, x - 40 * s, y0 + 16 * s, x + 40 * s, y0 + 26 * s, (60, 60, 66), r=5)
    yy = y0 + 160 * s
    for i, r_ in enumerate(rows):
        if t < 0.4 + i * 0.6: break
        name, val = (r_ + ["", ""])[:2] if isinstance(r_, list) else (str(r_), "")
        last = (i == len(rows) - 1 and len(rows) > 2)
        if last: line(img, (x0 + 34 * s, yy - 20 * s), (x0 + w - 34 * s, yy - 20 * s), (200, 200, 205), 2)
        col = (30, 30, 36) if not last else head
        _txt(img, name[:16], (21 if not last else 26) * s, col, x0 + 36 * s, yy, anchor="l", font=FB if last else FM)
        vi = text_img(str(val)[:9], int((23 if not last else 28) * s), col)
        blit(img, vi, x0 + w - 36 * s - vi[0].shape[1], yy, anchor="l")
        yy += 64 * s
    if rows and button and t > 0.4 + len(rows) * 0.6:
        rect(img, x0 + 40 * s, y0 + h - 130 * s, x0 + w - 40 * s, y0 + h - 70 * s, head, r=30 * s)
        _txt(img, button, 26 * s, (255, 255, 255), x, y0 + h - 100 * s)


def bill(img, x, y, t, rows=(), title="BILL"):
    w = 420; n = max(1, len(rows)); h = 150 + n * 62
    x0, y0 = x - w / 2, y - h / 2
    pts = [(x0, y0), (x0 + w, y0)]
    for i in range(15, -1, -1):
        pts.append((x0 + w * i / 15, y0 + h + (14 if i % 2 else 0)))
    poly(img, [(p[0] + 8, p[1] + 8) for p in pts], (0, 0, 0)) if False else None
    poly(img, pts, (255, 253, 245))
    _txt(img, title, 34, (40, 40, 48), x, y0 + 46)
    for k in range(0, int(w - 60), 18): line(img, (x0 + 30 + k, y0 + 84), (x0 + 40 + k, y0 + 84), (180, 180, 180), 2)
    yy = y0 + 124
    for i, r_ in enumerate(rows):
        if t < 0.3 + i * 0.7: break
        name, val = (list(r_) + ["", ""])[:2] if isinstance(r_, (list, tuple)) else (str(r_), "")
        last = i == len(rows) - 1 and len(rows) > 2
        col = (214, 48, 49) if last else (40, 40, 48)
        if last: line(img, (x0 + 30, yy - 28), (x0 + w - 30, yy - 28), (120, 120, 120), 2)
        _txt(img, name[:20], 28 if last else 26, col, x0 + 34, yy, anchor="l", font=FB if last else FM)
        vi = text_img(str(val)[:10], 30 if last else 27, col)
        blit(img, vi, x0 + w - 34 - vi[0].shape[1], yy, anchor="l")
        yy += 62


def biryani(img, x, y, s=1.0, t=0.0):
    ellipse(img, (x, y), (120 * s, 26 * s), 0, 0, 360, (210, 210, 220))           # plate
    ellipse(img, (x, y - 8 * s), (100 * s, 20 * s), 0, 0, 360, (240, 240, 245))
    ellipse(img, (x, y - 28 * s), (80 * s, 50 * s), 0, 180, 360, (245, 200, 90))     # rice mound
    for i in range(14):
        a = i * 0.9; r = 20 + (i * 13) % 55
        circle(img, (x + math.cos(a) * r * s, y - 30 * s - abs(math.sin(a)) * r * 0.55 * s), 5 * s, (250, 230, 150) if i % 3 else (230, 130, 50))
    ellipse(img, (x + 18 * s, y - 48 * s), (26 * s, 16 * s), -20, 0, 360, (160, 80, 40))   # chicken
    circle(img, (x - 30 * s, y - 40 * s), 7 * s, (60, 160, 70))
    for k in range(3):                                                             # steam
        ph = t * 1.5 + k * 2.1; yy = y - 90 * s - (ph % 1.5) * 50 * s; al = 1 - (ph % 1.5) / 1.5
        ellipse(img, (x - 30 * s + k * 30 * s + math.sin(ph * 3) * 8, yy), (8 * s, 14 * s), 0, 0, 360, tuple(int(240 * al + 80 * (1 - al)) for _ in range(3)), 3)


def bike(img, x, y, t, s=1.0, face=1, box_text="FOOD", box_col=(214, 48, 49), rider=None):
    ang = -t * 14 * face
    for wx in (x - 62 * s * face, x + 62 * s * face):
        circle(img, (wx, y - 28 * s), 28 * s, (30, 30, 34)); circle(img, (wx, y - 28 * s), 14 * s, (160, 160, 170))
        for k in range(3):
            a = ang + k * 2.094
            line(img, (wx, y - 28 * s), (wx + math.cos(a) * 14 * s, y - 28 * s + math.sin(a) * 14 * s), (60, 60, 66), 3)
    poly(img, [(x - 70 * s * face, y - 40 * s), (x + 50 * s * face, y - 40 * s), (x + 70 * s * face, y - 70 * s), (x - 30 * s * face, y - 78 * s)], (240, 120, 40))
    line(img, (x + 60 * s * face, y - 30 * s), (x + 75 * s * face, y - 100 * s), (40, 40, 46), 6 * s)
    line(img, (x + 75 * s * face, y - 100 * s), (x + 55 * s * face, y - 104 * s), (40, 40, 46), 6 * s)
    if rider is not None:
        rider.draw(img, x - 5 * s * face, y - 30 * s, 0.75 * s, t, mood="happy", arms="point", face=face)
        hx_, hy_ = x - 5 * s * face, y - 30 * s - 202 * 0.75 * s
        ellipse(img, (hx_, hy_ - 4), (46 * 0.75 * s, 44 * 0.75 * s), 0, 180, 360, box_col)   # helmet
    bx = x - 75 * s * face
    rect(img, bx - 48 * s, y - 190 * s, bx + 48 * s, y - 92 * s, box_col, r=8)
    _txt(img, box_text, 24 * s, (255, 255, 255), bx, y - 141 * s)


def chart(img, x, y, t, up=True, w=520, h=340, col=(30, 150, 80)):
    rect(img, x - w / 2, y - h / 2, x + w / 2, y + h / 2, (255, 255, 255), r=18)
    line(img, (x - w / 2 + 40, y + h / 2 - 40), (x + w / 2 - 30, y + h / 2 - 40), (90, 90, 100), 3)
    line(img, (x - w / 2 + 40, y + h / 2 - 40), (x - w / 2 + 40, y - h / 2 + 30), (90, 90, 100), 3)
    vals = [0.25, 0.35, 0.3, 0.5, 0.6, 0.78, 0.95] if up else [0.95, 0.8, 0.85, 0.6, 0.45, 0.3, 0.15]
    k = ease(min(1, t / 1.6)); bw = (w - 110) / len(vals)
    if not up: col = (214, 48, 49)
    pts = []
    for i, v in enumerate(vals):
        bh = (h - 100) * v * k; bx = x - w / 2 + 60 + i * bw
        rect(img, bx, y + h / 2 - 40 - bh, bx + bw * 0.62, y + h / 2 - 40, tuple(min(255, c_ + 60) for c_ in col), r=4)
        pts.append((bx + bw * 0.31, y + h / 2 - 40 - bh))
    for a, b in zip(pts, pts[1:]): line(img, a, b, col, 6)
    if pts: arrow(img, pts[-2], pts[-1], col, 6, dashed=False)


def coins_rain(img, t, n=16):
    for i in range(n):
        x = (i * 137) % W; sp = 300 + (i * 53) % 200
        yy = ((t * sp + i * 211) % (H + 200)) - 100
        if t > 0.2: coin(img, x, yy, 16 + (i % 3) * 3)


def laptop(img, x, y, t, txt="DASHBOARD"):
    rect(img, x - 190, y - 230, x + 190, y, (40, 44, 52), r=14); rect(img, x - 175, y - 215, x + 175, y - 15, (230, 240, 250), r=6)
    poly(img, [(x - 230, y), (x + 230, y), (x + 260, y + 26), (x - 260, y + 26)], (170, 175, 185))
    _txt(img, txt, 24, (40, 60, 120), x, y - 190)
    for i in range(6):
        hh = 30 + ((i * 37 + int(t * 2) * 11) % 90)
        rect(img, x - 140 + i * 48, y - 30 - hh, x - 108 + i * 48, y - 30, (70, 150, 230))


def map_route(img, x, y, t, w=560, h=380):
    rect(img, x - w / 2, y - h / 2, x + w / 2, y + h / 2, (225, 240, 220), r=20)
    for k in range(1, 4):
        line(img, (x - w / 2 + 10, y - h / 2 + k * h / 4), (x + w / 2 - 10, y - h / 2 + k * h / 4), (255, 255, 255), 14)
        line(img, (x - w / 2 + k * w / 4, y - h / 2 + 10), (x - w / 2 + k * w / 4, y + h / 2 - 10), (255, 255, 255), 14)
    a, b = (x - w / 2 + w / 4, y + h / 4), (x + w / 4, y - h / 4)
    path = [a, (a[0], b[1] + 0 if False else y - h / 4 + 0), b]
    path = [a, (a[0], y - h / 4), b]
    for p, q in zip(path, path[1:]): line(img, p, q, (214, 48, 49), 6)
    for pt, c_ in ((a, (214, 48, 49)), (b, (30, 150, 80))):
        circle(img, (pt[0], pt[1] - 22), 18, c_); poly(img, [(pt[0] - 14, pt[1] - 14), (pt[0] + 14, pt[1] - 14), pt], c_)
        circle(img, (pt[0], pt[1] - 22), 7, (255, 255, 255))
    u = (t * 0.25) % 1; L1 = abs(path[1][1] - path[0][1]); L2 = abs(path[2][0] - path[1][0]); d = u * (L1 + L2)
    p = (a[0], a[1] - d) if d < L1 else (a[0] + (d - L1), path[1][1])
    rect(img, p[0] - 16, p[1] - 12, p[0] + 16, p[1] + 12, (240, 120, 40), r=6)


def clock(img, x, y, t, r=60):
    circle(img, (x, y), r + 6, (60, 60, 70)); circle(img, (x, y), r, (255, 255, 255))
    for k in range(12):
        a = k * math.pi / 6; line(img, (x + math.cos(a) * r * 0.8, y + math.sin(a) * r * 0.8), (x + math.cos(a) * r * 0.92, y + math.sin(a) * r * 0.92), (60, 60, 70), 3)
    a = t * 0.8 - math.pi / 2; line(img, (x, y), (x + math.cos(a) * r * 0.8, y + math.sin(a) * r * 0.8), (214, 48, 49), 3)
    a = t * 0.07 - math.pi / 2; line(img, (x, y), (x + math.cos(a) * r * 0.55, y + math.sin(a) * r * 0.55), (40, 40, 48), 6)


def tower(img, x, y, label="HQ", col=(70, 110, 170)):
    rect(img, x - 150, y - 520, x + 150, y, col)
    for r_ in range(9):
        for c_ in range(4): rect(img, x - 120 + c_ * 64, y - 490 + r_ * 54, x - 82 + c_ * 64, y - 456 + r_ * 54, (190, 220, 250))
    blit(img, text_img(label, 40, (255, 255, 255), box=(214, 48, 49), radius=10), x, y - 560)


def kitchen(img, x, y, t):
    rect(img, x - 260, y - 120, x + 260, y, (150, 150, 160), r=8); rect(img, x - 270, y - 136, x + 270, y - 116, (110, 110, 120))
    for k, px in enumerate((x - 150, x + 20)):
        for f in range(5):
            fx = px + 20 + f * 18; fh = 18 + 8 * math.sin(t * 12 + f + k)
            poly(img, [(fx - 7, y - 136), (fx + 7, y - 136), (fx, y - 136 - fh)], (250, 150, 40))
        rect(img, px - 30, y - 240, px + 110, y - 140, (60, 60, 66), r=10); rect(img, px - 40, y - 250, px + 120, y - 232, (90, 90, 96), r=6)
        for s_ in range(2):
            ph = t * 1.2 + s_ + k; sy = y - 270 - (ph % 1.4) * 60
            ellipse(img, (px + 40 + math.sin(ph * 3) * 10, sy), (10, 16), 0, 0, 360, (235, 235, 240), 3)


PROPS = {"phone", "bill", "biryani", "bike", "chart_up", "chart_down", "coins", "laptop", "map", "clock", "tower",
         "kitchen", "money_bag", "cash"}


def ambient(img, bg, t):
    """small moving details so no scene is ever static."""
    if bg in ("city", "shop"):
        for i in range(3):                                   # drifting clouds
            cx = ((t * (14 + i * 6) + i * 700) % (W + 400)) - 200; cy = 90 + i * 60
            for dx, r in ((-50, 34), (0, 46), (50, 36)): circle(img, (cx + dx, cy), r, (255, 255, 255))
    if bg == "city":
        for i in range(2):                                   # cars passing behind
            per = 9 + i * 4; u = ((t + i * 5) % per) / per
            cx = -250 + u * (W + 500) if i == 0 else W + 250 - u * (W + 500)
            col = [(60, 120, 220), (230, 200, 60)][i]
            rect(img, cx - 90, 800, cx + 90, 850, col, r=14); rect(img, cx - 55, 772, cx + 50, 805, tuple(min(255, c + 40) for c in col), r=12)
            rect(img, cx - 45, 778, cx - 5, 800, (200, 230, 250), r=4); rect(img, cx + 5, 778, cx + 42, 800, (200, 230, 250), r=4)
            for wx in (cx - 55, cx + 55): circle(img, (wx, 852), 17, (30, 30, 34))
    if bg == "night":
        for i in range(40):
            sx, sy = (i * 211) % W, (i * 97) % 380 + 20
            if math.sin(t * 3 + i) > 0.2: circle(img, (sx, sy), 2 + (i % 3), (255, 255, 230))
    if bg in ("home", "office"):
        clock(img, 1100 if bg == "home" else 1830, 240 if bg == "home" else 150, t, 46)


# ------------------------------------------------------------------ premium finish (vignette + film grain)
_VIG = None; _GRAIN = None


def finish(img, f):
    """vignette + light film grain, done with fast OpenCV uint8 ops."""
    global _VIG, _GRAIN
    h, w = img.shape[:2]
    if _VIG is None or _VIG.shape[:2] != (h, w):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2))
        v = (np.clip(1.0 - 0.28 * np.clip(r - 0.45, 0, None) ** 1.6, 0.6, 1) * 255).astype(np.uint8)
        _VIG = cv2.merge([v, v, v])
        rng = np.random.default_rng(7); _GRAIN = []
        for _ in range(6):
            n = cv2.resize(rng.integers(-7, 8, (h // 2, w // 2)).astype(np.int16), (w, h), interpolation=cv2.INTER_NEAREST)
            pos = cv2.merge([np.clip(n, 0, 255).astype(np.uint8)] * 3); neg = cv2.merge([np.clip(-n, 0, 255).astype(np.uint8)] * 3)
            _GRAIN.append((pos, neg))
    out = cv2.multiply(img, _VIG, scale=1 / 255)
    pos, neg = _GRAIN[f % 6]
    return cv2.subtract(cv2.add(out, pos), neg)

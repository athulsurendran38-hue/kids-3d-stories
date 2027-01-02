"""Konafo.in daily 1-minute Short: its own script, the Gemini voice, hand-built vertical visuals,
and a different look (theme) every day so the channel never looks the same two days in a row.
Called from money_story.py on the days that are not long-video days."""
import datetime as dt, functools, json, math, os, re, subprocess
from pathlib import Path
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import stick as S
import money_story as M

W, H, FPS = 1080, 1920, 25
SHORT_PROMPT = """You write 1-minute YouTube Shorts in Malayalam for the channel Konafo.in, which reveals the hidden money and
systems behind everyday things that everyone sees but nobody thinks about. The viewer must feel "I never knew this!"

TOPIC: {topic}

FACTS you must use (do not contradict them; do not invent precise numbers that are not here):
{facts}

Write ONE Short of 110-140 Malayalam words (45-58 seconds when spoken), told as a tiny story with one person (Raju or
someone from Kerala) when it fits. Natural spoken Malayalam in Malayalam script; common English money words may stay in English.
Structure, as "beats":
1. "hook" (2 lines): line 1 (max 10 words) is a curiosity gap about something the viewer sees every day. Never a greeting.
2. "guess" (exactly 3 lines): ask the viewer to guess ("ഒന്ന് ഊഹിക്കൂ..."), a suspense line ("...? ...? അല്ല..."), then the
   shocking answer. The answer line has "big" = the answer (e.g. "₹1 LAKH CR").
3. one or two "fact" beats (2-3 lines each): the hidden system, step by step, with the key numbers.
4. "how" (optional, 2-3 lines): what the viewer can do or the final twist.
5. "end" (2 lines): one-line takeaway, then exactly: "ഇതുപോലുള്ള രഹസ്യങ്ങൾക്ക് കൊണാഫോ ഡോട്ട് ഇൻ ഫോളോ ചെയ്യൂ."
Every line: 5-14 words. Most lines have "label" (short English CAPS, max 30 letters) and many have "big" (max 12 letters:
a number like "₹4,00,000", "10 YEARS", or 1-2 words like "STILL YOURS"). Each beat may have ONE "visual":
 "coins" (a gold coin stack for an amount), "bars" (growth over time; give "bars": 2-5 items [label, amount-text, number]
 using real numbers from the facts), "transfer" (money moving; give "from" and "to", short English), "phone" (an app/website
 screen; give "phone": {{"title": "...", "rows": [[left, right], ...]}} max 4 rows, short English), or "none".

Return JSON only:
{{"title": "Malayalam title", "yt_title": "catchy Malayalam/English title with #Shorts (max 90 chars)",
"description": "2 lines + 4 hashtags", "tags": ["..."], "head": "ENGLISH TOPIC CAPS max 22 letters",
"beats": [{{"kind": "hook", "visual": "coins", "lines": [{{"text": "...", "label": "...", "big": "..."}}]}}]}}"""

THEMES = ["coins", "studio", "sunset", "night", "market", "ruby", "ocean"]


def pick_theme(seed):
    return THEMES[seed % len(THEMES)]


# ---------------------------------------------------------------- text + glow (fonts exist on the GitHub runner)
@functools.lru_cache(None)
def _font(fp, s): return ImageFont.truetype(fp, s)


PALETTES = {"gold": [(255, 236, 170), (255, 200, 70), (196, 128, 30)], "red": [(255, 170, 160), (255, 70, 70), (170, 20, 30)],
            "white": [(255, 255, 255), (235, 238, 245), (190, 196, 210)], "cyan": [(200, 250, 255), (70, 220, 255), (20, 120, 170)],
            "pink": [(255, 210, 240), (255, 110, 200), (170, 40, 130)], "mint": [(210, 255, 230), (90, 230, 170), (20, 130, 90)]}


@functools.lru_cache(None)
def metal(txt, size, pal="gold", glow=True):
    cols = PALETTES[pal]; f = _font(S.FB, size)
    tw = int(f.getlength(txt)); asc, desc = f.getmetrics(); pad = int(size * 0.5)
    w, h = tw + 2 * pad, asc + desc + 2 * pad
    mask = Image.new("L", (w, h), 0); ImageDraw.Draw(mask).text((pad, pad), txt, font=f, fill=255)
    ys = np.linspace(0, 1, h)[:, None]; top, mid, bot = [np.array(c, np.float32) for c in cols]
    g = np.where(ys < 0.5, top * (1 - ys * 2) + mid * ys * 2, mid * (1 - (ys - 0.5) * 2) + bot * (ys - 0.5) * 2)
    grad = np.broadcast_to(g[:, None, :], (h, w, 3)).astype(np.float32)
    m = np.asarray(mask, np.float32) / 255; out, a = grad, m
    if glow:
        gl = np.asarray(mask.filter(ImageFilter.GaussianBlur(size * 0.22)), np.float32) / 255 * 0.55
        gc = np.array(cols[1], np.float32)
        out = (grad * m[..., None] + gc * gl[..., None] * (1 - m[..., None])) / np.maximum(m + gl * (1 - m), 1e-3)[..., None]
        a = m + gl * (1 - m)
    return np.clip(out, 0, 255).astype(np.uint8), np.clip(a * 255, 0, 255).astype(np.uint8)


@functools.lru_cache(None)
def label(txt, size=30, col=(200, 205, 215), bold=False, track=6):
    f = _font(S.FB if bold else S.FM, size); ws = [f.getlength(c) for c in txt]
    tw = int(sum(ws) + track * max(0, len(txt) - 1)); asc, desc = f.getmetrics()
    im = Image.new("RGBA", (tw + 8, asc + desc + 8), (0, 0, 0, 0)); d = ImageDraw.Draw(im); x = 4
    for c, cw in zip(txt, ws): d.text((x, 4), c, font=f, fill=tuple(col) + (255,)); x += cw + track
    a = np.asarray(im); return a[..., :3].copy(), a[..., 3].copy()


@functools.lru_cache(None)
def mltxt(txt, size, col):
    rgb, a = S.text_img(txt, size, col, font=M.ml_font_path(), maxw=960)
    im = Image.fromarray(np.dstack([rgb, a]), "RGBA"); pad = 30
    big = Image.new("RGBA", (im.width + 2 * pad, im.height + 2 * pad), (0, 0, 0, 0))
    sh = Image.new("RGBA", big.size, (0, 0, 0, 0)); sh.paste((0, 0, 0, 200), (pad, pad + 4), im)
    big.alpha_composite(sh.filter(ImageFilter.GaussianBlur(9))); big.alpha_composite(im, (pad, pad))
    a = np.asarray(big); return a[..., :3].copy(), a[..., 3].copy()


def fit(txt, size, maxw=980, pal="gold"):
    """shrink a big word until it fits the phone width"""
    while size > 60:
        rgb, a = metal(txt, size, pal)
        if a.shape[1] <= maxw + size: return rgb, a
        size = int(size * 0.88)
    return metal(txt, size, pal)


# ---------------------------------------------------------------- motion helpers
def ease(x): x = min(1, max(0, x)); return 1 - (1 - x) ** 3


def back(x):
    x = min(1, max(0, x)); c = 1.9; return 1 + (c + 1) * (x - 1) ** 3 + c * (x - 1) ** 2


def shine(ov, age):
    if not (0 < age < 0.7): return ov
    rgb, a = ov; h, w = a.shape
    pos = (age / 0.7) * (w + h) - h
    xs = np.arange(w)[None, :] + np.arange(h)[:, None] * 0.5
    band = np.clip(1 - np.abs(xs - pos) / (w * 0.08), 0, 1)[..., None]
    return np.clip(rgb + band * 120, 0, 255).astype(np.uint8), a


def show(img, ov, x, y, t0, now, mode="rise", out=None):
    age = now - t0
    if age < 0: return
    k = 1.0
    if out is not None and now > out:
        k = 1 - ease((now - out) / 0.25)
        if k <= 0: return
    if mode == "slam":
        sc = 1 + 1.6 * (1 - ease(age / 0.22)); al = ease(age / 0.12); ov = shine(ov, age - 0.2)
    elif mode == "pop":
        sc = max(0.06, back(age / 0.45)); al = ease(age / 0.2); ov = shine(ov, age - 0.3)
    else:
        sc, al = 1.0, ease(age / 0.4); y = y + 50 * (1 - ease(age / 0.5))
    if sc < 0.06 or al * k <= 0.01: return
    S.blit(img, ov, x, y, scale=sc, alpha=al * k)


# ---------------------------------------------------------------- themes: backgrounds that move slowly
yy = xx = None


def _grid():
    global yy, xx
    if yy is None: yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)


_SPARK = np.random.default_rng(9).random((45, 3))
_CACHE = {}


def _glow_bg(base, glow, T, cx=540, cy=900, rx=620, ry=720):
    _grid()
    key = (base, glow, int(T * 2))                      # the glow drifts; recompute twice a second, in between reuse
    if key not in _CACHE:
        if len(_CACHE) > 4: _CACHE.clear()
        g = np.full((H, W, 3), base, np.float32) + np.exp(-(((xx - cx - 60 * math.sin(T * 0.3)) / rx) ** 2 + ((yy - cy) / ry) ** 2))[..., None] * np.array(glow, np.float32)
        _CACHE[key] = np.clip(g, 0, 255).astype(np.uint8)
    return _CACHE[key].copy()


def _sparkles(img, T, col):
    for px, py, sp in _SPARK:
        y = (py * H - T * (20 + 40 * sp)) % H; a = 0.5 + 0.5 * math.sin(T * 3 + px * 20)
        cv2.circle(img, (int(px * W), int(y)), int(1 + 2 * sp), tuple(int(c * a) for c in col), -1, cv2.LINE_AA)


def _blobs(base, blobs, T):
    _grid()
    key = (base, int(T * 2))
    if key not in _CACHE:
        if len(_CACHE) > 4: _CACHE.clear()
        img = np.full((H, W, 3), base, np.float32)
        for k, (c, x, y, r) in enumerate(blobs):
            x += 50 * math.sin(T * 0.35 + k); y += 50 * math.cos(T * 0.3 + k)
            m = np.exp(-(((xx - x) ** 2 + (yy - y) ** 2) / (2 * r * r)))[..., None]
            img = img * (1 - m * 0.8) + np.array(c, np.float32) * m * 0.8
        _CACHE[key] = np.clip(img, 0, 255).astype(np.uint8)
    return _CACHE[key].copy()


THEME_STYLE = {   # background, number palette, small-label colour, highlight colour, sparkle colour
    "coins": (lambda T: _glow_bg((14, 22, 40), (40, 60, 115), T), "gold", (200, 205, 215), (255, 200, 70), (220, 170, 60)),
    "studio": (lambda T: _glow_bg((12, 10, 26), (90, 40, 150), T, cy=700), "gold", (210, 205, 230), (255, 200, 70), (200, 150, 255)),
    "sunset": (lambda T: _blobs((60, 30, 90), [((255, 120, 90), 220, 480, 560), ((200, 70, 160), 900, 900, 600), ((255, 170, 80), 400, 1650, 620)], T),
               "white", (255, 220, 200), (255, 236, 160), (255, 220, 180)),
    "night": (lambda T: _glow_bg((8, 10, 24), (20, 50, 110), T, cy=1100), "cyan", (190, 210, 235), (120, 230, 255), (120, 200, 255)),
    "market": (lambda T: _glow_bg((4, 20, 18), (10, 90, 70), T), "mint", (190, 225, 215), (120, 255, 190), (120, 255, 190)),
    "ruby": (lambda T: _glow_bg((24, 6, 14), (130, 20, 50), T), "gold", (235, 200, 205), (255, 200, 90), (255, 150, 150)),
    "ocean": (lambda T: _blobs((8, 30, 60), [((20, 120, 170), 200, 500, 560), ((40, 80, 200), 900, 1000, 600), ((20, 160, 160), 450, 1700, 560)], T),
              "white", (200, 230, 245), (150, 240, 255), (160, 230, 255)),
}


# ---------------------------------------------------------------- props
def coin(img, x, y, w=80):
    cv2.ellipse(img, (x, y), (w, 22), 0, 0, 360, (200, 140, 30), -1, cv2.LINE_AA)
    cv2.ellipse(img, (x, y - 8), (w, 22), 0, 0, 360, (255, 200, 70), -1, cv2.LINE_AA)
    cv2.ellipse(img, (x, y - 8), (w, 22), 0, 0, 360, (170, 110, 20), 2, cv2.LINE_AA)
    cv2.ellipse(img, (x, y - 8), (int(w * 0.6), 12), 0, 0, 360, (235, 175, 50), 2, cv2.LINE_AA)


def stack(img, x, base, n, w=80):
    for i in range(int(n)): coin(img, x, base - i * 26, w)
    return base - int(n) * 26


def _num(s):
    m = re.findall(r"[\d,.]+", str(s))
    try: return float(m[0].replace(",", "")) if m else 0.0
    except ValueError: return 0.0


# ---------------------------------------------------------------- script
def _clean(sh):
    beats = []
    for b in sh.get("beats", []):
        lines = [{"text": M._s(l.get("text"), 300), "label": M._s(l.get("label"), 32).upper(), "big": M._s(l.get("big"), 14).upper()}
                 for l in b.get("lines", []) if M._s(l.get("text"), 300)]
        if not lines: continue
        v = b.get("visual") if b.get("visual") in ("coins", "bars", "transfer", "phone", "none") else "none"
        ph = b.get("phone") if isinstance(b.get("phone"), dict) else {}
        beats.append({"kind": b.get("kind") if b.get("kind") in ("hook", "guess", "fact", "how", "end") else "fact", "visual": v, "lines": lines,
                      "bars": [[M._s(x[0], 8), M._s(x[1], 14), _num(x[2] if len(x) > 2 else x[1])] for x in (b.get("bars") or []) if isinstance(x, list) and len(x) >= 2][:5],
                      "from": M._s(b.get("from"), 16).upper() or "YOU", "to": M._s(b.get("to"), 16).upper() or "THEM",
                      "phone": {"title": M._s(ph.get("title"), 14).upper() or "APP", "rows": [[M._s(r[0], 14), M._s(r[1] if len(r) > 1 else "", 12)]
                                                                                              for r in (ph.get("rows") or []) if isinstance(r, list)][:4]}})
    if len(beats) < 3: raise ValueError("short has too few beats")
    sh["beats"] = beats
    sh["head"] = M._s(sh.get("head"), 24).upper() or "KONAFO.IN"
    sh.setdefault("yt_title", sh.get("title", "") + " #Shorts")
    return sh


def write_short(topic, facts):
    body = {"contents": [{"role": "user", "parts": [{"text": SHORT_PROMPT.format(topic=topic, facts=facts[:9000])}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.9, "maxOutputTokens": 8000}}
    last = None
    for _ in range(3):
        try:
            model, text, _ = M.gemini_call(body)
            sh = _clean(json.loads(re.sub(r"^```(json)?|```$", "", text.strip()).strip()))
            words = sum(len(l["text"].split()) for b in sh["beats"] for l in b["lines"])
            M.log(f"short script by {model}: {sh.get('title')} ({words} words)")
            return sh
        except Exception as e:
            last = e; M.log("short script attempt failed:", e)
    raise SystemExit("Gemini could not write the Short: " + str(last))


# ---------------------------------------------------------------- timing + audio
def time_lines(sh, test):
    lines = [l for b in sh["beats"] for l in b["lines"]]
    if test:
        for l in lines: l["_dur"], l["_file"] = max(1.8, len(l["text"]) * 0.06), None
    else:
        M.gemini_voice(sh, lines)
    t = 0.3
    for b in sh["beats"]:
        b["_t0"] = max(0.0, t - 0.1)
        for l in b["lines"]: l["_t"] = t; t += l["_dur"] + 0.08
        b["_t1"] = t
    sh["_total"] = t + 0.7
    return lines


def make_audio(sh, path, seed):
    scenes = [{"bg": "spot", "type": "hook" if b["kind"] == "hook" else "talk", "_t0": b["_t0"], "_t1": b["_t1"],
               "lines": [{"label": l["label"] or l["big"], "_t": l["_t"]} for l in b["lines"]]} for b in sh["beats"]]
    items = [(l["_t"], l["_file"]) for b in sh["beats"] for l in b["lines"] if l.get("_file")]
    M.make_audio(scenes, items, sh["_total"], path, seed)


# ---------------------------------------------------------------- render
def _chunks(sh):
    out = []
    for b in sh["beats"]:
        for l in b["lines"]:
            words = l["text"].split(); groups = []
            while words:
                n = 3 if len(words) > 4 else len(words)
                groups.append(" ".join(words[:n])); words = words[n:]
            Ln = sum(len(g) for g in groups) or 1; x = l["_t"]
            for g in groups:
                d = l["_dur"] * len(g) / Ln; out.append((x, x + d, g)); x += d
    return out


def render(sh, theme, silent_mp4):
    oldW, oldH = S.W, S.H
    S.W, S.H = W, H
    try:
        _render(sh, theme, silent_mp4)
    finally:
        S.W, S.H = oldW, oldH


def _render(sh, theme, out):
    bgf, pal, small, hi, spark = THEME_STYLE[theme]
    raju = S.Guy((245, 245, 245), (40, 160, 150), skin=(200, 140, 100))
    chunks = _chunks(sh); total = sh["_total"]; beats = sh["beats"]
    impacts = []
    for b in beats:
        for i, l in enumerate(b["lines"]):
            if l["big"] and (b["kind"] == "guess" and i == len(b["lines"]) - 1): impacts.append((l["_t"], 28))
            elif l["big"] and i == 0 and b["kind"] != "hook": impacts.append((l["_t"], 10))

    def actor(img, x, T, mood, arms, s=0.95, y=1450):
        y0, y1, x0, x1 = y - 40, y + 50, max(0, x - 160), min(W, x + 160)
        sub = img[y0:y1, x0:x1]; sh_ = sub.copy()
        cv2.ellipse(sh_, (x - x0, 46), (int(120 * s), int(26 * s)), 0, 0, 360, (0, 0, 0), -1, cv2.LINE_AA)
        img[y0:y1, x0:x1] = cv2.addWeighted(sub, 0.6, sh_, 0.4, 0)
        raju.draw(img, x, y, s, T, mood=mood, arms=arms, talk=True)

    def frame(f):
        T = f / FPS
        bi = max([i for i, b in enumerate(beats) if T >= b["_t0"]] or [0]); b = beats[bi]
        img = np.ascontiguousarray(bgf(T)); _sparkles(img, T, spark)
        lines = b["lines"]; li = max([i for i, l in enumerate(lines) if T >= l["_t"]] or [0]); cur = lines[li]
        # the current label (small English line) + the latest big word of this beat
        labs = [l for l in lines[:li + 1] if l["label"]]
        bigs = [l for l in lines[:li + 1] if l["big"]]
        if b["kind"] == "guess":
            last = lines[-1]
            if T < last["_t"]:
                show(img, label(lines[0]["label"] or "CAN YOU GUESS?", 32, hi, True, 4), 540, 380, lines[0]["_t"], T)
                show(img, metal("?", 360, pal), 540, 760, lines[0]["_t"] + 0.3, T, "pop")
                if len(lines) > 1 and T > lines[1]["_t"]:
                    k = min(1, (T - lines[1]["_t"]) / max(0.6, lines[1]["_dur"]))
                    cv2.ellipse(img, (540, 760), (230, 230), -90, 0, int(360 * (1 - k)), hi, 12, cv2.LINE_AA)
                show(img, label("G U E S S !", 44, (255, 255, 255), True, 6), 540, 1060, lines[0]["_t"] + 0.7, T)
                actor(img, 540, T, "worried", "think", s=1.2)
            else:
                show(img, fit(last["big"] or "?", 190, pal=pal), 540, 560, last["_t"], T, "slam")
                if last["label"]: show(img, label(last["label"], 38, hi, True, 4), 540, 730, last["_t"] + 0.4, T)
                if b["visual"] == "coins": stack(img, 540, 1200, 12 * ease((T - last["_t"] - 0.3) / 0.8), 100)
                actor(img, 540 if b["visual"] != "coins" else 160, T, "shock", "scared", s=1.1 if b["visual"] != "coins" else 0.85)
        else:
            if labs: show(img, label(labs[-1]["label"], 32, hi, True, 6), 540, 380, labs[-1]["_t"], T)
            if bigs: show(img, fit(bigs[-1]["big"], 160, pal=pal), 540, 520, bigs[-1]["_t"], T, "pop" if len(bigs) == 1 else "slam")
            v = b["visual"]; t0 = b["_t0"]
            if v == "coins":
                top_amt = max([_num(l["big"]) for l in bigs] or [0])
                stack(img, 540, 1230, 14 * ease((T - t0 - 0.6) / 1.2), 95)
                actor(img, 170, T, "shock" if bigs else "happy", "scared" if bigs else "explain")
            elif v == "bars" and b["bars"]:
                mx = max(x[2] for x in b["bars"]) or 1; n = len(b["bars"]); gap = 880 / n
                for i, (lab, txt, val) in enumerate(b["bars"]):
                    x = int(100 + gap * (i + 0.5)); hgt = 24 * val / mx
                    shown = hgt * ease((T - t0 - 0.4 - i * 0.35) / 0.8)
                    top = stack(img, x, 1240, max(0, shown), int(min(80, gap * 0.42)))
                    show(img, label(lab, 34, small, True, 2), x, 1290, t0 + 0.4 + i * 0.35, T)
                    if shown > hgt - 0.5: show(img, label(txt, 26, hi, True, 1), x, top - 40, t0 + 0.9 + i * 0.35, T)
                actor(img, 90, T, "shock", "scared", s=0.75, y=1480)
            elif v == "transfer":
                left = 10 if T < t0 + 1.0 else max(0, 10 - int((T - t0 - 1.0) / 0.3)); right = 10 - left
                stack(img, 250, 1180, left, 90); stack(img, 830, 1180, right, 90)
                if 0 < left < 10 or (T - t0 - 1.0) % 0.3 < 0.3 and left > 0:
                    k = ((T - t0 - 1.0) / 0.3) % 1 if T > t0 + 1.0 else 0
                    if T > t0 + 1.0 and left > 0: coin(img, int(250 + 580 * k), int(1000 - 260 * math.sin(k * math.pi)), 60)
                show(img, label(b["from"], 34, (235, 238, 245), True, 6), 250, 1240, t0 + 0.3, T)
                show(img, label(b["to"], 34, hi, True, 6), 830, 1240, t0 + 0.6, T)
                actor(img, 540, T, "worried", "explain", s=0.8, y=1480)
            elif v == "phone":
                S.phone(img, 400, 990, T - t0, title=b["phone"]["title"], rows=b["phone"]["rows"] or [["", ""]],
                        head=(30, 60, 140), s=1.0, button="OPEN")
                actor(img, 860, T, "shock" if li > 0 else "worried", "point", s=0.9)
            else:
                end = b["kind"] == "end"
                if end and li == len(lines) - 1:
                    for i in range(14):
                        k = ((T - cur["_t"]) * 0.9 + i / 14) % 1; coin(img, int(80 + (i * 137) % 920), int(760 + k * 520), 40)
                actor(img, 540, T, "happy" if end else ("shock" if bigs else "happy"), "wave" if end else ("scared" if bigs else "explain"), s=1.15)
        for c0, c1, txt in chunks:
            if c0 <= T < c1 + 0.05:
                hotw = any(ch.isdigit() for ch in txt) or "₹" in txt
                show(img, mltxt(txt, 74, tuple(hi) if hotw else (255, 255, 255)), 540, 1665, c0, T, "rise"); break
        S.blit(img, label("K O N A F O . I N", 26, hi, False, 4), 540, 110)
        S.blit(img, label(sh["head"], 34, (235, 238, 245), True, 8), 540, 165)
        zoom = 1 + 0.03 * (T - b["_t0"]) / 12; dx = dy = 0
        for ti, st in impacts:
            a = T - ti
            if 0 <= a < 0.35:
                dx += st * math.sin(a * 90) * (1 - a / 0.35); dy += st * 0.6 * math.cos(a * 70) * (1 - a / 0.35); zoom += 0.04 * (1 - a / 0.35)
        for bb in beats[1:]:
            a = T - bb["_t0"]
            if -0.15 < a < 0.2: zoom += 0.08 * (1 - abs(a) / 0.2)
        if zoom > 1.0005 or dx or dy:
            M2 = cv2.getRotationMatrix2D((W / 2, H / 2), 0, zoom); M2[0, 2] += dx; M2[1, 2] += dy
            img = cv2.warpAffine(img, M2, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        for bb in beats[1:]:
            a = T - bb["_t0"]
            if -0.15 < a < 0.2: img = (img * (abs(a) / 0.2 if a > 0 else abs(a) / 0.15)).astype(np.uint8)
        img[H - 6:, :int(W * T / total)] = hi
        return S.finish(img, f)

    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "27", "-maxrate", "4000k", "-bufsize", "8000k", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    for f in range(int(total * FPS)): enc.stdin.write(frame(f).tobytes())
    enc.stdin.close(); enc.wait()


# ---------------------------------------------------------------- deliver
def deliver(sh, mp4, theme):
    chat = os.environ.get("TELEGRAM_CHAT_ID")
    if not chat or not os.environ.get("TELEGRAM_BOT_TOKEN"): M.log("Telegram secrets missing, not sending"); return
    cap = (f"📱 TODAY'S SHORT ({M.probe_dur(mp4):.0f} s, look: {theme})\n\n🎬 TITLE (copy):\n{sh.get('yt_title', '')}\n\n"
           f"📝 DESCRIPTION (copy):\n{sh.get('description', '')}\n\n🏷 TAGS: {', '.join(sh.get('tags', []))}")
    M.tg_video(mp4, cap, {"title_en": "Short " + M._s(sh.get("head"), 40), "title": sh.get("title", "")})
    src = sh.get("_sources") or []
    note = ("🔎 FACT CHECK before uploading:\n" + "\n".join(f"• {s}" for s in src)) if src else \
        "⚠️ FACT CHECK: Google Search was not available, check the main numbers before uploading."
    M.tg("sendMessage", {"chat_id": chat, "disable_web_page_preview": "true", "text": note[:4000]})
    M.log("Short sent to Telegram")


def daily_short(hist, test=False, story_file=""):
    stamp = dt.datetime.now(M.IST).strftime("%Y-%m-%d"); seed = int(dt.datetime.now(M.IST).strftime("%j"))
    theme = os.getenv("SHORT_THEME") or pick_theme(seed)
    if story_file:
        sh = _clean(json.loads(Path(story_file).read_text())); topic = sh.get("topic", sh.get("title"))
    else:
        topic = M.next_topic(hist); M.log("short topic:", topic)
        facts, sources, _ = M.research(topic)
        sh = write_short(topic, facts); sh["_sources"] = sources
    M.log("short look:", theme)
    time_lines(sh, test)
    M.WORK.mkdir(parents=True, exist_ok=True); M.OUT.mkdir(parents=True, exist_ok=True)
    wav, silent, mp4 = M.WORK / "short.wav", M.WORK / "short_silent.mp4", M.OUT / f"short-{stamp}.mp4"
    make_audio(sh, wav, seed)
    render(sh, theme, silent)
    M.mux(silent, wav, mp4)
    M.log(f"daily short: {M.probe_dur(mp4):.0f} s ->", mp4)
    if not test:
        deliver(sh, mp4, theme)
        hist.setdefault("titles", []).append(f"SHORT: {sh.get('title', '')}")
        hist.setdefault("done_topics", []).append(topic)
    return mp4

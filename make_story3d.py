#!/usr/bin/env python3
"""
3D Kids Stories (Malayalam): one new 3D cartoon Short every day, sent to Telegram.

Kunju (toddler) and Appu (baby elephant) act out a new moral story in their 3D garden.
Muthashi (grandma) narrates. Each one has a voice; mouths move with the voice.

  story  : Gemini API free tier writes script + acting directions (JSON)
  voices : Microsoft Edge Malayalam voices (edge-tts, free)
  3D     : r3d.c, our own CPU renderer (compiled automatically with gcc)
  output : vertical 1080x1920 Short under 1 minute, with captions, title and moral cards

Run:  python make_story3d.py            real run (GEMINI_API_KEY, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID)
      python make_story3d.py --test     offline: sample_story.json + silent voices
      python make_story3d.py --test --stills 1,5,9   only a sheet of still frames (quick check)
"""
import argparse
import asyncio
import datetime as dt
import glob
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from toon3d import PROPS, Scene, appu, kunju, world  # noqa: E402

OUT, WORK, HISTORY = ROOT / "output", ROOT / "output" / "work", ROOT / "history.json"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

RW, RH = 720, 1280            # 3D render size
W, H, FPS = 1080, 1920, 24    # final video
LEAD, PAUSE, TAIL, MAXLEN = 0.9, 0.25, 1.8, 57.0
YELLOW, WHITE, RED = (255, 214, 0), (255, 255, 255), (229, 40, 40)

GEMINI_MODELS = [m.strip() for m in os.getenv(
    "GEMINI_MODELS", "gemini-3.6-flash,gemini-3.8-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite").split(",") if m.strip()]
M_VOICE, F_VOICE = "ml-IN-MidhunNeural", "ml-IN-SobhanaNeural"
VOICE_MAP = {                 # voice, speed, pitch
    "narrator": (F_VOICE, "-4%", "-4Hz"),
    "kunju": (F_VOICE, "+10%", "+55Hz"),
    "appu": (M_VOICE, "+8%", "+40Hz"),
}
NAMES = {"narrator": "മുത്തശ്ശി", "kunju": "കുഞ്ഞു", "appu": "അപ്പു"}
COLORS = {"narrator": (150, 90, 200), "kunju": (235, 150, 0), "appu": (70, 110, 200)}

K_ACTIONS = ["idle", "talk", "jump", "cheer", "wave", "sad", "surprised", "point", "point_up", "laugh", "think",
             "pick", "hold_up", "give", "dance", "nod", "shake_head"]
A_ACTIONS = ["idle", "talk", "trumpet", "cheer", "sad", "surprised", "nod", "shake_head", "dance", "take"]
WIDE_K = {"jump", "cheer", "wave", "pick", "hold_up", "give", "dance", "surprised", "point_up"}
WIDE_A = {"trumpet", "cheer", "dance", "take"}

CAMS = {
    "wide": (0.15, 1.1, 5.8, 0.15, 0.85, 0.0, 34.0),
    "kunju": (-0.28, 0.78, 3.5, -0.42, 0.50, 0.0, 30.0),
    "appu": (0.85, 0.82, 4.5, 0.66, 0.54, 0.1, 30.0),
}
K_HOME, A_HOME = -0.4, 0.62
HANG = np.array([K_HOME, 1.72, 0.0])
GROUND_SPOT = np.array([0.12, 0.115, 0.55])


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-3000:], file=sys.stderr)
        raise RuntimeError("command failed: " + " ".join(map(str, cmd[:8])))
    return r.stdout


def probe_dur(path):
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)]).strip())


def ss(t, a, b):
    x = min(max((t - a) / (b - a), 0.0), 1.0)
    return x * x * (3 - 2 * x)


def bump(t, a, b):
    return math.sin(math.pi * min(max((t - a) / (b - a), 0.0), 1.0))


def lerp(a, b, u):
    return a + (b - a) * u


def ease_out_back(x):
    x = min(max(x, 0.0), 1.0)
    return 1 + 2.70158 * (x - 1) ** 3 + 1.70158 * (x - 1) ** 2


# ---------------------------------------------------------------- 1. story
PROMPT = """You write a daily 3D animated Malayalam Short (under 1 minute) for small kids (age 2-7).
Write a NEW, ORIGINAL, gentle, funny little story with a clear good moral.
No religion, politics, violence, brands or real people. Nothing scary.

CAST (only these):
  narrator - Muthashi (grandma), warm storyteller
  kunju    - Kunju, a cute curious toddler boy
  appu     - Appu, a kind baby elephant, Kunju's best friend
PLACE: always their sunny garden with a big mango tree, a white fence and flowers.
PROP (optional, one for the whole story): "mango", "ball", "balloon" or "none".
  prop_at = where it starts: "ground", "kunju" (in his hands), "appu" (on his trunk),
  or "tree" (mango only: it hangs high on the tree and FALLS when Appu does the action "trumpet").

Every line is spoken by one of the three, and says what each character DOES during that line:
  kunju actions: {k_actions}
     ("pick" = picks the prop up from the ground, "hold_up" = shows the prop high, "give" = gives the prop to Appu)
  appu actions: {a_actions}
     ("trumpet" = lifts trunk and calls loudly, "take" = takes the prop with his trunk)
Use lots of different actions so the video is lively. The one who speaks can also act.

RULES
- 9 to 11 lines. Whole story must be spoken in under 48 seconds: every line max 9 words.
- Very simple spoken Malayalam that small kids understand. Fun sounds are good (അയ്യോ!, ഹായ്!, ഹഹഹ!).
- Line 1: narrator, a curious hook that makes kids want to watch.
- Last line: narrator says the moral in one short sentence (start with "ഗുണപാഠം:").
- Narrator max 4 lines. Kunju and Appu call each other കുഞ്ഞൂ and അപ്പൂ.

Return ONLY JSON:
{{
 "title": "story title in Malayalam, max 24 characters",
 "moral": "the moral, one short Malayalam sentence",
 "yt_title": "Shorts title, Malayalam + few English words, max 70 chars, ends with #Shorts",
 "description": "2-3 line Malayalam description",
 "hashtags": ["10-12 hashtags like #MalayalamCartoon #KidsStories #3DCartoon #കുട്ടിക്കഥകൾ #Shorts"],
 "prop": "mango", "prop_at": "tree",
 "lines": [{{"who": "narrator", "text": "...", "kunju": "idle", "appu": "idle"}}]
}}

Stories already told (write something different):
{recent}
"""


def gemini_story(hist):
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("GEMINI_API_KEY is not set.")
    recent = "\n".join(f"- {t}" for t in hist.get("titles", [])[-40:]) or "- none"
    prompt = PROMPT.format(k_actions=", ".join(K_ACTIONS), a_actions=", ".join(A_ACTIONS), recent=recent)
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 1.0}}
    last = None
    for model in GEMINI_MODELS:
        for attempt in range(3):
            try:
                r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                                  json=body, timeout=240, headers={"x-goog-api-key": key})
                if r.status_code in (429, 500, 503):
                    last = f"{model}: HTTP {r.status_code}"
                    time.sleep(20 * (attempt + 1))
                    continue
                if r.status_code != 200:
                    last = f"{model}: HTTP {r.status_code} {r.text[:300]}"
                    break
                text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                story = json.loads(re.sub(r"^```(json)?|```$", "", text.strip()).strip())
                validate(story)
                log("story by", model, "-", story["title"])
                return story
            except Exception as e:
                last = f"{model}: {e}"
                time.sleep(5)
    raise SystemExit("Gemini failed: " + str(last))


def validate(st):
    assert st.get("title") and st.get("lines"), "story has no title or lines"
    lines = []
    for ln in st["lines"]:
        who = str(ln.get("who", "narrator")).lower().strip()
        who = who if who in VOICE_MAP else "narrator"
        text = str(ln.get("text", "")).strip()
        if not text:
            continue
        k = str(ln.get("kunju", "")).lower().strip()
        a = str(ln.get("appu", "")).lower().strip()
        lines.append({"who": who, "text": text,
                      "kunju": k if k in K_ACTIONS else ("talk" if who == "kunju" else "idle"),
                      "appu": a if a in A_ACTIONS else ("talk" if who == "appu" else "idle")})
    assert len(lines) >= 3, "too few lines"
    if lines[-1]["kunju"] in ("idle", "talk"):
        lines[-1]["kunju"] = "wave"
    if lines[-1]["appu"] in ("idle", "talk"):
        lines[-1]["appu"] = "cheer"
    st["lines"] = lines
    st["prop"] = st.get("prop") if st.get("prop") in PROPS else "none"
    at = st.get("prop_at", "ground")
    st["prop_at"] = at if at in ("ground", "kunju", "appu", "tree") else "ground"
    if st["prop_at"] == "tree" and st["prop"] != "mango":
        st["prop_at"] = "ground"
    st.setdefault("moral", lines[-1]["text"])
    st.setdefault("yt_title", st["title"] + " #Shorts")
    st.setdefault("hashtags", ["#MalayalamCartoon", "#KidsStories", "#3DCartoon", "#Shorts"])


# ---------------------------------------------------------------- 2. voices
async def _tts(text, mp3, voice, rate, pitch):
    import edge_tts
    try:
        comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch, boundary="WordBoundary")
    except TypeError:
        comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
    words = []
    with open(mp3, "wb") as f:
        async for ch in comm.stream():
            if ch["type"] == "audio":
                f.write(ch["data"])
            elif ch["type"] == "WordBoundary":
                words.append((ch["offset"] / 1e7, (ch["offset"] + ch["duration"]) / 1e7))
    return words


def tts(text, mp3, who, test=False, extra=0):
    voice, rate, pitch = VOICE_MAP[who]
    rate = f"{int(rate.strip('%+')) + extra:+d}%"
    bounds = []
    if test:
        secs = max(1.3, len(text) * 0.062 * (1 - extra / 100))
        run(["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono", "-t", f"{secs:.2f}", "-q:a", "9", str(mp3)])
    else:
        for attempt in range(4):
            try:
                bounds = asyncio.run(_tts(text, mp3, voice, rate, pitch))
                if mp3.stat().st_size > 1000:
                    break
            except Exception as e:
                log("tts retry", attempt, e)
            time.sleep(3 * (attempt + 1))
        else:
            raise RuntimeError("TTS failed: " + text[:40])
    dur = probe_dur(mp3)
    words = text.split()
    if bounds and len(bounds) == len(words):
        return dur, [(w, a, b) for w, (a, b) in zip(words, bounds)]
    a = bounds[0][0] if bounds else 0.08
    b = bounds[-1][1] if bounds else dur - 0.12
    total = sum(len(w) + 2 for w in words)
    timed, t = [], a
    for w in words:
        d = (b - a) * (len(w) + 2) / total
        timed.append((w, t, t + d))
        t += d
    return dur, timed


def build_timeline(lines, test=False, extra=0):
    segs, t = [], LEAD
    for n, ln in enumerate(lines):
        mp3 = WORK / f"v{n:02d}.mp3"
        dur, words = tts(ln["text"], mp3, ln["who"], test, extra)
        segs.append(dict(ln, mp3=mp3, start=t, speech=dur, end=t + dur + PAUSE,
                         words=[(w, t + a, t + b) for w, a, b in words]))
        t = segs[-1]["end"]
    return segs


def fit_timeline(story, test):
    lines, extra = story["lines"], 0
    segs = build_timeline(lines, test)
    for extra in (8, 16):
        if segs[-1]["end"] + TAIL <= MAXLEN:
            break
        log(f"{segs[-1]['end'] + TAIL:.1f}s is too long, speaking faster")
        segs = build_timeline(lines, test, extra)
    while segs[-1]["end"] + TAIL > MAXLEN and len(lines) > 5:
        lines.pop(len(lines) // 2)
        segs = build_timeline(lines, test, extra)
    return segs


def shot_for(i, seg, n):
    if i == 0 or i == n - 1 or seg["who"] == "narrator":
        return "wide"
    if seg["kunju"] in WIDE_K or seg["appu"] in WIDE_A:
        return "wide"
    return seg["who"]


# ---------------------------------------------------------------- 3. acting
K_BASE = dict(thighL=0, thighR=0, kneeL=0, kneeR=0, aLs=0, aLr=12, aLe=12, aRs=0, aRr=12, aRe=12, head_yaw=0, head_pitch=0,
              mouth=0, smile=0.7, brow=0, blink=0, jump=0, lean=0, yaw=32, x=K_HOME)
A_BASE = dict(yaw=-40, trunk=0.08, curl=0, ear=0, head_pitch=0, blink=0, jump=0, x=A_HOME)
CALM = {"idle", "talk", "sad", "nod", "shake_head", "laugh", "think", "surprised", "point", "point_up"}


def arms(P, L=None, R=None):
    if L:
        P["aLs"], P["aLr"], P["aLe"] = L
    if R:
        P["aRs"], P["aRr"], P["aRe"] = R


def kunju_act(act, u, speaking, holding):
    P = dict(K_BASE)
    P["head_yaw"] = -14 if speaking else 20
    P["lean"] = 1.5 * math.sin(u * 1.8)
    if act == "talk":
        arms(P, L=(28 + 14 * math.sin(u * 3.1), 18, 62), R=(8, 14, 20 + 10 * math.sin(u * 2.3)))
        P.update(brow=0.4, head_pitch=3 * math.sin(u * 2.7))
    elif act == "jump":
        q = (u % 0.85) / 0.85
        cr = bump(q, 0, 0.3) if q < 0.3 else bump(q, 0.8, 1.0) * 0.6
        air = ss(q, 0.2, 0.3) * (1 - ss(q, 0.7, 0.8))
        P.update(jump=0.34 * math.sin(math.pi * min(max((q - 0.22) / 0.56, 0), 1)), thighL=45 * cr + 22 * air,
                 thighR=45 * cr + 30 * air, kneeL=80 * cr + 45 * air, kneeR=80 * cr + 55 * air, head_pitch=30, brow=1,
                 mouth=0.4, lean=14 * cr)
        a = ss(q, 0.12, 0.3)
        arms(P, L=(lerp(40, 176, a), lerp(15, 38, a), lerp(30, 4, a)), R=(lerp(40, 176, a), lerp(15, 38, a), lerp(30, 4, a)))
    elif act == "cheer":
        hop = abs(math.sin(math.pi * u / 0.62))
        P.update(jump=0.2 * hop, smile=1, mouth=0.5 + 0.3 * hop, brow=1, head_pitch=6, thighL=18 * (1 - hop), thighR=18 * (1 - hop),
                 kneeL=34 * (1 - hop), kneeR=34 * (1 - hop), head_yaw=-10)
        arms(P, L=(176, 48, 4), R=(176, 44, 20 + 25 * math.sin(u * 12)))
    elif act == "wave":
        P.update(smile=1, mouth=0.4, brow=0.6, head_yaw=-16, head_pitch=4)
        arms(P, L=(176, 46, 22 + 26 * math.sin(u * 11)))
    elif act == "sad":
        P.update(head_pitch=-16, smile=-0.85, brow=-1, lean=9)
    elif act == "surprised":
        P.update(mouth=0.85, smile=-0.1, brow=1, jump=0.10 * bump(u, 0, 0.35), head_pitch=6)
        arms(P, L=(20, 62, 12), R=(20, 62, 12))
    elif act == "point":
        P.update(brow=0.6, head_yaw=24, mouth=0.3)
        arms(P, R=(12, 84, 2))
    elif act == "point_up":
        P.update(head_pitch=30, mouth=0.6, brow=1)
        arms(P, L=(172, 42, 5))
    elif act == "laugh":
        b = math.sin(u * 13)
        P.update(blink=1, smile=1, mouth=0.9, brow=1, head_pitch=10 + 5 * b, lean=-6 + 3 * b, jump=0.015 * abs(b))
        arms(P, L=(34, 18, 74), R=(34, 18, 74))
    elif act == "think":
        P.update(head_pitch=14, head_yaw=-4, brow=0.6, smile=0.1)
        arms(P, L=(46, 0, 124))
    elif act == "pick":
        b = bump(u, 0, 0.9)
        P.update(lean=58 * b, kneeL=42 * b, kneeR=42 * b, thighL=30 * b, thighR=30 * b, head_pitch=-12 * b, yaw=lerp(32, 20, b))
        arms(P, L=(55, 4, 12), R=(55, 4, 12))
    elif act == "hold_up":
        P.update(smile=1, mouth=0.5, brow=1, head_pitch=10, head_yaw=-12, jump=0.03 * abs(math.sin(u * 5)))
        arms(P, L=(176, 48, 4))
    elif act == "give":
        a = ss(u, 0, 0.5)
        P.update(yaw=lerp(32, 72, a), head_yaw=0, smile=1, lean=10 * a)
        arms(P, L=(72, 0, 14), R=(72, 0, 14))
    elif act == "dance":
        s = math.sin(u * 5.2)
        P.update(yaw=32 + 26 * s, jump=0.07 * abs(math.sin(u * 5.2)), smile=1, mouth=0.4, thighL=24 * max(0, s), kneeL=40 * max(0, s),
                 thighR=24 * max(0, -s), kneeR=40 * max(0, -s), head_yaw=-10 * s, lean=4 * s)
        arms(P, L=(120 + 50 * s, 40, 20), R=(120 - 50 * s, 40, 20))
    elif act == "nod":
        P.update(head_pitch=-11 * abs(math.sin(u * 5)), smile=0.9)
    elif act == "shake_head":
        P.update(head_yaw=24 * math.sin(u * 8), smile=-0.4, brow=-0.5)
    if holding and act in CALM:
        arms(P, L=(36, 4, 52), R=(36, 4, 52))
    return P


def appu_act(act, u, speaking, e):
    P = dict(A_BASE)
    if act == "talk":
        P.update(head_pitch=5 + 9 * e, trunk=0.14 + 0.22 * e, ear=10 * math.sin(u * 6), yaw=-28)
    elif act == "trumpet":
        a = ss(u, 0, 0.5)
        P.update(trunk=0.08 + 0.92 * a, head_pitch=22 * a, ear=22 * a * math.sin(u * 14), jump=0.05 * a * abs(math.sin(u * 9)))
    elif act == "cheer":
        hop = abs(math.sin(math.pi * u / 0.62))
        P.update(trunk=0.88 + 0.08 * math.sin(u * 6), head_pitch=14, ear=8 + 24 * math.sin(u * 10), jump=0.10 * hop, yaw=-30)
    elif act == "sad":
        P.update(head_pitch=-18, trunk=0.0, curl=-12, ear=-16)
    elif act == "surprised":
        P.update(head_pitch=12, ear=30, trunk=0.35, jump=0.08 * bump(u, 0, 0.35))
    elif act == "nod":
        P.update(head_pitch=-13 * abs(math.sin(u * 5)), ear=6)
    elif act == "shake_head":
        P.update(yaw=-40 + 12 * math.sin(u * 8), ear=14 * math.sin(u * 8))
    elif act == "dance":
        s = math.sin(u * 5.2)
        P.update(yaw=-40 + 20 * s, jump=0.06 * abs(s), trunk=0.5 + 0.35 * s, ear=22 * s, head_pitch=8)
    elif act == "take":
        P.update(trunk=0.45, head_pitch=4, yaw=-58)
    if speaking and act != "talk":
        P["head_pitch"] += 6 * e
        P["ear"] += 8 * math.sin(u * 6)
    return P


def blend(A, B, a):
    return {k: (B[k] if k == "blink" else A[k] + (B[k] - A[k]) * a) for k in B}


# ---------------------------------------------------------------- 4. overlay graphics
FONT_CANDIDATES = {
    "bold": ["fonts/*Malayalam*Bold*.ttf", "/usr/share/fonts/truetype/noto/NotoSansMalayalam-Black.ttf",
             "/usr/share/fonts/truetype/noto/NotoSansMalayalam-ExtraBold.ttf",
             "/usr/share/fonts/truetype/noto/NotoSansMalayalam-Bold.ttf", "/usr/share/fonts/**/*Malayalam*Bold*",
             "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf"],
}
_fonts, _cache, _sc = {}, {}, {}


def font(size):
    if size not in _fonts:
        for pat in FONT_CANDIDATES["bold"]:
            hits = sorted(glob.glob(pat if pat.startswith("/") else str(ROOT / pat), recursive=True))
            if hits:
                _fonts[size] = ImageFont.truetype(hits[0], size, layout_engine=ImageFont.Layout.RAQM)
                break
        else:
            raise SystemExit("No Malayalam font found (install fonts-noto-core).")
    return _fonts[size]


def text_sprite(text, size, fill=WHITE, stroke=0, stroke_fill=(0, 0, 0)):
    key = ("t", text, size, fill, stroke, stroke_fill)
    if key not in _cache:
        f = font(size)
        d = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        l, t, r, b = d.textbbox((0, 0), text, font=f, stroke_width=stroke)
        pad = 18 + stroke
        img = Image.new("RGBA", (r - l + 2 * pad, b - t + 2 * pad), (0, 0, 0, 0))
        sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).text((pad - l + 4, pad - t + 6), text, font=f, fill=(0, 0, 0, 150), stroke_width=stroke,
                                stroke_fill=(0, 0, 0, 150))
        img = Image.alpha_composite(img, sh.filter(ImageFilter.GaussianBlur(5)))
        ImageDraw.Draw(img).text((pad - l, pad - t), text, font=f, fill=fill, stroke_width=stroke, stroke_fill=stroke_fill)
        _cache[key] = img
    return _cache[key]


def wrap(text, size, max_w):
    d, f = ImageDraw.Draw(Image.new("RGBA", (1, 1))), font(size)
    lines, cur = [], ""
    for w in text.split():
        trial = (cur + " " + w).strip()
        if d.textlength(trial, font=f) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    return lines + ([cur] if cur else [])


def chip(text, bg, size, fg=WHITE):
    key = ("chip", text, bg, size, fg)
    if key not in _cache:
        f = font(size)
        d = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        l, t, r, b = d.textbbox((0, 0), text, font=f)
        w, h = r - l + int(size * 1.3), int(size * 1.7)
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dd = ImageDraw.Draw(img)
        dd.rounded_rectangle([0, 0, w - 1, h - 1], h // 2, fill=tuple(bg) + (240,), outline=(255, 255, 255, 235), width=max(2, size // 14))
        dd.text(((w - (r - l)) / 2 - l, (h - (b - t)) / 2 - t), text, font=f, fill=fg)
        _cache[key] = img
    return _cache[key]


CAP = 68


def caption_sprite(words, hi, who):
    key = ("cap", tuple(words), hi, who)
    if key not in _cache:
        f = font(CAP)
        d = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        sp = d.textlength(" ", font=f)
        widths = [d.textlength(w, font=f) for w in words]
        img = Image.new("RGBA", (int(sum(widths) + sp * (len(words) - 1)) + 60, int(CAP * 2.1)), (0, 0, 0, 0))
        dd = ImageDraw.Draw(img)
        x = 30
        for i, w in enumerate(words):
            dd.text((x, int(CAP * 0.35)), w, font=f, fill=YELLOW if i == hi else WHITE, stroke_width=8,
                    stroke_fill=COLORS[who] if i == hi else (20, 20, 30))
            x += widths[i] + sp
        _cache[key] = img
    return _cache[key]


def chunks_for(seg):
    d, f = ImageDraw.Draw(Image.new("RGBA", (1, 1))), font(CAP)
    out, cur = [], []
    for w in seg["words"]:
        trial = [x[0] for x in cur + [w]]
        if cur and (len(trial) > 3 or d.textlength(" ".join(trial), font=f) > 960):
            out.append(cur)
            cur = [w]
        else:
            cur.append(w)
    return out + ([cur] if cur else [])


def scaled(img, s):
    s = round(max(0.05, s), 2)
    if s == 1.0:
        return img
    key = (id(img), s)
    if key not in _sc:
        if len(_sc) > 2500:
            _sc.clear()
        _sc[key] = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.BILINEAR)
    return _sc[key]


def put(cv, img, x, y, center=False):
    if center:
        x, y = x - img.width // 2, y - img.height // 2
    x, y = int(x), int(y)
    l, t = max(0, -x), max(0, -y)
    r, b = min(img.width, W - x), min(img.height, H - y)
    if r <= l or b <= t:
        return
    if (l, t, r, b) != (0, 0, img.width, img.height):
        img = img.crop((l, t, r, b))
    cv.alpha_composite(img, (x + l, y + t))


def moral_panel(story):
    if "moral" not in _cache:
        pw, size = 940, 58
        lines = wrap(story.get("moral", ""), size, pw - 90)[:4]
        ph = 150 + len(lines) * 84 + 40
        pnl = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        d = ImageDraw.Draw(pnl)
        d.rounded_rectangle([0, 0, pw - 1, ph - 1], 44, fill=(255, 248, 225, 245), outline=(255, 170, 0, 255), width=10)
        hdr = text_sprite("ഗുണപാഠം", 76, fill=(229, 90, 0))
        pnl.alpha_composite(hdr, ((pw - hdr.width) // 2, 16))
        y = 140
        for ln in lines:
            s = text_sprite(ln, size, fill=(40, 30, 80))
            pnl.alpha_composite(s, ((pw - s.width) // 2, y))
            y += 84
        _cache["moral"] = pnl
    return _cache["moral"]


def loudness(wav, nframes):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(wav), "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
                         capture_output=True, check=True).stdout
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    hop = 16000 // FPS
    n = min(nframes, len(a) // hop)
    env = np.zeros(nframes, dtype=np.float32)
    if n:
        env[:n] = np.sqrt((a[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
        live = env[:n][env[:n] > 1e-4]
        if live.size:
            env = np.clip(env / np.percentile(live, 90), 0, 1)
    return env


# ---------------------------------------------------------------- 5. render
def build_renderer():
    exe, src = ROOT / "r3d", ROOT / "r3d.c"
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
        log("compiling 3D renderer")
        run(["gcc", "-O3", "-march=native", "-ffast-math", "-fopenmp", str(src), "-o", str(exe), "-lm"])
    return exe


def hdr(kind, n, cam):
    return np.array([kind, n, *cam], dtype=np.float32).tobytes()


class Stage:
    """Turns the story timeline into 3D scenes, frame by frame."""

    def __init__(self, story, segs, total, env):
        self.story, self.segs, self.total, self.env = story, segs, total, env
        self.use_env = env.max() > 0.05
        self.shots = [shot_for(i, s, len(segs)) for i, s in enumerate(segs)]
        self.prop = story["prop"]
        self.events, holder = [(-1.0, story["prop_at"], "set")], story["prop_at"]
        self.bonk = None
        if self.prop != "none":
            for s in segs:
                if holder == "tree" and s["appu"] == "trumpet":
                    self.events.append((s["start"] + 0.8, "kunju", "fall"))
                    self.bonk, holder = s["start"] + 1.25, "kunju"
                elif holder == "ground" and s["kunju"] == "pick":
                    self.events.append((s["start"] + 0.45, "kunju", "move"))
                    holder = "kunju"
                elif holder == "kunju" and s["kunju"] == "give":
                    self.events.append((s["start"] + 0.6, "appu", "move"))
                    holder = "appu"
                elif holder in ("kunju", "ground") and s["appu"] == "take":
                    self.events.append((s["start"] + 0.5, "appu", "move"))
                    holder = "appu"
        rng = np.random.default_rng(5)
        self.blinks = {c: np.cumsum(rng.uniform(2.0, 4.2, 40)) for c in ("k", "a")}

    def seg_at(self, t):
        cur = None
        for i, s in enumerate(self.segs):
            if s["start"] <= t:
                cur = i
        return cur

    def frame(self, t):
        segs, i = self.segs, self.seg_at(t)
        fi = min(len(self.env) - 1, int(t * FPS))
        e = float(self.env[fi]) if self.use_env else 0.0
        holder = [h for (tt, h, _) in self.events if tt <= t][-1]
        if i is None:
            KP, AP = kunju_act("idle", t, False, holder == "kunju"), appu_act("idle", t, False, 0)
            seg, speaking = None, None
        else:
            seg = segs[i]
            u = t - seg["start"]
            speaking = seg["who"] if t < seg["start"] + seg["speech"] else None
            if not self.use_env and speaking:
                e = 0.7 if any(a <= t < b for _, a, b in seg["words"]) and int(t * 14) % 5 < 3 else 0.1
            KP = kunju_act(seg["kunju"], u, speaking == "kunju", holder == "kunju")
            AP = appu_act(seg["appu"], u, speaking == "appu", e)
            if i > 0 and u < 0.3:
                p = segs[i - 1]
                a = ss(u, 0, 0.3)
                KP = blend(kunju_act(p["kunju"], t - p["start"], False, holder == "kunju"), KP, a)
                AP = blend(appu_act(p["appu"], t - p["start"], False, 0), AP, a)
            if speaking == "kunju":
                KP["mouth"] = max(KP["mouth"], 0.12 + 0.78 * e if e > 0.12 else 0.04)
        # Kunju walks in at the very start
        if t < 1.5:
            w = 1 - ss(t, 1.15, 1.5)
            s, c = math.sin(2 * math.pi * t * 1.9), math.cos(2 * math.pi * t * 1.9)
            KP.update(x=lerp(-1.75, K_HOME, min(1, t / 1.45)), yaw=lerp(90, KP["yaw"], ss(t, 1.0, 1.5)),
                      thighL=lerp(KP["thighL"], 30 * s, w), thighR=lerp(KP["thighR"], -30 * s, w),
                      kneeL=lerp(KP["kneeL"], 42 * max(0, -c), w), kneeR=lerp(KP["kneeR"], 42 * max(0, c), w),
                      aLs=lerp(KP["aLs"], -32 * s, w), aRs=lerp(KP["aRs"], 32 * s, w), head_yaw=lerp(KP["head_yaw"], -25, w))
        if self.bonk and self.bonk <= t < self.bonk + 0.5:
            b = bump(t, self.bonk, self.bonk + 0.5)
            KP.update(blink=1, head_pitch=KP["head_pitch"] - 16 * b, kneeL=KP["kneeL"] + 40 * b, kneeR=KP["kneeR"] + 40 * b,
                      thighL=KP["thighL"] + 22 * b, thighR=KP["thighR"] + 22 * b, mouth=0.8)
        if any(0 <= t - b < 0.13 for b in self.blinks["k"]):
            KP["blink"] = 1
        AP["trunk"] += 0.04 * math.sin(t * 1.7)
        AP["curl"] += 6 * math.sin(t * 2.3)
        AP["ear"] += 8 * math.sin(t * 2.4)
        AP["blink"] = 1 if any(0 <= t - b < 0.13 for b in self.blinks["a"]) else AP["blink"]

        S = Scene()
        kp = {k: KP[k] for k in ("thighL", "thighR", "kneeL", "kneeR", "head_yaw", "head_pitch", "mouth", "smile", "brow", "jump", "lean")}
        kp.update(blink=1 if KP["blink"] > 0.5 else 0, armL=(KP["aLs"], KP["aLr"], KP["aLe"]), armR=(KP["aRs"], KP["aRr"], KP["aRe"]))
        J = kunju(S, (KP["x"], 0, 0), KP["yaw"], kp)
        ap = {k: AP[k] for k in ("trunk", "curl", "ear", "head_pitch", "jump")}
        ap["blink"] = 1 if AP["blink"] > 0.5 else 0
        A = appu(S, (AP["x"], 0, 0.05), AP["yaw"], ap)
        if self.prop != "none":
            self.place_prop(S, t, J, A, seg)
        return S.data(), (self.shots[i] if i is not None else "wide")

    def spot(self, holder, J, A, seg):
        up = np.array([0, 1.0, 0])
        if holder == "tree":
            return HANG, HANG
        if holder == "ground":
            return GROUND_SPOT, GROUND_SPOT * np.array([1, 0, 1])
        if holder == "appu":
            return A["tip"] + up * 0.11, A["tip"]
        if seg and seg["kunju"] not in CALM:
            return J["hands"][0] + up * 0.11, J["hands"][0]
        mid = (J["hands"][0] + J["hands"][1]) / 2
        return mid + np.array([0, 0.09, 0.03]), mid

    def place_prop(self, S, t, J, A, seg):
        past = [ev for ev in self.events if ev[0] <= t]
        tt, holder, kind = past[-1]
        pos, anchor = self.spot(holder, J, A, seg)
        if kind == "fall":
            top = J["head_top"] + np.array([0, 0.07, 0])
            if t < tt + 0.45:
                q = (t - tt) / 0.45
                pos = HANG + (top - HANG) * q * q
            elif t < tt + 1.05:
                q = (t - tt - 0.45) / 0.6
                pos = top + (pos - top) * q + np.array([0, 0.30 * 4 * q * (1 - q), 0])
            anchor = pos
        elif kind == "move" and t < tt + 0.35 and len(past) > 1:
            q = ss(t, tt, tt + 0.35)
            p0, a0 = self.spot(past[-2][1], J, A, seg)
            pos = p0 + (pos - p0) * q + np.array([0, 0.12 * 4 * q * (1 - q), 0])
            anchor = a0 + (anchor - a0) * q
        elif holder == "tree":
            nxt = [ev for ev in self.events if ev[0] > t]
            if nxt and nxt[0][0] - t < 0.4:
                pos = pos + np.array([0.02 * math.sin((t - nxt[0][0]) * 34), 0, 0])
        if self.prop == "balloon":
            c = anchor + np.array([0.03 * math.sin(t * 1.6), 0.62, 0.0])
            PROPS["balloon"](S, c, anchor)
        else:
            PROPS[self.prop](S, pos)


def overlay(cv, story, segs, chunks, t, total):
    d = ImageDraw.Draw(cv)
    d.rectangle([0, 0, W, 10], fill=(255, 255, 255, 90))
    d.rectangle([0, 0, int(W * t / total), 10], fill=YELLOW + (255,))
    first, last = segs[0], segs[-1]
    if t < first["end"]:                                   # title card
        p = ease_out_back((t - 0.15) / 0.5) * (1 - ss(t, first["end"] - 0.25, first["end"]))
        if p > 0.02:
            put(cv, scaled(chip("ഇന്നത്തെ കഥ", RED, 46), p), W // 2, 250, center=True)
            for k, ln in enumerate(wrap(story["title"], 108, W * 0.88)[:2]):
                spr = text_sprite(ln, 108, fill=YELLOW, stroke=10, stroke_fill=(110, 40, 0))
                put(cv, scaled(spr, p * (1 + 0.02 * math.sin(t * 4))), W // 2, 390 + k * 130, center=True)
    if t >= last["start"]:                                 # moral card + follow button
        pnl = moral_panel(story)
        put(cv, scaled(pnl, ease_out_back((t - last["start"]) / 0.5)), W // 2, 520, center=True)
        if t > last["end"] - 0.2:
            pp = ease_out_back((t - last["end"] + 0.2) / 0.45)
            put(cv, scaled(chip("FOLLOW ചെയ്യൂ", RED, 58), pp * (1 + 0.06 * math.sin(t * 7))), W // 2, 520 + pnl.height / 2 + 80, center=True)
    g = next((s for s in segs if s["start"] <= t < s["end"]), None)
    if g and g["words"] and g is not last:                 # word-by-word captions
        ch = chunks[id(g)]
        ci = wi = 0
        for a, c in enumerate(ch):
            for b, w in enumerate(c):
                if w[1] <= t:
                    ci, wi = a, b
        if t >= ch[0][0][1] - 0.05:
            c = ch[ci]
            hi = wi if t < c[-1][2] + 0.05 else -1
            cap = caption_sprite([w[0] for w in c], hi, g["who"])
            cap = scaled(cap, 0.85 + 0.15 * ease_out_back((t - c[0][1]) / 0.14))
            put(cv, cap, W // 2, 1520, center=True)
            name = chip(NAMES[g["who"]], COLORS[g["who"]], 40)
            put(cv, name, W // 2 - name.width // 2, 1520 - cap.height // 2 - name.height + 14)


def render(story, test=False, stills=None):
    WORK.mkdir(parents=True, exist_ok=True)
    exe = build_renderer()
    segs = fit_timeline(story, test)
    total = segs[-1]["end"] + TAIL
    nframes = int(round(total * FPS))
    log(f"{len(segs)} lines, {total:.1f}s, {nframes} frames")

    parts, prev = [], 0.0
    for n, g in enumerate(segs):
        wav = WORK / f"v{n:02d}.wav"
        gap = int((g["start"] - prev) * 1000)
        run(["ffmpeg", "-y", "-i", str(g["mp3"]), "-af", f"adelay={gap}|{gap},apad,atrim=0:{g['end'] - prev:.3f}",
             "-ar", "44100", "-ac", "1", str(wav)])
        parts.append(wav)
        prev = g["end"]
    (WORK / "voice.txt").write_text("".join(f"file '{p.name}'\n" for p in parts))
    voice = WORK / "voice.wav"
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(WORK / "voice.txt"), "-c", "copy", str(voice)])

    stage = Stage(story, segs, total, loudness(voice, nframes))
    st = Scene()
    world(st)
    sd = st.data().tobytes()
    nstatic = len(st.rows)
    chunks = {id(g): chunks_for(g) for g in segs}
    r3d = subprocess.Popen([str(exe), str(RW), str(RH)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def shoot(t):
        data, shot = stage.frame(t)
        cam = CAMS[shot]
        r3d.stdin.write(hdr(0, nstatic, cam) + sd + hdr(1, len(data), cam) + data.tobytes())
        r3d.stdin.flush()
        raw = b""
        while len(raw) < RW * RH * 3:
            chunk = r3d.stdout.read(RW * RH * 3 - len(raw))
            if not chunk:
                raise RuntimeError("3D renderer stopped")
            raw += chunk
        cv = Image.frombytes("RGB", (RW, RH), raw).resize((W, H), Image.BICUBIC).convert("RGBA")
        overlay(cv, story, segs, chunks, t, total)
        return cv.convert("RGB")

    if stills:
        sheet = Image.new("RGB", (len(stills) * 360, 640))
        for k, t in enumerate(stills):
            sheet.paste(shoot(min(t, total - 0.05)).resize((360, 640)), (k * 360, 0))
        r3d.stdin.close()
        out = OUT / "stills.jpg"
        sheet.save(out, quality=90)
        return out, segs

    stamp = dt.datetime.now(IST).strftime("%Y-%m-%d")
    out = OUT / f"story3d-{stamp}.mp4"
    music = next(iter(sorted(glob.glob(str(ROOT / "music" / "*.mp3")))), None)
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0",
           "-i", str(voice)]
    if music:
        cmd += ["-stream_loop", "-1", "-i", music, "-filter_complex",
                f"[2:a]volume=0.10,afade=t=out:st={max(0, total - 2):.2f}:d=2[m];[1:a][m]amix=inputs=2:duration=first:normalize=0,apad[a]",
                "-map", "0:v", "-map", "[a]"]
    else:
        cmd += ["-af", "apad", "-map", "0:v", "-map", "1:a"]
    cmd += ["-t", f"{nframes / FPS:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out)]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    for fi in range(nframes):
        ff.stdin.write(shoot(fi / FPS).tobytes())
        if fi and fi % 120 == 0:
            el = time.time() - t0
            log(f"  frame {fi}/{nframes}, {el / fi:.2f}s per frame, about {el / fi * (nframes - fi) / 60:.0f} min left")
    r3d.stdin.close()
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    log(f"video ready: {out.name} ({probe_dur(out):.1f}s, {out.stat().st_size / 1e6:.1f} MB, {(time.time() - t0) / 60:.1f} min)")
    return out, segs


# ---------------------------------------------------------------- 6. telegram
def tg(method, data=None, files=None, timeout=300):
    r = requests.post(f"https://api.telegram.org/bot{os.environ.get('TELEGRAM_BOT_TOKEN')}/{method}", data=data, files=files, timeout=timeout)
    if not r.ok:
        log("telegram", method, r.status_code, r.text[:200])
    return r


def send(story, mp4):
    chat = os.environ.get("TELEGRAM_CHAT_ID")
    if not chat or not os.environ.get("TELEGRAM_BOT_TOKEN"):
        log("Telegram secrets missing, not sending")
        return
    with open(mp4, "rb") as f:
        r = tg("sendVideo", {"chat_id": chat, "caption": f"🎬 TITLE (copy):\n{story['yt_title']}"[:1000],
                             "supports_streaming": "true", "width": W, "height": H}, {"video": f})
    if not r.ok:
        with open(mp4, "rb") as f:
            tg("sendDocument", {"chat_id": chat, "caption": story["yt_title"][:1000]}, {"document": f})
    script = "\n".join(f"{NAMES[l['who']]}: {l['text']}" for l in story["lines"])
    text = (f"📝 DESCRIPTION (copy):\n{story.get('description', '')}\n\nഗുണപാഠം: {story.get('moral', '')}\n\n"
            f"{' '.join(story.get('hashtags', []))}\n\n📖 Script:\n{script}\n\n"
            "✅ On YouTube choose: Yes, it's made for kids.")
    tg("sendMessage", {"chat_id": chat, "text": text[:4000]})
    log("sent to Telegram")


def send_error(msg):
    chat = os.environ.get("TELEGRAM_CHAT_ID")
    if chat and os.environ.get("TELEGRAM_BOT_TOKEN"):
        try:
            tg("sendMessage", {"chat_id": chat, "text": "⚠️ Today's 3D story failed:\n" + msg[:3500]}, timeout=30)
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--stills", default="")
    ap.add_argument("--story", default="")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    try:
        hist = json.loads(HISTORY.read_text())
    except Exception:
        hist = {"titles": []}
    if args.story or args.test:
        story = json.loads(Path(args.story or ROOT / "sample_story.json").read_text())
        validate(story)
    else:
        story = gemini_story(hist)
    (OUT / "story.json").write_text(json.dumps(story, ensure_ascii=False, indent=1))
    stills = [float(x) for x in args.stills.split(",") if x] or None
    mp4, _ = render(story, args.test, stills)
    if not args.test and not stills:
        send(story, mp4)
        hist.setdefault("titles", []).append(f"{story['title']} ({story.get('moral', '')})")
        hist["titles"] = hist["titles"][-150:]
        HISTORY.write_text(json.dumps(hist, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        if e.code not in (0, None):
            send_error(str(e.code))
        raise
    except Exception as e:
        send_error(repr(e))
        raise

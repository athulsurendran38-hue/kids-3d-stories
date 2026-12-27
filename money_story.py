#!/usr/bin/env python3
"""
Money Katha: one new ~10 minute Malayalam money-story video every day, in flat stick-figure cartoon style. Free.

  1. Gemini (free tier) writes an original Malayalam money story (scam, business rise & fall, money trap...)
     as scenes built from ready-made cartoon layouts (talk, walk-in, queue, flow board, money counter, list...).
  2. Free Microsoft Malayalam voice reads it.
  3. Code draws the characters, places, labels and animation; adds captions, music and sound effects.
  4. Makes the long 16:9 video, a vertical Short from the opening, and a thumbnail.
  5. Long video goes to a GitHub Release (Telegram bots can't send files over 50 MB); you get the link,
     the Short, the thumbnail, title, description and tags on Telegram.

Run:  python money_story.py            real run (GEMINI_API_KEY, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, GH_TOKEN)
      python money_story.py --test     offline test with sample_money.json and silent voice
"""
import argparse, asyncio, datetime as dt, glob, json, math, os, random, re, subprocess, sys, time, wave
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

import stick
from stick import (mixed_len, mixed_metrics, draw_mixed, W, H, Guy, INK, FB, FM, blit, text_img, ease, pop, rect, line, circle, money, bag, coin, arrow, ambient,
                   bg_city, bg_office, bg_spot, bg_board, bg_home, bg_shop)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output_money"
WORK = OUT / "work"
HISTORY = ROOT / "money_history.json"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
FPS = 25
stick.FPS = FPS
SR = 44100
CHANNEL = os.getenv("CHANNEL_NAME", "MONEY KATHA").upper()
VOICE_ENGINE = os.getenv("VOICE_ENGINE", "gemini")          # gemini = natural AI storyteller voice, edge = old robotic voice
GEMINI_VOICE = os.getenv("GEMINI_VOICE", "Puck")               # try: Puck, Fenrir, Charon, Orus, Algenib, Iapetus
VOICE_STYLE = os.getenv("VOICE_STYLE", (
    "Energetic, friendly Malayalam YouTube storyteller, a young man in his late twenties. Natural and conversational, "
    "like telling an interesting true story to a friend. Lively pitch, excitement on surprising numbers, a short "
    "suspense pause before reveals, slightly faster than normal pace. Never robotic, never like a news reader."))
_STYLE_MODE = {}
TTS_MODELS = [m.strip() for m in os.getenv("GEMINI_TTS_MODELS", "").split(",") if m.strip()]
VOICE, RATE, PITCH = os.getenv("VOICE", "ml-IN-MidhunNeural"), os.getenv("VOICE_RATE", "+0%"), os.getenv("VOICE_PITCH", "+0Hz")
TEXT_MODELS = [m.strip() for m in os.getenv("GEMINI_MODELS", "").split(",") if m.strip()]
LINE_GAP, SCENE_GAP = 0.25, 0.55
RED, YEL, GRN, BLU, WHITE = (214, 48, 49), (255, 214, 64), (30, 150, 80), (40, 60, 120), (255, 255, 255)
OUTRO = "ഈ വീഡിയോ ഇഷ്ടപ്പെട്ടെങ്കിൽ ലൈക്ക് ചെയ്യൂ. അടുത്തത് ഏത് കമ്പനിയുടെ കഥ വേണം എന്ന് കമന്റ് ചെയ്യൂ. ഇതുപോലുള്ള വീഡിയോകൾക്കായി ചാനൽ സബ്സ്ക്രൈബ് ചെയ്യൂ."


_ti = text_img


def text_img(txt, size, col=(255, 255, 255), font=FB, **kw):
    """Same as stick.text_img, but switches to the Malayalam font when the text has Malayalam letters."""
    return _ti(str(txt), size, col, font=font, **kw)     # stick.text_img mixes Malayalam + English fonts per letter


def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


def run(cmd, env=None):
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        print(r.stderr[-3000:], file=sys.stderr)
        raise RuntimeError("command failed: " + " ".join(map(str, cmd[:6])))
    return r.stdout


def probe_dur(p):
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(p)]).strip())


# =========================================================== 1. story
TYPES = ["hook", "talk", "walk_in", "queue", "flow", "money", "compare", "list", "run_away"]
BGS = ["spot", "city", "night", "office", "board", "home", "shop"]
ROLES = ["hero", "villain", "friend", "woman", "elder"]

RESEARCH = """Research this topic for an Indian YouTube business explainer video, using Google Search:
TOPIC: {topic}

Write a FACT SHEET in English (plain text, not JSON), 25-40 bullet points:
- how the company / system actually makes money, step by step, with the main revenue streams
- real, recent numbers in ₹ (revenue, profit or loss, commission %, number of users/orders/stores, founding year) with the year of each number
- a simple per-unit example (e.g. where the money from one ₹300 order goes) using realistic numbers
- key turning points in its history, and any controversy only as reported by reliable news (say "reported" / "alleged" when not proven)
- 3 surprising facts that would make a viewer say "wow"
Only include facts you found or are sure of. Mark rough estimates with "approx"."""

PROMPT = """You are the head writer of a top Malayalam YouTube channel that explains how real businesses make money,
using simple animated stick-figure stories (like popular Hindi channels that explain business with cartoon characters).
Write ONE episode, about 10 minutes long when read aloud.

TOPIC: {topic}

FACTS you must use (and not contradict). Use numbers from here; do not invent new precise numbers:
{facts}

HOW TO TELL IT:
- A common Kerala person (e.g. Raju, a young guy in Kochi) uses the product/service; follow his money step by step
  (e.g. Raju orders a ₹300 biryani -> where every rupee goes). Real company names may be said and shown on signs/labels.
- Real founders/people may be named in narration, but never put words in a real person's mouth, never mock them,
  and describe controversies only as reported ("reported", "alleged"). The cartoon characters are generic.
- Scene 1 is a "hook": a surprising fact or question (e.g. "Zomato-ക്ക് ഒരു ഓർഡറിൽ നിന്ന് എത്ര കിട്ടും?").
- Then 3-4 parts, each starting with a new "chapter" (e.g. "PART 1 • THE ORDER", "PART 2 • THE COMMISSION").
- Explain each money stream with a "flow", "money" or "compare" scene. Use real ₹ numbers from the facts.
- Near the end: a "list" scene with the 3-4 main ways it earns or key lessons, then the last line asks viewers a question to comment.
- 26 to 34 scenes, each with 3 to 6 narration lines. Total narration 1300-1600 Malayalam words.
- Narration: natural spoken Malayalam (Malayalam script), friendly and curious, like explaining to a friend, short sentences
  (8-18 words). Common English business words (commission, delivery fee, profit, loss, app, order) may stay in English
  written in Malayalam script, like Malayalis really speak.

Each scene has a "type" (cartoon layout). Allowed types and their extra fields:
- "hook": big label, main character in a spotlight. fields: none extra.
- "talk": 1 or 2 characters talking/reacting. fields: "who": list of 1-2 cast ids.
- "walk_in": a character walks to a building/shop with a sign. fields: "who": [id], "sign": short English text (company or shop name).
- "queue": many customers line up and pay at a counter. fields: "who": [owner id], "sign".
- "flow": a board diagram A -> B -> C showing how money moves. fields: "from", "mid", "to" (short English, max 14 letters each).
- "money": a big amount changes from one value to another (growth, loss...). fields: "who": [id], "start": "₹300", "end": "₹45".
- "compare": two things side by side. fields: "left": {{"title": "RESTAURANT", "value": "₹225"}}, "right": {{...}}, "who": [id].
- "list": numbered points on screen. fields: "items": 3-4 short English points (max 30 letters each).
- "run_away": someone runs away at night with money, shop closed (only for fraud stories). fields: "who": [cheat id, victim id].
Allowed "bg" (background): spot, city, night, office, board, home, shop.

Each scene SHOULD add 1-2 "props" (detailed drawings) so the screen is rich, e.g.:
  {{"name": "phone", "title": "ZOMATO", "rows": [["Chicken Biryani", "₹300"], ["Delivery fee", "₹30"], ["TOTAL", "₹330"]]}}  (an app screen, max 5 rows, last row = total)
  {{"name": "bill", "title": "BILL", "rows": [[item, amount], ...]}}  (paper receipt)
  {{"name": "chart_up"}} / {{"name": "chart_down"}} (growth or loss chart), {{"name": "laptop", "text": "SALES"}},
  {{"name": "map"}} (delivery route), {{"name": "bike", "text": "FOOD"}} (delivery rider rides in), {{"name": "biryani"}} (plate of food),
  {{"name": "kitchen"}} (restaurant stoves), {{"name": "tower", "text": "SWIGGY"}} (company office building), {{"name": "clock"}},
  {{"name": "coins"}} (coins raining), {{"name": "cash"}} (cash stack), {{"name": "money_bag"}}.
  Use at most ONE of phone/bill/chart_up/chart_down/laptop/map per scene (they sit on the right side), and do not add them to
  "walk_in", "queue", "money", "compare" or "list" scenes (those already use the right side).
Each narration line may add an on-screen "label" (short English or ₹ number, max 18 letters, CAPITALS, e.g. "₹300 ORDER",
"25% COMMISSION", "₹40 FEE") and/or "sub" (smaller English text, max 26 letters). Use labels often for numbers and key words.
Each line may set "mood" for the main character: happy, sad, shock, worried, sly, angry; and "action": idle, wave, point,
explain, shrug, cheer, think, scared, facepalm, hold.

CAST: 2-4 generic characters with ids and roles. roles: hero (common man), villain (a cheat — only in fraud stories;
otherwise use it for a smart businessman/owner), friend, woman, elder. Give each a Malayalam name.

TITLE RULES (for clicks, but never a lie — the video must deliver what the title promises):
- Malayalam with the company name and key English words, 50-80 characters.
- Use a curiosity gap or a surprising number from the facts: "₹100-ൽ Zomato-ക്ക് ₹5.50 മാത്രം? 😳 | ...",
  "Jio ഫ്രീ ഡാറ്റ കൊടുത്തിട്ടും എങ്ങനെ കോടികൾ? 🤯", "നിങ്ങൾ അറിയാത്ത ... രഹസ്യം".
- No ALL-CAPS whole title, no fake claims, no words like "shocking" without a real fact behind it.

Reply with ONLY JSON:
{{"title": "Malayalam title", "title_en": "English title", "yt_title": "your best YouTube title (see TITLE RULES)",
"yt_titles": ["3 different title options following TITLE RULES"],
"description": "3-5 line Malayalam+English description with 5 hashtags", "tags": ["..."], "thumbnail_text": "max 3 English words in CAPS, e.g. ₹300 → ₹45?",
"thumb_lines": ["line 1: the shocking number or claim, max 14 characters, e.g. ₹100 → ₹5.50", "line 2: max 3 English words in CAPS that create curiosity, e.g. THE REAL TRUTH"],
"thumb_prop": "one of: money, phone, tower", "thumb_brand": "company name in CAPS for the phone/tower, max 10 letters",
"short_title": "title for the Short with #Shorts",
"cast": [{{"id": "raju", "name": "രാജു", "role": "hero"}}, ...],
"scenes": [{{"type": "hook", "bg": "spot", "chapter": "THE HOOK", "who": ["raju"], "props": [{{"name": "biryani"}}], "lines": [{{"text": "...", "label": "₹300 ORDER", "sub": "WHO GETS WHAT?", "mood": "shock", "action": "think"}}, ...]}}, ...]}}"""

AUTO_TOPIC = """Suggest ONE new topic for a Malayalam YouTube channel that explains how real companies or systems make money
(Indian, Kerala or global brands, apps, industries, rise-and-fall stories). It must not be one of these done topics:
{recent}
Reply with only the topic in one line, like: "Swiggy Instamart: how 10-minute delivery makes money (dark stores, ads, fees)"."""


def text_models(key):
    found = []
    try:
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models", params={"pageSize": 200},
                         headers={"x-goog-api-key": key}, timeout=60)
        for m in r.json().get("models", []):
            n = m.get("name", "").split("/")[-1]
            if "generateContent" in m.get("supportedGenerationMethods", []) and ("flash" in n or "pro" in n) \
                    and not any(x in n for x in ("image", "tts", "audio", "live", "embed", "vision")):
                found.append(n)
    except Exception as e:
        log("could not list models:", e)
    found.sort(key=lambda n: (("lite" in n), ("preview" in n or "exp" in n), ("pro" in n),
                              [-int(x) for x in re.findall(r"\d+", n)[:2]]))
    return (TEXT_MODELS + [m for m in found if m not in TEXT_MODELS])[:6] or ["gemini-2.5-flash"]


def gemini_call(body, timeout=400):
    key = os.environ.get("GEMINI_API_KEY")
    if not key: raise SystemExit("GEMINI_API_KEY is not set.")
    last = None
    for model in text_models(key):
        for attempt in range(3):
            try:
                r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                                  json=body, timeout=timeout, headers={"x-goog-api-key": key})
                if r.status_code in (429, 500, 503):
                    last = f"{model}: HTTP {r.status_code} {r.text[:150]}"; time.sleep(25 * (attempt + 1)); continue
                if r.status_code == 400 and "maxOutputTokens" in body.get("generationConfig", {}) and attempt == 0:
                    body["generationConfig"].pop("maxOutputTokens", None); continue
                if r.status_code != 200:
                    last = f"{model}: HTTP {r.status_code} {r.text[:200]}"; break
                cand = r.json()["candidates"][0]
                text = "".join(p_.get("text", "") for p_ in cand["content"]["parts"])
                if text.strip(): return model, text, cand
                last = f"{model}: empty reply"
            except Exception as e:
                last = f"{model}: {e}"; time.sleep(5)
    raise RuntimeError(str(last))


def next_topic(hist):
    topics = json.loads((ROOT / "topics.json").read_text()) if (ROOT / "topics.json").exists() else []
    done = hist.get("done_topics", [])
    for t in topics:
        if t not in done: return t
    recent = "\n".join(f"- {t}" for t in (done + hist.get("titles", []))[-80:])
    _, text, _ = gemini_call({"contents": [{"role": "user", "parts": [{"text": AUTO_TOPIC.format(recent=recent)}]}],
                              "generationConfig": {"temperature": 1.0}})
    return text.strip().strip('"').splitlines()[0][:200]


def research(topic):
    """Facts from Google Search (free grounding when the key allows it); falls back to Gemini's own knowledge."""
    body = {"contents": [{"role": "user", "parts": [{"text": RESEARCH.format(topic=topic)}]}], "tools": [{"google_search": {}}]}
    try:
        model, text, cand = gemini_call(body, timeout=300)
        src = []
        for ch in (cand.get("groundingMetadata") or {}).get("groundingChunks", []):
            w_ = ch.get("web") or {}
            if w_.get("uri"): src.append(f"{w_.get('title', '')}: {w_['uri']}")
        if src:
            log(f"facts from Google Search ({len(src)} sources) by {model}")
            return text, src[:8], True
        log("search returned no sources; facts from model knowledge")
        return text, [], False
    except Exception as e:
        log("Google Search research failed:", e)
    body.pop("tools")
    _, text, _ = gemini_call(body, timeout=300)
    return text, [], False


def gemini_story(hist):
    topic = next_topic(hist)
    log("topic:", topic)
    facts, sources, searched = research(topic)
    body = {"contents": [{"role": "user", "parts": [{"text": PROMPT.format(topic=topic, facts=facts[:12000])}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.9, "maxOutputTokens": 40000}}
    last = None
    for attempt in range(3):
        try:
            model, text, _ = gemini_call(body)
            story = json.loads(re.sub(r"^```(json)?|```$", "", text.strip()).strip())
            validate(story)
            words = sum(len(l["text"].split()) for s in story["scenes"] for l in s["lines"])
            if words < 700 and attempt < 2:
                last = f"story too short ({words} words)"; continue
            story["_topic"], story["_sources"], story["_searched"] = topic, sources, searched
            log(f"story by {model}: {story['title_en']} ({len(story['scenes'])} scenes, {words} words)")
            return story
        except Exception as e:
            last = e; log("story attempt failed:", e)
    raise SystemExit("Gemini could not write the story: " + str(last))


def _s(x, n): return str(x or "").strip()[:n]


def _props(raw):
    out = []
    for pr in (raw or [])[:3]:
        if isinstance(pr, str): pr = {"name": pr}
        if not isinstance(pr, dict) or pr.get("name") not in stick.PROPS: continue
        rows = []
        for r in (pr.get("rows") or [])[:6]:
            if isinstance(r, (list, tuple)): rows.append([_s(r[0], 18), _s(r[1] if len(r) > 1 else "", 10)])
            elif r: rows.append([_s(r, 18), ""])
        out.append({"name": pr["name"], "title": _s(pr.get("title"), 14).upper(), "text": _s(pr.get("text"), 12).upper(), "rows": rows})
    return out


PANELS = ("phone", "bill", "chart_up", "chart_down", "laptop", "map")


def draw_props(img, c):
    t = c.t
    for pr in c.sc.get("props", []):
        n = pr["name"]; k = pop((t - 0.3) / 0.4)
        if n in PANELS and k > 0:
            sub = img.copy() if k < 1 else None
            if n == "phone": stick.phone(img, 1460, 560, t, pr["title"] or "FOOD APP", pr["rows"])
            elif n == "bill": stick.bill(img, 1460, 520, t, pr["rows"], pr["title"] or "BILL")
            elif n == "chart_up": stick.chart(img, 1430, 520, t, True)
            elif n == "chart_down": stick.chart(img, 1430, 520, t, False)
            elif n == "laptop": stick.laptop(img, 1430, 720, t, pr["text"] or "DASHBOARD")
            elif n == "map": stick.map_route(img, 1430, 520, t)
            if sub is not None: img[:] = cv2.addWeighted(img, k, sub, 1 - k, 0)
        elif n == "bike":
            p = min(1, t / 2.5); x = -250 + (1250 + 250) * ease(p)
            stick.bike(img, x, 1010, t if p < 1 else 2.5, 1.1, 1, pr["text"] or "FOOD", rider=CROWD[2])
        elif n == "biryani": stick.biryani(img, 1250 if not _has_panel(c.sc) else 980, 880, 1.2, t)
        elif n == "kitchen": stick.kitchen(img, 1450, 900, t)
        elif n == "tower": stick.tower(img, 1650, 790, pr["text"] or "HQ")
        elif n == "clock": stick.clock(img, 1700, 200, t, 55)
        elif n == "coins": stick.coins_rain(img, t)
        elif n == "cash": money(img, 1250, 900, 6, 1.2)
        elif n == "money_bag": bag(img, 1250, 900, 1.4)


def _has_panel(sc): return any(p["name"] in PANELS + ("tower",) for p in sc.get("props", []))


def validate(st):
    cast = [c for c in st.get("cast", []) if c.get("id")][:5]
    if not cast: cast = [{"id": "hero", "name": "രാജു", "role": "hero"}]
    for c in cast:
        c["role"] = c.get("role") if c.get("role") in ROLES else "friend"
    if not any(c["role"] == "hero" for c in cast): cast[0]["role"] = "hero"
    st["cast"] = cast
    ids = [c["id"] for c in cast]
    hero = next(c["id"] for c in cast if c["role"] == "hero")
    villain = next((c["id"] for c in cast if c["role"] == "villain"), None)
    scenes = []
    for sc in st.get("scenes", []):
        lines = []
        for l in sc.get("lines", []):
            if not _s(l.get("text"), 600): continue
            lines.append({"text": _s(l["text"], 600), "label": _s(l.get("label"), 20).upper(), "sub": _s(l.get("sub"), 30),
                          "mood": l.get("mood") if l.get("mood") in ("happy", "sad", "shock", "worried", "sly", "angry") else None,
                          "action": l.get("action") if l.get("action") in stick.ARMS else None})
        if not lines: continue
        t = sc.get("type") if sc.get("type") in TYPES else "talk"
        who = [w for w in (sc.get("who") or []) if w in ids][:2] or [hero]
        if t == "run_away":
            who = [villain or who[0], hero] if (villain and villain != hero) else who
        bg = sc.get("bg") if sc.get("bg") in BGS else {"hook": "spot", "flow": "board", "list": "spot", "run_away": "night",
                                                       "queue": "city", "walk_in": "city"}.get(t, "city")
        if t in ("hook", "list"): bg = "spot"
        if t == "flow": bg = "board"
        if t == "run_away": bg = "night"
        scenes.append(dict(type=t, bg=bg, chapter=_s(sc.get("chapter"), 28).upper(), who=who, lines=lines,
                           sign=_s(sc.get("sign"), 18).upper() or "SHOP", frm=_s(sc.get("from"), 16).upper() or "NEW PEOPLE",
                           mid=_s(sc.get("mid"), 16).upper() or "BOSS", to=_s(sc.get("to"), 16).upper() or "OLD PEOPLE",
                           start=_s(sc.get("start"), 16) or "", end=_s(sc.get("end"), 16) or "",
                           left=sc.get("left") if isinstance(sc.get("left"), dict) else {"title": "OPTION A", "value": ""},
                           right=sc.get("right") if isinstance(sc.get("right"), dict) else {"title": "OPTION B", "value": ""},
                           items=[_s(i, 34) for i in (sc.get("items") or []) if _s(i, 34)][:4],
                           props=_props(sc.get("props"))))
    assert len(scenes) >= 6, "story has too few scenes"
    if scenes[0]["type"] != "hook": scenes[0]["type"], scenes[0]["bg"] = "hook", "spot"
    last = ""
    for sc in scenes:
        sc["chapter"] = sc["chapter"] or last; last = sc["chapter"]
    st["scenes"] = scenes
    st.setdefault("title_en", "Money story"); st.setdefault("title", st["title_en"])
    st["thumbnail_text"] = _s(st.get("thumbnail_text"), 22).upper() or scenes[0]["lines"][0]["label"] or "MONEY TRAP"
    st.setdefault("yt_title", st["title"]); st.setdefault("short_title", st["title"] + " #Shorts")
    st["yt_titles"] = [_s(t, 100) for t in (st.get("yt_titles") or []) if _s(t, 100)][:3] or [st["yt_title"]]
    st["thumb_lines"] = [_s(t, 18) for t in (st.get("thumb_lines") or []) if _s(t, 18)][:2]
    st["thumb_prop"] = st.get("thumb_prop") if st.get("thumb_prop") in ("money", "phone", "tower") else ""
    st["thumb_brand"] = _s(st.get("thumb_brand"), 12).upper()
    st.setdefault("description", ""); st.setdefault("tags", ["malayalam", "money", "finance malayalam", "scam"])


# =========================================================== 2. voice
async def _tts(text, mp3):
    import edge_tts
    try: comm = edge_tts.Communicate(text, VOICE, rate=RATE, pitch=PITCH, boundary="WordBoundary")
    except TypeError: comm = edge_tts.Communicate(text, VOICE, rate=RATE, pitch=PITCH)
    words = []
    with open(mp3, "wb") as f:
        async for ch in comm.stream():
            if ch["type"] == "audio": f.write(ch["data"])
            elif ch["type"] == "WordBoundary": words.append((ch["offset"] / 1e7, (ch["offset"] + ch["duration"]) / 1e7))
    return words


def tts(text, mp3, test=False):
    bounds = []
    if test:
        secs = max(1.8, len(text) * 0.065)
        run(["ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r={SR}:cl=mono", "-t", f"{secs:.2f}", "-q:a", "9", str(mp3)])
    else:
        for attempt in range(5):
            try:
                bounds = asyncio.run(_tts(text, mp3))
                if mp3.stat().st_size > 1000: break
            except Exception as e:
                log("voice retry", attempt, e)
            time.sleep(4 * (attempt + 1))
        else:
            raise RuntimeError("voice failed for: " + text[:40])
    dur = probe_dur(mp3)
    if bounds:                                    # trim the silence edge-tts adds at both ends
        a0, b0 = max(0.0, bounds[0][0] - 0.05), min(dur, bounds[-1][1] + 0.15)
        cut = mp3.with_name(mp3.stem + "_c.mp3")
        run(["ffmpeg", "-y", "-i", str(mp3), "-ss", f"{a0:.3f}", "-to", f"{b0:.3f}", "-q:a", "2", str(cut)])
        cut.replace(mp3); bounds = [(x - a0, y - a0) for x, y in bounds]; dur = probe_dur(mp3)
    words = text.split()
    if bounds and len(bounds) == len(words):
        return dur, [(w_, a, b) for w_, (a, b) in zip(words, bounds)]
    a, b = (bounds[0][0], bounds[-1][1]) if bounds else (0.05, dur - 0.1)
    tot = sum(len(w_) + 2 for w_ in words); timed, t = [], a
    for w_ in words:
        d = (b - a) * (len(w_) + 2) / tot; timed.append((w_, t, t + d)); t += d
    return dur, timed


# ---------- natural voice: Gemini TTS (whole story in a few requests, then cut back into lines)
class Quota(Exception): pass


def tts_models(key):
    found = []
    try:
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models", params={"pageSize": 200},
                         headers={"x-goog-api-key": key}, timeout=60)
        for m in r.json().get("models", []):
            n = m.get("name", "").split("/")[-1]
            if "tts" in n and "generateContent" in m.get("supportedGenerationMethods", []): found.append(n)
    except Exception as e:
        log("could not list TTS models:", e)
    found.sort(key=lambda n: (("lite" in n), ("preview" in n), [-int(x) for x in re.findall(r"\d+", n)[:2]]))
    return (TTS_MODELS + [m for m in found if m not in TTS_MODELS])[:4] or ["gemini-3.8-flash-tts", "gemini-2.5-flash-preview-tts"]


def _tts_body(text, mode):
    part = {"text": text}
    if mode == "meta": part["speechMetadata"] = {"style": VOICE_STYLE}
    elif mode == "prefix": part["text"] = f"Read the following in this style: {VOICE_STYLE}\n\n{text}"
    return {"contents": [{"role": "user", "parts": [part]}],
            "generationConfig": {"responseModalities": ["AUDIO"],
                                 "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": GEMINI_VOICE}}}}}


def gemini_say(text, key, model):
    # newer TTS models take the style as metadata (inline directions may be read aloud); older 2.5 models take a prefix
    modes = [_STYLE_MODE[model]] if model in _STYLE_MODE else (["meta", "prefix" if "2.5" in model else "plain", "plain"])
    for mode in dict.fromkeys(modes):
        for attempt in range(4):
            r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                              json=_tts_body(text, mode), timeout=600, headers={"x-goog-api-key": key})
            if r.status_code == 429:
                if "per day" in r.text.lower() or "limit: 0" in r.text or attempt == 3: raise Quota(r.text[:300])
                time.sleep(40 * (attempt + 1)); continue
            if r.status_code in (500, 503): time.sleep(20 * (attempt + 1)); continue
            if r.status_code == 200 and not (r.json().get("candidates") or [{}])[0].get("content", {}).get("parts"):
                log(f"  TTS reply had no audio (finish={(r.json().get('candidates') or [{}])[0].get('finishReason')}), retrying")
                time.sleep(8 * (attempt + 1)); continue
            break
        if r.status_code == 400 and mode != "plain":
            log(f"  TTS style mode '{mode}' not accepted by {model}, trying next"); continue
        if r.status_code != 200: raise RuntimeError(f"HTTP {r.status_code} {r.text[:300]}")
        _STYLE_MODE[model] = mode
        for part in ((r.json().get("candidates") or [{}])[0].get("content") or {}).get("parts", []):
            d = part.get("inlineData") or part.get("inline_data")
            if d and d.get("data"):
                import base64
                raw = base64.b64decode(d["data"]); mime = d.get("mimeType") or d.get("mime_type") or ""
                if raw[:4] == b"RIFF":
                    tmp = WORK / "_g.wav"; tmp.write_bytes(raw); src = ["-i", str(tmp)]
                else:
                    rate = int((re.findall(r"rate=(\d+)", mime) or ["24000"])[0])
                    tmp = WORK / "_g.pcm"; tmp.write_bytes(raw); src = ["-f", "s16le", "-ar", str(rate), "-ac", "1", "-i", str(tmp)]
                out = subprocess.run(["ffmpeg", "-v", "error", *src, "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
                                     capture_output=True, check=True).stdout
                return np.frombuffer(out, np.int16).astype(np.float32) / 32768.0
        raise RuntimeError("no audio in reply")
    raise RuntimeError("TTS failed for all style modes")


def _pauses(x):
    fr = int(SR * 0.02); n = len(x) // fr
    e = np.sqrt((x[:n * fr].reshape(n, fr) ** 2).mean(1) + 1e-12)
    th = max(1e-4, np.percentile(e, 95) * 0.06)
    quiet = e < th; out, i = [], 0
    while i < n:
        if quiet[i]:
            j = i
            while j < n and quiet[j]: j += 1
            if (j - i) * 0.02 >= 0.16: out.append(((i + j) / 2 * 0.02, (j - i) * 0.02))
            i = j
        else: i += 1
    return out, e, th


def _trim(seg):
    fr = int(SR * 0.02); n = len(seg) // fr
    if n < 3: return seg
    e = np.sqrt((seg[:n * fr].reshape(n, fr) ** 2).mean(1)); th = max(1e-4, e.max() * 0.04)
    idx = np.where(e > th)[0]
    if not len(idx): return seg
    a = max(0, (idx[0] - 2) * fr); b = min(len(seg), (idx[-1] + 4) * fr)
    return seg[a:b]


def split_lines(x, texts):
    """cut one long recording into len(texts) parts at the pauses closest to where each line should end."""
    pauses, _, _ = _pauses(x)
    total = len(x) / SR; chars = [max(1, len(t)) for t in texts]; per = total / sum(chars)
    cuts, pos = [], 0.0
    for k in range(len(texts) - 1):
        want = pos + chars[k] * per
        cand = [p for p in pauses if pos + 0.4 < p[0] < total - 0.3]
        win = max(1.2, chars[k] * per * 0.35)
        near = [p for p in cand if abs(p[0] - want) < win]
        cut = min(near, key=lambda p: abs(p[0] - want) - 0.4 * p[1])[0] if near else want
        cuts.append(cut); pos = cut
        rest = total - pos; per = rest / max(1, sum(chars[k + 1:]))
    edges = [0.0] + cuts + [total]
    return [_trim(x[int(edges[i] * SR):int(edges[i + 1] * SR)]) for i in range(len(texts))]


def gemini_voice(story, lines):
    """lines: list of dicts with 'text'. Fills _dur, _words, _file. Returns model name used."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key: raise RuntimeError("no GEMINI_API_KEY")
    chunks, cur, n = [], [], 0
    for l in lines:
        if cur and (n + len(l["text"]) > 1700 or l.get("_brk")): chunks.append(cur); cur, n = [], 0
        cur.append(l); n += len(l["text"])
    if cur: chunks.append(cur)
    last_err = None
    for model in tts_models(key):
        try:
            for ci, ch in enumerate(chunks):
                if all("_dur" in l for l in ch): continue
                x = gemini_say("\n\n".join(l["text"] for l in ch), key, model)
                parts = split_lines(x, [l["text"] for l in ch])
                for li, (l, seg) in enumerate(zip(ch, parts)):
                    f = WORK / f"g{ci:02d}_{li:02d}.wav"; write_wav(f, seg)
                    d = len(seg) / SR; words = l["text"].split(); tot = sum(len(w_) + 2 for w_ in words); t = 0.05
                    timed = []
                    for w_ in words:
                        dd = (d - 0.15) * (len(w_) + 2) / tot; timed.append((w_, t, t + dd)); t += dd
                    l["_dur"], l["_words"], l["_file"] = d, timed, f
                log(f"  natural voice part {ci + 1}/{len(chunks)} done")
            return model
        except Quota as e:
            last_err = e; log(f"TTS model {model}: no free quota ({str(e)[:120]})")
        except Exception as e:
            last_err = e; log(f"TTS model {model} failed: {e}")
        for l in lines:
            for k in ("_dur", "_words", "_file"): l.pop(k, None)
    raise RuntimeError(f"natural voice not available: {last_err}")


def voice_all(story, test):
    """Try the natural Gemini voice for the whole story; fall back to the Microsoft voice."""
    story["_voice"] = "Microsoft Malayalam voice"
    if test or VOICE_ENGINE != "gemini": return
    lines = []
    for sc in story["scenes"]:
        for i, l in enumerate(sc["lines"]):
            l["_brk"] = False; lines.append(l)
    outro = {"text": OUTRO}; lines.append(outro)
    try:
        model = gemini_voice(story, lines)
        story["_outro"] = (outro["_dur"], outro["_words"], outro["_file"])
        story["_voice"] = f"Gemini natural voice ({model}, {GEMINI_VOICE})"
    except Exception as e:
        if os.getenv("ALLOW_MS_VOICE", "0") != "1":
            raise RuntimeError("Google voice (" + GEMINI_VOICE + ") is not available right now, so no video was made "
                               "(the robotic Microsoft voice is switched off). Today's free voice limit is probably used up; "
                               "it resets daily around 1:30 PM India time.\n\nDetail: " + str(e)[:400])
        log("natural voice failed, using Microsoft voice:", e)
    log("voice:", story["_voice"])


# =========================================================== 3. captions (Malayalam font)
ML_FONTS = ["fonts/*Malayalam*Bold*.ttf", "/usr/share/fonts/truetype/noto/NotoSansMalayalam-Bold.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansMalayalam*Bold*.ttf", "/usr/share/fonts/**/*Malayalam*Bold*",
            "/usr/share/fonts/**/*Malayalam*"]
_ml = None


def ml_font_path():
    global _ml
    if _ml is None:
        import stick as _st
        log("Malayalam font:", _st.ML or "NOT FOUND (captions will break)"); _ml = FB
    return _ml      # base font; Malayalam letters are switched to the Malayalam font letter by letter


def caption_chunks(words, size, max_w=1500, max_words=9):
    out, cur = [], []
    for w_ in words:
        trial = " ".join(x[0] for x in cur + [w_])
        if cur and (len(cur) >= max_words or mixed_len(trial, size) > max_w): out.append(cur); cur = [w_]
        else: cur.append(w_)
    return out + ([cur] if cur else [])


def caption_img(txt, size):
    return text_img(txt, size, WHITE, font=ml_font_path(), box=(16, 16, 24, 205), radius=18, pad=(28, 14))


# =========================================================== 4. cast + scene layouts
LOOKS = {"hero": dict(shirt=(245, 245, 245), pants=(40, 160, 150), skin=(200, 140, 100)),
         "villain": dict(shirt=None, pants=(40, 40, 50), suit=(45, 50, 70), glasses=True, tie=(210, 40, 50), skin=(222, 170, 130)),
         "friend": dict(shirt=(214, 70, 60), pants=(50, 50, 70), mustache=True, skin=(176, 118, 80)),
         "woman": dict(shirt=(240, 140, 60), pants=(240, 140, 60), female=True, skin=(214, 160, 120)),
         "elder": dict(shirt=(250, 250, 250), pants=(250, 250, 250), white_hair=True, mustache=True, glasses=True, skin=(190, 132, 95))}
CROWD = [Guy(c, (40, 60, 120), skin=sk) for c, sk in zip( ((70, 120, 230), (60, 110, 215), (80, 130, 240), (65, 115, 225), (75, 125, 235), (90, 140, 245)),
                   ((200, 140, 100), (176, 118, 80), (222, 170, 130), (190, 132, 95), (214, 160, 120), (168, 110, 75)))]


def make_cast(story):
    cast, used = {}, {}
    for c in story["cast"]:
        look = dict(LOOKS[c["role"]])
        n = used.get(c["role"], 0); used[c["role"]] = n + 1
        if n:  # second character with same role: change colours
            if look.get("suit"): look["suit"] = (90, 40, 60)
            elif look.get("shirt"): look["shirt"] = (120, 90, 200) if not look.get("female") else (60, 170, 120)
            if look.get("female"): look["pants"] = look["shirt"]
        cast[c["id"]] = Guy(look.pop("shirt"), look.pop("pants"), **look)
    return cast


BACKS = {}


def back(name):
    if name not in BACKS:
        BACKS[name] = {"spot": bg_spot, "city": bg_city, "night": lambda: bg_city(night=True), "office": bg_office,
                       "board": bg_board, "home": bg_home, "shop": bg_shop, "spotL": lambda: bg_spot(560)}[name]()
    return BACKS[name]


class Ctx:
    """What a layout needs at time t of a scene."""
    def __init__(self, sc, t, li, lt, speaking, cast, line, dur):
        self.sc, self.t, self.li, self.lt, self.speaking, self.cast, self.line, self.dur = sc, t, li, lt, speaking, cast, line, dur

    def mood(self, default="happy"): return self.line.get("mood") or default
    def act(self, default="idle"): return self.line.get("action") or default


def labels(img, c, x, y):
    """the current line's label (+sub) pops in at the line start and stays until the next label."""
    lab = None
    for i in range(c.li, -1, -1):
        l = c.sc["lines"][i]
        if l["label"] or l["sub"]: lab = (i, l); break
    if not lab: return
    i, l = lab; age = c.t - c.sc["_starts"][i]
    if _has_panel(c.sc) and x > 1000: x, y = 760, 250
    if l["label"]:
        col = RED if any(k in l["label"] for k in ("LOSS", "GONE", "SCAM", "DEBT", "-", "FAKE", "TRAP", "LOST")) else \
            GRN if "₹" in l["label"] or "%" in l["label"] else RED
        blit(img, text_img(l["label"], 92, WHITE, box=col, radius=20), x, y, pop(age / 0.35))
    if l["sub"]:
        blit(img, text_img(l["sub"], 46, YEL, stroke=5), x, y + (100 if l["label"] else 0), pop((age - 0.25) / 0.35))


def person(img, c, gid, x, y, s, face=1, **kw):
    g = c.cast.get(gid) or next(iter(c.cast.values()))
    main = (gid == c.sc["who"][0])
    mood = kw.pop("mood", c.mood() if main else "happy")
    arms = kw.pop("arms", c.act("explain" if c.speaking and main else "idle") if main else "idle")
    g.draw(img, x, y, s, c.t + hash(gid) % 7, mood=mood, arms=arms, face=face, talk=kw.pop("talk", c.speaking and main),
           blink_seed=hash(gid) % 11, **kw)


def L_hook(img, c):
    person(img, c, c.sc["who"][0], 960, 900, 1.6, mood=c.mood("shock"), arms=c.act("scared"))
    labels(img, c, 1450, 360)
    money(img, 500, 905, max(0, 7 - int(c.t * 1.5)), 1.3)


def L_talk(img, c):
    who = c.sc["who"]
    if len(who) == 1:
        person(img, c, who[0], 620, 900, 1.6); labels(img, c, 1360, 400)
    else:
        sp = c.li % 2
        for k, gid in enumerate(who):
            g = c.cast.get(gid); x = 520 + k * 420
            main = (k == sp)
            line_ = c.line
            mood = (line_.get("mood") or "happy") if main else ("sly" if c.cast.get(gid) and c.cast[gid].suit else "happy")
            arms = (line_.get("action") or "explain") if main else "idle"
            if g: g.draw(img, x, 900, 1.5, c.t + k * 3, mood=mood, arms=arms, face=1 if k == 0 else -1, talk=main and c.speaking, blink_seed=k)
        labels(img, c, 1480, 400)


def L_walk_in(img, c):
    rect(img, 1180, 330, 1760, 790, (250, 236, 200)); rect(img, 1180, 330, 1760, 360, (220, 190, 120))
    rect(img, 1380, 600, 1560, 790, (120, 90, 60))
    for wx in (1220, 1600): rect(img, wx, 420, wx + 130, 540, (180, 220, 245))
    blit(img, text_img(c.sc["sign"], 58, (90, 60, 0), box=(255, 205, 60), radius=12), 1470, 280, pop((c.t - 0.5) / 0.4))
    p = min(1, c.t / 1.8); x = -120 + 900 * ease(p)
    person(img, c, c.sc["who"][0], x, 900, 1.5, walk=p < 1, face=1, **({"arms": "idle"} if p < 1 else {}))
    labels(img, c, 480, 330)


def L_queue(img, c):
    owner = c.sc["who"][0]
    blit(img, text_img(c.sc["sign"], 40, (90, 60, 0), box=(255, 205, 60), radius=10), 1560, 250)
    person(img, c, owner, 1560, 600, 1.15, face=-1, arms="hold", talk=False)
    rect(img, 1300, 560, 1820, 820, (120, 85, 55)); rect(img, 1290, 545, 1830, 575, (90, 60, 35))
    money(img, 1420, 548, int(min(10, 1 + c.t * 1.0)), 1.0)
    for i, g in enumerate(CROWD):
        tx = 1190 - i * 165; start = -150 - i * 220
        p = min(1, max(0, (c.t - i * 0.25) / 2.0)); x = start + (tx - start) * ease(p)
        g.draw(img, x, 900, 1.25, c.t + i, mood="happy", arms="hold" if p >= 1 else "idle", walk=p < 1, face=1, blink_seed=i)
    labels(img, c, 640, 300)


def L_flow(img, c):
    sc = c.sc
    for txt, x in ((sc["frm"], 470), (sc["to"], 1450)): blit(img, text_img(txt, 40, WHITE), x, 200)
    blit(img, text_img(sc["mid"], 34, YEL), 960, 760 - 20)
    for i in range(3):
        CROWD[i].draw(img, 380 + i * 90, 620, 0.85, c.t + i, mood="happy", blink_seed=i)
        CROWD[i + 3].draw(img, 1360 + i * 90, 620, 0.85, c.t + i + 3, mood="happy", arms="cheer" if c.t % 4 < 2 else "idle", blink_seed=i + 3)
    mid = next((g for g in sc["who"] if c.cast.get(g) and c.cast[g].suit), sc["who"][0])
    person(img, c, mid, 960, 650, 0.95, mood="sly", arms="explain", talk=False)
    if c.t > 0.6:
        arrow(img, (600, 470), (850, 470), YEL, 8, c.t); arrow(img, (1070, 470), (1320, 470), YEL, 8, c.t)
        for k in range(3):
            x = 600 + ((c.t * 0.6 + k / 3) % 1) * 720
            if not 850 < x < 1070: coin(img, x, 430, 18)
    lab = next((c.sc["lines"][i] for i in range(c.li, -1, -1) if c.sc["lines"][i]["label"]), None)
    if lab:
        i = c.sc["lines"].index(lab)
        blit(img, text_img(lab["label"], 84, YEL, stroke=7), 960, 830, pop((c.t - c.sc["_starts"][i]) / 0.35))


def _amount(s):
    d = re.sub(r"[^\d.]", "", s or "").strip(".")
    try: return float(d) if d else None
    except ValueError: return None


def _fmt_inr(v, dec=False):
    if dec: return f"₹{v:,.2f}"
    s = str(int(round(v)))
    if len(s) <= 3: return "₹" + s
    head, tail = s[:-3], s[-3:]
    head = re.sub(r"(\d)(?=(\d\d)+$)", r"\1,", head)
    return "₹" + head + "," + tail


def L_money(img, c):
    sc = c.sc; a, b = _amount(sc["start"]), _amount(sc["end"])
    up = (b or 0) >= (a or 0)
    person(img, c, sc["who"][0], 520, 900, 1.5, mood=c.mood("happy" if up else "shock"), arms=c.act("cheer" if up else "scared"))
    k = ease(min(1, max(0, (c.t - 0.6) / max(1.5, c.dur * 0.6))))
    if a is not None and b is not None:
        txt = _fmt_inr(a + (b - a) * k, dec=("." in sc["start"] + sc["end"]))
    else:
        txt = sc["start"] if k < 0.5 else (sc["end"] or sc["start"])
    if txt:
        blit(img, text_img(txt, 120, WHITE, box=GRN if up else RED, radius=24), 1300, 420, pop(c.t / 0.35))
        bar_h = int(320 * (0.15 + 0.85 * (k if up else 1 - k)))
        rect(img, 1180, 860 - bar_h, 1420, 860, GRN if up else RED, r=10)
        for i in range(min(8, bar_h // 40)): money(img, 1300, 856 - i * 40, 1, 1.1)
    labels(img, c, 1300, 175)


def L_compare(img, c):
    sc = c.sc
    for k, (side, x, col) in enumerate(((sc["left"], 560, BLU), (sc["right"], 1360, RED))):
        st = 0.4 + k * 0.8
        s = pop((c.t - st) / 0.35)
        if s <= 0: continue
        rect(img, x - 300, 220, x + 300, 640, (255, 255, 255), r=26)
        rect(img, x - 300, 220, x + 300, 320, col, r=26); rect(img, x - 300, 290, x + 300, 320, col)
        blit(img, text_img(_s(side.get("title"), 18).upper() or "OPTION", 52, WHITE), x, 272, s)
        blit(img, text_img(_s(side.get("value"), 18) or "?", 74, INK), x, 470, s)
    person(img, c, sc["who"][0], 960, 940, 1.2, arms=c.act("point"))


def L_list(img, c):
    sc = c.sc
    person(img, c, sc["who"][0], 560, 900, 1.5, arms=c.act("explain"))
    blit(img, text_img("REMEMBER", 64, YEL, stroke=5), 1260, 220, pop((c.t - 0.3) / 0.4))
    items = sc["items"] or [l["label"] for l in sc["lines"] if l["label"]][:4]
    n = max(1, len(items))
    for i, it in enumerate(items):
        st = 0.8 + i * max(1.0, (c.dur * 0.7) / n)
        if c.t > st:
            blit(img, text_img(f"{i + 1}. {it}", 44, INK, box=WHITE, radius=14), 1260, 360 + i * 125, pop((c.t - st) / 0.35))


def L_run_away(img, c):
    sc = c.sc
    rect(img, 1150, 330, 1750, 790, (70, 66, 80)); rect(img, 1150, 330, 1750, 360, (50, 46, 60))
    for y in range(400, 790, 22): line(img, (1200, y), (1700, y), (110, 110, 125), 3)
    blit(img, text_img("CLOSED", 60, WHITE, box=RED, radius=12), 1450, 590, pop((c.t - 0.5) / 0.3))
    v, h = sc["who"][0], sc["who"][-1]
    run_t = min(3.2, c.dur * 0.4)
    if c.t < run_t:
        x = 1300 - c.t * 520
        person(img, c, v, x, 900, 1.4, mood="sly", walk=1, run=True, face=-1, arms="idle", talk=False); bag(img, x - 40, 800, 1.1)
    if c.t > run_t and h != v:
        p = min(1, (c.t - run_t) / 1.6); x = 2050 - 900 * ease(p)
        c.cast.get(h, CROWD[0]).draw(img, x, 900, 1.4, c.t, mood="shock" if p >= 1 else "worried", arms="scared" if p >= 1 else "idle",
                                     walk=p < 1, face=-1, talk=False)
    labels(img, c, 520, 330)


def L_outro(img, c):
    person(img, c, c.sc["who"][0], 620, 900, 1.6, mood="happy", arms="wave")
    k = pop((c.t - 0.3) / 0.4)
    blit(img, text_img("SUBSCRIBE", 80, WHITE, box=RED, radius=20), 1320, 380, k * (1 + 0.04 * math.sin(c.t * 6)))
    blit(img, text_img("LIKE  •  SHARE  •  COMMENT", 44, YEL, stroke=5), 1320, 520, pop((c.t - 0.9) / 0.4))


LAYOUTS = {"outro": L_outro, "hook": L_hook, "talk": L_talk, "walk_in": L_walk_in, "queue": L_queue, "flow": L_flow, "money": L_money,
           "compare": L_compare, "list": L_list, "run_away": L_run_away}


# =========================================================== 5. timeline, sound
def build_timeline(story, scenes, test, outro):
    t, items = 0.4, []
    for si, sc in enumerate(scenes):
        sc["_t0"] = t; sc["_starts"] = []
        for li, l in enumerate(sc["lines"]):
            mp3 = l.get("_file") or WORK / f"v{sc['_i']:02d}_{li:02d}.mp3"
            if "_dur" not in l: l["_dur"], l["_words"] = tts(l["text"], mp3, test)
            l["_mp3"] = mp3; l["_t"] = t; sc["_starts"].append(t - sc["_t0"])
            items.append((t, mp3)); t += l["_dur"] + LINE_GAP
        t += SCENE_GAP
        sc["_t1"] = t
    if outro:
        if "_outro" not in story:
            mp3 = WORK / "outro.mp3"; story["_outro"] = (*tts(OUTRO, mp3, test), mp3)
        d, wds, mp3 = story["_outro"]
        last = dict(scenes[-1]); last.update(type="outro", bg="spot", chapter="", lines=[{"text": OUTRO, "label": "", "sub": "", "mood": "happy",
                    "action": "wave", "_dur": d, "_words": wds, "_mp3": mp3, "_t": t}], _t0=t, _starts=[0.0], _outro=True)
        items.append((t, mp3)); t += d + 1.2; last["_t1"] = t
        scenes = scenes + [last]
    return scenes, items, t


def write_wav(path, buf):
    with wave.open(str(path), "wb") as w_:
        w_.setnchannels(1); w_.setsampwidth(2); w_.setframerate(SR)
        w_.writeframes((np.clip(buf, -1, 1) * 32767).astype(np.int16).tobytes())


def add(buf, sig, at, g=1.0):
    i = int(at * SR)
    if 0 <= i < len(buf):
        j = min(len(buf), i + len(sig)); buf[i:j] += sig[:j - i] * g


def make_audio(scenes, items, total, path, seed):
    n = int((total + 0.5) * SR); voice = np.zeros(n, np.float32)
    for t0, mp3 in items:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp3), "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
                             capture_output=True, check=True).stdout
        add(voice, np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0, t0)
    rng = np.random.default_rng(seed)
    # ---- music: a 16-bar loop built once, repeated
    def pluck(f, d, v):
        tt = np.arange(int(SR * d)) / SR
        return ((np.sin(2 * np.pi * f * tt) + 0.4 * np.sin(4 * np.pi * f * tt) * np.exp(-tt * 12)) * np.exp(-tt * 6) * v * np.minimum(1, tt * 600)).astype(np.float32)
    mid = lambda m: 440 * 2 ** ((m - 69) / 12)
    progs = [[(57, 60, 64), (53, 57, 60), (48, 52, 55), (55, 59, 62)], [(50, 53, 57), (46, 50, 53), (48, 52, 55), (45, 49, 52)],
             [(52, 55, 59), (48, 52, 55), (55, 59, 62), (50, 54, 57)]]
    prog = progs[seed % len(progs)]; bpm = 96 + seed % 12; step = 60 / bpm / 2
    loop = np.zeros(int(SR * step * 64) + SR, np.float32)
    patt = [0, 1, 2, 1, 2, 1, 0, 2]
    for b in range(64):
        ch = prog[(b // 16) % 4]; tb = b * step
        add(loop, pluck(mid(ch[patt[b % 8]] + 12), 0.45, 0.10), tb)
        if b % 8 == 0: add(loop, pluck(mid(ch[0] - 12), 1.4, 0.22), tb)
        if b % 4 == 2:
            k = int(SR * 0.05); add(loop, (rng.standard_normal(k) * np.exp(-np.arange(k) / SR * 80) * 0.025).astype(np.float32), tb)
    L = int(SR * step * 64)
    music = np.tile(loop[:L], n // L + 1)[:n]
    # duck under the voice
    env = np.abs(voice); k = int(SR * 0.25)
    cs = np.cumsum(np.concatenate([[0], env])); sm = (cs[k:] - cs[:-k]) / k; sm = np.concatenate([sm, np.zeros(n - len(sm))])
    duck = 1 - 0.55 * np.clip(sm * 12, 0, 1)
    for sc in scenes:                                  # quieter music in night / sad scenes
        if sc["bg"] == "night": duck[int(sc["_t0"] * SR):int(sc["_t1"] * SR)] *= 0.5
    mix = voice + music * duck * 0.9
    # ---- sfx
    def whoosh():
        k = int(SR * 0.45); x = np.convolve(rng.standard_normal(k), np.ones(30) / 30, "same")
        return (x * np.sin(np.linspace(0, np.pi, k)) ** 2 * 0.35).astype(np.float32)
    def popfx():
        tt = np.arange(int(SR * 0.12)) / SR; return (np.sin(2 * np.pi * (500 + 900 * tt / 0.12) * tt) * np.exp(-tt * 35) * 0.16).astype(np.float32)
    def coinfx():
        tt = np.arange(int(SR * 0.3)) / SR; return ((np.sin(2 * np.pi * 2100 * tt) + np.sin(2 * np.pi * 3150 * tt)) * np.exp(-tt * 18) * 0.04).astype(np.float32)
    def sting():
        tt = np.arange(int(SR * 1.2)) / SR; return (sum(np.sin(2 * np.pi * f * tt) for f in (220, 233.1, 329.6)) * np.exp(-tt * 2.5) * 0.06).astype(np.float32)
    def thud():
        tt = np.arange(int(SR * 0.6)) / SR; return (np.sin(2 * np.pi * (90 - 50 * tt) * tt) * np.exp(-tt * 7) * 0.4).astype(np.float32)
    W_, P_, C_, S_, T_ = whoosh(), popfx(), coinfx(), sting(), thud()
    for sc in scenes:
        add(mix, W_, max(0, sc["_t0"] - 0.25))
        for i, l in enumerate(sc["lines"]):
            if l["label"]: add(mix, S_ if any(x in l["label"] for x in ("GONE", "LOSS", "SCAM", "LOST", "DEBT")) else P_, l["_t"])
        if sc["type"] == "queue":
            for i in range(int((sc["_t1"] - sc["_t0"]))): add(mix, C_, sc["_t0"] + i)
        if sc["type"] == "run_away": add(mix, T_, sc["_t0"] + 0.5)
        if sc["type"] == "hook": add(mix, S_, sc["_t0"] + 0.3)
    tt = np.arange(n) / SR
    mix *= np.minimum(1, tt / 0.4) * np.clip((total + 0.5 - tt) / 1.0, 0, 1)
    mix = mix / max(1e-6, np.abs(mix).max()) * 0.92
    write_wav(path, mix)


# =========================================================== 6. render
def frame_at(scenes, cast, si, t_abs):
    sc = scenes[si]; t = t_abs - sc["_t0"]; dur = sc["_t1"] - sc["_t0"]
    li = 0
    for i, l in enumerate(sc["lines"]):
        if t_abs >= l["_t"]: li = i
    l = sc["lines"][li]; lt = t_abs - l["_t"]
    speaking = 0 <= lt <= l["_dur"]
    bgname = "spotL" if sc["type"] in ("list", "outro") else sc["bg"]
    img = back(bgname).copy()
    ambient(img, sc["bg"], t_abs)
    ctx = Ctx(sc, t, li, lt, speaking, cast, l, dur)
    LAYOUTS[sc["type"]](img, ctx)
    draw_props(img, ctx)
    z = 1.0 + 0.03 * min(1, t / max(1, dur)) + 0.05 * (1 - ease(t / 0.35))
    M = cv2.getRotationMatrix2D((W / 2, H * 0.55), 0, z)
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return img, l, lt


def caption_for(l, lt, size):
    if os.getenv("NO_CAPTIONS"): return None
    if not (0 <= lt <= l["_dur"] + LINE_GAP): return None
    chunks = l.setdefault("_chunks", {}).get(size)
    if chunks is None:
        chunks = caption_chunks(l["_words"], size, max_w=1500 if size < 60 else 900, max_words=9 if size < 60 else 5)
        l["_chunks"][size] = chunks
    cur = chunks[0]
    for ch in chunks:
        if lt >= ch[0][1] - 0.05: cur = ch
    return " ".join(w_[0] for w_ in cur)


def encoder(path, w, h):
    return subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS),
                             "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-maxrate", "4M", "-bufsize", "8M",
                             "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)


def render_long(story, scenes, cast, total, out_silent):
    enc = encoder(out_silent, W, H)
    nf = int(total * FPS); si = 0
    for f in range(nf):
        ta = f / FPS
        while si + 1 < len(scenes) and ta >= scenes[si + 1]["_t0"] - 0.0: si += 1
        img, l, lt = frame_at(scenes, cast, si, ta)
        sc = scenes[si]
        if sc["chapter"]:
            blit(img, text_img(sc["chapter"], 26, WHITE, font=FM, box=(30, 34, 48), radius=16, pad=(20, 8)), 40, 50, anchor="l")
        tag = text_img(CHANNEL, 26, WHITE, font=FB, box=RED, radius=16, pad=(18, 8))
        blit(img, tag, W - 40 - tag[0].shape[1], 50, anchor="l")
        cap = caption_for(l, lt, 46)
        if cap: blit(img, caption_img(cap, 46), W / 2, 990)
        rect(img, 0, H - 8, int(W * ta / total), H, RED)
        if ta < 4.0:                                     # title card over the hook
            k = min(1, ta / 0.4) * min(1, (4.0 - ta) / 0.4)
            blit(img, text_img(story["title"], 62, WHITE, font=ml_font_path(), box=(214, 48, 49, 235), radius=20, maxw=1400), W / 2, 170, alpha=k)
        enc.stdin.write(img.tobytes())
        if f % (FPS * 60) == 0: log(f"  long video {ta / 60:.0f}/{total / 60:.1f} min")
    enc.stdin.close(); enc.wait()


def render_short(story, scenes, cast, total, out_silent):
    SW_, SH_ = 1080, 1920
    enc = encoder(out_silent, SW_, SH_)
    base = np.zeros((SH_, SW_, 3), np.uint8); base[:] = (16, 18, 30)
    title = text_img(story["short_hook"], 70, WHITE, font=ml_font_path(), box=RED, radius=24, maxw=950)
    nf = int(total * FPS); si = 0
    for f in range(nf):
        ta = f / FPS
        while si + 1 < len(scenes) and ta >= scenes[si + 1]["_t0"]: si += 1
        img, l, lt = frame_at(scenes, cast, si, ta)
        fr = base.copy()
        crop = img[:, 180:1740]                                     # keep the centre, 1560x1080 -> 1080x748
        fr[560:560 + 748] = cv2.resize(crop, (1080, 748), interpolation=cv2.INTER_AREA)
        blit(fr, title, SW_ / 2, 330)
        cap = caption_for(l, lt, 64)
        if cap: blit(fr, text_img(cap, 64, YEL, font=ml_font_path(), stroke=6, maxw=980), SW_ / 2, 1480)
        blit(fr, text_img("Full video on channel ▶", 40, WHITE, font=FB), SW_ / 2, 1740, alpha=0.9) if ta > total - 4 else None
        rect(fr, 0, SH_ - 10, int(SW_ * ta / total), SH_, RED)
        enc.stdin.write(fr.tobytes())
    enc.stdin.close(); enc.wait()


THUMB_STYLES = [((255, 214, 0), (255, 120, 0)), ((255, 60, 60), (120, 0, 30)), ((40, 200, 120), (0, 90, 60)), ((60, 150, 255), (20, 30, 120))]


def _burst(c1, c2, seed):
    """bright radial-burst background, the classic high-CTR thumbnail look."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = W * 0.30, H * 0.55
    ang = np.arctan2(yy - cy, xx - cx); r = np.hypot(xx - cx, yy - cy) / 1400
    rays = (np.sin(ang * 18 + seed) > 0).astype(np.float32)
    t = np.clip(r, 0, 1)[..., None]
    base = np.array(c1, np.float32) * (1 - t) + np.array(c2, np.float32) * t
    img = base * (0.86 + 0.14 * rays[..., None])
    vig = np.clip(1.15 - r * 0.6, 0.55, 1)[..., None]
    return np.clip(img * vig, 0, 255).astype(np.uint8)


def _big_text(txt, size, fill, stroke=(0, 0, 0), sw=14, maxw=1050):
    while mixed_len(txt, size, stroke=sw) > maxw and size > 60: size -= 6
    asc, desc = mixed_metrics(txt, size)
    w_, h_ = int(mixed_len(txt, size, stroke=sw)) + 40, asc + desc + 2 * sw + 30
    im = Image.new("RGBA", (w_, h_), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    draw_mixed(d, 10 + sw + 6, 10 + sw + asc + 8, txt, size, fill=(0, 0, 0, 160), stroke_width=sw, stroke_fill=(0, 0, 0, 160))  # drop shadow
    draw_mixed(d, 10 + sw, 10 + sw + asc, txt, size, fill=fill, stroke_width=sw, stroke_fill=stroke)
    a = np.asarray(im); ys, xs = np.nonzero(a[..., 3])
    a = a[max(0, ys.min() - 4):ys.max() + 5, max(0, xs.min() - 4):xs.max() + 5]
    return a[..., :3].copy(), a[..., 3].copy()


def _arrow(img, a, b, col, th, outline=None):
    ang = math.atan2(b[1] - a[1], b[0] - a[0]); hl = th * 2.6
    base = (b[0] - math.cos(ang) * hl, b[1] - math.sin(ang) * hl)
    head = [b, (base[0] + math.sin(ang) * hl * 0.8, base[1] - math.cos(ang) * hl * 0.8),
            (base[0] - math.sin(ang) * hl * 0.8, base[1] + math.cos(ang) * hl * 0.8)]
    if outline:
        stick.line(img, a, base, outline, th + 16)
        o = [(x + (x - b[0]) * 0.0, y) for x, y in head]
        cx, cy = sum(x for x, _ in head) / 3, sum(y for _, y in head) / 3
        stick.poly(img, [(cx + (x - cx) * 1.25, cy + (y - cy) * 1.25) for x, y in head], outline)
    stick.line(img, a, base, col, th); stick.poly(img, head, col)


def thumbnail(story, cast, path):
    """Bright burst background, huge shocked face, 2 lines of giant text, red arrow + circle: built for clicks."""
    seed = sum(map(ord, story.get("title_en", "x")))
    c1, c2 = THUMB_STYLES[seed % len(THUMB_STYLES)]
    img = _burst(c1, c2, seed % 7)
    hero = next(c["id"] for c in story["cast"] if c["role"] == "hero")
    villain = next((c["id"] for c in story["cast"] if c["role"] == "villain"), None)
    lines = [l for l in (story.get("thumb_lines") or []) if l][:2] or [story["thumbnail_text"]]
    prop = story.get("thumb_prop") or ("money" if any(ch in "".join(lines) for ch in "₹%") else "")
    # prop behind the text side
    if prop == "tower" and story.get("thumb_brand"):
        stick.tower(img, 1650, 1080, story["thumb_brand"])
    elif prop == "phone":
        stick.phone(img, 1700, 820, 99, story.get("thumb_brand") or "APP", [["Order", "₹300"], ["Fees", "₹58"], ["TOTAL", "₹358"]], s=0.95)
    elif prop == "money":
        for i, x in enumerate((1460, 1640, 1820)): money(img, x, 1060, 9 - i * 2, 1.5)
    # huge shocked hero, cropped at the bottom like a close-up
    cast[hero].draw(img, 430, 1500, 4.6, 0.2, mood="shock", arms="scared")
    for k, (dx, dy) in enumerate(((-150, -880), (150, -900), (190, -780))):     # sweat drops
        x, y = 430 + dx, 1500 + dy
        stick.poly(img, [(x, y - 34), (x - 16, y), (x + 16, y)], (120, 200, 255)); stick.circle(img, (x, y + 4), 16, (120, 200, 255))
    if villain and prop not in ("tower", "phone"):
        cast[villain].draw(img, 1760, 1180, 2.0, 0.2, mood="sly", arms="hips", face=-1)
    # giant text: line 1 white (an arrow "→" is drawn, fonts don't have it), line 2 yellow on a red box
    parts = [x.strip() for x in lines[0].split("→")] if "→" in lines[0] else [lines[0]]
    imgs = [_big_text(x, 190, (255, 255, 255), maxw=1050 // len(parts)) for x in parts]
    gap = 170 if len(parts) > 1 else 0
    total = sum(i[1].shape[1] for i in imgs) + gap * (len(parts) - 1)
    x, cy1 = 1250 - total / 2, 290
    h1 = max(i[1].shape[0] for i in imgs)
    for k, ti in enumerate(imgs):
        w_ = ti[1].shape[1]; blit(img, ti, x + w_ / 2, cy1)
        x += w_
        if k < len(imgs) - 1:
            _arrow(img, (x + 14, cy1 + 2), (x + gap - 8, cy1 + 2), (255, 230, 0), 22, outline=(0, 0, 0))
            x += gap
    stick.ellipse(img, (1250, cy1), (total / 2 + 70, h1 / 2 + 40), -3, 0, 360, (230, 20, 30), 12)
    if len(lines) > 1:
        t2 = text_img(lines[1], 110, (255, 230, 0), box=(214, 30, 40), radius=26, pad=(34, 14), stroke=6, scol=(0, 0, 0))
        blit(img, t2, 1250, 530)
    # big red arrow pointing at the shocked face
    _arrow(img, (1080, 770), (700, 640), (230, 20, 30), 34, outline=(255, 255, 255))
    # thin white frame
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), (255, 255, 255), 14)
    small = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
    Image.fromarray(small).save(path, quality=93)


def mux(silent, wav, out):
    run(["ffmpeg", "-y", "-i", str(silent), "-i", str(wav), "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", str(out)])


# =========================================================== 7. delivery
def tg(method, data=None, files=None, timeout=300):
    r = requests.post(f"https://api.telegram.org/bot{os.environ.get('TELEGRAM_BOT_TOKEN')}/{method}", data=data, files=files, timeout=timeout)
    if not r.ok: log("telegram", method, r.status_code, r.text[:200])
    return r


def release_upload(story, files):
    repo, token = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GH_TOKEN")
    if not repo or not token: return None
    env = dict(os.environ)
    tag = "money-" + dt.datetime.now(IST).strftime("%Y-%m-%d-%H%M")
    run(["gh", "release", "create", tag, *map(str, files), "--repo", repo, "--title", story["title_en"][:80], "--notes", story["title"]], env=env)
    try:
        rels = json.loads(run(["gh", "release", "list", "--repo", repo, "--limit", "80", "--json", "tagName,createdAt"], env=env))
        cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=10)
        for r in rels:
            if r["tagName"].startswith(("money-", "story-")) and dt.datetime.fromisoformat(r["createdAt"].replace("Z", "+00:00")) < cutoff:
                run(["gh", "release", "delete", r["tagName"], "--repo", repo, "--yes", "--cleanup-tag"], env=env)
    except Exception as e:
        log("old release cleanup skipped:", e)
    return f"https://github.com/{repo}/releases/download/{tag}/"


def deliver(story, long_mp4, short_mp4, thumb):
    chat, token = os.environ.get("TELEGRAM_CHAT_ID"), os.environ.get("TELEGRAM_BOT_TOKEN")
    base = release_upload(story, [long_mp4, thumb])
    if not chat or not token: log("Telegram secrets missing, not sending"); return
    if not tg("getMe", timeout=30).ok: raise SystemExit("Telegram bot token is wrong. Fix the TELEGRAM_BOT_TOKEN secret.")
    with open(thumb, "rb") as f:
        tg("sendPhoto", {"chat_id": chat, "caption": "🖼 Thumbnail (download and set it on YouTube)"}, {"photo": f})
    link = (base + long_mp4.name) if base else "(not uploaded: GH_TOKEN missing)"
    tg("sendMessage", {"chat_id": chat, "disable_web_page_preview": "true", "text": (
        f"📺 TODAY'S VIDEO ({probe_dur(long_mp4) / 60:.1f} min)\n⬇️ Download: {link}\n\n"
        f"🎬 TITLE (copy one):\n" + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(story.get('yt_titles') or [story['yt_title']])) + f"\n\n📝 DESCRIPTION (copy):\n{story['description']}\n\n"
        f"🏷 TAGS (copy):\n{', '.join(story.get('tags', []))}\n\n🎙 Voice: {story.get('_voice', '')}\n\n"
        "✅ On YouTube choose: No, it's not made for kids. Tick 'Altered or synthetic content: No' only if true — "
        "the characters are cartoons, so this is usually not needed.\n"
        "💡 Watch it once before uploading and add one line of your own opinion in the description.")[:4000]})
    src = story.get("_sources") or []
    note = ("🔎 FACT CHECK before uploading — numbers came from these sources:\n" + "\n".join(f"• {s}" for s in src)) if src else \
        "⚠️ FACT CHECK: Google Search was not available today, so the numbers come from the AI's own knowledge. Check the main numbers on Google before uploading."
    tg("sendMessage", {"chat_id": chat, "disable_web_page_preview": "true", "text": note[:4000]})
    with open(short_mp4, "rb") as f:
        r = tg("sendVideo", {"chat_id": chat, "caption": f"📱 SHORT\n\n🎬 TITLE (copy):\n{story['short_title']}"[:1000],
                             "supports_streaming": "true"}, {"video": f})
    if not r.ok: raise SystemExit("Telegram did not accept the Short: " + r.text[:200])
    log("sent to Telegram")


def send_error(msg):
    chat, token = os.environ.get("TELEGRAM_CHAT_ID"), os.environ.get("TELEGRAM_BOT_TOKEN")
    if chat and token:
        try: tg("sendMessage", {"chat_id": chat, "text": "⚠️ Today's money video failed:\n" + msg[:3500]}, timeout=30)
        except Exception: pass


# =========================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--story", default="")
    ap.add_argument("--scenes", type=int, default=0)
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    try: hist = json.loads(HISTORY.read_text())
    except Exception: hist = {"titles": []}
    if args.story or args.test:
        sp = Path(args.story) if args.story else ROOT / "sample_money.json"
        if not sp.is_absolute() and not sp.exists(): sp = ROOT / sp
        story = json.loads(sp.read_text()); validate(story)
        story["_topic"], story["_sources"] = story.get("topic"), story.get("sources", [])
    else:
        if os.environ.get("TELEGRAM_BOT_TOKEN") and not tg("getMe", timeout=30).ok:
            raise SystemExit("Telegram bot token is wrong. Fix the TELEGRAM_BOT_TOKEN secret, then run again.")
        story = gemini_story(hist)
    if args.scenes: story["scenes"] = story["scenes"][:args.scenes]
    for i, sc in enumerate(story["scenes"]): sc["_i"] = i
    cast = make_cast(story)
    seed = int(dt.datetime.now(IST).strftime("%j"))
    stamp = dt.datetime.now(IST).strftime("%Y-%m-%d")
    long_mp4, short_mp4, thumb = OUT / f"money-{stamp}.mp4", OUT / f"money-{stamp}-short.mp4", OUT / f"thumbnail-{stamp}.jpg"

    log("voice...")
    voice_all(story, args.test)
    scenes, items, total = build_timeline(story, story["scenes"], args.test, outro=True)
    log(f"long video: {len(scenes)} scenes, {total / 60:.1f} min")
    make_audio(scenes, items, total, WORK / "long.wav", seed)
    render_long(story, scenes, cast, total, WORK / "long_silent.mp4")
    mux(WORK / "long_silent.mp4", WORK / "long.wav", long_mp4)

    # Short: the hook + first scenes, under 58 s
    picked, t_end = [], 0
    for sc in story["scenes"]:
        if sc["_t1"] - story["scenes"][0]["_t0"] > 57 and picked: break
        picked.append(sc)
    off = picked[0]["_t0"] - 0.3
    sh_sc = []
    for sc in picked:
        s2 = dict(sc); s2["_t0"] -= off; s2["_t1"] -= off
        s2["lines"] = [dict(l, _t=l["_t"] - off) for l in sc["lines"]]
        sh_sc.append(s2)
    sh_total = sh_sc[-1]["_t1"] + 0.6
    story["short_hook"] = story.get("short_hook") or story["title"]
    make_audio(sh_sc, [(l["_t"], l["_mp3"]) for s in sh_sc for l in s["lines"]], sh_total, WORK / "short.wav", seed)
    render_short(story, sh_sc, cast, sh_total, WORK / "short_silent.mp4")
    mux(WORK / "short_silent.mp4", WORK / "short.wav", short_mp4)
    thumbnail(story, cast, thumb)
    log("done:", long_mp4, f"{probe_dur(long_mp4) / 60:.1f} min,", short_mp4)

    if not args.test:
        deliver(story, long_mp4, short_mp4, thumb)
        hist.setdefault("titles", []).append(f"{story['title_en']} - {story['title']}")
        if story.get("_topic"): hist.setdefault("done_topics", []).append(story["_topic"])
        hist["titles"] = hist["titles"][-200:]
        HISTORY.write_text(json.dumps(hist, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        if e.code not in (0, None): send_error(str(e.code))
        raise
    except Exception as e:
        send_error(repr(e)); raise

#!/usr/bin/env python3
"""Make short Malayalam voice samples (Gemini natural voices + the old Microsoft voices) and send them to Telegram."""
import os, subprocess, sys
import numpy as np
import money_story as m

TEXT = ("500 പേരുടെ പത്തു കോടി രൂപ... ഒറ്റ രാത്രി കൊണ്ട് കാണാതായി. "
        "മാസം പത്തു ശതമാനം ലാഭം തരാമെന്നു പറഞ്ഞാണ് ബാബു തുടങ്ങിയത്. "
        "പക്ഷേ ആ ലാഭം എവിടെ നിന്നാണ് വന്നത്? അതാണ് ഇന്നത്തെ കഥ.")
GEMINI_VOICES = [v.strip() for v in os.getenv("SAMPLE_VOICES", "Puck,Fenrir,Charon,Orus,Iapetus,Algenib,Umbriel,Enceladus").split(",")]
EDGE_VOICES = [("ml-IN-MidhunNeural", "Microsoft Midhun (old voice)"), ("ml-IN-SobhanaNeural", "Microsoft Sobhana (female)")]


def to_ogg(x, path):
    wav = path.with_suffix(".wav"); m.write_wav(wav, x)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-c:a", "libopus", "-b:a", "48k", str(path)], check=True)


def send(path, caption):
    chat = os.environ["TELEGRAM_CHAT_ID"]
    with open(path, "rb") as f:
        r = m.tg("sendAudio", {"chat_id": chat, "caption": caption, "title": caption}, {"audio": (path.name, f, "audio/ogg")})
    if not r.ok: print("telegram failed:", r.text[:200])


def main():
    m.WORK.mkdir(parents=True, exist_ok=True)
    if not m.tg("getMe", timeout=30).ok: sys.exit("Telegram bot token is wrong.")
    chat = os.environ["TELEGRAM_CHAT_ID"]
    m.tg("sendMessage", {"chat_id": chat, "text": "🎙 Voice samples are coming. Listen and reply in Claude chat with the name you like."})
    key = os.environ.get("GEMINI_API_KEY", "")
    models = m.tts_models(key) if key else []
    model = None
    for mod in models:                                   # find a TTS model that works with this key
        try:
            m.GEMINI_VOICE = GEMINI_VOICES[0]
            x = m.gemini_say(TEXT, key, mod); model = mod
            p = m.WORK / f"1_{GEMINI_VOICES[0]}.ogg"; to_ogg(x, p); send(p, f"1. {GEMINI_VOICES[0]} (Gemini storyteller)")
            break
        except Exception as e:
            print("model", mod, "failed:", e)
            err = str(e)
    if model:
        for i, v in enumerate(GEMINI_VOICES[1:], 2):
            try:
                m.GEMINI_VOICE = v
                x = m.gemini_say(TEXT, key, model)
                p = m.WORK / f"{i}_{v}.ogg"; to_ogg(x, p); send(p, f"{i}. {v} (Gemini storyteller)")
            except Exception as e:
                m.tg("sendMessage", {"chat_id": chat, "text": f"{i}. {v}: failed ({str(e)[:150]})"})
        m.tg("sendMessage", {"chat_id": chat, "text": f"✅ Gemini natural voice works with your key (model {model}, style mode {m._STYLE_MODE.get(model)})."})
    else:
        m.tg("sendMessage", {"chat_id": chat, "text": "⚠️ Gemini natural voice is NOT available on your free key:\n" + (err if models else "no TTS model found")[:600]})
    n = len(GEMINI_VOICES) + 1
    for i, (v, name) in enumerate(EDGE_VOICES, n):
        m.VOICE = v
        mp3 = m.WORK / f"edge_{v}.mp3"
        m.tts(TEXT, mp3)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp3), "-f", "s16le", "-ac", "1", "-ar", str(m.SR), "-"],
                             capture_output=True, check=True).stdout
        p = m.WORK / f"{i}_{v}.ogg"; to_ogg(np.frombuffer(raw, np.int16).astype(np.float32) / 32768, p)
        send(p, f"{i}. {name}")


if __name__ == "__main__":
    main()

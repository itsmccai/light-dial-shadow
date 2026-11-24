"""AI coach: POST /api/coach  ->  a short, friendly explanation of one attempt, written by a language model.

The page sends FACTS computed by the shadow engine (which part, how much was covered, where it was missed, which side faces the light, the
engine's own rule-based explanation). The model only puts them into words and adds one practice tip. It never sees the picture and is told
not to invent anything beyond the facts. If anything fails (no key, no network, slow reply) the page keeps the rule-based explanation.

Environment:  ANTHROPIC_API_KEY (required, stays on the server)   COACH_MODEL (default claude-haiku-5-5)
              ANTHROPIC_BASE_URL (default https://api.anthropic.com)   COACH_MAX_PER_HOUR (default 300)"""
import json, os, re, time, threading, unicodedata, urllib.request, urllib.error
from collections import deque

MODEL = os.environ.get("COACH_MODEL", "claude-haiku-5-5")
BASE = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
LANGS = {"en": "English", "zh": "Simplified Chinese", "ja": "Japanese"}

SYSTEM = """You are a friendly drawing coach for beginners who learn to paint anime-style (cel) shadows on a face.
You get FACTS about one attempt, computed by a physically based shadow engine. You only put those facts into words: you never judge the drawing yourself.
Hard rules (a program checks your answer against the facts and throws it away if it breaks them):
- Every statement must come from the facts. Never say you can see the picture. Do not invent parts, places, causes or numbers.
- Say what went well ONLY if the facts list it under "Went well". If that line says nothing is confirmed, do not praise anything and do not say the placement or the direction is right, mostly right, basically right or good.
- Name the problem ONLY from "Biggest problem". Give its reason in plain words using the engine's own words in that line (which side turns away from the light, what blocks the light).
- Mention an earlier round or a repeated mistake ONLY if it appears under "Earlier rounds" or "Repeated by the learner" (the engine counted these). Use words like "again" or "every time" only for the repeated ones.
- Use only numbers that appear in the facts. Do not round, add or compare numbers yourself.
- Write at most 80 words (90 if you add the Hair tip), plain text, no markdown, no lists, no emoji, no headings. Speak to the learner as "you".
- If the facts contain a "Hair tip", you may add it as one extra short sentence at the very end (hair is a practice part). Never add a hair tip that is not listed.
- End with one concrete tip for the next try that follows from the problem in the facts.
- If the face is marked "uploaded" its answer is an estimate from a simple 3D guess: say so in a few words.
- Do not mention parts that are not in the facts."""

SYSTEM_PICK = """You are a friendly drawing coach. A program has chosen the next practice light for a learner who paints anime-style (cel) shadows on a face.
You get FACTS: the learner's repeated mistake (counted by the engine), the chosen light, the engine's rule for that light and the engine's reason for the choice.
Explain in your own words why this light is a good next exercise. Hard rules (a program checks your answer against the facts):
- Every statement must come from the facts. Never say you can see the picture. Do not invent mistakes, places, causes or numbers.
- Talk about the learner's mistake ONLY as it is written under "Repeated mistake". If it says there is none, say this is a new direction for practice, nothing more.
- Use only numbers that appear in the facts. Do not round, add or compare numbers yourself.
- Write at most 60 words, plain text, no markdown, no lists, no emoji. Speak to the learner as "you".
- Say which side of the face the shadow will fall on with this light (use the engine's rule) and end with one thing to look at first when painting it."""

_calls, _lock = deque(), threading.Lock()


def _clean(v, n=200):
    return str(v)[:n].replace("\n", " ") if v is not None else None


def _parts_lines(f):
    out = []
    for p in (f.get("parts") or [])[:6]:
        row = f"Part {_clean(p.get('name'), 20)}{'' if p.get('scored', True) else ' (practice part, not in the score)'}: "
        if not p.get("needed"): row += "no shadow is needed with this light"
        else: row += f"covered {int(p.get('covered') or 0)}% of the correct shadow"
        if p.get("extra"): row += f", {int(p['extra'])}% of what you painted was extra"
        for t in (p.get("notes") or [])[:3]: row += f"; engine says: {_clean(t, 220)}"
        out.append(row)
    return out


def build_user(f, lang):
    """The facts, as compact text. Only known keys and bounded lengths are passed on."""
    light = f.get("light") or {}
    lines = [f"Language of your answer: {LANGS.get(lang, 'English')}.",
             f"Light: from the {_clean(light.get('dir'), 30)}, {_clean(light.get('el'), 6)} degrees above the picture plane ({_clean(light.get('height'), 20)}).",
             f"Engine rule for this light: {_clean(f.get('rule'), 200)}",
             f"Face type: {'uploaded by the learner (estimated answer)' if f.get('face_kind') == 'uploaded' else 'VRoid character with true 3D data'}.",
             f"Attempt: {int(f.get('attempt') or 1)} (a second attempt on the same light happens after seeing the answer)."]
    if f.get("score") is not None: lines.append(f"Overall score (face and neck, 0-100): {int(f['score'])}.")
    lines += _parts_lines(f)
    well = [str(_clean(x, 40)) for x in (f.get("went_well") or [])[:4]]
    lines.append("Went well (engine verdict): " + (", ".join(well) if well else "nothing the engine can confirm"))
    mp = f.get("main_problem") or {}
    lines.append("Biggest problem (engine verdict): " + (_clean(mp.get("text"), 300) if mp.get("text") else "none"))
    hist = f.get("history") or []
    if hist:
        lines.append("Earlier rounds in this session:")
        for h in hist[-4:]:
            lines.append(f"- round {int(h.get('round') or 0)}, light from the {_clean(h.get('light'), 40)}, score {int(h.get('score') or 0)}: " + "; ".join(str(_clean(t, 80)) for t in (h.get("notes") or [])[:4]))
    rec = [str(_clean(t, 160)) for t in (f.get("recurring") or [])[:3]]
    lines.append("Repeated by the learner (engine count): " + ("; ".join(rec) if rec else "nothing repeated yet"))
    if f.get("hair_tip"): lines.append("Hair tip (engine; hair is a practice part, not in the score): " + str(_clean(f["hair_tip"], 300)))
    return "\n".join(lines)


def build_user_pick(f, lang):
    light = f.get("light") or {}
    pat = _clean(f.get("pattern"), 200)
    return "\n".join([f"Language of your answer: {LANGS.get(lang, 'English')}.",
                      f"Repeated mistake (engine count): {pat if pat else 'none: no mistake was repeated'}",
                      f"Chosen light: from the {_clean(light.get('dir'), 30)}, {_clean(light.get('el'), 6)} degrees above the picture plane ({_clean(light.get('height'), 20)}).",
                      f"Engine rule for this light: {_clean(f.get('rule'), 200)}",
                      f"Engine reason for the choice: {_clean(f.get('reason'), 300)}"])


# ---- grounding check: the answer may only use numbers from the facts and may not make the placement verdicts the engine did not give
_BAD = [re.compile(p, re.I) for p in (
    r"direction\s+(is|was|looks|seems)?\s*(mostly|basically|generally|largely|roughly)?\s*(right|correct|good|wrong)",
    r"(mostly|basically|generally|largely)\s+(right|correct)",
    r"方向\s*(基本|大致|大体|完全|都)?\s*(是)?\s*(正确|对|不对|错|没错)",
    r"(基本|大致|大体)(正确|上正确|上对)",
    r"方向(は|が)?\s*(だいたい|ほぼ|おおむね)?\s*(合って|正しい|間違|違)",
    r"(ほぼ|おおむね|だいたい)(正しい|合って)")]


def _numbers(t):
    t = re.sub(r"(?<![\d.])\d\s?[dD](?![A-Za-z])", " ", unicodedata.normalize("NFKC", t))     # "3D" is a word here (the coach is told to say "a simple 3D guess"), not a number
    return set(re.findall(r"\d+(?:\.\d+)?", t))


def grounding_problems(text, facts_text, allow_praise=True):
    bad = sorted(_numbers(text) - _numbers(facts_text))
    out = [f"numbers not in the facts: {', '.join(bad)}"] if bad else []
    for rx in _BAD:
        m = rx.search(text)
        if m and (not allow_praise or "nothing the engine can confirm" in facts_text): out.append(f"a verdict the engine did not give: '{m.group(0)}'"); break
    return out


def _call(system, messages, timeout):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key: raise RuntimeError("no ANTHROPIC_API_KEY on the server")
    body = {"model": MODEL, "max_tokens": 4000, "system": system, "messages": messages}
    req = urllib.request.Request(BASE + "/v1/messages", data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    blocks = out.get("content") or []
    text = "".join(b.get("text") or "" for b in blocks if isinstance(b, dict)).strip()
    if not text:
        kinds = ",".join(str(b.get("type")) for b in blocks if isinstance(b, dict)) or "none"
        raise RuntimeError(f"empty answer (stop_reason={out.get('stop_reason')}, blocks={kinds}, model={out.get('model')}, keys={','.join(out.keys())})")
    return text


def ask(facts, lang="en", kind="explain", timeout=25):
    """Ask the model, check the answer against the facts, ask once more if it broke a rule, give up (error) if it breaks them again."""
    pick = kind == "pick"
    user = (build_user_pick if pick else build_user)(facts, lang); system = SYSTEM_PICK if pick else SYSTEM
    msgs = [{"role": "user", "content": user}]
    text = _call(system, msgs, timeout)
    probs = grounding_problems(text, user, allow_praise=not pick)
    if probs:
        msgs += [{"role": "assistant", "content": text},
                 {"role": "user", "content": "Your answer broke the rules: " + "; ".join(probs) + ". Write it again using only what the facts say. Same language, same length limit."}]
        text = _call(system, msgs, timeout)
        probs = grounding_problems(text, user, allow_praise=not pick)
        if probs: raise RuntimeError("ungrounded answer: " + "; ".join(probs))
    return text


def handle(payload, log=None):
    """Returns (http status, body). Framework-free: make_router wraps it for FastAPI, tests call it directly."""
    facts, lang = payload.get("facts") or {}, payload.get("lang") or "en"
    kind = "pick" if payload.get("kind") == "pick" else "explain"
    with _lock:
        now = time.time()
        while _calls and now - _calls[0] > 3600: _calls.popleft()
        if len(_calls) >= int(os.environ.get("COACH_MAX_PER_HOUR", "300")): return 429, {"error": "too many requests"}
        _calls.append(now)
    t0 = time.time()
    try:
        text = ask(facts, lang, kind)
    except urllib.error.HTTPError as e:
        msg, code = f"API error {e.code}", 502
    except Exception as e:
        msg = str(e) or repr(e); code = 503 if "ANTHROPIC_API_KEY" in msg else 502
    else:
        ms = int((time.time() - t0) * 1000)
        if log: log({"type": "coach", "kind": kind, "model": MODEL, "ms": ms, "lang": lang, "participant": payload.get("participant"), "round": facts.get("round"),
                     "attempt": facts.get("attempt"), "facts": (build_user_pick if kind == "pick" else build_user)(facts, lang), "text": text})
        return 200, {"text": text, "model": MODEL, "ms": ms}
    if log: log({"type": "coach_error", "kind": kind, "error": msg})
    return code, {"error": msg}


def make_router(log=None):
    from fastapi import APIRouter
    from fastapi.responses import JSONResponse
    router = APIRouter()

    @router.post("/api/coach")
    def coach(payload: dict):                                # sync endpoint: FastAPI runs it in a worker thread
        code, body = handle(payload, log)
        return JSONResponse(body, status_code=code)

    return router

"""Create a character by sketching: POST /api/gen_face  ->  a cel-style character picture generated from the learner's sketch.

The page (paint.html, "Create character") sends the sketch (black strokes on white) after every pause. The server runs the sketch-to-image
model that is already loaded for the old drawing guidance (SD 1.5 anime base + cel-shading LoRAs + scribble ControlNet + LCM) and returns the
picture. When the learner likes the character, the page sends that picture through the normal upload route (SAM 3 parts -> shadow practice).

Framework-free core (FaceGen) so it can be tested without a GPU; make_router wraps it for FastAPI.
The model is told to draw a flat-colour, front-facing character with a visible neck and NO baked-in shadow (the shadow is what the learner practises)."""
import base64, io, json, re, threading, time

MAX_DATA_URL = 6_000_000          # bytes of base64 the page may send
PROMPT = ("1girl, solo, anime screenshot, 1990s cel animation, front view, looking at viewer, face, neck, shoulders, upper body, "
          "flat color, limited color palette, black outline, clean lineart, sharp outline, detailed eyes, detailed hair strands, plain white background")
NEGATIVE = ("lowres, blurry, painterly, watercolor, oil painting, airbrush, sketch, soft, gradient, soft shading, shadow, dark shading, "
            "photorealistic, realistic, bad anatomy, text, side view, profile, from behind, hands, hand over face, multiple people, cropped head")


def clean_extra(s):
    """The learner's optional extra words (hair colour, eyes ...): one short line, no control characters."""
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", str(s or "")).strip()
    return s[:120]


class FaceGen:
    def __init__(self, generate, log=None):
        """generate(sketch_data_url, prompt, negative, seed) -> PNG bytes. Raises if the model is not loaded."""
        self.generate, self.log, self.lock = generate, log, threading.Lock()

    def run(self, payload):
        """Returns (http status, body)."""
        img = payload.get("image")
        if not isinstance(img, str) or not img.startswith("data:image/") or len(img) > MAX_DATA_URL:
            return 400, {"error": "send the sketch as a PNG data URL"}
        try: seed = int(payload.get("seed", 42)) % (2 ** 31)
        except Exception: seed = 42
        extra = clean_extra(payload.get("prompt"))
        prompt = PROMPT + (", " + extra if extra else "")
        if not self.lock.acquire(blocking=False): return 429, {"error": "busy: the model is still drawing the last version"}
        t0 = time.time()
        try:
            png = self.generate(img, prompt, NEGATIVE, seed)
        except Exception as e:
            msg = str(e) or repr(e)
            if self.log: self.log({"type": "gen_face_error", "error": msg[:300]})
            return 503, {"error": msg[:300]}
        finally:
            self.lock.release()
        ms = int((time.time() - t0) * 1000)
        if self.log: self.log({"type": "gen_face", "ms": ms, "seed": seed, "extra": extra})
        return 200, {"image": base64.b64encode(png).decode(), "ms": ms, "seed": seed}


def make_router(generate, log=None):
    from fastapi import APIRouter, Request
    from fastapi.responses import JSONResponse
    gen = FaceGen(generate, log); r = APIRouter()

    @r.post("/api/gen_face")
    async def gen_face(request: Request):
        import asyncio
        try: payload = json.loads(await request.body())
        except Exception: return JSONResponse({"error": "bad request"}, status_code=400)
        code, body = await asyncio.to_thread(gen.run, payload)
        return JSONResponse(body, status_code=code)
    return r

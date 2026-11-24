"""Guidance server: iPad canvas -> sketch-controlled diffusion -> guidance image.

Run:  uvicorn server:app --host 0.0.0.0 --port 8000
Open on the iPad:  http://<laptop-ip>:8000
Untested skeleton: check the model ids and swap in an anime SD1.5 checkpoint.
"""
import asyncio
import base64
import io
import json
import os
import time
from pathlib import Path

import torch
from diffusers import ControlNetModel, LCMScheduler, StableDiffusionControlNetPipeline
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from PIL import Image, ImageOps

from light_service import LightService   # light dial -> shadow polygons (needs light_shadow.py next to it)
from fixed_face import FixedFaces   # fixed reference faces: faces/<name>.png + .json (annotate.html)
from shadow_pipeline import ShadowPipeline   # matting + regions + proxy fit -> shaded picture (needs bgremove.py, decompose.py, rembg)
from workspace import Workspace   # painting workspace (paint.html): colour layer, line art, region masks, saving the learner's work

# Swap BASE_MODEL for an anime SD1.5 checkpoint (local folder or Hugging Face id).
#   BASE_MODEL: a Hugging Face id (diffusers format) OR a local .safetensors/.ckpt file path.
#   CONTROLNET: try "lllyasviel/control_v11p_sd15s2_lineart_anime" for clean line art (verify the id).
#   CN_SCALE:   0.5-1.0. Lower = the model idealizes your lines more (better "guidance"); 1.0 = copy them.
#   SEED:       fixed seed so the same sketch gives the same guidance.
BASE = os.environ.get("BASE_MODEL", "stable-diffusion-v1-5/stable-diffusion-v1-5")
CONTROLNET = os.environ.get("CONTROLNET", "lllyasviel/control_v11p_sd15_scribble")
LCM_LORA = "latent-consistency/lcm-lora-sdv1-5"
DEFAULT_PROMPT = ("1girl, anime, face, upper body, cel shading, flat color, hard shadow, "
                  "clean outline, white background")
NEGATIVE = "lowres, blurry, gradient, soft shading, photorealistic, realistic, bad anatomy, text"
SIZE = int(os.environ.get("SIZE", "512"))
STEPS = int(os.environ.get("STEPS", "4"))
CN_SCALE = float(os.environ.get("CN_SCALE", "0.8"))
SEED = int(os.environ.get("SEED", "42"))
#   STYLE_LORA: optional cel-shading / flat-color LoRA (.safetensors file path or a Hugging Face id).
#   STYLE_LORA_WEIGHT: default weight (0.5-1.0) for entries without "|weight". Several LoRAs: separate with ";".
STYLE_LORA = os.environ.get("STYLE_LORA", "")
STYLE_LORA_WEIGHT = float(os.environ.get("STYLE_LORA_WEIGHT", "0.8"))

def parse_style_loras(spec: str, default_weight: float):
    """STYLE_LORA may list several LoRAs separated by ';', each optionally 'path|weight'.
    Example: C:\\models\\Mandio.safetensors|0.8;C:\\models\\CelshadedArtStylev2.safetensors|0.6"""
    out = []
    for item in filter(None, (x.strip() for x in spec.split(";"))):
        path, _, w = item.partition("|")
        out.append((path.strip(), float(w) if w.strip() else default_weight))
    return out


HERE = Path(__file__).parent
LOG_DIR = HERE / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / f"session_{int(time.time())}.jsonl"
IMG_DIR = LOG_DIR / "images"          # every sketch and its generated guidance image is saved here
IMG_DIR.mkdir(exist_ok=True)

app = FastAPI()
light = LightService(log_path=str(LOG_DIR / f"light_{int(time.time())}.jsonl"))
pipeline = ShadowPipeline()
fixed = FixedFaces(Path(__file__).parent / "faces")
work = Workspace(fixed, Path(__file__).parent / "saves")      # saves/<time>_<face>/ holds what learners save from paint.html
fixed_state = {"name": None}          # None = generated face (diffusion); a name = fixed reference face
last_light = {"az": 315.0, "el": 45.0, "intensity": 0.7}
prep = {"running": False, "pending": None}
clients = set()
busy = asyncio.Lock()
pipe = None


@app.on_event("startup")
def load_model():
    global pipe
    cn = ControlNetModel.from_pretrained(CONTROLNET, torch_dtype=torch.float16)
    if BASE.lower().endswith((".safetensors", ".ckpt")):
        p = StableDiffusionControlNetPipeline.from_single_file(
            BASE, controlnet=cn, torch_dtype=torch.float16, safety_checker=None
        )
    else:
        p = StableDiffusionControlNetPipeline.from_pretrained(
            BASE, controlnet=cn, torch_dtype=torch.float16, safety_checker=None
        )
    p.scheduler = LCMScheduler.from_config(p.scheduler.config)
    p.load_lora_weights(LCM_LORA, adapter_name="lcm")
    names, weights = ["lcm"], [1.0]
    for i, (path, w) in enumerate(parse_style_loras(STYLE_LORA, STYLE_LORA_WEIGHT)):
        name = f"style{i}"
        if os.path.isfile(path):
            p.load_lora_weights(os.path.dirname(path), weight_name=os.path.basename(path), adapter_name=name)
        else:
            p.load_lora_weights(path, adapter_name=name)
        names.append(name)
        weights.append(w)
        print(f"[lora] {name}: {path} (weight {w})")
    p.set_adapters(names, adapter_weights=weights)
    p.fuse_lora(adapter_names=names)
    p.to("cuda")
    pipe = p
    try:                                            # load + warm up the matting model now, not on the first stroke
        print(f"[shadow] matting warm-up: {pipeline.warm()} ms")
    except Exception as e:
        print("[shadow] matting warm-up failed:", repr(e))


def log(event: dict):
    event["server_time"] = time.time()
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


# AI parts: uploading your own face (SAM 3 part segmentation) and the AI coach (a language model words the engine's facts)
from upload_router import make_router as make_upload_router
from coach import make_router as make_coach_router
app.include_router(make_upload_router(HERE / "faces", fixed))
app.include_router(make_coach_router(log))


def generate(data_url: str, prompt: str):
    """Canvas PNG (black lines on white) -> guidance PNG. Returns (b64, ms)."""
    raw = base64.b64decode(data_url.split(",", 1)[-1])
    img = Image.open(io.BytesIO(raw)).convert("L").resize((SIZE, SIZE))
    # Scribble ControlNet expects white lines on a black background.
    cond = ImageOps.invert(img).convert("RGB")
    t0 = time.time()
    out = pipe(
        prompt=prompt or DEFAULT_PROMPT,
        negative_prompt=NEGATIVE,
        image=cond,
        num_inference_steps=STEPS,
        guidance_scale=1.5,
        controlnet_conditioning_scale=CN_SCALE,
        generator=torch.Generator("cuda").manual_seed(SEED),
    ).images[0]
    ms = int((time.time() - t0) * 1000)
    stamp = int(time.time() * 1000)
    img.save(IMG_DIR / f"{stamp}_sketch.png")
    out.save(IMG_DIR / f"{stamp}_guidance.png")
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode(), ms, out


def generate_face(data_url: str, prompt: str, negative: str, seed: int) -> bytes:
    """'Create character' (paint.html): the learner's sketch -> a flat-colour character picture, PNG bytes.
    Same model as generate(), but a practice prompt (front view, neck visible, no baked-in shadow) and a seed chosen by the page."""
    if pipe is None:
        raise RuntimeError("the drawing model is not loaded on the server")
    raw = base64.b64decode(data_url.split(",", 1)[-1])
    im = Image.open(io.BytesIO(raw)).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im)
    img = bg.convert("L").resize((SIZE, SIZE))
    cond = ImageOps.invert(img).convert("RGB")                     # scribble ControlNet: white lines on black
    out = pipe(prompt=prompt, negative_prompt=negative, image=cond, num_inference_steps=STEPS, guidance_scale=1.5,
               controlnet_conditioning_scale=CN_SCALE, generator=torch.Generator("cuda").manual_seed(int(seed))).images[0]
    stamp = int(time.time() * 1000)
    img.save(IMG_DIR / f"{stamp}_char_sketch.png"); out.save(IMG_DIR / f"{stamp}_char.png")
    buf = io.BytesIO(); out.save(buf, format="PNG")
    return buf.getvalue()


from gen_router import make_router as make_gen_router
app.include_router(make_gen_router(generate_face, log))


async def broadcast(message: dict):
    text = json.dumps(message)
    for c in list(clients):
        try:
            await c.send_text(text)
        except Exception:
            clients.discard(c)


@app.get("/")
def index():
    return HTMLResponse((HERE / "canvas.html").read_text(encoding="utf-8"))


@app.get("/paint")
def paint_page():
    return HTMLResponse((HERE / "paint.html").read_text(encoding="utf-8"))


async def send_layers(ws, name):
    """Colour layer + line art + region masks of a fixed face, to the page that asked (not to everyone)."""
    try:
        msg = await asyncio.to_thread(work.layers_message, name)
        await ws.send_text(json.dumps(msg))
    except Exception as e:
        log({"type": "layers_error", "name": name, "error": repr(e)})
        print("[layers] could not build", name, repr(e))


async def save_work(ws, msg):
    try:
        info = await asyncio.to_thread(work.save, msg)
        log({"type": "work_saved", **info})
        await ws.send_text(json.dumps({"type": "saved", **info}))
    except Exception as e:
        log({"type": "save_error", "error": repr(e)})
        print("[save] failed", repr(e))


async def handle_canvas(msg: dict):
    """Run diffusion in its own task so the receive loop (and the light dial) is never blocked."""
    log({"type": "canvas_received", "prompt": msg.get("prompt", "")})
    if fixed_state["name"]:
        return  # a fixed reference face is selected: no generation, the shadows come from that face
    if busy.locked():
        return  # drop while generating; the next stroke end resends
    async with busy:
        b64, ms, img = await asyncio.to_thread(generate, msg["image"], msg.get("prompt", ""))
    log({"type": "guidance_sent", "latency_ms": ms})
    await broadcast({"type": "guidance", "image": b64, "latency_ms": ms})
    asyncio.create_task(prepare_shadow(img))      # background: matting + regions + proxy fit for the new picture


async def send_shadow_image(reply=None):
    """Shaded picture for the current light, as JPEG, to every client."""
    if reply is None:
        reply = await asyncio.to_thread(light.handle, {**last_light, "nolog": True})
    jpg = await asyncio.to_thread(pipeline.render_jpeg, reply)
    if jpg:
        await broadcast({"type": "shadow_image", "image": base64.b64encode(jpg).decode()})


face_lock = asyncio.Lock()      # one face switch at a time, in arrival order: the last request wins (two quick requests used to race)


async def select_face(name):
    async with face_lock:
        await _select_face(name)


async def _select_face(name):
    """Choose a fixed reference face (or None to go back to generated faces) and show it with the current light."""
    try:
        if not name:
            fixed_state["name"] = None
            await broadcast({"type": "face_loaded", "name": None})
            return
        info = await asyncio.to_thread(fixed.info, name)
        fixed_state["name"] = name
        log({"type": "face_selected", "name": name})
        await broadcast(info)
        cur = (last_light["az"], last_light["el"], last_light["intensity"])
        reply = await asyncio.to_thread(fixed.shadow, name, *cur)
        for _ in range(2):          # the dial / a round may have moved the light meanwhile: never send a stale light after a newer one
            now = (last_light["az"], last_light["el"], last_light["intensity"])
            if now == cur: break
            cur = now; reply = await asyncio.to_thread(fixed.shadow, name, *cur)
        await broadcast(reply)
        jpg = await asyncio.to_thread(fixed.render_jpeg, name, reply)
        await broadcast({"type": "shadow_image", "image": base64.b64encode(jpg).decode()})
    except Exception as e:
        log({"type": "face_error", "name": name, "error": repr(e)})
        print("[face] could not load", name, repr(e))


async def prepare_shadow(img):
    """Matting + decomposition for a new guidance picture (about 1 s). If another picture arrives meanwhile, the latest wins."""
    if prep["running"]:
        prep["pending"] = img
        return
    prep["running"] = True
    try:
        while img is not None:
            try:
                info = await asyncio.to_thread(pipeline.prepare, img)
                log({"type": "shadow_prepared", **info})
                await send_shadow_image()
            except Exception as e:                  # e.g. rembg not installed: the generic head preview keeps working
                log({"type": "shadow_prepare_error", "error": repr(e)})
                print("[shadow] prepare failed:", repr(e))
            img, prep["pending"] = prep["pending"], None
    finally:
        prep["running"] = False


async def light_worker(state: dict):
    """Latest-wins: while the dial moves, only the newest light message is computed."""
    try:
        while state["latest"] is not None:
            msg, state["latest"] = state["latest"], None
            last_light.update(az=float(msg.get("az", 0)), el=float(msg.get("el", 40)), intensity=float(msg.get("intensity", 0.7)))
            name = fixed_state["name"]
            if name:                        # fixed reference face: shadows from its own height map
                reply = await asyncio.to_thread(fixed.shadow, name, last_light["az"], last_light["el"], last_light["intensity"])
                log({"type": "light_fixed", "face": name, "az": last_light["az"], "el": last_light["el"], "intensity": last_light["intensity"]})
                await broadcast(reply)
                jpg = await asyncio.to_thread(fixed.render_jpeg, name, reply)
                await broadcast({"type": "shadow_image", "image": base64.b64encode(jpg).decode()})
            else:
                reply = await asyncio.to_thread(light.handle, msg)
                await broadcast(reply)          # iPad and Unity both receive the shadow polygons
                await send_shadow_image(reply)  # the same shadows drawn on the real guidance picture (after the first prepare)
    finally:
        state["running"] = False


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    clients.add(ws)
    await ws.send_text(json.dumps({"type": "base", "regions": light.base_regions()}))
    await ws.send_text(json.dumps({"type": "faces", "names": fixed.names(), "active": fixed_state["name"]}))
    light_state = {"latest": None, "running": False}
    try:
        while True:
            msg = json.loads(await ws.receive_text())
            kind = msg.get("type")
            if kind == "canvas":
                asyncio.create_task(handle_canvas(msg))
            elif kind == "face":
                asyncio.create_task(select_face(msg.get("name")))
            elif kind == "layers":
                asyncio.create_task(send_layers(ws, msg.get("name")))
            elif kind == "save":
                asyncio.create_task(save_work(ws, msg))
            elif kind == "light":
                light_state["latest"] = msg
                if not light_state["running"]:
                    light_state["running"] = True
                    asyncio.create_task(light_worker(light_state))
            else:
                log(msg)  # strokes, undo, clear, and any Unity-side events
    except WebSocketDisconnect:
        pass
    finally:
        clients.discard(ws)

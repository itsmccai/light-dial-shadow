"""Upload your own face.  POST /api/upload_face (raw image bytes in the body) -> {"job": id};  GET /api/upload_status/<id>.

Pipeline (about 20-60 s, once per face):
  1. normalise: EXIF rotation, fit into 512 x 512 on white
  2. foreground mask: the file's own transparency if it has any, otherwise rembg (isnet-anime, bgremove.py)
  3. SAM 3 text-prompted part segmentation (annotate_sam3.py) -> faces/<name>_parts.png + _parts.json
  4. checks (face found? neck? hair?), a neck is added under the chin when SAM 3 found none
  5. previews: the parts, and the shadow the engine will use as the answer
SAM 3 usually lives in its own conda environment: set SAM3_PYTHON to that python (default: the server's python).
SAM3_SCRIPT (default annotate_sam3.py next to this file) and SAM3_TIMEOUT (seconds, default 300) can be changed too.
The uploaded face has no 3D data: its height map is a dome inflated from the parts, so its answer is an estimate."""
import base64, io, json, os, subprocess, sys, threading, time, uuid
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).parent
MAX_BYTES = 15 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 60_000_000
try:                                                # iPad photos are often HEIC: readable when pillow-heif is installed (pip install pillow-heif)
    import pillow_heif; pillow_heif.register_heif_opener()
except Exception:
    pass
PREVIEW_LIGHT = (315.0, 45.0, 0.7)


def _jpeg_b64(img_bgr, q=88):
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(buf.tobytes()).decode()


def normalise(data):
    """Raw image bytes -> (bgr 512x512 on white, alpha 512x512 uint8 or None when the file had no real transparency)."""
    try:
        im = Image.open(io.BytesIO(data))
    except Exception:
        raise RuntimeError("This file is not a picture the server can read. Use a PNG or JPG (an iPad HEIC photo: choose it from Photos, or save it as JPG first).")
    im = ImageOps.exif_transpose(im); im.load()
    rgba = im.convert("RGBA")
    a = np.asarray(rgba)[..., 3]
    has_alpha = (a < 250).mean() > 0.02 and (a > 250).mean() > 0.05
    w, h = rgba.size; s = 512.0 / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    rgba = rgba.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("RGBA", (512, 512), (255, 255, 255, 0)); canvas.paste(rgba, ((512 - nw) // 2, (512 - nh) // 2))
    rgb = Image.new("RGB", (512, 512), (255, 255, 255)); rgb.paste(canvas, mask=canvas.split()[3])
    bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    return bgr, (np.asarray(canvas)[..., 3].copy() if has_alpha else None)


def default_matting(bgr):
    """rembg (anime model) -> alpha uint8. Needs rembg in the server's environment (the shadow pipeline needs it as well)."""
    import bgremove
    _, alpha = bgremove.remove_bg(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    return cv2.resize(np.asarray(alpha), (512, 512))


def add_neck_if_missing(faces_dir, name, alpha):
    """SAM 3 sometimes finds no neck. The engine needs one (the chin shadows it), so draw a plain block under the chin. Returns True if added."""
    pp, jp = faces_dir / (name + "_parts.png"), faces_dir / (name + "_parts.json")
    pmap = cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE); meta = json.loads(jp.read_text())
    ids = {v: int(k) for k, v in meta["parts"].items()}
    if "neck" in ids or "face" not in ids: return False
    face = pmap == ids["face"]; ys, xs = np.where(face)
    if len(ys) < 100: return False
    chin, cx, fw = int(np.percentile(ys, 99)), int(xs.mean()), int(xs.max() - xs.min())
    x0, x1 = max(0, cx - int(0.22 * fw)), min(511, cx + int(0.22 * fw)); y0, y1 = max(0, chin - 18), min(511, chin + int(0.45 * (ys.max() - ys.min())))
    neck = np.zeros(face.shape, bool); neck[y0:y1, x0:x1] = True
    neck &= (alpha > 127) & (pmap == 0)
    if neck.sum() < 400: return False
    nid = max(int(k) for k in meta["parts"]) + 1
    pmap[neck] = nid; meta["parts"][str(nid)] = "neck"
    cv2.imwrite(str(pp), pmap); jp.write_text(json.dumps(meta, indent=2))
    return True


class Uploader:
    """Framework-free job runner (make_router wraps it for FastAPI; tests call it directly)."""
    def __init__(self, faces_dir, fixed, matting=default_matting):
        self.faces_dir, self.fixed, self.matting = Path(faces_dir), fixed, matting
        self.jobs, self.jobs_lock, self.run_lock = {}, threading.Lock(), threading.Lock()

    def setj(self, jid, **kw):
        with self.jobs_lock: self.jobs[jid].update(kw)

    def submit(self, data):
        """Start a job. Returns (http status, body)."""
        if not data: return 400, {"error": "empty upload"}
        if len(data) > MAX_BYTES: return 413, {"error": "picture too large (15 MB max)"}
        jid = uuid.uuid4().hex[:8]
        with self.jobs_lock:
            for k in [k for k, v in self.jobs.items() if time.time() - v["t"] > 3600]: self.jobs.pop(k, None)
            self.jobs[jid] = {"t": time.time(), "state": "queued", "msg": "Uploaded"}
        t = threading.Thread(target=self.work, args=(jid, data), daemon=True); t.start()
        self.last_thread = t
        return 200, {"job": jid}

    def status(self, jid):
        with self.jobs_lock: j = dict(self.jobs.get(jid) or {})
        if not j: return 404, {"error": "unknown job"}
        j.pop("t", None); return 200, j

    def work(self, jid, data):
        faces_dir, fixed, setj = self.faces_dir, self.fixed, self.setj
        try:
            setj(jid, state="prepare", msg="Reading the picture…")
            bgr, alpha = normalise(data)
            name = "my_" + time.strftime("%m%d_%H%M%S") + "_" + jid[:3]
            img_path = faces_dir / (name + ".png"); cv2.imwrite(str(img_path), bgr)
            if not self.run_lock.acquire(blocking=False):
                setj(jid, msg="Another face is being processed, waiting…"); self.run_lock.acquire()
            try:
                setj(jid, state="matting", msg="Cutting the character out…")
                if alpha is None: alpha = self.matting(bgr)
                if (alpha > 127).mean() < 0.03: raise RuntimeError("Could not find a character in the picture. Try a picture with one character facing the viewer.")
                cv2.imwrite(str(faces_dir / (name + "_alpha.png")), alpha)
                setj(jid, state="sam3", msg="Finding face, neck and hair with SAM 3 (20-60 s)…")
                py = os.environ.get("SAM3_PYTHON") or sys.executable
                script = os.environ.get("SAM3_SCRIPT") or str(HERE / "annotate_sam3.py")
                p = subprocess.run([py, script, str(img_path)], capture_output=True, text=True, cwd=str(HERE),
                                   timeout=float(os.environ.get("SAM3_TIMEOUT", "300")))
                if p.returncode != 0:
                    tail = (p.stderr or p.stdout or "").strip().splitlines()[-3:]
                    raise RuntimeError("SAM 3 failed: " + " | ".join(tail))
            finally:
                self.run_lock.release()
            setj(jid, state="checks", msg="Checking the parts…")
            warn = []
            pp, jp = faces_dir / (name + "_parts.png"), faces_dir / (name + "_parts.json")
            if not pp.exists() or not jp.exists(): raise RuntimeError("SAM 3 wrote no parts.")
            pmap = cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE); meta = json.loads(jp.read_text())
            area = {v: int((pmap == int(k)).sum()) for k, v in meta["parts"].items()}
            if area.get("face", 0) < 2500: raise RuntimeError("SAM 3 did not find a face. Use a picture where one face is clearly visible, or change the picture.")
            if add_neck_if_missing(faces_dir, name, alpha): warn.append("No neck found: a simple neck block was added under the chin."); area["neck"] = 1
            if area.get("hair", 0) < 1500: warn.append("Little or no hair found: the hair shadow will be rough.")
            setj(jid, state="preview", msg="Computing the shadow…")
            fixed.faces.pop(name, None)
            reply = fixed.shadow(name, *PREVIEW_LIGHT)
            shadow_jpg = fixed.render_jpeg(name, reply)
            pv = cv2.imread(str(faces_dir / (name + "_parts_preview.png")))
            setj(jid, state="done", msg="Ready", name=name, warnings=warn, names=fixed.names(),
                 parts=sorted(area), preview_parts=_jpeg_b64(pv) if pv is not None else None,
                 preview_shadow=base64.b64encode(shadow_jpg).decode())
        except subprocess.TimeoutExpired:
            setj(jid, state="error", msg="SAM 3 took too long (timeout).")
        except Exception as e:
            setj(jid, state="error", msg=str(e) or repr(e))
            print("[upload] failed:", repr(e))


def make_router(faces_dir, fixed, matting=default_matting):
    from fastapi import APIRouter, Request
    from fastapi.responses import JSONResponse
    up, router = Uploader(faces_dir, fixed, matting), APIRouter()

    @router.post("/api/upload_face")
    async def upload_face(request: Request):
        code, body = up.submit(await request.body())
        return JSONResponse(body, status_code=code)

    @router.get("/api/upload_status/{jid}")
    def upload_status(jid: str):
        code, body = up.status(jid)
        return JSONResponse(body, status_code=code)

    return router

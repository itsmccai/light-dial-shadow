"""Fixed reference faces: faces/<name>.png (512 x 512) + faces/<name>.json (from annotate.html).
Optional faces/<name>_alpha.png (foreground mask); without it the background is removed with rembg once, at load.
Shadows come from a height map built from the marked shapes, then rounded into colour blocks. Used by server.py."""
import base64, io, json, threading, time
from collections import OrderedDict
from pathlib import Path
import numpy as np, cv2
from PIL import Image
import face_asset as fa

SHADE = {"face": (0.84, 0.78, 0.80), "hair": (0.74, 0.72, 0.80), "neck": (0.82, 0.78, 0.80)}   # BGR multipliers

class FixedFaces:
    def __init__(self, folder, cache_size=512):
        self.dir = Path(folder); self.faces = {}; self.cache = OrderedDict(); self.cache_size = cache_size
        self.lock = threading.Lock()

    def names(self):
        return sorted(p.stem for p in self.dir.glob("*.json") if (self.dir / (p.stem + ".png")).exists())

    def _load(self, name):
        if name in self.faces: return self.faces[name]
        img = cv2.imread(str(self.dir / (name + ".png")))
        if img is None: raise FileNotFoundError(name)
        img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
        ann = json.loads((self.dir / (name + ".json")).read_text())
        ap = self.dir / (name + "_alpha.png")
        if ap.exists():
            alpha = cv2.resize(cv2.imread(str(ap), 0), (512, 512))
        else:
            import bgremove
            _, alpha = bgremove.remove_bg(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            alpha = cv2.resize(np.asarray(alpha), (512, 512))
        clean = img.copy(); clean[alpha <= 127] = 255
        h, lab, masks = fa.build(clean, alpha, ann["face_poly"], ann["neck_poly"], tuple(ann["nose"]))
        self.faces[name] = dict(clean=clean, h=h, lab=lab, masks=masks)
        return self.faces[name]

    def info(self, name):
        f = self._load(name)
        ok, buf = cv2.imencode(".jpg", f["clean"], [cv2.IMWRITE_JPEG_QUALITY, 90])
        return {"type": "face_loaded", "name": name, "image": base64.b64encode(buf.tobytes()).decode()}

    def shadow(self, name, az, el, intensity):
        f = self._load(name)
        key = (name, round(az / 3), round(el / 3), round(intensity / 0.05))
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key); return self.cache[key]
        t0 = time.perf_counter()
        polys = fa.styled_polygons(f["h"], f["lab"], az, el, intensity)
        reply = {"type": "shadow", "az": az, "el": el, "intensity": intensity, "polys": polys,
                 "order": [p["region"] for p in polys], "ms": int((time.perf_counter() - t0) * 1000), "face": name}
        with self.lock:
            self.cache[key] = reply
            while len(self.cache) > self.cache_size: self.cache.popitem(last=False)
        return reply

    def render_jpeg(self, name, reply, quality=88):
        f = self._load(name); img = f["clean"].astype(np.float32); lab = f["lab"]
        for p in reply["polys"]:
            m = np.zeros(lab.shape, np.uint8)
            cv2.fillPoly(m, [np.array(p["poly"], np.int32)], 1)
            for hole in p["holes"]: cv2.fillPoly(m, [np.array(hole, np.int32)], 0)
            region = {"face": fa.FACE, "hair": fa.HAIR, "neck": fa.NECK}[p["region"]]
            m = m.astype(bool) & (lab == region)
            img[m] *= np.array(SHADE[p["region"]], np.float32)
        ok, buf = cv2.imencode(".jpg", np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes()

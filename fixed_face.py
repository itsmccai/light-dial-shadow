"""Fixed reference faces: faces/<name>.png (512 x 512) + faces/<name>.json (from annotate.html).
Optional faces/<name>_alpha.png (foreground mask); without it the background is removed with rembg once, at load.
Optional faces/<name>_parts.png + <name>_parts.json (part layers from annotate_sam3.py): they replace the hand-marked shapes, and
give the page one layer per part (face, neck, hair, ear, clothes, ...). A face may have only the parts files and no .json.
Shadows come from a height map built from the marked shapes, then rounded into colour blocks. Used by server.py."""
import base64, io, json, threading, time
from collections import OrderedDict
from pathlib import Path
import numpy as np, cv2
from PIL import Image
import face_asset as fa
import face_maps as fm

HAIR_LIT = (18, 14, 11)        # BGR added to lit hair
SHADE = {"face": (0.84, 0.78, 0.80), "hair": (0.74, 0.72, 0.80), "neck": (0.82, 0.78, 0.80)}   # BGR multipliers

class FixedFaces:
    def __init__(self, folder, cache_size=512):
        self.dir = Path(folder); self.faces = {}; self.cache = OrderedDict(); self.cache_size = cache_size
        self.lock = threading.Lock()

    def names(self):
        hand = {p.stem for p in self.dir.glob("*.json") if not p.stem.endswith(("_maps", "_parts")) and (self.dir / (p.stem + ".png")).exists()}
        hand |= {p.stem[:-6] for p in self.dir.glob("*_parts.json") if (self.dir / (p.stem[:-6] + ".png")).exists()}
        return sorted(hand | set(fm.names(self.dir)))       # hand-marked faces + faces that come as rendered maps (Unity)

    def assets(self, name):
        """Everything known about a face: clean, h, lab, masks, normal (or None), alpha. Used by layers.py."""
        return self._load(name)

    def _load(self, name):
        if name in self.faces: return self.faces[name]
        if fm.exists(self.dir, name):                       # rendered maps: height, labels and normals are given
            self.faces[name] = fm.load(self.dir, name)
            return self.faces[name]
        img = cv2.imread(str(self.dir / (name + ".png")))
        if img is None: raise FileNotFoundError(name)
        img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
        jp = self.dir / (name + ".json")
        ann = json.loads(jp.read_text()) if jp.exists() else {}
        parts = self._load_parts(name)
        ap = self.dir / (name + "_alpha.png")
        if ap.exists():
            alpha = cv2.resize(cv2.imread(str(ap), 0), (512, 512))
        else:
            import bgremove
            _, alpha = bgremove.remove_bg(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            alpha = cv2.resize(np.asarray(alpha), (512, 512))
        alpha = self._tidy_alpha(alpha)
        clean = img.copy(); clean[alpha <= 127] = 255
        if parts:
            grp = lambda *ids: np.isin(parts["map"], [int(i) for i, p in parts["ids"].items() if p in ids])
            fm_, nm_, hm_ = grp("face"), grp("neck"), grp("hair")
            nose = tuple(parts["nose"]) if parts.get("nose") else (tuple(ann["nose"]) if ann.get("nose") else self._guess_nose(fm_))
            h, lab, masks = fa.build(clean, alpha, ann.get("face_poly"), ann.get("neck_poly"), nose,
                                     face_mask=fm_ if fm_.any() else None, neck_mask=nm_ if nm_.any() else None, hair_mask=hm_ if hm_.any() else None)
        else:
            h, lab, masks = fa.build(clean, alpha, ann["face_poly"], ann["neck_poly"], tuple(ann["nose"]))
        self.faces[name] = dict(clean=clean, h=h, lab=lab, masks=masks, normal=None, alpha=alpha, source="hand", parts=parts)
        return self.faces[name]

    def _load_parts(self, name):
        """faces/<name>_parts.png (grey level = part index, 0 = none) + <name>_parts.json ({"parts": {"1": "face", ...}, "nose": [x, y]}), at 512 px."""
        pp, jp = self.dir / (name + "_parts.png"), self.dir / (name + "_parts.json")
        if not pp.exists() or not jp.exists(): return None
        m = cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE)
        if m is None: return None
        m = cv2.resize(m, (512, 512), interpolation=cv2.INTER_NEAREST)
        meta = json.loads(jp.read_text())
        return {"map": m, "ids": {str(k): v for k, v in meta["parts"].items()}, "nose": meta.get("nose")}

    @staticmethod
    def _guess_nose(face):
        """No nose given: a point a little below the middle of the face mask."""
        ys, xs = np.where(face)
        return (int(xs.mean()), int(ys.min() + 0.58 * (ys.max() - ys.min()))) if len(ys) else (256, 260)

    @staticmethod
    def _tidy_alpha(alpha, thr=200, r=7):
        """Soft matte -> clean silhouette: strict threshold, open away thin strands (e.g. a wall shadow the matting kept), keep the biggest piece."""
        m = (alpha > thr).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        n, cc, st, _ = cv2.connectedComponentsWithStats(m)
        if n > 1: m = (cc == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        return m * 255

    def info(self, name):
        f = self._load(name)
        ok, buf = cv2.imencode(".jpg", f["clean"], [cv2.IMWRITE_JPEG_QUALITY, 90])
        return {"type": "face_loaded", "name": name, "image": base64.b64encode(buf.tobytes()).decode()}

    def shadow(self, name, az, el, intensity):
        f = self._load(name)
        key = (name, round(az), round(el), round(intensity / 0.05))   # 1 degree steps: a cached reply must stay within the page's 1 degree check (3 degree steps returned el 36.9 for a round at el 35)
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key); return self.cache[key]
        t0 = time.perf_counter()
        polys = fa.styled_polygons2(f["h"], f["lab"], az, el, intensity, normal=f.get("normal"))
        reply = {"type": "shadow", "az": az, "el": el, "intensity": intensity, "polys": polys,
                 "order": [p["region"] for p in polys], "ms": int((time.perf_counter() - t0) * 1000), "face": name}
        with self.lock:
            self.cache[key] = reply
            while len(self.cache) > self.cache_size: self.cache.popitem(last=False)
        return reply

    def render_jpeg(self, name, reply, quality=88):
        f = self._load(name); img = f["clean"].astype(np.float32); lab = f["lab"]; hair_shadow = np.zeros(lab.shape, bool)
        for p in reply["polys"]:
            m = np.zeros(lab.shape, np.uint8)
            cv2.fillPoly(m, [np.array(p["poly"], np.int32)], 1)
            for hole in p["holes"]: cv2.fillPoly(m, [np.array(hole, np.int32)], 0)
            region = {"face": fa.FACE, "hair": fa.HAIR, "neck": fa.NECK}[p["region"]]
            m = m.astype(bool) & (lab == region)
            img[m] *= np.array(SHADE[p["region"]], np.float32)
            if region == fa.HAIR: hair_shadow |= m
        if hair_shadow.any():          # black hair hides a multiply shadow, so the LIT hair is lifted instead (a cool sheen)
            lit = (lab == fa.HAIR) & ~hair_shadow
            img[lit] += np.array(HAIR_LIT, np.float32)
        ok, buf = cv2.imencode(".jpg", np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes()

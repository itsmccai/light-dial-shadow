"""Teaching layers of a fixed reference face, for the painting workspace (paint.html).

  flat   : the colour layer WITHOUT baked-in shading (skin = one flat colour, hair = one flat colour, clothes posterised)
  line   : the line art, black strokes on transparent, drawn at 2 x resolution so it stays crisp on the iPad
  regions: face / hair / neck masks (R, G, B of a 512 px PNG) so the page can check the learner's shadow per region
  parts  : the character split into part layers (index map + list), so the learner paints one part at a time

If faces/<name>_flat.png or faces/<name>_line.png exist they are used instead of the automatic ones (for example the
clean layers of a Unity head, or an artist's own line art). Framework-free: numpy + OpenCV only."""
import base64
from pathlib import Path
import numpy as np, cv2
import face_asset as fa

OUT = 1024                      # size of the layers sent to the page
INK = (34, 30, 44)              # BGR of the line colour
HAIR_MIN_L = 62                 # flat hair is lifted to at least this Lab L (0-255) so a multiply shadow still shows


def _bgr(lab_pixel):
    return cv2.cvtColor(np.asarray(lab_pixel, np.float32).reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_LAB2BGR).reshape(3)


def flat_colour(clean, lab, alpha, ear_hint=None):
    """Colour layer at 512 px (BGR, white background). ear_hint: optional 512 px bool mask of the ears (from the part layers)."""
    out = np.full(clean.shape, 255, np.uint8)
    sm = cv2.medianBlur(cv2.bilateralFilter(clean, 9, 40, 9), 5)
    L = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(np.float32)
    fg = alpha > 127
    rest = fg & (lab == 0)                                              # clothes, accessories, ears: not part of the marked regions
    skin = (lab == fa.FACE) | (lab == fa.NECK)
    ears = np.zeros(lab.shape, bool)
    med = None
    if skin.any():
        Ls = L[skin]
        med = np.median(Ls[Ls[:, 0] > np.percentile(Ls[:, 0], 40)], axis=0)        # lit skin
        dist = np.abs(L[..., 1] - med[1]) + np.abs(L[..., 2] - med[2])
        near_face = cv2.dilate((lab == fa.FACE).astype(np.uint8), np.ones((61, 61), np.uint8)).astype(bool)
        ears = rest & near_face & (dist < 22) & (L[..., 0] > med[0] - 112) & (L[..., 2] > med[2] - 6)   # skin outside the marked face: ears (often in hair shadow), forehead between bangs; blue-ish hair is excluded by the b channel
        ears = cv2.morphologyEx(ears.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        if ear_hint is not None: ears = ears | (ear_hint & rest)
        rest = rest & ~ears
    pockets = np.zeros(lab.shape, bool)
    hair_lab = lab == fa.HAIR
    if hair_lab.any():                                                  # thin pockets between hair strands (the wall shows through the gap) touch the hair: they get the hair colour
        near_hair = cv2.dilate(hair_lab.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        r8 = rest.astype(np.uint8)
        dt = cv2.distanceTransform(r8, cv2.DIST_L2, 3)
        n, cc, st, _ = cv2.connectedComponentsWithStats(r8, connectivity=8)
        for i in range(1, n):
            x, y, w, h, _a = st[i]
            m = cc[y:y + h, x:x + w] == i
            if dt[y:y + h, x:x + w][m].max() < 5.5 and near_hair[y:y + h, x:x + w][m].any():      # thinner than 11 px
                pockets[y:y + h, x:x + w] |= m
        rest = rest & ~pockets
    if rest.sum() > 200:                                                # clothes etc.: posterise with k-means
        X = L[rest]
        cv2.setRNGSeed(0)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.5)
        _, _, cen = cv2.kmeans(np.ascontiguousarray(X[::2]), 5, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        idx = ((X[:, None, :] - cen[None]) ** 2).sum(-1).argmin(1)
        cen_bgr = np.array([_bgr(c) for c in cen])
        out[rest] = cen_bgr[idx]
    if skin.any():
        like = skin & (dist < 16) & (L[..., 0] > med[0] - 70)           # skin-coloured pixels, baked soft shading included
        like = cv2.morphologyEx(like.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        out[like] = _bgr(med)
        out[ears] = _bgr(med)
        out[lab == fa.NECK] = _bgr(med)                                 # the neck has no features: one flat colour, no baked chin shadow
        feat = (lab == fa.FACE) & ~like                                 # eyes, brows, mouth keep their own (smoothed) pixels
        out[feat] = sm[feat]
    hair = lab == fa.HAIR
    if hair.any():
        hm = np.median(L[hair], axis=0); hm[0] = max(hm[0], HAIR_MIN_L)
        out[hair | pockets] = _bgr(hm)
    return out


def _xdog(gray, sigma=1.4, k=1.6, p=22.0, eps=-0.012, phi=18.0):
    g1 = cv2.GaussianBlur(gray, (0, 0), sigma); g2 = cv2.GaussianBlur(gray, (0, 0), sigma * k)
    d = (1 + p) * g1 - p * g2
    return np.where(d >= eps, 1.0, 1.0 + np.tanh(phi * (d - eps)))


def _ell(px, scale):
    n = int(round(px * scale)) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def face_detail(clean, lab, scale=2, thr=8.0):
    """Faint marks inside the face (nostrils, mouth, small creases) as an alpha mask at 512 * scale px.
    The general line detector misses them because they are low contrast; eyes, lashes and brows are left to it."""
    big = cv2.resize(clean, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    L = cv2.cvtColor(big, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    hp = cv2.GaussianBlur(L, (0, 0), 1.2) - cv2.GaussianBlur(L, (0, 0), 5.0)         # negative: darker than its surroundings
    face = cv2.resize((lab == fa.FACE).astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    inner = cv2.erode(face, _ell(16, scale)) > 0                                     # away from the face outline
    very_dark = (cv2.GaussianBlur(L, (0, 0), 1.0) < 125) & (face > 0)                # eyes, lashes, brows
    near_dark = cv2.dilate(very_dark.astype(np.uint8), _ell(24, scale)) > 0
    cand = ((hp < -thr) & inner & ~near_dark).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    keep = np.zeros(n, bool); keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 10 * scale * scale
    m = keep[cc].astype(np.float32)
    return (np.clip(cv2.GaussianBlur(m, (0, 0), 0.8) * 1.4, 0, 1) * 255).astype(np.uint8)


def line_art(clean, alpha, scale=2, lab=None, fine=False):
    """Line art as an alpha mask (uint8, 0-255) at 512 * scale px. With lab, faint face marks (nose, mouth) are added.
    fine=True: a more sensitive detector for soft, painterly pictures (generated or uploaded faces): it keeps hair strands, the ear,
    the collar and other faint lines that the default settings drop. Checked on a generated face and on a flat cel picture (no regression)."""
    big = cv2.resize(clean, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    a = cv2.resize(alpha, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR) > 127
    bil = (7, 40, 7) if fine else (9, 60, 9)
    g = cv2.cvtColor(cv2.bilateralFilter(big, *bil), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    ink = (_xdog(g, sigma=0.9, p=40.0, eps=0.0) < 0.5).astype(np.uint8) if fine else (_xdog(g) < 0.5).astype(np.uint8)
    fg = a.astype(np.uint8)
    sil = fg - cv2.erode(fg, np.ones((5, 5), np.uint8))                 # silhouette outline
    ink = (ink & cv2.dilate(fg, np.ones((5, 5), np.uint8))) | sil
    n, cc, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros(n, bool); keep[1:] = st[1:, cv2.CC_STAT_AREA] >= (10 if fine else 40) * scale          # drop specks
    ink = keep[cc].astype(np.float32)
    ink = np.clip(cv2.GaussianBlur(ink, (0, 0), 0.7) * 1.5, 0, 1)       # soft edge
    out = (ink * 255).astype(np.uint8)
    if lab is not None:
        out = np.maximum(out, (face_detail(clean, lab, scale).astype(np.float32) * 0.85).astype(np.uint8))
    return out


PART_ORDER = ["face", "neck", "hair", "ear", "clothes", "other"]       # the order the part buttons appear in (also a sensible painting order)
PART_NAME = {"face": "Face", "neck": "Neck", "hair": "Hair", "ear": "Ears", "clothes": "Clothes", "other": "Other"}
PART_REF = ("face", "neck", "hair")                                    # parts the shadow engine models: they have a reference shadow


def parts_of(f, lab, alpha):
    """The character split into part layers (like Live2D): returns (index map uint8 512 x 512, list of {id, name, ref}).
    From faces/<name>_parts.png when the face has one (SAM 3, see annotate_sam3.py); otherwise face / neck / hair from the
    marked regions and one 'other' part for everything else that is picture (ears, clothes, ...)."""
    masks = {}
    given = f.get("parts")
    if given:
        for idx, pid in given["ids"].items():
            m = given["map"] == int(idx)
            if m.any(): masks[pid] = m
    else:
        masks = {"face": lab == fa.FACE, "neck": lab == fa.NECK, "hair": lab == fa.HAIR}
        other = (alpha > 127) & (lab == 0)
        if other.sum() > 200: masks["other"] = other
    ids = [p for p in PART_ORDER if p in masks and masks[p].any()] + sorted(p for p in masks if p not in PART_ORDER and masks[p].any())
    pmap = np.zeros(lab.shape, np.uint8)
    for i, pid in enumerate(ids, 1): pmap[masks[pid] & (pmap == 0)] = i
    return pmap, [{"id": p, "name": PART_NAME.get(p, p.capitalize()), "ref": p in PART_REF} for p in ids]


def _png_b64(img):
    ok, buf = cv2.imencode(".png", img)
    return base64.b64encode(buf.tobytes()).decode()


def _read_layer(path, size):
    if not Path(path).exists(): return None
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return None if im is None else cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA if im.shape[0] > size else cv2.INTER_CUBIC)


class TeachingLayers:
    def __init__(self, fixed):
        self.fixed = fixed
        self.cache = {}

    def message(self, name):
        if name in self.cache: return self.cache[name]
        f = self.fixed.assets(name)
        clean, lab, alpha = f["clean"], f["lab"], f["alpha"]
        d = Path(self.fixed.dir)

        flat = _read_layer(d / (name + "_flat.png"), OUT)
        if flat is None and f.get("source") == "maps":                   # a rendered albedo (Unity) has no baked shading: use it as it is
            flat = cv2.resize(clean, (OUT, OUT), interpolation=cv2.INTER_CUBIC)
        elif flat is None and str(name).startswith("my_"):               # a face made with Create character: the picture is already soft cel art, flattening only loses hair shade / eye detail, so keep its own colours
            a = (alpha.astype(np.float32) / 255)[..., None]
            soft = cv2.edgePreservingFilter(clean, flags=1, sigma_s=40, sigma_r=0.25)
            flat = cv2.resize((soft * a + 255 * (1 - a)).astype(np.uint8), (OUT, OUT), interpolation=cv2.INTER_CUBIC)
        elif flat is None:                                               # a painted / generated face: take the baked shading out
            ear_hint = None
            if f.get("parts"):
                ear_ids = [i for i, p in f["parts"]["ids"].items() if p == "ear"]
                if ear_ids: ear_hint = f["parts"]["map"] == int(ear_ids[0])
            flat = cv2.resize(flat_colour(clean, lab, alpha, ear_hint), (OUT, OUT), interpolation=cv2.INTER_CUBIC)
        elif flat.ndim == 3 and flat.shape[2] == 4:                      # RGBA given: put it on white
            a = flat[..., 3:4].astype(np.float32) / 255
            flat = (flat[..., :3] * a + 255 * (1 - a)).astype(np.uint8)

        line = _read_layer(d / (name + "_line.png"), OUT)
        if line is None:
            ink = line_art(clean, alpha, scale=OUT // 512, lab=None if f.get("source") == "maps" else lab, fine=str(name).startswith("my_"))      # generated / uploaded pictures: the sensitive detector
        elif line.ndim == 3 and line.shape[2] == 4:
            ink = line[..., 3]
        else:                                                           # dark lines on light paper
            g = line if line.ndim == 2 else cv2.cvtColor(line, cv2.COLOR_BGR2GRAY)
            ink = 255 - g
        rgba = np.zeros((OUT, OUT, 4), np.uint8)
        rgba[..., 0], rgba[..., 1], rgba[..., 2], rgba[..., 3] = INK[0], INK[1], INK[2], ink

        reg = np.zeros((512, 512, 3), np.uint8)                          # BGR order: B = neck, G = hair, R = face
        reg[..., 2] = (lab == fa.FACE) * 255
        reg[..., 1] = (lab == fa.HAIR) * 255
        reg[..., 0] = (lab == fa.NECK) * 255

        pmap, plist = parts_of(f, lab, alpha)
        msg = {"type": "layers", "name": name, "size": OUT, "source": f.get("source", "hand"),
               "flat": _png_b64(flat), "line": _png_b64(rgba), "regions": _png_b64(reg),
               "parts": plist, "parts_map": _png_b64(pmap)}              # parts_map: grey levels 1..n = index into parts (0 = no part)
        self.cache[name] = msg
        return msg

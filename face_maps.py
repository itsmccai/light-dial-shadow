"""A reference face that comes as RENDERED MAPS (for example exported from a Unity head) instead of hand-marked shapes.

Files in faces/ for a face called <name>:
  <name>.png          flat colour picture, 512 x 512, white background (what the learner sees as the colour layer)
  <name>_ids.png      8-bit grey, 512 x 512:  0 background, 1 face skin (eyes / brows / mouth included),
                      2 hair, 3 neck and other body skin, 4 anything else (clothes ...)
  <name>_depth.png    height above the back plane, 16 bit. Either a real 16-bit grey PNG, or an 8-bit RGB PNG with the
                      high byte in R and the low byte in G (what Unity writes). Nearest surface = largest value.
  <name>_normal.png   (optional) 8-bit RGB, n = rgb / 255 * 2 - 1, x right, y UP, z towards the viewer (screen space)
  <name>_maps.json    {"height_px": 220}   the height that 65535 stands for, in 512-px units (orthographic camera:
                      metres * 512 / (2 * orthographic size)). Defaults to 200 if the file is missing.
  <name>_flat.png / <name>_line.png (optional) your own colour / line-art layers for the workspace (see layers.py).

The shadow engine only needs a height map h and a label map lab, so nothing in face_asset.py has to change:
this module just produces them (plus the optional normal map) from the maps."""
import json
from pathlib import Path
import numpy as np, cv2
import face_asset as fa

N = 512


def exists(folder, name):
    d = Path(folder)
    return all((d / f).exists() for f in (name + ".png", name + "_ids.png", name + "_depth.png"))


def names(folder):
    d = Path(folder)
    return sorted(p.name[:-len("_ids.png")] for p in d.glob("*_ids.png") if exists(d, p.name[:-len("_ids.png")]))


def _rgb01(path):
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None: raise FileNotFoundError(path)
    return im[..., ::-1].astype(np.float32)          # RGB


def _read_depth16(path):
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None: raise FileNotFoundError(path)
    if im.dtype == np.uint16:
        g = im if im.ndim == 2 else im[..., 0]
        return g.astype(np.float32) / 65535.0
    if im.ndim == 2:                                    # 8-bit grey: only 256 levels, still usable
        return im.astype(np.float32) / 255.0
    r, g = im[..., 2].astype(np.float32), im[..., 1].astype(np.float32)      # BGR(A) -> R high byte, G low byte
    return (r * 256.0 + g) / 65535.0


def load(folder, name):
    """-> dict(clean BGR 512, alpha uint8 512, lab uint8 512, h float32 512, normal float32 512x512x3 or None, masks)"""
    d = Path(folder)
    clean = cv2.imread(str(d / (name + ".png")), cv2.IMREAD_COLOR)
    ids = cv2.imread(str(d / (name + "_ids.png")), cv2.IMREAD_GRAYSCALE)
    if clean is None or ids is None: raise FileNotFoundError(name)
    meta = {}
    mp = d / (name + "_maps.json")
    if mp.exists(): meta = json.loads(mp.read_text())
    height_px = float(meta.get("height_px", 200.0))

    clean = cv2.resize(clean, (N, N), interpolation=cv2.INTER_AREA)
    ids = cv2.resize(ids, (N, N), interpolation=cv2.INTER_NEAREST)
    depth = cv2.resize(_read_depth16(d / (name + "_depth.png")), (N, N), interpolation=cv2.INTER_AREA)

    lab = np.zeros((N, N), np.uint8)
    lab[ids == 1] = fa.FACE; lab[ids == 2] = fa.HAIR; lab[ids == 3] = fa.NECK
    fg = ids > 0
    h = (depth * height_px).astype(np.float32)
    h[~fg] = 0
    clean = clean.copy(); clean[~fg] = 255

    normal = None
    npath = d / (name + "_normal.png")
    if npath.exists():
        n = _rgb01(npath) / 255.0 * 2.0 - 1.0
        n = cv2.resize(n, (N, N), interpolation=cv2.INTER_AREA)
        ln = np.maximum(np.sqrt((n ** 2).sum(-1, keepdims=True)), 1e-6)
        n = n / ln
        n[~fg] = (0.0, 0.0, 1.0)
        normal = n.astype(np.float32)

    alpha = (fg * 255).astype(np.uint8)
    masks = dict(fg=fg, face=lab == fa.FACE, hair=lab == fa.HAIR, neck=lab == fa.NECK)
    return dict(clean=clean, h=h, lab=lab, masks=masks, normal=normal, alpha=alpha, source="maps")

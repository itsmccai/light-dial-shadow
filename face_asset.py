"""Per-face shadow asset for the FIXED reference faces.
A face is described once by a few hand-marked shapes (face polygon, neck polygon, nose tip) in 512-px picture coordinates.
From these and the picture itself we build a height map that follows THIS face's outline, and compute shadows from it.
No fitting of a generic head, no depth model needed. Used offline per reference face; polygons come out in picture coordinates."""
import numpy as np, cv2
import light_shadow as ls

FACE, HAIR, NECK = ls.FACE, ls.HAIR, ls.NECK

def _dome(mask, height):
    """Inflate a mask into a dome whose outline is the mask outline (profile sqrt(2p - p^2) of the distance to the edge)."""
    d = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    if d.max() <= 0: return np.zeros(mask.shape, np.float32)
    p = d / d.max()
    return (height * np.sqrt(np.clip(2 * p - p * p, 0, 1))).astype(np.float32)

def _poly_mask(shape, poly):
    m = np.zeros(shape, np.uint8); cv2.fillPoly(m, [np.int32(poly)], 1); return m.astype(bool)

def build(clean_bgr, alpha, face_poly, neck_poly, nose, hair_dark=95, hair_ymax=345, n=512):
    """Returns (h, lab, masks). h: height map (n x n, 512-unit heights), lab: 0 bg / FACE / HAIR / NECK."""
    shape = alpha.shape
    fg = alpha > 127
    face = _poly_mask(shape, face_poly)
    neck = _poly_mask(shape, neck_poly) & fg & ~face
    lab_L = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2LAB)[..., 0]
    yy = np.mgrid[0:shape[0], 0:shape[1]][0]
    hair = fg & ~face & ~neck & (lab_L < hair_dark) & (yy < hair_ymax)
    hair = cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool) & ~face
    hf = _dome(face, 115.0)
    nx, ny = nose
    X, Y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    hf = hf + np.where(face, 20.0 * np.exp(-(((X - nx) / 9.0) ** 2 + ((Y - ny) / 15.0) ** 2)), 0)      # nose bump
    head = face | hair | neck
    hh = _dome(cv2.dilate(head.astype(np.uint8), np.ones((3, 3), np.uint8)), 150.0)      # one shell over the whole head
    h = np.zeros(shape, np.float32)
    h[face] = hf[face]
    h[hair] = hh[hair] + 28.0                      # hair sits on top of the head shell
    h[neck] = 30.0
    lab = np.zeros(shape, np.uint8); lab[face] = FACE; lab[neck] = NECK; lab[hair] = HAIR
    return h, lab, dict(face=face, hair=hair, neck=neck, fg=fg)

def compute(h, lab, az, el, intensity, n=256):
    """Shadow polygons in 512 picture coordinates (same format as light_shadow.compute)."""
    hs = cv2.resize(h, (n, n), interpolation=cv2.INTER_AREA) * (n / 512.0)
    ls_lab = cv2.resize(lab, (n, n), interpolation=cv2.INTER_NEAREST)
    sh = ls.shade(hs, az, el, intensity) & (ls_lab > 0)
    return ls.polygons(sh, ls_lab), sh, ls_lab


def stylize(mask, lab, sigma=6.0, open_r=3, min_area=300):
    """Round and simplify a geometric shadow mask (512 x 512, bool) the way a hand-drawn colour-block shadow looks:
    smooth outline, no specks, no tiny pieces. Works per region so shadows never leak across face / hair / neck."""
    out = np.zeros_like(mask, bool)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_r + 1, 2 * open_r + 1))
    for r in (FACE, HAIR, NECK):
        m = (mask & (lab == r)).astype(np.uint8)
        if not m.any(): continue
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
        g = (cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma) > 0.5) & (lab == r)
        nn, cc, st, _ = cv2.connectedComponentsWithStats(g.astype(np.uint8))
        for i in range(1, nn):
            if st[i, cv2.CC_STAT_AREA] >= min_area: out |= (cc == i)
    return out

def styled_polygons(h, lab, az, el, intensity, n=256, max_verts=14):
    """Geometric shadow at n px -> stylized at 512 -> polygons (512 coordinates, even-odd holes)."""
    hs = cv2.resize(h, (n, n), interpolation=cv2.INTER_AREA) * (n / 512.0)
    ls_lab = cv2.resize(lab, (n, n), interpolation=cv2.INTER_NEAREST)
    sh = ls.shade(hs, az, el, intensity) & (ls_lab > 0)
    sh = cv2.resize(sh.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST).astype(bool)
    sh = stylize(sh, lab)
    return ls.polygons(sh, lab, max_verts=max_verts, min_frac=0.0015, min_hole_frac=0.002)

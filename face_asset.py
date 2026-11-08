"""Per-face shadow asset for the FIXED reference faces.
A face is described once by a few hand-marked shapes (face polygon, neck polygon, nose tip) in 512-px picture coordinates.
From these and the picture itself we build a height map that follows THIS face's outline, and compute shadows from it.
No fitting of a generic head, no depth model needed. Used offline per reference face; polygons come out in picture coordinates."""
import numpy as np, cv2
import light_shadow as ls

FACE, HAIR, NECK = ls.FACE, ls.HAIR, ls.NECK
NECK_H = 10.0      # neck surface sits low so the chin throws a visible shadow onto it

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
    lab_L0 = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2LAB)[..., 0]
    neck = _poly_mask(shape, neck_poly)
    ys, xs = np.where(neck)
    if len(ys):                                               # carry the neck straight up under the chin, so the chin can shadow it
        x0, x1, y0 = xs.min() + 20, xs.max() - 20, ys.min()
        up = np.zeros(shape, bool); up[max(0, y0 - 90):y0, max(0, x0):x1] = True
        neck = neck | (up & (lab_L0 >= hair_dark))
    neck = neck & fg & ~face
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
    h[neck] = NECK_H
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


# ---------------------------------------------------------------------------------------------------------
# v2: continuous shadow field. Instead of a yes/no shadow mask we compute a signed field F (>0 = in shadow) that changes
# smoothly with the light, smooth it per region and cut it at 0. Contours are round, and the shape morphs continuously
# as the dial moves (no jumps). Face shadow is capped so a face is never all dark (anime colour blocks need a lit side).
FACE_MAX_SHADOW = 0.35      # at most this fraction of the face may be in shadow (hand-drawn anime faces keep most of the face lit)
FACE_MIN_SHADOW = 0.03      # below this the shadow is dropped (no specks)
HAIR_SHADOW = True          # hair gets large block shadows (from the head shell)

def shadow_field(h, az, el, intensity, n=256):
    """Signed shadow field at n px: >0 shadow. max(form term, cast term); both continuous in the light."""
    hs = cv2.resize(h, (n, n), interpolation=cv2.INTER_AREA) * (n / 512.0)
    L = ls.light_vec(az, el)
    gy, gx = np.gradient(hs)
    nx, ny, nz = -gx, +gy, np.ones_like(hs)
    nrm = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
    d = (nx * L[0] + ny * L[1] + nz * L[2]) / nrm
    form = (0.62 * (1 - intensity) - d) * 40.0
    hx, hy = L[0], -L[1]; hn = max(float(np.hypot(hx, hy)), 1e-4)
    dx, dy, tan_e = hx / hn, hy / hn, L[2] / hn
    if n not in ls._grid: ls._grid[n] = np.mgrid[0:n, 0:n]
    yy, xx = ls._grid[n]
    cast = np.full(hs.shape, -50.0, np.float32)
    for s in range(1, int(70 * n / 256), 2):
        sx = np.clip((xx + dx * s).round().astype(np.int32), 0, n - 1)
        sy = np.clip((yy + dy * s).round().astype(np.int32), 0, n - 1)
        cast = np.maximum(cast, hs[sy, sx] - (hs + s * tan_e + 1.0))
    return np.maximum(form, cast).astype(np.float32)

def smooth_regions(F, lab, sigma=5.0, sigma_hair=12.0):
    """Blur F inside each region only (normalised by the region mask), so shadows round off but never leak across regions."""
    out = np.zeros_like(F)
    for r in (FACE, HAIR, NECK):
        m = (lab == r).astype(np.float32)
        if not m.any(): continue
        sg = sigma_hair if r == HAIR else sigma
        w = cv2.GaussianBlur(m, (0, 0), sg) + 1e-6
        out = np.where(lab == r, cv2.GaussianBlur(F * m, (0, 0), sg) / w, out)
    return out

def shadow_mask(h, lab, az, el, intensity, n=256, sigma=5.0, min_area=250):
    F = shadow_field(h, az, el, intensity, n)
    F = cv2.resize(F, (512, 512), interpolation=cv2.INTER_CUBIC)
    F = smooth_regions(F, lab, sigma)
    out = np.zeros(lab.shape, bool)
    for r in (FACE, HAIR, NECK):
        if r == HAIR and not HAIR_SHADOW: continue
        reg = lab == r
        if not reg.any(): continue
        thr = 0.0
        if r == FACE:
            thr = max(0.0, float(np.quantile(F[reg], 1 - FACE_MAX_SHADOW)))       # cap shadow share
        m = (F > thr) & reg
        if r == FACE and m.sum() < FACE_MIN_SHADOW * reg.sum(): continue
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))   # remove thin strips
        nn, cc, st, _ = cv2.connectedComponentsWithStats(m)
        for i in range(1, nn):
            if st[i, cv2.CC_STAT_AREA] >= min_area: out |= (cc == i)
    return out

def styled_polygons2(h, lab, az, el, intensity, max_verts=40):
    sh = shadow_mask(h, lab, az, el, intensity)
    return ls.polygons(sh, lab, max_verts=max_verts, min_frac=0.0015, min_hole_frac=0.002)
"""Light-aware cel shadow from a simple head proxy (height field). Prototype v2.
Everything is computed at N px (default 256) and polygons are returned in 512-px canvas coordinates."""
import numpy as np, cv2
CANVAS = 512
N = 256
S = N / 512.0
BG, FACE, HAIR, NECK = 0, 1, 2, 3

def height_field(n=N):
    s = n / 512.0
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    x, y = x / s, y / s                                   # work in 512-px units
    cx, cy = 255.5, 300
    v = (y - cy) / 170.0
    taper = 1.0 - 0.42 * np.clip(v, 0, 1) ** 1.6          # pointed chin
    u = (x - cx) / (128.0 * taper)
    r2 = u**2 + v**2
    face = np.where(r2 < 1, 115.0 * np.sqrt(np.clip(1 - r2, 0, 1)), 0.0)
    nose = 20.0 * np.exp(-(((x - cx) / 9.0) ** 2 + ((y - 326) / 15.0) ** 2))
    face = face + np.where(face > 0, nose, 0)
    hu = (x - cx) / 170.0; hv = (y - 252) / 205.0
    hr2 = hu**2 + hv**2
    shell = np.where(hr2 < 1, 150.0 * np.sqrt(np.clip(1 - hr2, 0, 1)), 0.0)
    ax = np.abs(x - cx) / 128.0
    fringe = 232 + 16 * ax ** 1.5 + 9 * np.abs(np.sin(ax * 9.0))      # bangs: curved, with strand notches
    in_face = r2 < 1
    hair_mask = (shell > 0) & ((y < fringe) | ~in_face | (np.abs(x - cx) > 118 * taper))
    hair = np.where(hair_mask, shell + 28.0, 0.0)
    h = np.maximum(face, hair)
    neck = (np.abs(x - cx) < 46) & (y > 440) & (y < 505) & (h == 0)
    h = np.where(neck, 30.0, h)
    lab = np.zeros(h.shape, np.uint8)
    lab[face > 0] = FACE; lab[neck] = NECK; lab[hair > 0] = HAIR
    return (h * s).astype(np.float32), lab               # heights scale with the grid so slopes stay the same

def light_vec(az_deg, el_deg):
    a, e = np.radians(az_deg), np.radians(el_deg)
    # az is a SCREEN angle (0 right, 90 down, y down) but shade() works with y pointing up, so flip y here:
    # sun at the top of the dial must light the face from above (shadows fall downward).
    return np.array([np.cos(e) * np.cos(a), -np.cos(e) * np.sin(a), np.sin(e)], np.float32)

_grid = {}
def shade(h, az, el, intensity):
    n = h.shape[0]
    L = light_vec(az, el)
    gy, gx = np.gradient(h)
    nx, ny, nz = -gx, +gy, np.ones_like(h)
    nrm = np.sqrt(nx**2 + ny**2 + nz**2); nx, ny, nz = nx / nrm, ny / nrm, nz / nrm
    d = nx * L[0] + ny * L[1] + nz * L[2]
    form = d < 0.62 * (1 - intensity)
    hx, hy = L[0], -L[1]; hn = max(float(np.hypot(hx, hy)), 1e-4)
    dx, dy, tan_e = hx / hn, hy / hn, L[2] / hn
    if n not in _grid: _grid[n] = np.mgrid[0:n, 0:n]
    yy, xx = _grid[n]
    cast = np.zeros(h.shape, bool)
    for s in range(1, int(70 * n / 256), 2):
        sx = np.clip((xx + dx * s).round().astype(np.int32), 0, n - 1)
        sy = np.clip((yy + dy * s).round().astype(np.int32), 0, n - 1)
        cast |= h[sy, sx] > h + s * tan_e + 1.0
    return form | cast

def _iou(poly, mask):
    f = np.zeros(mask.shape, np.uint8); cv2.fillPoly(f, [poly.reshape(-1, 1, 2).astype(np.int32)], 1)
    i = int((f & mask).sum()); u = int((f | mask).sum())
    return i / u if u else 0.0

def _approx(cnt, max_verts):
    per = cv2.arcLength(cnt, True); eps = 0.004
    while True:
        poly = cv2.approxPolyDP(cnt, eps * per, True).reshape(-1, 2)
        if len(poly) <= max_verts or eps > 0.3: return poly
        eps *= 1.15

def _render(n, outer, holes):
    f = np.zeros((n, n), np.uint8); cv2.fillPoly(f, [outer.reshape(-1, 1, 2).astype(np.int32)], 1)
    for h in holes: cv2.fillPoly(f, [h.reshape(-1, 1, 2).astype(np.int32)], 0)
    return f

def polygons(shadow, label, max_shapes=6, max_verts=8, min_frac=0.004, min_hole_frac=0.004, min_iou=0.85):
    """One shape per connected shadow area per region (face / hair / neck). A shape is an outer polygon plus
    optional holes (draw with even-odd fill), so ring-shaped shadows stay ONE drawable shape."""
    n = shadow.shape[0]; min_area = min_frac * n * n; min_hole = min_hole_frac * n * n; k = 512 / n
    res = []
    for region, name in ((FACE, 'face'), (HAIR, 'hair'), (NECK, 'neck')):
        m = (shadow & (label == region)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) & (label == region).astype(np.uint8)
        cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hier is None: continue
        for i, c in enumerate(cnts):
            if hier[0][i][3] != -1 or cv2.contourArea(c) < min_area: continue      # outer contours only
            holes = []
            j = hier[0][i][2]
            while j != -1:
                if cv2.contourArea(cnts[j]) >= min_hole: holes.append(_approx(cnts[j], max_verts))
                j = hier[0][j][0]
            part = np.zeros((n, n), np.uint8); cv2.drawContours(part, [c], -1, 1, -1)
            for j2 in range(len(cnts)):
                if hier[0][j2][3] == i: cv2.drawContours(part, [cnts[j2]], -1, 0, -1)
            for mv in (max_verts, max_verts + 4, max_verts + 8):        # add vertices only where the shape needs them
                outer = _approx(c, mv)
                fit = _render(n, outer, holes)
                iou = int((fit & part).sum()) / max(1, int((fit | part).sum()))
                if iou >= min_iou: break
            res.append({'region': name, 'area': int(part.sum()), 'iou': iou,
                        'poly': (outer * k).round().astype(int).tolist(),
                        'holes': [(h * k).round().astype(int).tolist() for h in holes]})
    res.sort(key=lambda r: -r['area'])
    return res[:max_shapes]

_cache = {}
def compute(az, el, intensity, n=N):
    if n not in _cache: _cache[n] = height_field(n)
    h, lab = _cache[n]
    sh = shade(h, az, el, intensity) & (lab > 0)
    return polygons(sh, lab), sh, lab
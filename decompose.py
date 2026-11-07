"""Decompose a background-free guidance image into skin / other regions and fit the head proxy to the face,
so that light_shadow polygons can be drawn directly on the generated picture.

Input : <name>_clean.png (character on white) and <name>_alpha.png (foreground mask), made by bgremove.py
Usage : python decompose.py logs\\images\\x_guidance_clean.png [az el intensity]
Output: <name>_regions.png (flat colours), <name>_face.png (face mask), <name>_shadow.png (shadow overlay)
Needs : numpy, opencv-python only (k-means is OpenCV's, no scikit-learn)."""
import sys
from pathlib import Path
import numpy as np, cv2
import light_shadow as ls

def regions(clean, alpha, k=8, hue_weight=2.0):
    """k-means on the foreground in Lab (a,b weighted). Returns labels(-1 = background), centers(Lab), fg."""
    fg = alpha > 127
    sm = cv2.medianBlur(cv2.bilateralFilter(clean, 9, 40, 9), 5)
    lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(np.float32)
    X = lab[fg]; Xw = X.copy(); Xw[:, 1:] *= hue_weight
    cv2.setRNGSeed(0)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    _, _, cen = cv2.kmeans(np.ascontiguousarray(Xw[::3]), k, None, crit, 4, cv2.KMEANS_PP_CENTERS)
    l = np.argmin(((Xw[:, None, :] - cen[None, :, :]) ** 2).sum(-1), axis=1)      # assign every pixel
    centers = np.array([X[l == i].mean(0) if (l == i).any() else [0, 128, 128] for i in range(k)])
    labels = np.full(alpha.shape, -1, np.int32); labels[fg] = l
    return labels, centers, fg

def skin_clusters(centers):
    L, A, B = centers[:, 0], centers[:, 1], centers[:, 2]
    return [i for i in range(len(centers)) if A[i] >= 131 and B[i] >= 132 and L[i] >= 150]

def skin_pixels(clean, fg):
    """Per-pixel skin test on the smoothed picture. Needed for pale faces, where k-means merges skin into white hair/clothes."""
    sm = cv2.GaussianBlur(cv2.bilateralFilter(clean, 9, 40, 9), (0, 0), 2)
    lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(np.float32)
    return fg & (lab[..., 0] >= 150) & (lab[..., 1] >= 132) & (lab[..., 2] >= 132)

def _cut_neck(f):
    """The skin component often runs on into neck, chest and shoulders. Cut it where the width is smallest below the cheeks."""
    w = f.sum(1).astype(np.float32)
    rows = np.where(w > 0)[0]
    if len(rows) < 20: return f
    y0, y1 = rows[0], rows[-1]
    ws = np.convolve(w, np.ones(15, np.float32) / 15, mode='same')
    yp = y0 + int(np.argmax(ws[y0:y0 + int(0.6 * (y1 - y0)) + 1]))            # cheeks: widest row in the upper part
    hi = max(yp + 5, y1 - int(0.1 * (y1 - y0)))
    yc = yp + int(np.argmin(ws[yp:hi + 1]))                                    # neck: narrowest row below
    if ws[yc] > 0.85 * ws[yp] or yc <= yp + 10: return f
    g = f.copy(); g[yc:] = 0
    return g

def face_mask(labels, centers, extra=None):
    m = np.isin(labels, skin_clusters(centers))
    if extra is not None: m = m | extra
    m = m.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, comp, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 2: return m
    # the face is the largest skin component that is not touching the bottom edge only (shoulders)
    order = np.argsort(-st[1:, cv2.CC_STAT_AREA]) + 1
    best = order[0]
    for c in order:
        y0, h = st[c, cv2.CC_STAT_TOP], st[c, cv2.CC_STAT_HEIGHT]
        if y0 + h < labels.shape[0] - 3 or st[c, cv2.CC_STAT_AREA] > 0.7 * st[best, cv2.CC_STAT_AREA]:
            best = c; break
    f = (comp == best).astype(np.uint8)
    f = _cut_neck(f)
    f = cv2.morphologyEx(f, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    cnts, _ = cv2.findContours(f, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = max(cnts, key=cv2.contourArea)
    if extra is not None: big = cv2.convexHull(big)          # pale faces: the skin test only finds patches, the hull joins them
    out = np.zeros_like(f); cv2.drawContours(out, [big], -1, 1, -1)   # fills eyes/holes
    return out

_proxy = {}
def _proxy_face(n=512):
    if n not in _proxy:
        _, lab = ls.height_field(n); _proxy[n] = (lab == ls.FACE).astype(np.uint8)
    return _proxy[n]

def fit_proxy(face):
    """Similarity transform (scale s + shift) moving the proxy face onto the detected face. Returns (s, tx, ty, iou, c0)."""
    S = 128; k = 512 / S
    det = cv2.resize(face, (S, S), interpolation=cv2.INTER_AREA)
    pr = cv2.resize(_proxy_face(512), (S, S), interpolation=cv2.INTER_AREA)
    ys, xs = np.where(pr > 0.5); c0 = np.array([xs.mean(), ys.mean()])
    yd, xd = np.where(det > 0.5)
    if len(xd) == 0: return 1.0, 0.0, 0.0, 0.0, c0 * k
    cd = np.array([xd.mean(), yd.mean()])
    s0 = np.sqrt(len(xd) / max(1, len(xs)))
    def iou(s, tx, ty):
        M = np.array([[s, 0, c0[0] - s * c0[0] + tx], [0, s, c0[1] - s * c0[1] + ty]], np.float32)
        w = cv2.warpAffine(pr, M, (S, S), flags=cv2.INTER_NEAREST) > 0.5
        d = det > 0.5
        return (w & d).sum() / max(1, (w | d).sum())
    best = (-1, s0, cd[0] - c0[0], cd[1] - c0[1])
    for rng, step_s, step_t in ((0.35, 0.05, 6), (0.08, 0.01, 1.5)):
        _, s_c, tx_c, ty_c = best
        for s in np.arange(s_c * (1 - rng), s_c * (1 + rng) + 1e-6, s_c * step_s):
            for tx in np.arange(tx_c - 3 * step_t, tx_c + 3 * step_t + 1e-6, step_t):
                for ty in np.arange(ty_c - 3 * step_t, ty_c + 3 * step_t + 1e-6, step_t):
                    v = iou(s, tx, ty)
                    if v > best[0]: best = (v, s, tx, ty)
    v, s, tx, ty = best
    return s, tx * k, ty * k, v, c0 * k

def to_image(polys, s, tx, ty, c0):
    out = []
    for p in polys:
        f = lambda pts: [[int(round(s * (x - c0[0]) + c0[0] + tx)), int(round(s * (y - c0[1]) + c0[1] + ty))] for x, y in pts]
        out.append({**p, 'poly': f(p['poly']), 'holes': [f(h) for h in p.get('holes', [])]})
    return out

def render(clean, fg, face, polys, skin_pix, proxy_face):
    """Hard-edged cel shadows: multiply the picture inside each shadow shape by a shade colour (BGR)."""
    img = clean.copy().astype(np.float32)
    ys, _ = np.where(face > 0); chin = ys.max() if len(ys) else clean.shape[0]
    face_area = (proxy_face & (skin_pix | (face > 0))) & fg
    hair_area = fg & ~(skin_pix | (face > 0))
    yy = np.arange(clean.shape[0])[:, None] * np.ones((1, clean.shape[1]))
    SHADE = {'face': (0.84, 0.78, 0.80), 'hair': (0.74, 0.72, 0.80), 'neck': (0.82, 0.78, 0.80)}   # BGR multipliers: cool grey-violet, not brown
    for p in polys:
        m = np.zeros(face.shape, np.uint8)
        cv2.fillPoly(m, [np.array(p['poly'], np.int32)], 1)
        for h in p['holes']: cv2.fillPoly(m, [np.array(h, np.int32)], 0)
        m = m.astype(bool)
        if p['region'] == 'face':   m &= face_area
        elif p['region'] == 'hair': m &= hair_area & (yy < chin)
        else:                       m &= fg & skin_pix & (yy >= chin - 4)      # neck = skin below the chin, not the clothes
        img[m] *= np.array(SHADE[p['region']], np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)

def flatten_skin(clean, face, skin_pix, tol=11.0, l_min=110):
    """Cel-style flat base: paint the skin of the face one colour, so the shadows baked into the generated picture
    do not show under ours. Lines, eyes, brows and hair (different chroma or much darker) are left alone."""
    lab = cv2.cvtColor(clean, cv2.COLOR_BGR2LAB).astype(np.float32)
    inside = face.astype(bool)
    ref = inside & skin_pix
    if ref.sum() < 200: return clean
    med = np.median(lab[ref], axis=0)
    sm = cv2.bilateralFilter(clean, 9, 30, 9)
    ls_ = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(np.float32)
    near = inside & (np.abs(ls_[..., 1] - med[1]) <= tol) & (np.abs(ls_[..., 2] - med[2]) <= tol) & (ls_[..., 0] >= l_min)
    near = cv2.morphologyEx(near.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    dark = (near & (ls_[..., 0] < med[0] - 6)).astype(np.uint8)              # darker than the skin: baked shadow OR a thin line (nose, mouth)
    broad = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(bool)
    thin = dark.astype(bool) & ~cv2.dilate(broad.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    near &= ~thin                                                              # keep the thin ones, flatten the broad ones
    flat = np.uint8(np.clip(med, 0, 255))[None, None, :]
    flat_bgr = cv2.cvtColor(flat, cv2.COLOR_LAB2BGR)[0, 0]
    al = cv2.GaussianBlur(near.astype(np.float32), (0, 0), 2.5)[..., None]       # soft edge so the flat patch does not show a seam
    out = clean.astype(np.float32) * (1 - al) + flat_bgr.astype(np.float32)[None, None, :] * al
    return np.clip(out, 0, 255).astype(np.uint8)

def analyze(clean, alpha):
    """Everything needed to draw shadows on this picture: regions, face mask and the proxy fitted onto the face."""
    labels, centers, fg = regions(clean, alpha)
    face = face_mask(labels, centers)
    sp = skin_pixels(clean, fg)
    if face.sum() < 0.02 * fg.sum():                          # clusters found no usable face -> per-pixel skin
        face = face_mask(labels, centers, sp)
    s, tx, ty, iou, c0 = fit_proxy(face)
    skin_pix = np.isin(labels, skin_clusters(centers)) | sp
    M = np.array([[s, 0, c0[0] - s * c0[0] + tx], [0, s, c0[1] - s * c0[1] + ty]], np.float32)
    proxy_face = cv2.warpAffine(_proxy_face(512), M, (face.shape[1], face.shape[0]), flags=cv2.INTER_NEAREST) > 0
    clean = flatten_skin(clean, face, skin_pix)
    return dict(clean=clean, fg=fg, face=face, skin_pix=skin_pix, proxy_face=proxy_face,
                fit=(s, tx, ty, c0), iou=iou, labels=labels, centers=centers)

def run(clean_path, az=315, el=45, it=0.7):
    p = Path(clean_path)
    alpha_path = p.with_name(p.name.replace('_clean', '_alpha'))
    clean = cv2.imread(str(p)); alpha = cv2.imread(str(alpha_path), 0)
    a = analyze(clean, alpha)
    shapes, _, _ = ls.compute(az, el, it)
    polys = to_image(shapes, *a['fit'])
    s, tx, ty, c0 = a['fit']
    return clean, a['fg'], a['face'], a['labels'], a['centers'], polys, (s, tx, ty, a['iou']), a['skin_pix'], a['proxy_face']

if __name__ == '__main__':
    a = sys.argv[1]; az, el, it = (float(x) for x in sys.argv[2:5]) if len(sys.argv) >= 5 else (315, 45, 0.7)
    clean, fg, face, labels, centers, polys, fit, skin_pix, proxy_face = run(a, az, el, it)
    base = Path(a).with_suffix('')
    cv2.imwrite(str(base) + '_face.png', face * 255)
    cv2.imwrite(str(base) + '_shadow.png', render(clean, fg, face, polys, skin_pix, proxy_face))
    print('fit scale %.2f shift (%.0f, %.0f) face IoU %.2f' % (fit[0], fit[1], fit[2], fit[3]))
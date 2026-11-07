"""Cel-style shadow guidance: turn a generated cel image into drawable shadow shapes.

Pipeline
  1. Denoise + quantize colors (k-means in Lab) -> a few flat regions, like a real cel.
  2. Detect shadow regions: a cluster that is darker than an adjacent cluster of similar hue
     (shadow of that lighter "parent" region) and shares a large part of its boundary with it.
  3. Simplify each shadow component into a few polygon vertices (approxPolyDP) so a novice can draw it.
  4. Order the shapes (big parent regions first, big shadows first) and render stage images.

Usage
  python shadow_guidance.py selftest
  python shadow_guidance.py run input.png out_dir [--k 10]

Needs:  pip install opencv-python scikit-learn numpy
Status: prototype, tested on a synthetic image only. Tune the thresholds on real generated images.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans

# Thresholds are in OpenCV 8-bit Lab units (L: 0-255, a/b: 0-255 with a 128 offset).
MIN_DL = 18          # a shadow must be at least this much darker than its parent
MAX_DAB = 32         # ...and have a similar hue (distance in a/b)
OUTLINE_L = 35       # clusters darker than this are treated as outline (pure black lines), never as shadow
MIN_SHARE = 0.25     # fraction of the shadow's boundary that touches the parent
MIN_AREA_FRAC = 0.0010   # drop shadow pieces smaller than this fraction of the image
MERGE_DIST = 8       # clusters closer than this in Lab are the same flat color
EPS_FRAC = 0.012     # polygon simplification strength (fraction of the perimeter)


def quantize(img_bgr, k=10, seed=0):
    """Return (label image, cluster centers in OpenCV Lab)."""
    smooth = cv2.bilateralFilter(img_bgr, 9, 40, 9)
    smooth = cv2.medianBlur(smooth, 5)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    km = KMeans(n_clusters=k, n_init=4, random_state=seed).fit(lab[::5])
    labels = km.predict(lab).reshape(img_bgr.shape[:2]).astype(np.uint8)
    labels = cv2.medianBlur(labels, 5)  # remove speckle
    return merge_close(labels, km.cluster_centers_)


def merge_close(labels, centers, thr=MERGE_DIST):
    """k-means often splits one flat color into several clusters; merge near-identical ones."""
    k = len(centers)
    parent = list(range(k))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i in range(k):
        for j in range(i + 1, k):
            if np.linalg.norm(centers[i] - centers[j]) < thr:
                parent[find(j)] = find(i)
    roots = sorted({find(i) for i in range(k)})
    remap = np.array([roots.index(find(i)) for i in range(k)], np.uint8)
    counts = np.bincount(labels.ravel(), minlength=k).astype(np.float64)
    new_centers = np.zeros((len(roots), 3), np.float32)
    for r_idx, r in enumerate(roots):
        members = [i for i in range(k) if find(i) == r]
        w = counts[members] + 1e-9
        new_centers[r_idx] = (centers[members] * w[:, None]).sum(0) / w.sum()
    return remap[labels], new_centers


def _border_background(labels, k):
    """The cluster that dominates the image border is the background."""
    border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    return int(np.bincount(border, minlength=k).argmax())


def find_shadow_clusters(labels, centers):
    """Return {shadow_cluster: parent_cluster}."""
    k = len(centers)
    bg = _border_background(labels, k)
    kernel = np.ones((3, 3), np.uint8)
    masks = [(labels == i).astype(np.uint8) for i in range(k)]
    relation = {}
    for j in range(k):
        if j == bg or centers[j][0] < OUTLINE_L or masks[j].sum() == 0:
            continue
        ring = cv2.dilate(masks[j], kernel, iterations=2) & (1 - masks[j])
        ring_total = int(ring.sum())
        if ring_total == 0:
            continue
        best, best_share = None, 0.0
        for i in range(k):
            if i in (j, bg) or masks[i].sum() == 0:
                continue
            dl = centers[i][0] - centers[j][0]
            dab = float(np.linalg.norm(centers[i][1:] - centers[j][1:]))
            if dl < MIN_DL or dab > MAX_DAB:
                continue
            share = float((ring & masks[i]).sum()) / ring_total
            if share > best_share:
                best, best_share = i, share
        if best is not None and best_share >= MIN_SHARE:
            relation[j] = best
    return relation


def extract_shadows(labels, centers, relation):
    """Simplified polygons for every shadow component."""
    h, w = labels.shape
    min_area = MIN_AREA_FRAC * h * w
    shapes = []
    for j, parent in relation.items():
        mask = (labels == j).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, comp, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for c in range(1, n):
            area = int(stats[c, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            cm = (comp == c).astype(np.uint8)
            cnts, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cnt = max(cnts, key=cv2.contourArea)
            poly = cv2.approxPolyDP(cnt, EPS_FRAC * cv2.arcLength(cnt, True), True)
            fill = np.zeros_like(cm)
            cv2.fillPoly(fill, [poly], 1)
            inter = int((fill & cm).sum())
            union = int((fill | cm).sum())
            shapes.append({
                "shadow_cluster": int(j),
                "parent_cluster": int(parent),
                "area": area,
                "vertices": int(len(poly)),
                "iou": inter / union if union else 0.0,
                "poly": poly.reshape(-1, 2).tolist(),
            })
    return shapes


def order_shapes(shapes, labels):
    """Big parent regions first, then big shadows first."""
    parent_area = {p: int((labels == p).sum()) for p in {s["parent_cluster"] for s in shapes}}
    shapes = sorted(shapes, key=lambda s: (-parent_area[s["parent_cluster"]], -s["area"]))
    for order, s in enumerate(shapes, 1):
        s["order"] = order
    return shapes


def render_stages(base_bgr, shapes, out_dir):
    """Stage k shows shadow outlines 1..k-1 in blue and the current one (k) in red."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for k in range(1, len(shapes) + 1):
        img = base_bgr.copy()
        for s in shapes[:k]:
            pts = np.array(s["poly"], np.int32).reshape(-1, 1, 2)
            color = (0, 0, 255) if s["order"] == k else (255, 120, 0)
            cv2.polylines(img, [pts], True, color, 2, cv2.LINE_AA)
            if s["order"] == k:
                overlay = img.copy()
                cv2.fillPoly(overlay, [pts], (0, 0, 255))
                img = cv2.addWeighted(overlay, 0.18, img, 0.82, 0)
        cv2.imwrite(str(out / f"stage_{k:02d}.png"), img)


def run(img_bgr, out_dir, k=10):
    labels, centers = quantize(img_bgr, k=k)
    relation = find_shadow_clusters(labels, centers)
    shapes = order_shapes(extract_shadows(labels, centers, relation), labels)
    render_stages(img_bgr, shapes, out_dir)
    summary = {
        "n_shapes": len(shapes),
        "mean_iou": float(np.mean([s["iou"] for s in shapes])) if shapes else 0.0,
        "mean_vertices": float(np.mean([s["vertices"] for s in shapes])) if shapes else 0.0,
        "shapes": shapes,
    }
    (Path(out_dir) / "shapes.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary


def synthetic_cel_face(size=512, noise=6.0, seed=0):
    """A fake cel face: flat colors + hard shadows + black outline + noise (like diffusion output)."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 255, np.uint8)
    skin, skin_sh = (200, 220, 255), (160, 185, 235)       # BGR
    hair, hair_sh = (120, 60, 70), (85, 40, 50)
    c = size // 2
    cv2.ellipse(img, (c, c + 20), (150, 190), 0, 0, 360, skin, -1)                       # face
    cv2.ellipse(img, (c, c - 120), (190, 110), 0, 180, 360, hair, -1)                    # hair
    cv2.fillPoly(img, [np.array([[c - 150, c + 40], [c - 60, c + 60], [c - 90, c + 190], [c - 130, c + 150]])],
                 skin_sh)                                                                  # cheek shadow
    cv2.fillPoly(img, [np.array([[c - 190, c - 120], [c - 80, c - 150], [c - 90, c - 60], [c - 180, c - 70]])],
                 hair_sh)                                                                  # hair shadow
    cv2.ellipse(img, (c, c + 20), (150, 190), 0, 0, 360, (20, 20, 20), 3)                # outline
    cv2.circle(img, (c - 60, c), 14, (20, 20, 20), -1)
    cv2.circle(img, (c + 60, c), 14, (20, 20, 20), -1)
    noisy = img.astype(np.float32) + rng.normal(0, noise, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def selftest():
    img = synthetic_cel_face()
    out = Path("shadow_selftest")
    out.mkdir(exist_ok=True)
    cv2.imwrite(str(out / "input.png"), img)
    s = run(img, out, k=8)
    print(f"shapes found: {s['n_shapes']} (expected 2)")
    print(f"mean IoU of simplified polygon vs original region: {s['mean_iou']:.3f}")
    print(f"mean vertices per shape: {s['mean_vertices']:.1f}")
    return s


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "selftest":
        selftest()
    elif len(sys.argv) >= 4 and sys.argv[1] == "run":
        k = int(sys.argv[sys.argv.index("--k") + 1]) if "--k" in sys.argv else 10
        image = cv2.imread(sys.argv[2])
        res = run(image, sys.argv[3], k=k)
        print({kk: vv for kk, vv in res.items() if kk != "shapes"})
    else:
        print(__doc__)
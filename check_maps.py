"""Check a face that came as rendered maps (for example from Unity's FaceMapExporter) before using it.

    python check_maps.py <name> [faces_folder]        e.g.  python check_maps.py unity1

Prints what is in the maps, warns about the usual mistakes (flipped normals, empty regions, wrong height scale),
and writes faces/<name>_check.png:  colour | region ids | height | normals | N.L from upper-left | engine shadow, upper-left | engine shadow, upper-right"""
import sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).parent))
import face_maps as fm
import face_asset as fa
import light_shadow as ls


def main(name, folder="faces"):
    folder = Path(folder)
    if not fm.exists(folder, name):
        print(f"missing files: need {name}.png, {name}_ids.png and {name}_depth.png in {folder}"); return 1
    f = fm.load(folder, name)
    lab, h, n, fg = f["lab"], f["h"], f["normal"], f["masks"]["fg"]
    warn = []
    print(f"{name}: foreground {fg.mean() * 100:.0f}% of the picture")
    for label, code in (("face", fa.FACE), ("hair", fa.HAIR), ("neck", fa.NECK)):
        c = int((lab == code).sum()); print(f"  {label:5s} {c:6d} px");
        if c < 500: warn.append(f"region '{label}' is (almost) empty: check the material keywords in the exporter")
    print(f"  height: max {h.max():.0f} px, face median {np.median(h[lab == fa.FACE]) if (lab == fa.FACE).any() else 0:.0f} px (hand-made faces use about 115)")
    if h.max() < 40: warn.append("heights are tiny: height_px in *_maps.json is probably too small")
    if h.max() > 400: warn.append("heights are huge: height_px in *_maps.json is probably too large")
    if n is None:
        print("  normal map: none (the engine derives normals from the height map)")
    else:
        nz = n[..., 2][fg]
        print(f"  normals: mean z {nz.mean():.2f}, {100 * (nz < 0).mean():.1f}% face away from the viewer")
        if nz.mean() < 0.4: warn.append("normals mostly do not face the viewer: z should point TOWARDS the viewer (y up, x right)")
        gy, gx = np.gradient(cv2.GaussianBlur(h, (0, 0), 3))
        g = np.dstack([-gx, +gy, np.ones_like(h)]); g /= np.linalg.norm(g, axis=-1, keepdims=True)
        m = (lab == fa.FACE)
        if m.any():
            agree = float((g[m] * n[m]).sum(-1).mean())
            print(f"  normals vs height-map slope on the face: mean dot {agree:.2f} (near 1 = consistent; low or negative = y flipped)")
            if agree < 0.5: warn.append("normal map and height map disagree: the normal map's Y (green) may be flipped, or heights are inverted")

    def panel(img): return cv2.resize(img, (384, 384), interpolation=cv2.INTER_AREA)
    pal = np.array([[255, 255, 255], [196, 200, 255], [60, 60, 60], [150, 210, 255], [200, 200, 200]], np.uint8)       # BGR for ids 0..4
    ids_vis = pal[np.clip(f["lab"], 0, 4)]
    ids_vis[(f["lab"] == 0) & fg] = pal[4]
    hv = (255 - np.clip(h / max(h.max(), 1) * 255, 0, 255)).astype(np.uint8); hv = cv2.cvtColor(hv, cv2.COLOR_GRAY2BGR)
    nv = np.full((512, 512, 3), 255, np.uint8)
    if n is not None: nv = np.clip((n * 0.5 + 0.5) * 255, 0, 255).astype(np.uint8)[..., ::-1]
    L = ls.light_vec(225, 45)
    if n is not None: d = (n * L).sum(-1)
    else:
        gy, gx = np.gradient(h); g = np.dstack([-gx, +gy, np.ones_like(h)]); g /= np.linalg.norm(g, axis=-1, keepdims=True); d = (g * L).sum(-1)
    lam = np.where(fg, np.clip(d, 0, 1) * 255, 255).astype(np.uint8); lam = cv2.cvtColor(lam, cv2.COLOR_GRAY2BGR)

    def shaded(az):
        img = f["clean"].astype(np.float32)
        polys = fa.styled_polygons2(f["h"], f["lab"], az, 45, 0.7, normal=f["normal"])
        for p in polys:
            m = np.zeros(lab.shape, np.uint8); cv2.fillPoly(m, [np.array(p["poly"], np.int32)], 1)
            for hole in p["holes"]: cv2.fillPoly(m, [np.array(hole, np.int32)], 0)
            img[m.astype(bool)] *= np.array([0.80, 0.70, 0.72], np.float32)
        return np.clip(img, 0, 255).astype(np.uint8)
    strip = np.hstack([panel(x) for x in (f["clean"], ids_vis, hv, nv, lam, shaded(225), shaded(315))])
    out = folder / f"{name}_check.png"; cv2.imwrite(str(out), strip)
    print(("WARNINGS:\n  - " + "\n  - ".join(warn)) if warn else "no problems found", f"\npreview: {out}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2: print(__doc__); sys.exit(1)
    sys.exit(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "faces"))

"""Score the shadow engine against real 3D shadows from Unity (GroundTruthShadows.cs).

    python eval_gt.py <name> [faces_folder] [--intensity 0.7] [--tol 6] [--raw-truth]

Needs in the folder: <name>.png, _ids.png, _depth.png, _normal.png, _maps.json  (from FaceMapExporter)
                     <name>_gt_meta.json and the <name>_gt_az*_el*.png files            (from GroundTruthShadows)
Regions scored: face and neck (hair, ears, clothes are not scored).

Truth = (N.L below the engine's threshold, same definition as the engine)  OR  (ray towards the light is blocked).
The real shadow is shown three ways, because bangs throw many thin strand shadows and "what a brush can follow" is a judgement:
  raw    exactly what the rays gave          clean  no strips thinner than 9 px, no blobs below 250 px (the old engine's own clean-up)
  block  strand shadows closed into blocks (13 px), then cleaned: what a person would paint as one shadow block.  <- default for the per-setting table
Metrics, with tolerance t px (default 6 = about one stroke at 512):
  P(t)  share of predicted shadow within t px of a real shadow      R(t)  share of real shadow within t px of a predicted one
  F1(t) their harmonic mean;  IoU for reference.   R1: face shadow sits on the side away from the light (centre of the shadow vs centre of the face; the neck is left out because it lies below the face whatever the light does).
  R2: shadow area is larger when the light is lower (more side-on), same azimuth.
Three engine settings are compared: OLD (35 % face cap, clean-up 9 px / 250 px: the engine before this validation), NEW (the engine as it is now) and NEW without any face cap.
Writes eval_<name>.csv and eval_<name>_old.png / _new.png / _nocap.png (red = only real, blue = only engine, purple = both)."""
import sys, json, csv, argparse
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).parent))
import face_maps as fm
import face_asset as fa
import light_shadow as ls

MIN_AREA, OPEN_K = 250, 9          # the 'clean' truth uses these (they are the OLD engine's values)
TARGET = dict(P=0.85, F1=0.70)


def clean(m):
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_K, OPEN_K)))
    nn, cc, st, _ = cv2.connectedComponentsWithStats(m)
    out = np.zeros(m.shape, bool)
    for i in range(1, nn):
        if st[i, cv2.CC_STAT_AREA] >= MIN_AREA: out |= (cc == i)
    return out


def dist_to(mask):
    return cv2.distanceTransform((~mask).astype(np.uint8) * 255, cv2.DIST_L2, 3) if mask.any() else np.full(mask.shape, 1e4, np.float32)


def metrics(pred, truth, tol):
    pa, ta = int(pred.sum()), int(truth.sum())
    inter, union = int((pred & truth).sum()), int((pred | truth).sum())
    iou = inter / union if union else 1.0
    if ta < MIN_AREA:                                    # no real shadow worth painting here
        return dict(P=None, R=None, F1=1.0 if pa < MIN_AREA else 0.0, IoU=iou, pred=pa, truth=ta)
    if pa == 0: return dict(P=None, R=0.0, F1=0.0, IoU=iou, pred=pa, truth=ta)
    P = float((dist_to(truth)[pred] <= tol).mean()); R = float((dist_to(pred)[truth] <= tol).mean())
    return dict(P=P, R=R, F1=(2 * P * R / (P + R) if P + R else 0.0), IoU=iou, pred=pa, truth=ta)


def side_ok(shadow, region, az):
    """True if the shadow centre lies on the side away from the light (screen: x right, y down; light comes from angle az)."""
    if shadow.sum() < MIN_AREA: return None
    ys, xs = np.nonzero(shadow); ry, rx = np.nonzero(region)
    off = np.array([xs.mean() - rx.mean(), ys.mean() - ry.mean()])
    to_light = np.array([np.cos(np.radians(az)), np.sin(np.radians(az))])
    return bool(off @ to_light < 0)


def block_truth(m):
    c = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
    return clean(c)


def make_truth(m, mode):
    return m if mode == "raw" else clean(m) if mode == "clean" else block_truth(m)


CONFIGS = {   # name: (FACE_MAX_SHADOW, FACE_MAX_SHADOW_LOW, OPEN_K, MIN_AREA)
    "old": (0.35, 0.35, 9, 250),
    "new": None,                                        # whatever face_asset.py has now
    "nocap": (1.0, 1.0, None, None),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("folder", nargs="?", default="faces")
    ap.add_argument("--intensity", type=float, default=0.7); ap.add_argument("--tol", type=float, default=6.0)
    ap.add_argument("--truth", choices=["raw", "clean", "block"], default="block", help="which version of the real shadow the per-setting table uses")
    a = ap.parse_args()
    folder = Path(a.folder)
    f = fm.load(folder, a.name)
    lab, h, nrm = f["lab"], f["h"], f["normal"]
    if nrm is None: print("need <name>_normal.png"); return 1
    mp = folder / f"{a.name}_gt_meta.json"
    if not mp.exists(): print(f"missing {mp.name}: run 'Export ground truth' in Unity and copy the _gt_ files here"); return 1
    meta = json.loads(mp.read_text())
    regions = {"face": lab == fa.FACE, "neck": lab == fa.NECK}
    both = regions["face"] | regions["neck"]

    worst = 0.0                                          # light convention: Unity's light in picture axes vs light_shadow.light_vec
    for s in meta["settings"]:
        worst = max(worst, float(np.abs(np.array(s["light_picture"]) - ls.light_vec(s["az"], s["el"])).max()))
    print(f"light convention: largest difference between Unity and the engine = {worst:.4f}  ({'ok' if worst < 1e-3 else 'MISMATCH: stop, the directions differ'})")

    saved = (fa.FACE_MAX_SHADOW, fa.FACE_MAX_SHADOW_LOW, fa.OPEN_K, fa.MIN_AREA)
    truths = {}
    for s in meta["settings"]:
        gt = cv2.imread(str(folder / s["file"]), cv2.IMREAD_GRAYSCALE)
        if gt is None: print("missing", s["file"]); return 1
        L = ls.light_vec(s["az"], s["el"])
        d = nrm[..., 0] * L[0] + nrm[..., 1] * L[1] + nrm[..., 2] * L[2]
        truths[(s["az"], s["el"])] = ((d < 0.62 * (1 - a.intensity)) | (gt == 255)) & (gt > 0)

    summary, rows, detail = {}, [], {}
    for cname, cfg in CONFIGS.items():
        fa.FACE_MAX_SHADOW, fa.FACE_MAX_SHADOW_LOW, fa.OPEN_K, fa.MIN_AREA = saved
        if cfg:
            fa.FACE_MAX_SHADOW, fa.FACE_MAX_SHADOW_LOW = cfg[0], cfg[1]
            if cfg[2] is not None: fa.OPEN_K, fa.MIN_AREA = cfg[2], cfg[3]
        preds = {(s["az"], s["el"]): fa.shadow_mask(h, lab, s["az"], s["el"], a.intensity, normal=nrm) for s in meta["settings"]}
        tiles = []
        for mode in ("raw", "clean", "block"):
            res = []
            for s in meta["settings"]:
                az, el = s["az"], s["el"]
                row = dict(config=cname, truth=mode, setting=f"az{az:g}_el{el:g}", az=az, el=el)
                tr_u = np.zeros_like(both); pr_u = np.zeros_like(both)
                for rn, rm in regions.items():
                    tr = make_truth(truths[(az, el)] & rm, mode); pr = preds[(az, el)] & rm
                    for k, v in metrics(pr, tr, a.tol).items(): row[f"{rn}_{k}"] = v
                    tr_u |= tr; pr_u |= pr
                fm_ = regions["face"]
                row["r1_pred"] = side_ok(pr_u & fm_, fm_, az); row["r1_truth"] = side_ok(tr_u & fm_, fm_, az)
                row["area_pred"] = int(pr_u.sum()); row["area_truth"] = int(tr_u.sum())
                res.append(row); rows.append(row)
                if mode == a.truth:
                    ov = np.clip(f["clean"].astype(np.float32) * 0.55 + 115, 0, 255)
                    ov[tr_u & ~pr_u] = (60, 60, 235); ov[pr_u & ~tr_u] = (235, 120, 60); ov[tr_u & pr_u] = (200, 60, 170)   # BGR
                    ov[~both] = 255
                    ov = np.ascontiguousarray(ov.astype(np.uint8))
                    cv2.putText(ov, f"az {az:g} el {el:g}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
                    tiles.append(cv2.resize(ov, (256, 256), interpolation=cv2.INTER_AREA))
            detail[(cname, mode)] = res
            def mean(v): v = [x for x in v if x is not None]; return float(np.mean(v)) if v else float("nan")
            sm = {rn: {k: mean([r[f"{rn}_{k}"] for r in res]) for k in ("P", "R", "F1", "IoU")} for rn in regions}
            r1p = sum(1 for r in res if r["r1_pred"] is True); r1n_p = sum(1 for r in res if r["r1_pred"] is not None)
            by = {(r["az"], r["el"]): r for r in res}
            els = sorted({r["el"] for r in res}); azs = sorted({r["az"] for r in res})
            r2 = sum(1 for az in azs if by[(az, els[0])]["area_pred"] >= 0.98 * by[(az, els[-1])]["area_pred"]) if len(els) >= 2 else 0
            summary[(cname, mode)] = dict(sm=sm, r1=f"{r1p}/{r1n_p}", r2=f"{r2}/{len(azs)}")
        per_el = len(meta["settings"]) // max(1, len({s["el"] for s in meta["settings"]}))
        cv2.imwrite(str(folder / f"eval_{a.name}_{cname}.png"), np.vstack([np.hstack(tiles[i:i + per_el]) for i in range(0, len(tiles), per_el)]))
    fa.FACE_MAX_SHADOW, fa.FACE_MAX_SHADOW_LOW, fa.OPEN_K, fa.MIN_AREA = saved

    keys = sorted({k for r in rows for k in r})
    with open(folder / f"eval_{a.name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)

    print(f"\nintensity {a.intensity}, tolerance {a.tol:g} px, {len(meta['settings'])} lighting settings")
    print(f"\nper setting: NEW engine against the '{a.truth}' real shadow")
    print(f"{'setting':14s} {'region':5s} {'truth':>6s} {'pred':>6s} {'P':>6s} {'R':>6s} {'F1':>6s} {'IoU':>6s}")
    fmt = lambda v: "   -  " if v is None else f"{v:6.2f}"
    for r in detail[("new", a.truth)]:
        for rn in regions:
            print(f"{r['setting']:14s} {rn:5s} {r[rn+'_truth']:6d} {r[rn+'_pred']:6d} {fmt(r[rn+'_P'])} {fmt(r[rn+'_R'])} {fmt(r[rn+'_F1'])} {fmt(r[rn+'_IoU'])}")
    print("\nsummary: mean over the settings; precision P, recall R, F1 (tolerance %g px)" % a.tol)
    print(f"{'engine':7s} {'real shadow':11s} | {'face P':>6s} {'R':>5s} {'F1':>5s} | {'neck P':>6s} {'R':>5s} {'F1':>5s} | R1 face  R2")
    for (cname, mode), v in summary.items():
        sm = v["sm"]
        print(f"{cname:7s} {mode:11s} | {sm['face']['P']:6.2f} {sm['face']['R']:5.2f} {sm['face']['F1']:5.2f} | {sm['neck']['P']:6.2f} {sm['neck']['R']:5.2f} {sm['neck']['F1']:5.2f} | {v['r1']:>7s}  {v['r2']}")
    print("\nR1: face shadow lies away from the light (13 settings have a face shadow >= 250 px).  R2: lower light -> more shadow, out of 8 azimuths.")
    sm = summary[("new", "block")]["sm"]
    print(f"provisional targets (NEW, block truth): face P>={TARGET['P']} {'PASS' if sm['face']['P'] >= TARGET['P'] else 'not yet'},  face F1>={TARGET['F1']} {'PASS' if sm['face']['F1'] >= TARGET['F1'] else 'not yet'}")
    print(f"\nwrote {folder / ('eval_' + a.name + '.csv')} and eval_{a.name}_old/new/nocap.png (rows = elevation, columns = azimuth)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

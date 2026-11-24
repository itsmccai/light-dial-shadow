"""How good is the UPLOAD route? Run a face with Unity ground truth through the real upload pipeline and score it.

    python eval_upload.py [vroid1 vroid2] [--truth <folder with <name>.png, _ids, _normal, _depth, _maps, _gt_*>] [--intensity 0.7] [--tol 6]

For each face, three versions of the engine are scored against the same Unity ray-cast truth (same metric as eval_gt.py: F1 within tol px,
'block' truth, face and neck separately):
  3D     engine fed with the REAL depth + normal maps         (this is the 0.85 number we already had)
  UP-ID  upload pipeline, but the cut-out is the true outline  (SAM 3 parts + dome height; isolates segmentation + dome)
  UP     the full upload pipeline: rembg cut-out + SAM 3 parts + dome height  (what a learner's picture really goes through)
The upload route never sees depth or normals: it only gets the flat picture.
Needs SAM3_PYTHON (python with sam3) in the environment, like the server. Run it with the server's .venv python.
Writes upload_eval/eval_upload.csv and upload_eval/<name>_<mode>_az*_el*.png (red = only real, blue = only engine, purple = both)."""
import sys, os, csv, json, argparse, time
from pathlib import Path
import numpy as np, cv2

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import face_maps as fm, face_asset as fa, light_shadow as ls, eval_gt as eg
import upload_router as ur
from fixed_face import FixedFaces

REGIONS = ("face", "neck")


def truth_sets(tdir, name, intensity):
    f = fm.load(tdir, name)
    meta = json.loads((Path(tdir) / f"{name}_gt_meta.json").read_text())
    truths = {}
    for s in meta["settings"]:
        gt = cv2.imread(str(Path(tdir) / s["file"]), cv2.IMREAD_GRAYSCALE)
        L = ls.light_vec(s["az"], s["el"]); n = f["normal"]
        d = n[..., 0] * L[0] + n[..., 1] * L[1] + n[..., 2] * L[2]
        truths[(s["az"], s["el"])] = ((d < 0.62 * (1 - intensity)) | (gt == 255)) & (gt > 0)
    return f, meta["settings"], truths


def run_upload(workdir, name, tdir, ideal_alpha, true_lab):
    """Push <name>.png through Uploader.work (the code the server runs). Returns the new face name in workdir."""
    data = (Path(tdir) / f"{name}.png").read_bytes()
    fixed = FixedFaces(workdir)
    if ideal_alpha: matting = lambda bgr: ((true_lab > 0) * 255).astype(np.uint8)
    else: matting = ur.default_matting
    up = ur.Uploader(workdir, fixed, matting)
    code, body = up.submit(data)
    if code != 200: raise RuntimeError(body)
    up.last_thread.join()
    st = up.status(body["job"])[1]
    if st.get("state") != "done": raise RuntimeError(f"upload failed for {name}: {st.get('msg')}")
    return fixed, st["name"], st.get("warnings", [])


def score(pred_masks, truths, tdir_f, labp, settings, tol):
    """pred_masks: {(az,el): bool shadow}. Regions for truth come from the truth ids, for the prediction from its own labels."""
    rows = []
    tl = tdir_f["lab"]
    for s in settings:
        az, el = s["az"], s["el"]
        row = dict(az=az, el=el)
        for rn in REGIONS:
            code = fa.FACE if rn == "face" else fa.NECK
            tr = eg.make_truth(truths[(az, el)] & (tl == code), "block")
            pr = pred_masks[(az, el)] & (labp == code)
            for k, v in eg.metrics(pr, tr, tol).items(): row[f"{rn}_{k}"] = v
        rows.append(row)
    return rows


def mean(v):
    v = [x for x in v if x is not None]; return float(np.mean(v)) if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", default=["vroid1", "vroid2"])
    ap.add_argument("--truth", default=str(HERE.parent / "ARGuidance" / "ARGuidance" / "FaceMaps"))
    ap.add_argument("--intensity", type=float, default=0.7); ap.add_argument("--tol", type=float, default=6.0)
    ap.add_argument("--modes", default="3D,UP-ID,UP")
    a = ap.parse_args()
    modes = a.modes.split(",")
    out = HERE / "upload_eval"; out.mkdir(exist_ok=True)
    allrows = []
    for name in a.names:
        print(f"\n=== {name} ===")
        tf, settings, truths = truth_sets(a.truth, name, a.intensity)
        for mode in modes:
            t0 = time.time()
            if mode == "3D":
                preds = {(s["az"], s["el"]): fa.shadow_mask(tf["h"], tf["lab"], s["az"], s["el"], a.intensity, normal=tf["normal"]) for s in settings}
                labp, warn = tf["lab"], []
            else:
                wd = out / f"{name}_{mode}"; wd.mkdir(exist_ok=True)
                fixed, fname, warn = run_upload(wd, name, a.truth, mode == "UP-ID", tf["lab"])
                g = fixed._load(fname)
                labp = g["lab"]
                preds = {(s["az"], s["el"]): fa.shadow_mask(g["h"], labp, s["az"], s["el"], a.intensity, normal=None) for s in settings}
                cv2.imwrite(str(out / f"{name}_{mode}_labels.png"), (labp * 60).astype(np.uint8))
            rows = score(preds, truths, tf, labp, settings, a.tol)
            both = tf["lab"] > 0
            for r, s in zip(rows, settings):
                r.update(face=name, mode=mode)
                if r["el"] in (20,) or (r["az"], r["el"]) == (315, 55):
                    tr_u = np.zeros_like(both); pr_u = np.zeros_like(both)
                    for rn in REGIONS:
                        code = fa.FACE if rn == "face" else fa.NECK
                        tr_u |= eg.make_truth(truths[(s["az"], s["el"])] & (tf["lab"] == code), "block"); pr_u |= preds[(s["az"], s["el"])] & (labp == code)
                    ov = np.clip(tf["clean"].astype(np.float32) * 0.55 + 115, 0, 255)
                    ov[tr_u & ~pr_u] = (60, 60, 235); ov[pr_u & ~tr_u] = (235, 120, 60); ov[tr_u & pr_u] = (200, 60, 170)
                    ov[~(both | (labp > 0))] = 255
                    cv2.imwrite(str(out / f"{name}_{mode}_az{s['az']:g}_el{s['el']:g}.png"), np.ascontiguousarray(ov.astype(np.uint8)))
            allrows += rows
            print(f"{mode:6s} done in {time.time() - t0:4.0f}s" + (f"  warnings: {warn}" if warn else ""))

    # summary
    print(f"\nintensity {a.intensity}, tolerance {a.tol:g} px, block truth; F1 = mean over azimuths")
    print(f"{'face':8s} {'mode':6s} | {'face F1':>7s} (el10  el20  el55) | {'neck F1':>7s} | {'face P':>6s} {'face R':>6s}")
    for name in a.names:
        for mode in modes:
            rs = [r for r in allrows if r["face"] == name and r["mode"] == mode]
            if not rs: continue
            byel = {e: mean([r["face_F1"] for r in rs if r["el"] == e]) for e in (10, 20, 55)}
            print(f"{name:8s} {mode:6s} | {mean([r['face_F1'] for r in rs]):7.2f} ({byel[10]:4.2f}  {byel[20]:4.2f}  {byel[55]:4.2f}) | {mean([r['neck_F1'] for r in rs]):7.2f} | "
                  f"{mean([r['face_P'] for r in rs]):6.2f} {mean([r['face_R'] for r in rs]):6.2f}")
    keys = sorted({k for r in allrows for k in r})
    with open(out / "eval_upload.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(allrows)
    print(f"\nwrote {out / 'eval_upload.csv'} and overlay pictures in {out}")


if __name__ == "__main__":
    sys.exit(main())

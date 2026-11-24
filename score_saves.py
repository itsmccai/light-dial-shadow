"""Score the saves made in Rounds mode again, offline, against the engine's reference shadow for the same light.

    python score_saves.py [saves_folder] [--faces faces] [--tol 6] [--out scores.csv]

For every saves/<time>_<face>/ whose meta.json says mode == "rounds" it reads shadow.png (the learner's shadow, 1024 px),
rebuilds the reference shadow for the round's light with the same engine the page used, and compares them on the face and
neck for the headline columns (the two parts the engine was checked against Unity ground truth); hair, face and neck also get
their own pixF1 / F1_tol columns (hair is the engine's rougher estimate and is not in the headline). One CSV row per round:
  pixF1, IoU        pixel overlap (what the page showed as the score)
  P, R, F1_tol      tolerance metrics as in eval_gt.py: P = share of the learner's shadow within tol px of the reference,
                    R = share of the reference within tol px of the learner's shadow, F1_tol = their harmonic mean
  outside           share of the learner's paint that fell outside face + neck (not scored)
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).parent))
from fixed_face import FixedFaces
import face_asset as fa

def dist_to(mask):
    return cv2.distanceTransform((~mask).astype(np.uint8) * 255, cv2.DIST_L2, 3) if mask.any() else np.full(mask.shape, 1e4, np.float32)

def f1(p, r): return 2 * p * r / (p + r) if p + r else 0.0

def score(mine, ref, tol):
    both = (mine & ref).sum(); nm, nr = mine.sum(), ref.sum()
    out = {"pixF1": 1.0 if nm + nr == 0 else 2 * both / (nm + nr), "IoU": 1.0 if (mine | ref).sum() == 0 else both / (mine | ref).sum()}
    if nm and nr:
        P = float((dist_to(ref)[mine] <= tol).mean()); R = float((dist_to(mine)[ref] <= tol).mean())
    else:
        P = R = 1.0 if nm == nr else 0.0                    # both empty: perfect; one empty: nothing matches
    out.update(P=P, R=R, F1_tol=f1(P, R)); return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("saves", nargs="?", default="saves"); ap.add_argument("--faces", default="faces")
    ap.add_argument("--tol", type=float, default=6.0); ap.add_argument("--out", default="scores.csv"); a = ap.parse_args()
    ff = FixedFaces(a.faces); rows = []
    for d in sorted(Path(a.saves).iterdir()):
        mp = d / "meta.json"
        if not mp.exists(): continue
        m = json.loads(mp.read_text())
        if m.get("mode") != "rounds" or not m.get("round"): continue
        name, light, rd = m["name"], m["light"], m["round"]
        img = cv2.imread(str(d / "shadow.png"), cv2.IMREAD_UNCHANGED)
        if img is None or img.ndim < 3 or img.shape[2] < 4: print("skip (no shadow.png):", d.name); continue
        alpha = cv2.resize(img[:, :, 3], (512, 512), interpolation=cv2.INTER_AREA) > 127
        lab = ff.assets(name)["lab"]; scored = (lab == fa.FACE) | (lab == fa.NECK); anypart = scored | (lab == fa.HAIR)
        reply = ff.shadow(name, light["az"], light["el"], light.get("it", 0.7))
        refs = {k: np.zeros((512, 512), np.uint8) for k in ("face", "neck", "hair")}
        for p in reply["polys"]:
            if p["region"] not in refs: continue
            t = np.zeros((512, 512), np.uint8); cv2.fillPoly(t, [np.array(p["poly"], np.int32)], 1)
            for h in p["holes"]: cv2.fillPoly(t, [np.array(h, np.int32)], 0)
            refs[p["region"]] |= t
        ids = {"face": fa.FACE, "neck": fa.NECK, "hair": fa.HAIR}
        refs = {k: (v > 0) & (lab == ids[k]) for k, v in refs.items()}
        ref = (refs["face"] | refs["neck"]) & scored; mine = alpha & scored
        row = {"folder": d.name, "participant": m.get("participant"), "condition": m.get("condition"), "phase": m.get("phase", "train"), "face": name, "round": rd["round"], "attempt": rd.get("attempt", 1),
               "az": light["az"], "el": light["el"], "seconds": m.get("seconds"), "strokes": m.get("ops"),
               "outside": round(float((alpha & ~anypart).sum() / max(1, alpha.sum())), 3), "page_score": rd.get("score")}
        row.update({k: round(v, 3) for k, v in score(mine, ref, a.tol).items()})
        for k in ("face", "neck", "hair"):                         # per part, on its own (hair: the engine's rougher estimate, not in the headline)
            sc = score(alpha & (lab == ids[k]), refs[k], a.tol); row[k + "_pixF1"] = round(sc["pixF1"], 3); row[k + "_F1_tol"] = round(sc["F1_tol"], 3)
        rows.append(row)
    if not rows: print("no round saves found in", a.saves); return
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} rounds -> {a.out}")
    for r in rows: print(f"{str(r['participant'] or '-'):>6} {r['condition'] or '-':>3} {r['phase']:>5} round {r['round']}.{r['attempt']} az{r['az']:>4} el{r['el']:>3}  pixF1 {r['pixF1']:.2f}  IoU {r['IoU']:.2f}  F1@{a.tol:g}px {r['F1_tol']:.2f}  (page showed {r['page_score']})")

if __name__ == "__main__": main()

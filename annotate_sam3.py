"""Split a reference face into part layers with SAM 3 (text prompts), once per face, offline.

    python annotate_sam3.py faces/ref2.png                  # writes faces/ref2_parts.png, ref2_parts.json, ref2_parts_preview.png
    python annotate_sam3.py faces/ref2.png --thr 0.35       # lower threshold if a part is missing
    python annotate_sam3.py faces/ref2.png --prompt hair="black hair" --prompt clothes="jacket"     # change a text prompt

Run it in the conda environment where SAM 3 is installed (not in the server's environment). The server needs nothing new:
when faces/<name>_parts.png and <name>_parts.json exist, fixed_face.py uses them instead of the hand-marked shapes
(face / neck / hair become the shadow engine's regions) and paint.html shows one layer per part.

Check the *_parts_preview.png before using it. Wrong part? Change the prompt or the threshold and run again, or edit
the grey-level image by hand (grey level = index in the json, 0 = no part).

SAM 3: https://github.com/facebookresearch/sam3 (needs access to the checkpoints on Hugging Face, `hf auth login`)."""
import argparse, json, sys
from pathlib import Path
import numpy as np, cv2

N = 512                                              # same size as the reference faces

# part -> text prompts whose masks are merged into it (features such as eyes and mouth belong to the face part)
PROMPTS = {
    "face":    ["face", "eye", "eyebrow", "nose", "mouth"],
    "neck":    ["neck"],
    "hair":    ["hair"],
    "ear":     ["ear"],
    "clothes": ["clothes"],
}
# when two parts claim the same pixel the later one wins (hair in front of the face, the face in front of the neck, ...)
PRIORITY = ["clothes", "neck", "ear", "face", "hair"]
INDEX_ORDER = ["face", "neck", "hair", "ear", "clothes"]         # grey level 1, 2, 3, ... in the output
CLOSE = {"neck": 9, "clothes": 15}                                      # smooth ragged edges / fill holes (px at 512) for parts SAM cuts roughly
COLOURS = {"face": (60, 130, 240), "neck": (200, 90, 120), "hair": (160, 150, 20), "ear": (150, 60, 200), "clothes": (70, 170, 80)}


def load_sam3():
    """Returns segment(prompt) -> list of (mask bool H x W, score). The image is set once; each prompt is a fresh text query."""
    import torch
    from PIL import Image
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    model = build_sam3_image_model()
    processor = Sam3Processor(model)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = lambda: torch.autocast(dev, dtype=torch.bfloat16)           # the checkpoint is bf16: run everything under autocast (as in the SAM 3 README)
    print("device:", dev)

    def start(image_path):
        im = Image.open(image_path).convert("RGB")
        with torch.inference_mode(), amp():
            state = processor.set_image(im)

        def segment(prompt):
            with torch.inference_mode(), amp():
                if hasattr(processor, "reset_all_prompts"): processor.reset_all_prompts(state)
                out = processor.set_text_prompt(state=state, prompt=prompt)
            masks, scores = out["masks"], out["scores"]
            masks = masks.detach().float().cpu().numpy() if hasattr(masks, "detach") else np.asarray(masks, np.float32)
            scores = scores.detach().float().cpu().numpy() if hasattr(scores, "detach") else np.asarray(scores, np.float32)
            masks = masks.reshape(-1, masks.shape[-2], masks.shape[-1]) > 0.5
            return [(m, float(s)) for m, s in zip(masks, np.ravel(scores))]
        return segment, im.size
    return start


def run(image_path, start, prompts=None, thr=0.4, out_dir=None, alpha_path=None):
    """Segment, merge, resolve overlaps, write <name>_parts.png / .json / _preview.png. Returns (index map, names, nose)."""
    prompts = prompts or PROMPTS
    image_path = Path(image_path); out_dir = Path(out_dir or image_path.parent); name = image_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    segment, _size = start(str(image_path))
    img = cv2.resize(cv2.imread(str(image_path)), (N, N), interpolation=cv2.INTER_AREA)
    fg = None
    ap = Path(alpha_path) if alpha_path else image_path.with_name(name + "_alpha.png")
    if ap.exists(): fg = cv2.resize(cv2.imread(str(ap), 0), (N, N)) > 127          # keep every part inside the cut-out silhouette

    masks, nose = {}, None
    for part, texts in prompts.items():
        merged = np.zeros((N, N), bool)
        for t in texts:
            got = [(m, s) for m, s in segment(t) if s >= thr]
            if not got: print(f"  {part:8s} '{t}': nothing above {thr}"); continue
            for m, s in got:
                m = cv2.resize(m.astype(np.uint8), (N, N), interpolation=cv2.INTER_NEAREST) > 0
                if t == "nose" and (nose is None or s >= nose[0]):
                    ys, xs = np.where(m)
                    if len(ys): nose = (s, [int(xs.mean()), int(ys.mean())])
                merged |= m
            print(f"  {part:8s} '{t}': {len(got)} mask(s), best score {max(s for _, s in got):.2f}")
        if fg is not None: merged &= fg
        if merged.any(): merged = _clean(merged, close=CLOSE.get(part, 0))
        masks[part] = merged

    pmap = np.zeros((N, N), np.uint8); names = {}
    order = [p for p in INDEX_ORDER if p in masks and masks[p].any()]
    for i, p in enumerate(order, 1): names[str(i)] = p
    for p in PRIORITY:                                                       # paint low to high priority
        if p in order: pmap[masks[p]] = order.index(p) + 1
    if "face" not in order or "hair" not in order:
        print("WARNING: no face or no hair found: lower --thr or change the prompt; the shadow engine needs both.")
    cv2.imwrite(str(out_dir / (name + "_parts.png")), pmap)
    meta = {"parts": names, "nose": nose[1] if nose else None, "thr": thr, "prompts": prompts}
    (out_dir / (name + "_parts.json")).write_text(json.dumps(meta, indent=2))
    cv2.imwrite(str(out_dir / (name + "_parts_preview.png")), _preview(img, pmap, names))
    print("parts:", ", ".join(f"{n} ({int((pmap == int(i)).sum())} px)" for i, n in names.items()), "| nose:", meta["nose"])
    return pmap, names, meta["nose"]


def _clean(m, min_frac=0.0008, close=0):
    """Drop specks and fill pin holes (SAM masks can have both). close > 0: also close gaps of that size and fill holes up to ~1500 px."""
    m = m.astype(np.uint8)
    if close:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close)))
    n, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool); keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_frac * N * N
    m = keep[cc].astype(np.uint8)
    inv = 1 - m
    n, cc, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < (1500 if close else 40): m[cc == i] = 1
    return m.astype(bool)


def _preview(img, pmap, names):
    out = img.astype(np.float32)
    for i, p in names.items():
        c = np.array(COLOURS.get(p, (128, 128, 128)), np.float32)
        m = pmap == int(i)
        out[m] = 0.5 * out[m] + 0.5 * c
    out = out.astype(np.uint8)
    for k, (i, p) in enumerate(names.items()):
        cv2.rectangle(out, (8, 8 + 22 * k), (22, 22 + 22 * k), COLOURS.get(p, (128, 128, 128)), -1)
        cv2.putText(out, p, (30, 21 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("image", help="faces/<name>.png")
    ap.add_argument("--thr", type=float, default=0.4, help="score threshold (default 0.4)")
    ap.add_argument("--prompt", action="append", default=[], metavar="PART=TEXT", help="replace the text prompt(s) of a part, e.g. hair=\"black hair\"")
    ap.add_argument("--out", default=None, help="output folder (default: next to the image)")
    a = ap.parse_args(argv)
    prompts = {k: list(v) for k, v in PROMPTS.items()}
    for item in a.prompt:
        k, _, v = item.partition("=")
        if k not in prompts or not v: sys.exit(f"--prompt needs PART=TEXT with PART in {list(PROMPTS)}")
        prompts[k] = [t.strip() for t in v.split(",")]
    run(a.image, load_sam3(), prompts, a.thr, a.out)


if __name__ == "__main__":
    main()
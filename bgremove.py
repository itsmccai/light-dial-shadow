"""Remove the background of generated guidance images (anime-specific matting) and put the character on plain white.
Also removes the wall cast shadow, since it belongs to the background.

Setup (once, inside the .venv):  pip install rembg onnxruntime
Usage:  python bgremove.py logs\\images\\1793888103909_guidance.png            (one file)
        python bgremove.py logs\\images                                        (every *_guidance.png in the folder)
Output: <name>_clean.png  (character on white) and <name>_alpha.png (mask) next to the input.
The first run downloads the isnet-anime model (needs internet)."""
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image

_session = None

def remove_bg(img: Image.Image, bg=(255, 255, 255)):
    """Return (clean RGB image on bg colour, alpha mask as uint8)."""
    global _session
    from rembg import new_session, remove
    if _session is None:
        _session = new_session("isnet-anime")
    rgba = remove(img.convert("RGB"), session=_session).convert("RGBA")
    alpha = np.array(rgba)[:, :, 3]
    canvas = Image.new("RGB", rgba.size, bg)
    canvas.paste(rgba, mask=rgba.split()[3])
    return canvas, alpha

def main(arg):
    p = Path(arg)
    files = sorted(p.glob("*_guidance.png")) if p.is_dir() else [p]
    t0 = time.perf_counter()
    remove_bg(Image.new("RGB", (64, 64), (255, 255, 255)))          # warm-up: loads the model once
    print("model load + warm-up: %.1f s" % (time.perf_counter() - t0))
    for f in files:
        t1 = time.perf_counter()
        clean, alpha = remove_bg(Image.open(f))
        clean.save(f.with_name(f.stem + "_clean.png"))
        Image.fromarray(alpha).save(f.with_name(f.stem + "_alpha.png"))
        print("done", f.name, "%.0f ms" % ((time.perf_counter() - t1) * 1000), "foreground fraction", round(float((alpha > 127).mean()), 2))

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__); sys.exit(1)
    main(sys.argv[1])
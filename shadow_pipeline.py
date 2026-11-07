"""Guidance picture -> (matting, regions, proxy fit) once per generation; then light settings -> shaded JPEG, fast.
Used by server.py.  Needs bgremove.py, decompose.py, light_shadow.py, rembg + onnxruntime."""
import threading, time
import numpy as np, cv2
from PIL import Image
import bgremove, decompose

class ShadowPipeline:
    def __init__(self):
        self.state = None
        self.lock = threading.Lock()

    def warm(self):
        """Load the matting model and run it once, so the first real stroke is not slow. Returns ms."""
        t0 = time.perf_counter()
        bgremove.remove_bg(Image.new("RGB", (512, 512), (255, 255, 255)))
        return int((time.perf_counter() - t0) * 1000)

    def prepare(self, pil_img):
        """Slow part (about 1 s): matting + regions + proxy fit. Returns timing info."""
        t0 = time.perf_counter()
        clean_rgb, alpha = bgremove.remove_bg(pil_img.convert("RGB").resize((512, 512)))
        t1 = time.perf_counter()
        clean = cv2.cvtColor(np.array(clean_rgb), cv2.COLOR_RGB2BGR)
        if alpha.shape != clean.shape[:2]:
            alpha = cv2.resize(alpha, (clean.shape[1], clean.shape[0]))
        st = decompose.analyze(clean, alpha)
        t2 = time.perf_counter()
        with self.lock:
            self.state = st
        return {"matting_ms": int((t1 - t0) * 1000), "decompose_ms": int((t2 - t1) * 1000), "face_iou": round(float(st["iou"]), 2)}

    def render_jpeg(self, shadow_reply, quality=85):
        """Fast part: shadow polygons (from LightService) -> shaded picture as JPEG bytes (None before the first prepare)."""
        with self.lock:
            st = self.state
        if st is None:
            return None
        s, tx, ty, c0 = st["fit"]
        polys = decompose.to_image(shadow_reply["polys"], s, tx, ty, c0)
        img = decompose.render(st["clean"], st["fg"], st["face"], polys, st["skin_pix"], st["proxy_face"])
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes() if ok else None
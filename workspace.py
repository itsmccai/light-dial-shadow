"""Painting workspace back end (framework-free, like light_service.py): the layers a learner paints on, and saving the work.

  layers_message(name) -> the 'layers' WebSocket message (colour layer, line art, region masks)
  save(msg)            -> writes saves/<time>_<face>/shadow.png, composite.png, shadow_<part>.png (one per painted part), meta.json
                          and returns where"""
import base64, json, re, time
from pathlib import Path
from layers import TeachingLayers

MAX_BYTES = 12 * 1024 * 1024


def _png_bytes(data_url):
    if not isinstance(data_url, str) or "," not in data_url: return None
    raw = base64.b64decode(data_url.split(",", 1)[1])
    if len(raw) > MAX_BYTES or raw[:8] != b"\x89PNG\r\n\x1a\n": raise ValueError("not a PNG, or too large")
    return raw


class Workspace:
    def __init__(self, fixed, save_dir):
        self.layers = TeachingLayers(fixed)
        self.save_dir = Path(save_dir)

    def layers_message(self, name):
        return self.layers.message(name)

    def save(self, msg):
        face = re.sub(r"[^A-Za-z0-9_-]", "", str(msg.get("name") or "face"))[:40] or "face"
        folder = self.save_dir / (time.strftime("%Y%m%d_%H%M%S") + "_" + face)
        folder.mkdir(parents=True, exist_ok=True)
        for key, fname in (("shadow", "shadow.png"), ("composite", "composite.png")):
            raw = _png_bytes(msg.get(key))
            if raw: (folder / fname).write_bytes(raw)
        parts = msg.get("part_shadows")
        if isinstance(parts, dict):                                   # one shadow layer per part (Live2D-style layers)
            for pid, data in list(parts.items())[:20]:
                raw = _png_bytes(data); pid = re.sub(r"[^A-Za-z0-9_-]", "", str(pid))[:20]
                if raw and pid: (folder / ("shadow_" + pid + ".png")).write_bytes(raw)
        meta = {k: msg.get(k) for k in ("name", "light", "ops", "tool_counts", "guide", "regions_shown", "seconds",
                                        "focus", "part_counts", "part_order", "mode", "round", "participant", "condition", "phase")}
        (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        return {"folder": folder.name, "files": sorted(p.name for p in folder.iterdir())}

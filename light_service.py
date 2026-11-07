"""Framework-free light -> shadow service. Used by light_router.py (FastAPI) and by tests."""
import json, time, threading
from collections import OrderedDict
import cv2, numpy as np
import light_shadow as ls

def _clamp(v, lo, hi): return max(lo, min(hi, v))

class LightService:
    def __init__(self, log_path=None, cache_size=512):
        self.log_path, self.cache, self.cache_size = log_path, OrderedDict(), cache_size
        self.lock = threading.Lock()
        self._base = None

    def base_regions(self):
        """Flat outlines of face / hair / neck (512 coords) for the demo base picture."""
        if self._base is None:
            _, lab = ls.height_field(ls.N)
            out = []
            for name, code in (('neck', ls.NECK), ('face', ls.FACE), ('hair', ls.HAIR)):
                m = (lab == code).astype(np.uint8)
                cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for c in cs:
                    if cv2.contourArea(c) < 50: continue
                    c = cv2.approxPolyDP(c, 1.0, True)[:, 0, :] * (ls.CANVAS / ls.N)
                    out.append({'region': name, 'poly': c.round().astype(int).tolist()})
            self._base = out
        return self._base

    def handle(self, msg):
        """msg: {"type":"light","az":deg,"el":deg,"intensity":0..1,"user":..,"t":..}"""
        az = _clamp(float(msg.get('az', 0.0)), -360, 720) % 360
        el = _clamp(float(msg.get('el', 40.0)), 5, 85)
        it = _clamp(float(msg.get('intensity', 0.7)), 0.0, 1.0)
        key = (round(az / 3) * 3 % 360, round(el / 3) * 3, round(it / 0.05))   # quantise -> cache hits while dragging
        t0 = time.perf_counter()
        with self.lock:
            hit = self.cache.get(key)
            if hit is None:
                shapes, _, _ = ls.compute(key[0], key[1], key[2] * 0.05)
                hit = [{'region': s['region'], 'poly': s['poly'], 'holes': s['holes']} for s in shapes]   # sorted by area desc
                self.cache[key] = hit
                if len(self.cache) > self.cache_size: self.cache.popitem(last=False)
        ms = (time.perf_counter() - t0) * 1000
        reply = {'type': 'shadow', 'az': key[0], 'el': key[1], 'intensity': round(key[2] * 0.05, 2),
                 'polys': hit, 'order': list(range(len(hit))), 'ms': round(ms, 1)}
        if self.log_path and not msg.get('nolog'):
            with open(self.log_path, 'a') as f:
                f.write(json.dumps({'t': msg.get('t', time.time()), 'user': msg.get('user'), 'az': az, 'el': el,
                                    'intensity': it, 'n': len(hit)}) + '\n')
        return reply
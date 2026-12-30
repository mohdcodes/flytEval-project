"""Tier 1 perception: local detectors that run on every frame and cost nothing per call."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import cv2, numpy as np

MODELS = Path(__file__).resolve().parent.parent / "models"


@dataclass
class Detection:
    label: str            # person | vehicle | bicycle
    conf: float
    x1: float; y1: float; x2: float; y2: float

    @property
    def box(self): return self.x1, self.y1, self.x2, self.y2


def nms(d: np.ndarray, thr: float) -> np.ndarray:
    """d: [n, 5+] rows of x1 y1 x2 y2 score. Returns kept row indices."""
    order, keep = d[:, 4].argsort()[::-1], []
    area = (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1])
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(i)
        w = np.clip(np.minimum(d[i, 2], d[rest, 2]) - np.maximum(d[i, 0], d[rest, 0]), 0, None)
        h = np.clip(np.minimum(d[i, 3], d[rest, 3]) - np.maximum(d[i, 1], d[rest, 1]), 0, None)
        inter = w * h
        order = rest[inter / (area[i] + area[rest] - inter + 1e-9) <= thr]
    return np.array(keep, int)


def _session(name):
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = 2
    return ort.InferenceSession(str(MODELS / name), o, providers=["CPUExecutionProvider"])


class DaylightDetector:
    """YOLOX-s (Apache-2.0, COCO weights) for colour footage."""
    KEEP = {0: "person", 1: "bicycle", 2: "vehicle", 3: "vehicle", 5: "vehicle", 7: "vehicle"}

    def __init__(self, conf=0.25, size=640):
        self.s, self.conf, self.size = _session("yolox_s.onnx"), conf, size
        g, st = [], []
        for s in (8, 16, 32):
            n = size // s
            yy, xx = np.mgrid[:n, :n]
            g.append(np.stack([xx, yy], -1).reshape(-1, 2)); st.append(np.full((n * n, 1), s))
        self.grid, self.stride = np.concatenate(g), np.concatenate(st)

    def __call__(self, bgr) -> list[Detection]:
        h, w = bgr.shape[:2]; r = self.size / max(h, w)
        pad = np.full((self.size, self.size, 3), 114, np.uint8)
        rs = cv2.resize(bgr, (round(w * r), round(h * r))); pad[:rs.shape[0], :rs.shape[1]] = rs
        o = self.s.run(None, {self.s.get_inputs()[0].name: pad.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        xy, wh = (o[:, :2] + self.grid) * self.stride / r, np.exp(o[:, 2:4]) * self.stride / r
        ids = np.array(list(self.KEEP)); sc = o[:, 4:5] * o[:, 5:][:, ids]
        c, best = sc.argmax(1), sc.max(1); m = best > self.conf
        d = np.concatenate([xy - wh / 2, xy + wh / 2, best[:, None], c[:, None]], 1)[m]
        out = []
        for lab in ("person", "bicycle", "vehicle"):
            q = d[[self.KEEP[ids[int(k)]] == lab for k in d[:, 5]]] if len(d) else d
            for i in nms(q, .45) if len(q) else []:
                x1, y1, x2, y2 = np.clip(q[i, :4], 0, [w, h, w, h])
                out.append(Detection(lab, float(q[i, 4]), float(x1), float(y1), float(x2), float(y2)))
        return out


class MotionAssist:
    """Catches large moving objects the classifier misses, while the drone hovers.

    COCO has few cars seen from straight above, so YOLOX drops some of them for seconds at a time. A
    background model does not care what a car looks like. Only blobs with a car-sized ground area count.
    """
    MIN_AREA_M2 = 2.5

    def __init__(self): self.bg = None

    def __call__(self, bgr, found, px_per_m) -> list[Detection]:
        g = cv2.GaussianBlur(bgr, (7, 7), 0).astype(np.float32)
        g *= 90. / max(float(np.median(g)), 1.)            # cancel auto-exposure swings
        if self.bg is None: self.bg = g; return []
        diff = np.abs(g - self.bg).max(2); still = (diff < 14)[..., None]
        self.bg = np.where(still, .95 * self.bg + .05 * g, self.bg)
        m = cv2.morphologyEx((diff > 26).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(m); out = []
        for x, y, w, h, a in st[1:]:
            if a < self.MIN_AREA_M2 * px_per_m ** 2 or a > .5 * m.size or a < .45 * w * h: continue
            b = (x, y, x + w, y + h)
            if any(_covered(b, d.box) > .35 or _covered(d.box, b) > .5 for d in found): continue
            out.append(Detection("vehicle", .5, *map(float, b)))
        return out


def _covered(a, b):
    """Fraction of box a that lies inside box b."""
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0) / max((a[2] - a[0]) * (a[3] - a[1]), 1)


class ThermalDetector:
    """ThermalNet: our own 0.47M-parameter detector, trained on HIT-UAV (see training/)."""
    NAMES = ("person", "vehicle", "bicycle")

    def __init__(self, conf=0.25, model="thermalnet.onnx"):
        self.s, self.conf = _session(model), conf

    def __call__(self, img) -> list[Detection]:
        g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        heat, reg = self.s.run(None, {"image": g[None, None].astype(np.float32) / 255})
        heat, reg = heat[0], reg[0]; out = []
        for c, lab in enumerate(self.NAMES):
            peak = (heat[c] == cv2.dilate(heat[c], np.ones((3, 3)))) & (heat[c] > self.conf)
            ys, xs = np.where(peak)
            if not len(xs): continue
            cx, cy = (xs + reg[0, ys, xs]) * 4, (ys + reg[1, ys, xs]) * 4
            w, h = np.exp(np.clip(reg[2, ys, xs], 0, 6)), np.exp(np.clip(reg[3, ys, xs], 0, 6))
            d = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, heat[c, ys, xs]], 1)
            for i in nms(d, .4):
                out.append(Detection(lab, float(d[i, 4]), *map(float, d[i, :4])))
        return out


class HotspotDetector:
    """Classical baseline: people are small bright blobs in thermal. Kept to show what the model buys us."""
    def __init__(self, k=9, thr=38): self.k, self.thr = k, thr

    def __call__(self, img) -> list[Detection]:
        g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        top = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.k + 1,) * 2))
        n, _, st, _ = cv2.connectedComponentsWithStats((top > self.thr).astype(np.uint8))
        return [Detection("person", 1., float(x), float(y), float(x + w), float(y + h))
                for x, y, w, h, a in st[1:] if 12 <= a <= 400 and h < 45 and w < 45]

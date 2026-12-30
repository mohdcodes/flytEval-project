"""Multi-object tracking in ground metres, not pixels, so a moving drone does not look like moving people."""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment

MAX_SPEED = {"person": 4.0, "bicycle": 9.0, "vehicle": 20.0}      # m/s, used for gating

COLOUR_VETO = 18       # distance in hue (Lab a,b), ignoring brightness; a teal car cannot become a red one


@dataclass
class Obs:
    frame: int; t: float; conf: float; box: tuple; east: float; north: float; range_m: float
    colour: tuple | None = None      # mean Lab colour, colour footage only


@dataclass
class Track:
    id: str; label: str
    obs: list = field(default_factory=list)
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    confirmed: bool = False

    @property
    def last(self): return self.obs[-1]
    @property
    def pos(self): return np.array([self.last.east, self.last.north])
    @property
    def duration(self): return self.last.t - self.obs[0].t

    def window(self, seconds):
        t = self.last.t - seconds
        return [o for o in self.obs if o.t >= t - 1e-6]

    def speed(self, seconds=1.2):
        """Net speed in m/s over a short window; robust to per-frame jitter."""
        w = self.window(seconds)
        if len(w) < 3 or w[-1].t - w[0].t < .4: return 0.0
        k = max(1, len(w) // 3)
        a = np.mean([(o.t, o.east, o.north) for o in w[:k]], 0); b = np.mean([(o.t, o.east, o.north) for o in w[-k:]], 0)
        return float(math.hypot(*(b[1:] - a[1:])) / max(b[0] - a[0], 1e-6))

    def roamed(self, seconds=40):
        """Furthest (m) the smoothed position moved within the window. A lamp scores ~0, plus position drift.
        The window matters: drift adds up, so over a whole flight even a lamp seems to wander."""
        w = self.window(seconds)
        if len(w) < 8: return 0.0
        p = np.array([(o.east, o.north) for o in w]); k = 7
        q = np.stack([np.convolve(p[:, i], np.ones(k) / k, "valid") for i in (0, 1)], 1)
        return float(np.linalg.norm(q - q[0], axis=1).max())

    def spread(self, seconds):
        """Radius (m) holding 90% of positions over the window, around their median."""
        p = np.array([(o.east, o.north) for o in self.window(seconds)])
        return float(np.percentile(np.linalg.norm(p - np.median(p, 0), axis=1), 90))


class Tracker:
    def __init__(self, prefix, max_age=1.6, min_hits=3, strong=.40):
        self.prefix, self.max_age, self.min_hits, self.strong = prefix, max_age, min_hits, strong
        self.active: list[Track] = []; self.finished: list[Track] = []; self.n = 0

    def _match(self, tracks, dets, t):
        if not tracks or not dets: return [], list(range(len(tracks))), list(range(len(dets)))
        C = np.full((len(tracks), len(dets)), 1e3)
        for i, tr in enumerate(tracks):
            dt = t - tr.last.t; pred = tr.pos + tr.vel * min(dt, 1.0)
            for j, (lab, o) in enumerate(dets):
                if lab != tr.label: continue
                # geolocation error grows with range, so the gate does too
                gate = MAX_SPEED[lab] * dt + 0.6 + .012 * o.range_m
                d = math.hypot(o.east - pred[0], o.north - pred[1])
                if o.colour and tr.last.colour and math.dist(o.colour[1:], tr.last.colour[1:]) > COLOUR_VETO: continue
                if d <= gate: C[i, j] = d / gate + .1 * (1 - o.conf)
        r, c = linear_sum_assignment(C)
        ok = [(i, j) for i, j in zip(r, c) if C[i, j] < 1e2]
        mi, mj = {i for i, _ in ok}, {j for _, j in ok}
        return ok, [i for i in range(len(tracks)) if i not in mi], [j for j in range(len(dets)) if j not in mj]

    def update(self, dets, t):
        """dets: [(label, Obs)]. Confident detections match first, weak ones only extend existing tracks."""
        hi = [d for d in dets if d[1].conf >= self.strong]; lo = [d for d in dets if d[1].conf < self.strong]
        ok, left, new = self._match(self.active, hi, t)
        for i, j in ok: self._add(self.active[i], hi[j][1])
        rest = [self.active[i] for i in left]
        for i, j in self._match(rest, lo, t)[0]: self._add(rest[i], lo[j][1])
        for j in new:
            self.n += 1; tr = Track(f"{self.prefix}-{self.n:03d}", hi[j][0]); tr.obs.append(hi[j][1]); self.active.append(tr)
        keep = []
        for tr in self.active:
            age = t - tr.last.t
            if age > (self.max_age if tr.confirmed else .7):
                if tr.confirmed: self.finished.append(tr)
            else: keep.append(tr)
        self.active = keep
        return [tr for tr in self.active if tr.confirmed and tr.last.t == t]

    def _add(self, tr, o):
        dt = max(o.t - tr.last.t, 1e-3); v = (np.array([o.east, o.north]) - tr.pos) / dt
        tr.vel = .75 * tr.vel + .25 * v; tr.obs.append(o)
        if len(tr.obs) >= self.min_hits: tr.confirmed = True

    def close(self):
        out = self.finished + [t for t in self.active if t.confirmed]
        self.active, self.finished = [], []
        return out

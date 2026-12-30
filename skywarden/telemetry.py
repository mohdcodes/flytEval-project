"""Simulated drone telemetry that agrees with the real footage.

Altitude and gimbal pitch for the thermal flights are the values HIT-UAV recorded. The clips carry
no GPS, so horizontal movement is recovered from the video (planar visual odometry), then sampled at
5 Hz with GPS/compass noise and a battery model. The pipeline only ever sees this noisy stream, on
its own clock, and has to synchronise it with the frames as a live system would.
"""
import json, math
from datetime import datetime, timedelta
from pathlib import Path
import cv2, numpy as np
from .geo import ground_points, to_latlon

RATE_HZ = 5.0


def visual_odometry(video, flight):
    """Per-frame (east, north, heading) of the drone, relative to flight['home']."""
    cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS)
    e, n, yaw = 0., 0., 0.; poses, prev, pts = [], None, None
    while True:
        ok, im = cap.read()
        if not ok: break
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if prev is not None and flight["sensor"] == "thermal":
            p0 = cv2.goodFeaturesToTrack(prev, 500, .005, 9)
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p0, None, winSize=(25, 25), maxLevel=4)
            ok = st.ravel() == 1; a, b = p0[ok].reshape(-1, 2), p1[ok].reshape(-1, 2)
            size = g.shape[1], g.shape[0]; args = flight["alt"], flight["pitch"], 0, flight["hfov"], size
            ga, gb = ground_points(a, *args), ground_points(b, *args)
            m = np.isfinite(ga).all(1) & np.isfinite(gb).all(1)
            # static ground seen from two poses: pose1 + R1*ga == pose2 + R2*gb
            T, inl = cv2.estimateAffinePartial2D(gb[m].astype(np.float32), ga[m].astype(np.float32),
                                                 ransacReprojThreshold=.012 * flight["alt"] / math.sin(math.radians(flight["pitch"])))
            if T is not None and inl.sum() > 12:
                rot = math.atan2(T[1, 0], T[0, 0])             # anticlockwise in E/N; heading is clockwise
                gm, hm = ga[m][inl.ravel() == 1], gb[m][inl.ravel() == 1]
                c, s = math.cos(rot), math.sin(rot); R = np.array([[c, -s], [s, c]])
                d = np.median(gm - hm @ R.T, 0)                # rigid: the scale term is discarded
                c, s = math.cos(yaw), math.sin(yaw)
                e, n, yaw = e + c * d[0] - s * d[1], n + s * d[0] + c * d[1], yaw + rot
        poses.append((e, n, -math.degrees(yaw))); prev = g
    return np.array(poses), fps


def simulate(video, flight, dock, seed=7):
    poses, fps = visual_odometry(video, flight)
    rng = np.random.default_rng(seed + sum(map(ord, flight["id"]))); dur = len(poses) / fps
    t0, ft, rows = datetime.fromisoformat(flight["start"]), np.arange(len(poses)) / fps, []
    batt0 = 96. - 9. * (int(flight["id"][1:]) % 3)
    for k in range(int(dur * RATE_HZ) + 2):
        t = k / RATE_HZ
        e, n, y = (np.interp(t, ft, poses[:, i]) for i in range(3))
        e += flight["home"][0] + rng.normal(0, .10); n += flight["home"][1] + rng.normal(0, .10)
        lat, lon = to_latlon(e, n, dock)
        rows.append(dict(flight=flight["id"], ts=(t0 + timedelta(seconds=t)).isoformat(timespec="milliseconds"),
                         t=round(t, 3), lat=round(lat, 7), lon=round(lon, 7), east=round(e, 2), north=round(n, 2),
                         alt=round(flight["alt"] + rng.normal(0, .04), 2), heading=round((flight["heading"] + y + rng.normal(0, .05)) % 360, 2),
                         gimbal_pitch=flight["pitch"], battery=round(batt0 - t * .035, 1)))
    return rows


class TelemetryBuffer:
    """Aligns the telemetry clock with the frame clock by interpolation."""
    KEYS = ("east", "north", "alt", "gimbal_pitch", "battery", "lat", "lon")

    def __init__(self, rows, max_gap=1.0):
        self.t = np.array([r["t"] for r in rows]); self.max_gap = max_gap
        self.c = {k: np.array([r[k] for r in rows], float) for k in self.KEYS}
        self.h = np.unwrap(np.radians([r["heading"] for r in rows]))

    def at(self, t):
        """Pose at time t, or None when the nearest sample is too old to trust."""
        if np.abs(self.t - t).min() > self.max_gap: return None
        out = {k: float(np.interp(t, self.t, v)) for k, v in self.c.items()}
        out["heading"] = float(np.degrees(np.interp(t, self.t, self.h)) % 360)
        return out


def load(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l]

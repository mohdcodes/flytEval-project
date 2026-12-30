"""Pinhole camera <-> flat ground geometry. Local frame: metres East/North of the dock."""
import math
import numpy as np

EARTH = 6378137.0


def ground_points(px, alt, pitch, heading, hfov, size, pos=(0., 0.)):
    """Project pixels [n,2] to ground E/N. pitch is degrees below the horizon (90 = straight down).
    Pixels at or above the horizon return NaN."""
    px = np.asarray(px, float).reshape(-1, 2); w, h = size
    f = w / 2 / math.tan(math.radians(hfov) / 2)
    x, y = (px[:, 0] - w / 2) / f, (px[:, 1] - h / 2) / f
    p, s = math.radians(pitch), math.radians(heading)
    fwd = np.array([math.sin(s), math.cos(s)]); right = np.array([math.cos(s), -math.sin(s)])
    down = math.sin(p) + y * math.cos(p)                       # downward component of each ray
    ahead = math.cos(p) - y * math.sin(p)                      # horizontal component along heading
    t = np.where(down > 1e-3, alt / np.where(down > 1e-3, down, 1), np.nan)
    return np.asarray(pos) + t[:, None] * (ahead[:, None] * fwd + x[:, None] * right)


def to_latlon(e, n, dock):
    return (dock["lat"] + math.degrees(n / EARTH),
            dock["lon"] + math.degrees(e / (EARTH * math.cos(math.radians(dock["lat"])))))


def in_polygon(pt, poly):
    x, y = pt; inside = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside

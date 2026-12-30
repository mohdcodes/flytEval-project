"""Alert rules. Plain code on purpose: an alert must be fast, repeatable and explainable, so no LLM decides one.

Every rule raises once per situation and then updates that alert, so an operator gets one line for
four people on a bench, not four lines per frame.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from datetime import datetime, time as dtime


@dataclass
class Alert:
    id: str; rule: str; severity: str; flight: str; t: float; ts: str; zone: str | None
    title: str; reason: str; frame: int | None
    tracks: list = field(default_factory=list); pos: tuple | None = None
    condition_t: float = 0.; last_t: float = 0.; peak: int = 1
    verdict: str | None = None; verdict_note: str | None = None


def is_after_hours(ts: datetime, site):
    a, b = (dtime.fromisoformat(site["after_hours"][k]) for k in ("start", "end"))
    x = ts.time()
    return (x >= a or x < b) if a > b else a <= x < b


class RuleEngine:
    def __init__(self, cfg, site, flight):
        self.cfg, self.site, self.flight = cfg, site, flight
        self.zones = {z["id"]: z for z in site["zones"]}
        self.alerts: list[Alert] = []; self.since = {}

    def _new(self, rule, t, ts, zone, title, reason, frame, tracks=(), pos=None, condition_t=None):
        a = Alert(f"{self.flight}-A{len(self.alerts)+1}", rule, self.cfg[rule]["severity"], self.flight, round(t, 2),
                  ts.isoformat(timespec="seconds"), zone, title, reason, frame, list(tracks), pos,
                  round(t if condition_t is None else condition_t, 2), round(t, 2))
        self.alerts.append(a); return a

    def _open(self, rule, zone=None):
        return next((a for a in self.alerts if a.rule == rule and a.zone == zone), None)

    def _held(self, key, cond, t):
        """Seconds for which a condition has been continuously true."""
        if not cond: self.since.pop(key, None); return None
        return t - self.since.setdefault(key, t)

    def on_telemetry(self, t, ts, pose, frame):
        out = []
        if pose is None:
            if not self._open("telemetry_lost"):
                out.append(self._new("telemetry_lost", t, ts, None, "Telemetry lost",
                    "No telemetry within 1 s of this frame, so detections cannot be placed on the map.", frame))
            return out
        c = self.cfg["altitude_limit"]; h = self._held("alt", pose["alt"] > c["max_altitude_m"], t)
        if h is not None and h >= c["min_seconds"] and not self._open("altitude_limit"):
            out.append(self._new("altitude_limit", t, ts, None, f"Drone above altitude limit ({pose['alt']:.0f} m)",
                f"Altitude held above {c['max_altitude_m']:.0f} m for {h:.1f} s.", frame, condition_t=t - h))
        if pose["battery"] < self.cfg["low_battery"]["min_percent"] and not self._open("low_battery"):
            out.append(self._new("low_battery", t, ts, None, f"Low battery ({pose['battery']:.0f}%)",
                f"Battery fell below {self.cfg['low_battery']['min_percent']}%.", frame))
        return out

    def on_tracks(self, t, ts, frame, live):
        """live: [(Track, zone_id)] seen in this frame."""
        out, night = [], is_after_hours(ts, self.site)
        people = [(k, z) for k, z in live if k.label == "person"]
        name = lambda z: self.zones[z]["name"] if z else "outside mapped zones"

        c = self.cfg["after_hours_presence"]
        for zid in {z for _, z in people if z}:
            if not night or self.zones[zid]["access"] != c["zones_with_access"]: continue
            here = [k for k, z in people if z == zid and k.duration >= c["min_seconds"]]
            if not here: continue
            a = self._open("after_hours_presence", zid)
            if a is None:
                first = max(here, key=lambda k: k.duration)
                a = self._new("after_hours_presence", t, ts, zid, f"People in {name(zid)} after hours",
                    f"{name(zid)} closes at {self.site['after_hours']['start']}; person tracked for {first.duration:.1f} s at {ts:%H:%M}.",
                    frame, pos=tuple(first.pos), condition_t=first.obs[0].t); out.append(a)
            a.peak = max(a.peak, len(here)); a.last_t = round(t, 2)
            a.tracks += [k.id for k in here if k.id not in a.tracks]

        c = self.cfg["loitering"]
        for k, z in people:
            if not night or k.duration < c["min_seconds"]: continue
            r = k.spread(c["min_seconds"])
            if r > c["max_radius_m"] + .01 * k.last.range_m: continue
            # A person standing still once arrived, shifts about, or leaves. Something never seen to move may be a lamp.
            # Once a spot is marked as a fixture, it takes twice the movement to call it a person.
            slack = self.cfg["static_heat_source"]["never_moved_m"] + .01 * k.last.range_m   # position drift grows with range
            marked = any(a.rule == "static_heat_source" and (k.id in a.tracks or math.dist(a.pos, k.pos) <= slack) for a in self.alerts)
            fixed = k.roamed() < slack * (2 if marked else 1)
            if fixed and any(a.rule == "loitering" and k.id in a.tracks for a in self.alerts): continue
            rule = "static_heat_source" if fixed else "loitering"
            near = next((a for a in self.alerts if a.rule == rule and math.dist(a.pos, k.pos) <= c["merge_within_m"]), None)
            if near is None:
                title = f"Unmoving heat source, {name(z)}: check" if fixed else f"Person loitering, {name(z)}"
                why = f"Stayed within {r:.1f} m for {c['min_seconds']} s at {ts:%H:%M}." + (" Never seen moving, so it may be a lamp or fixture and not a person." if fixed else f" Had moved {k.roamed():.1f} m earlier, so probably not a fixture.")
                out.append(self._new(rule, t, ts, z, title, why, frame, [k.id], tuple(k.pos)))
            else:
                near.last_t = round(t, 2)
                if k.id not in near.tracks: near.tracks.append(k.id); near.peak = len(near.tracks)

        c = self.cfg["vehicle_near_person"]
        cars = [k for k, _ in live if k.label == "vehicle" and k.speed() >= c["min_vehicle_speed_mps"]]
        best = min(((math.dist(v.pos, p.pos), v, p, z) for v in cars for p, z in people), key=lambda x: x[0], default=None)
        h = self._held("near", best is not None and best[0] <= c["max_distance_m"], t)
        if h is not None and h >= c["min_seconds"] and not self._open("vehicle_near_person", best[3]):
            d, v, p, z = best
            out.append(self._new("vehicle_near_person", t, ts, z, f"Moving vehicle close to a pedestrian, {name(z)}",
                f"About {d:.1f} m apart with the vehicle moving at {v.speed():.1f} m/s.", frame, [v.id, p.id], tuple(p.pos), t - h))
        return out

"""Runs flights in time order: telemetry + frame -> detect -> locate -> track -> rules -> memory -> index."""
from __future__ import annotations
import json, math, time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
import cv2
import numpy as np
from . import telemetry
from .detect import DaylightDetector, MotionAssist, ThermalDetector
from .geo import ground_points, in_polygon
from .memory import VehicleMemory
from .rules import RuleEngine
from .store import Store
from .track import Obs, Tracker

ROOT = Path(__file__).resolve().parent.parent
SCENE_EVERY = 15.0        # seconds between tier-2 scene descriptions


def plural(n, one, many=None): return f"{n} {one if n == 1 else many or one + 's'}"


class Pipeline:
    def __init__(self, vision, db=ROOT / "data/skywarden.db", site=None, rules=None, on_alert=None, req_dir=ROOT / "data/vision/requests"):
        self.site = site or json.loads((ROOT / "data/site.json").read_text())
        self.cfg = rules or json.loads((ROOT / "data/rules.json").read_text())
        self.vision, self.store, self.memory = vision, Store(db, create=True), VehicleMemory()
        self.on_alert = on_alert or (lambda a: None)
        self.req_dir = Path(req_dir); self.req_dir.mkdir(parents=True, exist_ok=True)
        self.requests, self.det, self.stats = [], {}, []
        self.zone_name = {z["id"]: z["name"] for z in self.site["zones"]}

    def detector(self, sensor):
        if sensor not in self.det: self.det[sensor] = DaylightDetector() if sensor == "rgb" else ThermalDetector()
        return self.det[sensor]

    def zone_of(self, e, n):
        return next((z["id"] for z in self.site["zones"] if in_polygon((e, n), z["polygon"])), None)

    def ask(self, image, **req):
        """Save the image, record the request, ask the provider."""
        name = f"{req['flight']}_{req['kind']}_{req['t']:06.1f}{'_' + req['rule'] if 'rule' in req else ''}{'_' + req['track'] if 'track' in req else ''}.jpg"
        cv2.imwrite(str(self.req_dir / name), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        req = {**req, "image": str(self.req_dir / name)}
        res = self.vision.ask(req)
        self.requests.append({**req, "image": name, "answered": res is not None})
        return res

    def run(self, flights=None, realtime=False):
        for f in self.site["flights"]:
            if not flights or f["id"] in flights: self.run_flight(f, realtime)
        self.finish(); return self.store

    def run_flight(self, f, realtime=False):
        path = ROOT / "data/video" / f["video"]
        cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS); W, H = int(cap.get(3)), int(cap.get(4))
        tel = telemetry.TelemetryBuffer(telemetry.load(ROOT / f"data/telemetry/{f['id']}.jsonl"))
        t0 = datetime.fromisoformat(f["start"]); det = self.detector(f["sensor"])
        trk, rules = Tracker(f["id"]), RuleEngine(self.cfg, self.site, f["id"])
        motion = MotionAssist() if f["sensor"] == "rgb" else None
        best, zones, raw, wall, next_scene, i, done = {}, {}, {}, time.time(), 5.0, -1, 0
        while True:
            ok, im = cap.read(); i += 1
            if not ok: break
            if i % f["step"]: continue
            t = i / fps; ts = t0 + timedelta(seconds=t)
            if realtime and (lag := t - (time.time() - wall)) > 0: time.sleep(lag)
            pose = tel.at(t); new = rules.on_telemetry(t, ts, pose, i); live = []; done += 1
            if pose:
                d = det(im)
                if motion:
                    ppm = W / 2 / math.tan(math.radians(f["hfov"] / 2)) * math.sin(math.radians(pose["gimbal_pitch"])) / pose["alt"]
                    d += motion(im, d, ppm)
                g = ground_points([((x.x1 + x.x2) / 2, x.y2 if x.label == "person" and f["pitch"] < 80 else (x.y1 + x.y2) / 2) for x in d],
                                  pose["alt"], pose["gimbal_pitch"], pose["heading"], f["hfov"], (W, H), (pose["east"], pose["north"]))
                obs = [(x.label, Obs(i, t, x.conf, x.box, float(e), float(n), math.dist((e, n, 0), (pose["east"], pose["north"], pose["alt"])),
                                     self.colour(im, x.box) if motion and x.label == "vehicle" else None))
                       for x, (e, n) in zip(d, g) if math.isfinite(e)]
                live = [(k, self.zone_of(*k.pos)) for k in trk.update(obs, t)]
                new += rules.on_tracks(t, ts, i, live)
            for k, z in live:
                zones.setdefault(k.id, Counter())[z] += 1
                if f["sensor"] == "rgb":
                    b = k.last.box; inside = b[0] > 3 and b[1] > 3 and b[2] < W - 3 and b[3] < H - 3
                    q = (b[2] - b[0]) * (b[3] - b[1]) * k.last.conf * (1 if inside else .35)
                    if q > best.get(k.id, (0,))[0]: best[k.id] = (q, i, t, b, self.crop(im, b))
            fid = self.store.insert("frames", flight=f["id"], idx=i, t=round(t, 3), ts=ts.isoformat(timespec="milliseconds"), zone=f["zone"],
                **({k: round(pose[k], 7) for k in ("lat", "lon", "alt", "heading", "battery")} if pose else {}),
                **{c: sum(k.label == l for k, _ in live) for c, l in (("people", "person"), ("vehicles", "vehicle"), ("bicycles", "bicycle"))}, caption="")
            for k, z in live:
                o = k.last; raw.setdefault(k.id, []).append(fid)
                self.store.insert("detections", frame_id=fid, track=k.id, label=k.label, conf=round(o.conf, 3), **{n: round(v, 1) for n, v in zip(("x1", "y1", "x2", "y2"), o.box)},
                                  east=round(o.east, 2), north=round(o.north, 2), zone=z)
            for a in new:
                self.on_alert(a)                                   # notify first: tier 2 must never delay an alert
                if a.rule not in ("altitude_limit", "low_battery", "telemetry_lost"):
                    r = self.ask(self.mark(im, [k for k, _ in live if k.id in a.tracks]), flight=f["id"], kind="alert", t=round(t, 2), rule=a.rule, title=a.title, reason=a.reason)
                    if r: a.verdict, a.verdict_note = r["verdict"], r["note"]
            if t >= next_scene:
                next_scene += SCENE_EVERY
                r = self.ask(im, flight=f["id"], kind="scene", t=round(t, 2))
                if r: self.store.insert("scenes", flight=f["id"], idx=i, t=round(t, 2), ts=ts.isoformat(timespec="seconds"), response=r)
        secs = i / fps
        self.store.insert("flights", id=f["id"], start=f["start"], seconds=round(secs, 1), video=f["video"], sensor=f["sensor"], zone=f["zone"], fps=fps, width=W, height=H, source=f["source"])
        for k in sorted(trk.close(), key=lambda k: k.obs[0].t): self.close_track(k, f, t0, best, zones, rules)
        for a in rules.alerts:
            d = {k: v for k, v in a.__dict__.items() if k != "pos"}; self.store.insert("alerts", **d)
        el = time.time() - wall
        self.stats.append(dict(flight=f["id"], frames=done, footage_s=round(secs, 1), wall_s=round(el, 1), realtime_factor=round(secs / el, 2)))

    def close_track(self, k, f, t0, best, zones, rules):
        a, b = k.obs[0].t, k.last.t; zone = zones.get(k.id, Counter({f["zone"]: 1})).most_common(1)[0][0]
        attrs, ent, bf = None, None, max(k.obs, key=lambda o: o.conf).frame
        if k.id in best and k.label != "bicycle":
            _, bf, bt, box, crop = best[k.id]
            attrs = self.ask(crop, flight=f["id"], kind=k.label, t=round(bt, 2), t0=round(a, 2), t1=round(b, 2), box=[round(v) for v in box], track=k.id)
        if attrs and k.label == "vehicle":
            e, new = self.memory.resolve(dict(track=k.id, flight=f["id"], ts=(t0 + timedelta(seconds=a)).isoformat(timespec="seconds"), t0=round(a, 2), t1=round(b, 2), zone=zone, attrs=attrs))
            ent = e["id"]
            if not new and len(e["visits"]) >= self.cfg["repeat_visit"]["min_visits"]:
                al = rules._new("repeat_visit", b, t0 + timedelta(seconds=b), zone, f"{e['label'].capitalize()} seen {len(e['visits'])} times today",
                    f"Matched to {e['id']} with score {e['match_score']}: {'; '.join(e['match_reasons'])}.", bf, [k.id], tuple(k.pos)); self.on_alert(al)
        self.store.insert("tracks", id=k.id, flight=f["id"], label=k.label, t0=round(a, 2), t1=round(b, 2), ts=(t0 + timedelta(seconds=a)).isoformat(timespec="seconds"),
                          zone=zone, best_frame=bf, path_m=round(sum(math.dist((p.east, p.north), (q.east, q.north)) for p, q in zip(k.obs[::4], k.obs[4::4])), 1), 
                          fixed=int(k.label == "person" and b - a >= 8 and max(k.roamed(1e9), 0) < 2 * (self.cfg["static_heat_source"]["never_moved_m"] + .01 * k.last.range_m)), attrs=attrs, entity=ent)

    def finish(self):
        """Write captions once descriptions are known, then build the full-text index."""
        s = self.store
        for e in self.memory.entities: s.insert("entities", **e)
        att = {r["id"]: r for r in s.rows("SELECT id,label,attrs FROM tracks")}
        # Counting people: leave out heat sources that never moved during their whole track (lamps, equipment).
        s.db.execute("UPDATE frames SET people=(SELECT count(*) FROM detections d JOIN tracks t ON t.id=d.track WHERE d.frame_id=frames.id AND t.label='person' AND t.fixed=0)")
        by = {}
        for r in s.rows("SELECT frame_id,track FROM detections"): by.setdefault(r["frame_id"], []).append(r["track"])
        scenes = {(r["flight"], r["idx"]): json.loads(r["response"])["summary"] for r in s.rows("SELECT * FROM scenes")}
        al = {}
        for r in s.rows("SELECT flight,frame,title FROM alerts"): al.setdefault((r["flight"], r["frame"]), []).append(r["title"])
        sensor = {f["id"]: f["sensor"] for f in self.site["flights"]}
        for f in s.rows("SELECT * FROM frames"):
            n = [plural(f[c], w, m) for c, w, m in (("people", "person", "people"), ("vehicles", "vehicle", None), ("bicycles", "bicycle", None)) if f[c]]
            h = int(f["ts"][11:13]); part = "night" if h >= 21 or h < 6 else "morning" if h < 12 else "afternoon" if h < 17 else "evening"
            bits = [f"{self.zone_name[f['zone']]}, {part}, {'thermal' if sensor[f['flight']] == 'thermal' else 'colour'} camera: {', '.join(n) or 'no activity'}."]
            for tid in by.get(f["id"], []):
                a = att.get(tid, {}).get("attrs")
                if a:
                    a = json.loads(a); bits.append(f"{a['colour']} {a['type']}." if "type" in a else f"Person {a['activity']}, {a['clothing']}.")
            bits += [scenes.get((f["flight"], f["idx"]), "")] + [f"Alert: {x}." for x in al.get((f["flight"], f["idx"]), [])]
            s.db.execute("UPDATE frames SET caption=? WHERE id=?", (" ".join(b for b in bits if b), f["id"]))
        s.reindex()

    @staticmethod
    def colour(im, b):
        x, y, w, h = b[0], b[1], b[2] - b[0], b[3] - b[1]
        c = im[int(y + .25 * h):int(y + .75 * h) + 1, int(x + .25 * w):int(x + .75 * w) + 1]
        return tuple(float(v) for v in np.median(cv2.cvtColor(c, cv2.COLOR_BGR2LAB).reshape(-1, 3), 0)) if c.size else None

    @staticmethod
    def crop(im, b, pad=.25):
        h, w = im.shape[:2]; px, py = (b[2] - b[0]) * pad, (b[3] - b[1]) * pad
        c = im[int(max(0, b[1] - py)):int(min(h, b[3] + py)), int(max(0, b[0] - px)):int(min(w, b[2] + px))]
        s = max(1, 320 / max(c.shape[:2])); return cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)

    @staticmethod
    def mark(im, tracks):
        im = cv2.resize(im, None, fx=1.5, fy=1.5)
        for k in tracks:
            b = [int(v * 1.5) for v in k.last.box]; cv2.rectangle(im, (b[0] - 3, b[1] - 3), (b[2] + 3, b[3] + 3), (0, 200, 255), 1)
        return im

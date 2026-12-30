"""End-to-end checks on the built index, plus two replays that isolate where errors come from.

    python -m skywarden run && python eval/eval_system.py
"""
import json, math, sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from skywarden.agent import Analyst
from skywarden.detect import Detection, ThermalDetector
from skywarden.geo import ground_points, in_polygon
from skywarden.rules import RuleEngine
from skywarden.store import Store
from skywarden.telemetry import TelemetryBuffer, load
from skywarden.track import Obs, Tracker

R = lambda p: json.loads((ROOT / p).read_text())
site, cfg, sc, human = R("data/site.json"), R("data/rules.json"), R("eval/scenario.json"), R("eval/human_labels.json")
FL = {f["id"]: f for f in site["flights"]}; s = Store(ROOT / "data/skywarden.db"); out = {}


def replay(fid, frames, start=None):
    """Tracker + rules on given detections {frame: [Detection]}; perception is taken out of the loop."""
    f = FL[fid]; tel = TelemetryBuffer(load(ROOT / f"data/telemetry/{fid}.jsonl")); t0 = datetime.fromisoformat(start or f["start"])
    trk, eng = Tracker(fid), RuleEngine(cfg, site, fid)
    for i in sorted(frames):
        t = i / 7.5; p = tel.at(t); d = frames[i]
        g = ground_points([((x.x1 + x.x2) / 2, x.y2 if x.label == "person" and f["pitch"] < 80 else (x.y1 + x.y2) / 2) for x in d], p["alt"], p["gimbal_pitch"], p["heading"], f["hfov"], (640, 512), (p["east"], p["north"]))
        live = trk.update([(x.label, Obs(i, t, x.conf, x.box, float(e), float(n), math.dist((e, n, 0), (p["east"], p["north"], p["alt"])))) for x, (e, n) in zip(d, g) if math.isfinite(e)], t)
        eng.on_tracks(t, t0 + timedelta(seconds=t), i, [(k, next((z["id"] for z in site["zones"] if in_polygon(tuple(k.pos), z["polygon"])), None)) for k in live])
    return eng.alerts


# 1. tracks against what is in the daylight clips
got = {f: Counter(r["label"] for r in s.rows("SELECT label FROM tracks WHERE flight=?", f)) for f in ("F1", "F2")}
out["daylight_tracks"] = {f: {k: dict(expected=n, got=got[f].get(k, 0)) for k, n in e.items()} for f, e in sc["daylight_tracks"].items()}

# 2. alerts against the scenario
rows = []; missed = extra = 0
for f, exp in sc["expected_alerts"].items():
    a = [r["rule"] for r in s.rows("SELECT rule FROM alerts WHERE flight=? ORDER BY t", f)]
    miss, more = sorted(set(exp) - set(a)), sorted(set(a) - set(exp) - {"static_heat_source", "loitering"}); missed += len(miss); extra += len(more)   # loitering is scored on its own below
    rows.append(dict(flight=f, expected=exp, got=dict(Counter(a)), missed=miss, unexpected=more))
lat = [round(r["t"] - r["condition_t"], 2) for r in s.rows("SELECT t,condition_t FROM alerts WHERE rule IN ('after_hours_presence','vehicle_near_person','altitude_limit')")]
out["alerts"] = dict(per_flight=rows, missed=missed, unexpected=extra, seconds_from_first_sight=lat)

# 3. same rules on the human-drawn boxes: are the midnight alerts right when perception is perfect?
hb = {x["frame"]: [Detection("person", .9, b[1], b[2], b[1] + b[3], b[2] + b[4]) for b in x["boxes"] if b[0] == "Person"] for x in human["F6"]}
oracle, sysl = [a for a in replay("F6", hb) if a.rule == "loitering"], s.rows("SELECT * FROM alerts WHERE flight='F6' AND rule='loitering'")
def ends(tracks, t):
    q = s.rows(f"SELECT east,north FROM detections d JOIN frames f ON f.id=d.frame_id WHERE track IN ({','.join('?' * len(tracks))}) ORDER BY abs(f.t-?) LIMIT 1", *tracks, t); return (q[0]["east"], q[0]["north"])
pos = [ends(json.loads(a["tracks"]), a["t"]) for a in sysl]; M = 10
out["loitering_vs_human_labels"] = dict(system=len(pos), human_label_replay=len(oracle), system_confirmed=sum(any(math.dist(p, o.pos) <= M for o in oracle) for p in pos), human_found_by_system=sum(any(math.dist(p, o.pos) <= M for p in pos) for o in oracle))

def is_person(fid, track):
    """Do annotators have a person where this track is, in most labelled frames it appears in?"""
    n = k = 0
    for h in human[fid]:
        q = s.rows("SELECT x1,y1,x2,y2 FROM detections d JOIN frames f ON f.id=d.frame_id WHERE f.flight=? AND f.idx=? AND track=?", fid, h["frame"], track)
        if q:
            n += 1; cx, cy = (q[0]["x1"] + q[0]["x2"]) / 2, (q[0]["y1"] + q[0]["y2"]) / 2
            k += any(b[0] == "Person" and abs(cx - b[1] - b[3] / 2) <= max(6, b[3] / 2) and abs(cy - b[2] - b[4] / 2) <= max(6, b[4] / 2) for b in h["boxes"])
    return k > n / 2
for rule in ("loitering", "static_heat_source"):
    v = [is_person(r["flight"], json.loads(r["tracks"])[0]) for r in s.rows("SELECT * FROM alerts WHERE rule=?", rule)]
    out[f"{rule}_subject"] = dict(alerts=len(v), on_a_labelled_person=sum(v), on_something_else=len(v) - sum(v))

# 4. people per frame, tracker against annotators
cnt = {r["idx"]: r["people"] for r in s.rows("SELECT idx,people FROM frames WHERE flight='F6'")}
h, g = np.array([len(hb[i]) for i in hb]), np.array([cnt.get(i, 0) for i in hb])
out["people_per_frame_F6"] = dict(frames=len(h), human_mean=round(float(h.mean()), 1), system_mean=round(float(g.mean()), 1), mean_abs_error=round(float(np.abs(h - g).mean()), 1), human_peak=int(h.max()), system_peak=int(max(cnt.values())))

# 5. same footage in opening hours must stay silent
det, n = ThermalDetector(), 0
for f, st in (("F3", "2026-12-29T19:00:00"), ("F6", "2026-12-29T20:00:00")):
    cap, fr, i = cv2.VideoCapture(str(ROOT / "data/video" / FL[f]["video"])), {}, 0
    while (im := cap.read())[0]: fr[i] = det(im[1]); i += 1
    n += len(replay(f, fr, st))
out["alerts_if_same_flights_were_at_19h_and_20h"] = n

# 6. questions
an, bad = Analyst(s, site), []
for q, must, never in sc["questions"]:
    r = an.answer(q); a = r["answer"] + " " + r["note"]; miss = [m for m in must if m.lower() not in a.lower()] + [f"should not say {m}" for m in never if m.lower() in a.lower()]
    if miss: bad.append(dict(q=q, problem=miss, answer=a[:300]))
out["questions"] = dict(asked=len(sc["questions"]), passed=len(sc["questions"]) - len(bad), failures=bad)
(ROOT / "eval/system.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))

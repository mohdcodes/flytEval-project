"""Package the index, videos and agent into web/ (a static site)."""
import json, shutil, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from skywarden.store import Store
from skywarden.telemetry import TelemetryBuffer, load

s, web = Store(ROOT / "data/skywarden.db"), ROOT / "web"
site = json.loads((ROOT / "data/site.json").read_text()); flights = []
for f in s.rows("SELECT * FROM flights ORDER BY start"):
    tel = TelemetryBuffer(load(ROOT / f"data/telemetry/{f['id']}.jsonl")); det = {}
    for d in s.rows("SELECT d.*,f.idx FROM detections d JOIN frames f ON f.id=d.frame_id WHERE f.flight=?", f["id"]):
        det.setdefault(d["idx"], []).append([d["track"].split("-")[1], d["label"], *(round(d[k]) for k in ("x1", "y1", "x2", "y2")), round(d["east"], 1), round(d["north"], 1)])
    fr = []
    for x in s.rows("SELECT idx,t FROM frames WHERE flight=? ORDER BY idx", f["id"]):
        p = tel.at(x["t"]); fr.append(dict(i=x["idx"], p=[round(p["lat"], 6), round(p["lon"], 6), round(p["alt"], 1), round(p["heading"], 1), round(p["battery"], 1), round(p["east"], 1), round(p["north"], 1)], d=det.get(x["idx"], [])))
    pts = [(d[6], d[7]) for x in fr for d in x["d"]] + [(x["p"][5], x["p"][6]) for x in fr]
    q = lambda i, a: sorted(p[i] for p in pts)[min(len(pts) - 1, int(a * len(pts)))]
    b = [q(0, .01), q(1, .01), q(0, .99), q(1, .99)]; m = max(b[2] - b[0], b[3] - b[1]) * .12 + 3; b = [b[0] - m, b[1] - m, b[2] + m, b[3] + m]
    names = {r["id"].split("-")[1]: f"{json.loads(r['attrs'])['colour']} {json.loads(r['attrs'])['type']}" for r in s.rows("SELECT id,attrs FROM tracks WHERE flight=? AND label='vehicle' AND attrs IS NOT NULL", f["id"])}
    flights.append({**f, "frames": fr, "names": names, "bounds": [round(v, 1) for v in b], "path": [x["p"][5:7] for x in fr[::8]]})
J = lambda rows, *k: [{**r, **{x: json.loads(r[x]) for x in k}} for r in rows]
out = dict(site=site, flights=flights, alerts=J(s.rows("SELECT * FROM alerts ORDER BY ts"), "tracks"), entities=J(s.rows("SELECT * FROM entities"), "attrs", "visits", "match_reasons"))
(web / "data.json").write_text(json.dumps(out, separators=(",", ":")))
shutil.rmtree(web / "video", ignore_errors=True); (web / "video").mkdir()
for f in flights:                    # small two-pass copies for the web; the pipeline analyses the originals
    src, out = str(ROOT / "data/video" / f["video"]), str(web / "video" / f["video"])
    for p in ("1", "2"):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-vf", "hqdn3d=3:3:8:8", "-c:v", "libx264", "-b:v", "90k", "-pass", p, "-passlogfile", "/tmp/sky_" + f["id"],
                        "-pix_fmt", "yuv420p", "-g", "45", "-movflags", "+faststart"] + (["-f", "null", "/dev/null"] if p == "1" else [out]), check=True)
(web / "index.json").write_text(s.to_json())
shutil.copy(ROOT / "data/site.json", web / "site.json")
print({p.name: p.stat().st_size // 1024 for p in sorted(web.glob("*.json"))}, "KB")

"""SQLite index: one row per analysed frame, searchable by text, time, place and object."""
import json, sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE flights(id TEXT PRIMARY KEY, start TEXT, seconds REAL, video TEXT, sensor TEXT, zone TEXT, fps REAL, width INT, height INT, source TEXT);
CREATE TABLE frames(id INTEGER PRIMARY KEY, flight TEXT, idx INT, t REAL, ts TEXT, zone TEXT, lat REAL, lon REAL, alt REAL, heading REAL, battery REAL,
  people INT, vehicles INT, bicycles INT, caption TEXT, UNIQUE(flight, idx));
CREATE TABLE detections(frame_id INT, track TEXT, label TEXT, conf REAL, x1 REAL, y1 REAL, x2 REAL, y2 REAL, east REAL, north REAL, zone TEXT);
CREATE TABLE tracks(id TEXT PRIMARY KEY, flight TEXT, label TEXT, t0 REAL, t1 REAL, ts TEXT, zone TEXT, best_frame INT, path_m REAL, fixed INT, attrs TEXT, entity TEXT);
CREATE TABLE entities(id TEXT PRIMARY KEY, label TEXT, attrs TEXT, visits TEXT, match_score REAL, match_reasons TEXT);
CREATE TABLE alerts(id TEXT PRIMARY KEY, rule TEXT, severity TEXT, flight TEXT, t REAL, ts TEXT, zone TEXT, title TEXT, reason TEXT, frame INT, tracks TEXT,
  condition_t REAL, last_t REAL, peak INT, verdict TEXT, verdict_note TEXT);
CREATE TABLE scenes(flight TEXT, idx INT, t REAL, ts TEXT, response TEXT);
CREATE VIRTUAL TABLE frames_fts USING fts5(caption, content='frames', content_rowid='id', tokenize='porter');
CREATE INDEX d1 ON detections(frame_id); CREATE INDEX d2 ON detections(track); CREATE INDEX f1 ON frames(ts);
"""


class Store:
    def __init__(self, path, create=False):
        if create and str(path) != ":memory:": Path(path).unlink(missing_ok=True)
        self.db = sqlite3.connect(str(path)); self.db.row_factory = sqlite3.Row
        if create: self.db.executescript(SCHEMA)

    def insert(self, table, **kw):
        kw = {k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in kw.items()}
        return self.db.execute(f"INSERT INTO {table}({','.join(kw)}) VALUES({','.join('?' * len(kw))})", list(kw.values())).lastrowid

    def rows(self, sql, *a): return [dict(r) for r in self.db.execute(sql, a)]

    def reindex(self):
        self.db.execute("INSERT INTO frames_fts(frames_fts) VALUES('rebuild')"); self.db.commit()

    # The demo page reads the same rows as JSON.
    PORTABLE = ("flights", "frames", "tracks", "entities", "alerts", "scenes")

    def to_json(self):
        out = []
        for t in self.PORTABLE:
            for r in self.rows(f"SELECT * FROM {t}"): out.append({"table": t, **r})
        return "[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in out) + "\n]\n"

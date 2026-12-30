import json, math
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np, pytest
from skywarden.agent import Analyst
from skywarden.geo import ground_points, in_polygon
from skywarden.memory import VehicleMemory, match_score
from skywarden.rules import RuleEngine, is_after_hours
from skywarden.store import Store
from skywarden.telemetry import TelemetryBuffer
from skywarden.track import Obs, Tracker
from skywarden.vision import RecordedVision, parse_json

ROOT = Path(__file__).resolve().parent.parent
SITE, CFG = (json.loads((ROOT / f"data/{n}.json").read_text()) for n in ("site", "rules"))
NIGHT, NOON = datetime(2026, 12, 30, 0, 6), datetime(2026, 12, 29, 12, 0)


# geometry -----------------------------------------------------------------------------------------
def test_centre_pixel_straight_down_is_under_the_drone():
    assert np.allclose(ground_points([(320, 256)], 70, 90, 123, 25, (640, 512), (5, 9)), [[5, 9]])

def test_oblique_range_and_heading():
    e, n = ground_points([(320, 256)], 60, 30, 90, 25, (640, 512))[0]        # looking east
    assert e == pytest.approx(60 / math.tan(math.radians(30))) and n == pytest.approx(0, abs=1e-6)

def test_above_horizon_is_nan(): assert np.isnan(ground_points([(320, 0)], 60, 5, 0, 60, (640, 640))).all()
def test_polygon(): assert in_polygon((0, 0), [[-1, -1], [1, -1], [1, 1], [-1, 1]]) and not in_polygon((2, 0), [[-1, -1], [1, -1], [1, 1], [-1, 1]])


# telemetry sync -----------------------------------------------------------------------------------
def tel(ts, headings): return [dict(t=t, east=t, north=0, alt=60, gimbal_pitch=30, battery=90, lat=0, lon=0, heading=h) for t, h in zip(ts, headings)]
def test_heading_interpolates_through_north():
    h = TelemetryBuffer(tel([0, 1], [359, 1])).at(.5)["heading"]; assert min(h, 360 - h) < 1e-6
def test_gap_returns_none(): assert TelemetryBuffer(tel([0, 1, 9], [0, 0, 0])).at(5) is None


# tracking and rules ---------------------------------------------------------------------------------
def drive(path, label="person", start=NIGHT, zone="sports_field", hz=5, extra=None, telemetry=None):
    """Feed positions through tracker and rules, as the pipeline does. path: t -> (e, n) or None."""
    trk, eng, fired = Tracker("T"), RuleEngine(CFG, SITE, "T"), []
    for k in range(40 * hz):
        t = k / hz; dets = []
        for lab, p in [(label, path)] + (extra or []):
            q = p(t)
            if q: dets.append((lab, Obs(k, t, .9, (0, 0, 9, 9), q[0], q[1], 60)))
        fired += eng.on_tracks(t, start + timedelta(seconds=t), k, [(x, zone) for x in trk.update(dets, t)])
    return fired, trk.close(), eng

rng = np.random.default_rng(1)
jit = lambda: rng.normal(0, .1)
def arrives_then_stands(t): return (min(t, 6) * 1.5 + jit(), jit())
def lamp(t): return (jit(), jit())
def walks(t): return (1.3 * t + jit(), jit())

def test_loiterer_raises_once():
    f, *_ = drive(arrives_then_stands); assert [a.rule for a in f].count("loitering") == 1
def test_lamp_is_not_called_a_loiterer():
    r = [a.rule for a in drive(lamp)[0]]; assert "loitering" not in r and r.count("static_heat_source") == 1
def test_walker_is_not_loitering():
    assert {a.rule for a in drive(walks)[0]} == {"after_hours_presence"}
def test_nothing_fires_in_daytime(): assert drive(arrives_then_stands, start=NOON)[0] == []
def test_open_zone_has_no_presence_alert(): assert drive(walks, zone="ring_road")[0] == []
def test_presence_alert_is_fast():
    a = next(a for a in drive(walks)[0] if a.rule == "after_hours_presence"); assert a.t - a.condition_t <= 2.0
def test_track_survives_short_gap():
    _, tr, _ = drive(lambda t: None if 5 < t < 6 else walks(t)); assert len(tr) == 1
def test_moving_car_near_person():
    f, *_ = drive(lambda t: (0 + jit(), 0), start=NOON, zone="main_gate_lot", extra=[("vehicle", lambda t: (-30 + 3 * t, 4))]); assert [a.rule for a in f] == ["vehicle_near_person"]
def test_parked_car_near_person(): assert drive(lambda t: (jit(), 0), start=NOON, extra=[("vehicle", lambda t: (3 + jit(), 2))])[0] == []

def test_colour_veto_keeps_cars_apart():
    trk = Tracker("T"); box = (0, 0, 9, 9)
    for k in range(6): trk.update([("vehicle", Obs(k, k * .25, .9, box, k * .5, 0, 10, (150, 118, 124)))], k * .25)
    trk.update([("vehicle", Obs(6, 1.5, .9, box, 3, 1, 10, (120, 180, 150)))], 1.5); assert trk.n == 2

def test_after_hours_wraps_midnight():
    assert is_after_hours(NIGHT, SITE) and is_after_hours(datetime(2026, 1, 1, 22, 0), SITE) and not is_after_hours(datetime(2026, 1, 1, 6, 0), SITE)

def test_telemetry_rules():
    e = RuleEngine(CFG, SITE, "T"); p = dict(alt=130, battery=90); out = []
    for k in range(20): out += e.on_telemetry(k / 5, NOON, p, k)
    out += e.on_telemetry(5, NOON, dict(alt=50, battery=20), 25) + e.on_telemetry(6, NOON, None, 30)
    assert [a.rule for a in out] == ["altitude_limit", "low_battery", "telemetry_lost"]


# memory ---------------------------------------------------------------------------------------------
PRIUS = dict(type="hatchback", colour="teal", make_model_guess="Toyota Prius", features=[])
def sight(track, flight, attrs, t0=0, t1=5): return dict(track=track, flight=flight, ts="2026-12-29T09:00:00", t0=t0, t1=t1, zone="main_gate_lot", attrs=attrs)
def test_same_car_is_remembered():
    m = VehicleMemory(); m.resolve(sight("a", "F1", PRIUS)); e, new = m.resolve(sight("b", "F2", {**PRIUS, "colour": "turquoise"})); assert not new and len(e["visits"]) == 2
def test_colour_and_type_alone_are_not_enough():
    a = dict(type="suv", colour="white", make_model_guess=None, features=[]); assert match_score(a, a)[0] < VehicleMemory.THRESHOLD
def test_one_car_cannot_be_two_overlapping_tracks():
    m = VehicleMemory(); m.resolve(sight("a", "F1", PRIUS)); assert m.resolve(sight("b", "F1", PRIUS, 3, 8))[1]


# vision and agent -------------------------------------------------------------------------------------
def test_reply_parsing():
    assert parse_json('Sure:\n```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError): parse_json("no")

def test_recorded_vision_refuses_a_different_object(tmp_path):
    p = tmp_path / "r.json"; p.write_text(json.dumps(dict(responses=[dict(flight="F1", kind="vehicle", t=5, t0=4, t1=8, box=[0, 0, 100, 100], response={"ok": 1})])))
    q = dict(flight="F1", kind="vehicle", t=5, t0=4, t1=8); v = RecordedVision(p)
    assert v.ask({**q, "box": [5, 5, 105, 105]}) and v.ask({**q, "box": [300, 0, 400, 100]}) is None

@pytest.fixture(scope="module")
def analyst(): return Analyst(Store(ROOT / "data/skywarden.db"), SITE)

@pytest.mark.parametrize("q,intent,args", [
    ("Did a blue Ford F150 come in twice today?", "vehicles", {"colour": "blue", "_make": "ford", "_repeat": True}),
    ("Any alerts after 10pm?", "alerts", {"start": "2026-12-29T22:00:00"}),
    ("How many people were on the field at midnight?", "count", {"zone": "sports_field"}),
    ("vehicles between 2 and 3pm", "vehicles", {"start": "2026-12-29T14:00:00", "end": "2026-12-29T15:00:00"}),
    ("What is the number plate of the red car?", "unsupported", {})])
def test_planner(analyst, q, intent, args):
    i, a = analyst.plan(q); assert i == intent and args.items() <= a.items()

def test_answers_are_grounded(analyst):
    r = analyst.answer("Which cars came back today?"); assert "eal hatchback" in r["answer"] and {e["flight"] for e in r["evidence"]} == {"F1", "F2"}
    assert "No red pickup was seen" in analyst.answer("Did a red pickup come in?")["answer"]
def test_says_when_drone_was_not_flying(analyst): assert "not flying" in analyst.answer("Was anyone at the courts at 3pm?")["answer"]

def test_llm_loop_uses_tools_and_survives_bad_calls(analyst):
    script = iter([{"tool": "drop_table", "args": {}}, {"tool": "alerts", "args": {"bogus": 1}}, {"tool": "alerts", "args": {}}, {"answer": "done", "evidence": []}])
    r = analyst.answer_llm("x", run=lambda p: next(script)); assert r["answer"] == "done" and [t["tool"] for t in r["trace"]] == ["drop_table", "alerts", "alerts"]

def test_every_frame_is_indexed(analyst):
    s = analyst.tools.s; assert s.rows("SELECT count(*) n FROM frames")[0]["n"] == 2108
    assert s.rows("SELECT count(*) n FROM frames WHERE caption='' OR lat IS NULL")[0]["n"] == 0


# live model, with a stand-in OpenRouter on this machine -------------------------------------------------
@pytest.fixture
def fake_openrouter(monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    seen, script = [], []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.headers["Authorization"], json.loads(self.rfile.read(int(self.headers["Content-Length"]))))); code, text = script.pop(0)
            b = json.dumps({"choices": [{"message": {"content": text}}]}).encode(); self.send_response(code); self.end_headers(); self.wfile.write(b)
        def log_message(self, *a): pass
    srv = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENROUTER_URL", f"http://127.0.0.1:{srv.server_port}"); monkeypatch.setenv("OPENROUTER_API_KEY", "test-only"); yield seen, script; srv.shutdown()

def test_live_question(analyst, fake_openrouter):
    seen, script = fake_openrouter
    script += [(200, '{"tool": "vehicles", "args": {"colour": "teal"}}'), (200, 'Sure: {"answer": "The teal car came twice.", "evidence": [{"flight": "F2", "t": 46, "why": "teal car"}, {"flight": "F9", "t": 1}, {"flight": "F1", "t": 9999}]}')]
    r = analyst.answer("Did the teal car return?", llm="openrouter")
    assert r["answer"] == "The teal car came twice." and [(e["flight"], e["ts"][11:19]) for e in r["evidence"]] == [("F2", "14:37:46")]      # invented moments are dropped
    assert seen[0][0] == "Bearer test-only" and "teal hatchback" in seen[1][1]["messages"][0]["content"][0]["text"]

def test_live_image_reading(tmp_path, fake_openrouter):
    from skywarden.vision import LiveVision
    seen, script = fake_openrouter; img = tmp_path / "a.jpg"; img.write_bytes(b"x"); v, q = LiveVision("openrouter"), dict(kind="vehicle", image=str(img))
    script += [(200, "not json"), (200, '{"type": "SUV", "colour": "White", "make_model_guess": null}')]
    assert v.ask(q) == {"type": "suv", "colour": "white", "make_model_guess": None, "features": []} and seen[0][1]["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    script += [(401, "no")]; assert v.ask(q) is None and "rejected the key" in v.failed and v.ask(q) is None and len(seen) == 3              # stops after a bad key

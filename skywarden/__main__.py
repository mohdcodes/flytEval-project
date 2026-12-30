"""python -m skywarden run | ask "question" | serve"""
import argparse, functools, http.server, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser(prog="skywarden"); sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="process the day's flights and rebuild the index")
    r.add_argument("--vision", choices=["recorded", "openrouter", "claude-code"], default="recorded")
    r.add_argument("--flights", nargs="*"); r.add_argument("--realtime", action="store_true", help="pace frames at video speed")
    a = sub.add_parser("ask", help="question the index"); a.add_argument("question"); a.add_argument("--llm", nargs="?", const="openrouter", choices=["openrouter", "claude-code"], help="let a model choose the lookups"); a.add_argument("--trace", action="store_true")
    s = sub.add_parser("serve", help="open the dashboard locally"); s.add_argument("--port", type=int, default=8000)
    o = p.parse_args()
    if o.cmd == "run":
        from .pipeline import Pipeline; from .vision import LiveVision, RecordedVision
        v = RecordedVision(ROOT / "data/vision/recorded.json") if o.vision == "recorded" else LiveVision(o.vision)
        pl = Pipeline(v, on_alert=lambda x: print(f"  [{x.severity.upper():6}] {x.ts[11:]} {x.title} | {x.reason}", flush=True))
        pl.run(o.flights, o.realtime)
        for x in pl.stats: print(f"{x['flight']}: {x['frames']} frames, {x['footage_s']} s of footage in {x['wall_s']} s ({x['realtime_factor']}x real time)")
        (ROOT / "data/run_stats.json").write_text(json.dumps(pl.stats, indent=1))
        (ROOT / "data/vision/requests.json").write_text(json.dumps(pl.requests, indent=1))
        print(f"tier-2 requests: {len(pl.requests)}, answered: {sum(q['answered'] for q in pl.requests)}")
        if getattr(v, "failed", None): print("AI descriptions stopped: " + v.failed)
    elif o.cmd == "ask":
        from .llm import LLMError
        try: res = analyst().answer(o.question, llm=o.llm)
        except (LLMError, ValueError) as e: sys.exit(f"The AI could not answer: {e}")
        print(res["answer"])
        if res["note"]: print("  (" + res["note"] + ")")
        for e in res["evidence"]: print(f"  - {e['flight']} at {e['t']:.1f} s ({e['ts'][11:19]}): {e['why']}")
        if o.trace: print(json.dumps(res["trace"], indent=1))
    else: serve(o.port)


def analyst():
    from .agent import Analyst; from .store import Store
    return Analyst(Store(ROOT / "data/skywarden.db"), json.loads((ROOT / "data/site.json").read_text()))


def serve(port):
    """The demo page, plus /api/ask with the key kept on this side. The hosted version is web/api/ask.js."""
    from .llm import LLMError, setting

    class Page(http.server.SimpleHTTPRequestHandler):
        def send(self, code, d):
            b = json.dumps(d).encode(); self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self):
            return self.send(200, {"ai": bool(setting("OPENROUTER_API_KEY"))}) if self.path == "/api/ask" else super().do_GET()
        def do_POST(self):
            if self.path != "/api/ask": return self.send(404, {"error": "not found"})
            try:
                q = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 5000)))["question"].strip()
                r = analyst().answer(q, llm="openrouter"); self.send(200, {k: r[k] for k in ("answer", "note", "evidence")})
            except LLMError as e: self.send(502, {"error": str(e)})
            except (ValueError, KeyError, AttributeError): self.send(400, {"error": "The AI reply or the question could not be read."})
        def log_message(self, *a): pass

    print(f"http://localhost:{port}  AI answers: {'on' if setting('OPENROUTER_API_KEY') else 'off (no key in .env)'}")
    http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Page, directory=str(ROOT / "web"))).serve_forever()


main()

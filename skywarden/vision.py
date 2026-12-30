"""Tier 2 perception: Claude looks at a few chosen images, never every frame.

Tier 1 finds and tracks. Tier 2 answers what a small detector cannot: what kind of car, what colour,
what are they doing, is this alert real. Both providers share one request/response format:

  RecordedVision  replays data/vision/recorded.json (default: free, offline, repeatable)
  LiveVision      asks a model through OpenRouter (your key) or Claude Code (your plan)
"""
from __future__ import annotations
import json
from pathlib import Path
from .llm import PROVIDERS, LLMError, parse_json  # noqa: F401 (parse_json is part of this module's interface)

PROMPTS = {
 "vehicle": 'Describe the vehicle in this aerial crop. JSON only: {"type": sedan|hatchback|suv|pickup|van|truck|other, "colour": one word, "make_model_guess": string or null, "features": [short strings], "summary": one sentence, "confidence": 0-1}. Use null rather than guessing a make you cannot support.',
 "person": 'Describe activity only, not identity, for the person in this aerial crop. JSON only: {"activity": short phrase, "clothing": short phrase, "carrying": string or null, "summary": one sentence, "confidence": 0-1}.',
 "scene": 'Describe this aerial security frame. JSON only: {"summary": one or two sentences, "activity": [short strings], "people_estimate": int, "vehicles_estimate": int, "confidence": 0-1}.',
 "alert": 'A rule raised the alert below. Judge only from the image. JSON only: {"verdict": "supported"|"doubtful"|"rejected", "note": one sentence, "confidence": 0-1}.',
}


class RecordedVision:
    name = "recorded"

    def __init__(self, path):
        p = Path(path); d = json.loads(p.read_text()) if p.exists() else {"responses": []}
        self.meta, self.items = d.get("meta", {}), d["responses"]

    def ask(self, req):
        """Match on what the request is about, not on a track number, so retraining a detector does not
        silently attach a description to the wrong object."""
        for r in sorted(self.items, key=lambda r: abs(r["t"] - req["t"])):
            if (r["flight"], r["kind"]) != (req["flight"], req["kind"]): continue
            if req["kind"] == "alert":
                if r["rule"] == req["rule"] and abs(r["t"] - req["t"]) <= .5: return r["response"]
            elif req["kind"] == "scene":
                if abs(r["t"] - req["t"]) < .5: return r["response"]
            elif min(r["t1"], req["t1"]) - max(r["t0"], req["t0"]) > .5 * min(r["t1"] - r["t0"], req["t1"] - req["t0"]) \
                    and iou(r["box"], req["box"]) > .3 and abs(r["t"] - req["t"]) < 1.0:
                return r["response"]
        return None


class LiveVision:
    """Asks a real model. A failed call returns None and the pipeline carries on without tier 2."""
    def __init__(self, provider, call=None): self.name, self.call, self.failed = provider, call or PROVIDERS[provider], None

    def ask(self, req):
        if self.failed: return None                   # do not repeat a call that cannot succeed (bad key, no credit)
        extra = f"\nAlert: {req['title']}. {req['reason']}" if req["kind"] == "alert" else ""
        for attempt in range(2):
            try: return checked(req["kind"], self.call(PROMPTS[req["kind"]] + extra, image=req["image"]))
            except LLMError as e: self.failed = str(e); return None
            except (ValueError, KeyError, TypeError, AttributeError): continue      # malformed reply: ask once more
        return None


NEED = {"vehicle": ("type", "colour"), "person": ("activity", "clothing"), "scene": ("summary",), "alert": ("verdict", "note")}


def checked(kind, r):
    """Refuse replies the rest of the system could not use."""
    if any(not isinstance(r[k], str) or not r[k].strip() for k in NEED[kind]): raise ValueError("missing field")
    if kind == "alert" and r["verdict"] not in ("supported", "doubtful", "rejected"): raise ValueError("bad verdict")
    if kind == "vehicle": r = {**r, "type": r["type"].lower(), "colour": r["colour"].lower(), "make_model_guess": r.get("make_model_guess") or None, "features": [str(f) for f in r.get("features") or []]}
    return r


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0: return 0.
    i = w * h
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)

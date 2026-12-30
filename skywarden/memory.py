"""Long-term memory for vehicles: is this the same car we saw this morning?

People are deliberately never matched across flights. Thermal and overhead video cannot support it,
and re-identifying people is not something this system should do quietly.
"""
import math
import numpy as np

FAMILY = {"teal": "blue-green", "turquoise": "blue-green", "aqua": "blue-green", "cyan": "blue-green",
          "white": "white", "silver": "grey", "grey": "grey", "gray": "grey", "black": "black",
          "red": "red", "maroon": "red", "blue": "blue", "navy": "blue", "green": "green"}


def match_score(a, b):
    """0..1 similarity of two vehicle descriptions, plus the reasons. A colour clash is a veto."""
    ca, cb = (FAMILY.get((x.get("colour") or "").lower()) for x in (a, b))
    if not ca or not cb or ca != cb: return 0., ["different or unknown colour"]
    s, why = .40, [f"same colour ({a['colour']})"]
    if a.get("type") == b.get("type"): s += .2; why.append(f"same body type ({a['type']})")
    else: s -= .25; why.append("body type differs")
    ma, mb = ((x.get("make_model_guess") or "").lower() for x in (a, b))
    if ma and mb:
        if ma == mb: s += .3; why.append(f"same model guess ({a['make_model_guess']})")
        else: s -= .3; why.append("model guess differs")
    fa, fb = set(a.get("features") or []), set(b.get("features") or [])
    if fa & fb: s += .1; why.append("shared features: " + ", ".join(sorted(fa & fb)))
    return max(0., min(1., s)), why


class VehicleMemory:
    THRESHOLD = .75

    def __init__(self): self.entities = []

    def resolve(self, sighting):
        """sighting: dict(track, flight, ts, t0, t1, zone, attrs). Returns (entity, is_new)."""
        best, score, why = None, 0., []
        for e in self.entities:
            # one car cannot be two overlapping tracks in the same flight
            if any(v["flight"] == sighting["flight"] and v["t0"] <= sighting["t1"] and sighting["t0"] <= v["t1"] for v in e["visits"]): continue
            s, w = match_score(e["attrs"], sighting["attrs"])
            if s > score: best, score, why = e, s, w
        visit = {k: sighting[k] for k in ("track", "flight", "ts", "t0", "t1", "zone")}
        if best and score >= self.THRESHOLD:
            best["visits"].append(visit); best["match_score"] = round(min(best.get("match_score") or 1, score), 2); best["match_reasons"] = why
            return best, False
        a = sighting["attrs"]
        e = dict(id=f"V{len(self.entities)+1}", attrs=a, visits=[visit], match_score=None, match_reasons=[],
                 label=" ".join(x for x in (a.get("colour"), a.get("type")) if x).replace("suv", "SUV"))
        self.entities.append(e); return e, True

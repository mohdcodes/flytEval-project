"""Score person detection against HIT-UAV's human-drawn boxes on flights held out of training.

    python eval/eval_detector.py --hit /path/to/HIT-UAV
"""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from skywarden.detect import HotspotDetector, ThermalDetector

FLIGHTS = {"60 m, 30 deg (sports field)": "1_60_30_", "70 m, 90 deg (courts)": "1_70_90_", "120 m, 30 deg (ring road)": "1_120_30_", "130 m, 60 deg (car park)": "1_130_60_"}


def match(dets, gts, r_px):
    """Greedy one-to-one match on centre distance. At 6-20 px per person, IoU punishes 2 px of slack."""
    used, tp = set(), 0
    for d in sorted(dets, key=lambda d: -d.conf):
        c = np.array([(d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2]); best, bi = 1e9, None
        for i, g in enumerate(gts):
            if i in used: continue
            q = np.linalg.norm(c - [g[0] + g[2] / 2, g[1] + g[3] / 2]); lim = max(r_px, .5 * max(g[2], g[3]))
            if q <= lim and q < best: best, bi = q, i
        if bi is not None: used.add(bi); tp += 1
    return tp, len(dets) - tp, len(gts) - tp


def main():
    p = argparse.ArgumentParser(); p.add_argument("--hit", type=Path, required=True); a = p.parse_args(); gt = {}
    for sp in ("train", "val", "test"):
        d = json.load(open(a.hit / f"normal_json/annotations/{sp}.json")); cat = {c["id"]: c["name"] for c in d["categories"]}; by = {}
        for x in d["annotation"]: by.setdefault(x["image_id"], []).append((cat[x["category_id"]], x["bbox"]))
        for im in d["images"]: gt[im["filename"]] = by.get(im["id"], [])
    # Pick the threshold on HIT-UAV's test split without the demo flights; the scores below never influence it.
    tune, best = [x["filename"] for x in json.load(open(a.hit / "normal_json/annotations/test.json"))["images"] if not x["filename"].startswith(tuple(FLIGHTS.values()))], (0, 0)
    low = ThermalDetector(conf=.15); cache = [([d for d in low(cv2.imread(str(a.hit / "normal_xml/JPEGImages" / f), 0)) if d.label == "person"], [b for c, b in gt[f] if c == "Person"]) for f in tune]
    for c in np.arange(.2, .7, .05):
        s = sum(np.array(match([d for d in d_ if d.conf > c], g, 5)) for d_, g in cache); f1 = row(s, 0)["f1"]; best = max(best, (f1, round(float(c), 2)))
    print(f"threshold {best[1]} (F1 {best[0]} on {len(tune)} tuning images)")
    out = {"threshold": dict(value=best[1], f1_on_tuning_images=best[0], tuning_images=len(tune))}
    for name, det in (("ThermalNet (ours)", ThermalDetector(conf=best[1])), ("Hotspot baseline", HotspotDetector())):
        out[name] = {}; T = np.zeros(3)
        for fl, pre in FLIGHTS.items():
            s = np.zeros(3); fs = [f for f in gt if f.startswith(pre)]
            for f in fs:
                im = cv2.imread(str(a.hit / "normal_xml/JPEGImages" / f), 0)
                s += match([d for d in det(im) if d.label == "person"], [b for c, b in gt[f] if c == "Person"], 5)
            T += s; out[name][fl] = row(s, len(fs))
        out[name]["all held-out flights"] = row(T, sum(v["images"] for v in out[name].values()))
    (ROOT / "eval/detector.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k); [print(f"  {f:32} {r}") for f, r in v.items()]


def row(s, n):
    tp, fp, fn = s; p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(images=n, people=int(tp + fn), precision=round(float(p), 3), recall=round(float(r), 3), f1=round(float(2 * p * r / max(p + r, 1e-9)), 3))


main()

"""Train ThermalNet: a small CenterNet-style detector for overhead thermal video.

Data: HIT-UAV (CC BY 4.0), human-labelled drone thermal images.
Split: every image recorded at the altitude/pitch of a demo flight is held out of training
(HOLDOUT). The model never sees the demo flights, so scores on them are out-of-sample.

    python training/train_thermal.py --hit /path/to/HIT-UAV --iters 2600
"""
import argparse, json, math, random, time
from pathlib import Path
import cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

HOLDOUT = ("1_60_30_", "1_70_90_", "1_120_30_", "1_130_60_")
CLASS_MAP = {"Person": 0, "Car": 1, "OtherVehicle": 1, "Bicycle": 2}
NAMES = ["person", "vehicle", "bicycle"]


def conv(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class ThermalNet(nn.Module):
    """U-Net encoder/decoder, output stride 4: 3 heatmaps + 2 offsets + 2 log-sizes."""
    def __init__(s):
        super().__init__()
        s.a = nn.Sequential(conv(1, 16, 2), conv(16, 16))
        s.b = nn.Sequential(conv(16, 40, 2), conv(40, 40))
        s.c = nn.Sequential(conv(40, 72, 2), conv(72, 72))
        s.d = nn.Sequential(conv(72, 112, 2), conv(112, 112), conv(112, 112))
        s.u1, s.m1 = nn.Conv2d(112, 72, 1), conv(72, 72)
        s.u2, s.m2 = nn.Conv2d(72, 40, 1), conv(40, 48)
        s.hm, s.reg = nn.Conv2d(48, 3, 1), nn.Conv2d(48, 4, 1)
        s.hm.bias.data.fill_(-4.0)

    def forward(s, x):
        a = s.a(x); b = s.b(a); c = s.c(b); d = s.d(c)
        up = lambda t: F.interpolate(t, scale_factor=2.0, mode="nearest")
        c = s.m1(c + up(s.u1(d)))
        b = s.m2(b + up(s.u2(c)))
        return torch.sigmoid(s.hm(b)), s.reg(b)


def load(hit):
    items = []
    for sp in ("train", "val", "test"):
        d = json.load(open(hit / f"normal_json/annotations/{sp}.json"))
        cat = {c["id"]: c["name"] for c in d["categories"]}
        by = {}
        for a in d["annotation"]:
            if cat[a["category_id"]] in CLASS_MAP:
                by.setdefault(a["image_id"], []).append([CLASS_MAP[cat[a["category_id"]]], *a["bbox"]])
        for im in d["images"]:
            items.append((sp, im["filename"], np.array(by.get(im["id"], []), np.float32).reshape(-1, 5)))
    return items


def sample(img, bx, S):
    H, W = img.shape
    if len(bx) and random.random() < .5:        # half the crops are random background: lamps and foliage are the hard part
        b = bx[random.randrange(len(bx))]
        cx, cy = b[1] + b[3] / 2 + random.uniform(-S / 3, S / 3), b[2] + b[4] / 2 + random.uniform(-S / 3, S / 3)
    else:
        cx, cy = random.uniform(0, W), random.uniform(0, H)
    x0, y0 = int(np.clip(cx - S / 2, 0, W - S)), int(np.clip(cy - S / 2, 0, H - S))
    im = img[y0:y0 + S, x0:x0 + S].astype(np.float32) / 255
    b = bx.copy(); b[:, 1] -= x0; b[:, 2] -= y0
    if random.random() < .5: im = im[:, ::-1]; b[:, 1] = S - b[:, 1] - b[:, 3]
    if random.random() < .5: im = im[::-1]; b[:, 2] = S - b[:, 2] - b[:, 4]
    if random.random() < .5: im = im.T; b = b[:, [0, 2, 1, 4, 3]]
    im = (im - .5) * random.uniform(.75, 1.3) + .5 + random.uniform(-.12, .12)
    im = im + np.random.randn(*im.shape) * random.uniform(0, .02)
    G = S // 4
    hm, reg, mk = np.zeros((3, G, G), np.float32), np.zeros((4, G, G), np.float32), np.zeros((G, G), np.float32)
    yy, xx = np.mgrid[:G, :G]
    for c, x, y, w, h in b:
        cx, cy = (x + w / 2) / 4, (y + h / 2) / 4
        ix, iy = int(cx), int(cy)
        if not (0 <= ix < G and 0 <= iy < G): continue
        s = max(.7, math.sqrt(w * h) / 4 * .16)
        hm[int(c)] = np.maximum(hm[int(c)], np.exp(-((xx - ix) ** 2 + (yy - iy) ** 2) / (2 * s * s)))
        reg[:, iy, ix] = cx - ix, cy - iy, math.log(max(w, 2)), math.log(max(h, 2)); mk[iy, ix] = 1
    return im.copy()[None].astype(np.float32), hm, reg, mk


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hit", type=Path, required=True); p.add_argument("--iters", type=int, default=4400)
    p.add_argument("--out", default="models/thermalnet.onnx"); p.add_argument("--bs", type=int, default=12)
    a = p.parse_args(); random.seed(0); np.random.seed(0); torch.manual_seed(0)
    items = [i for i in load(a.hit) if i[0] != "test" and not i[1].startswith(HOLDOUT)]
    print("training images", len(items), flush=True)
    imgs = [cv2.imread(str(a.hit / "normal_xml/JPEGImages" / f), 0) for _, f, _ in items]
    net = ThermalNet(); print("params", sum(q.numel() for q in net.parameters()), flush=True)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, a.iters, pct_start=.15)
    t0 = time.time(); run = 0
    for it in range(1, a.iters + 1):
        k = [random.randrange(len(items)) for _ in range(a.bs)]
        x, hm, rg, mk = (torch.from_numpy(np.stack(z)) for z in zip(*[sample(imgs[i], items[i][2], 256) for i in k]))
        ph, pr = net(x); ph = ph.clamp(1e-4, 1 - 1e-4); pos = hm.eq(1).float(); n = pos.sum().clamp(min=1)
        lh = -(pos * (1 - ph) ** 2 * ph.log() + (1 - pos) * (1 - hm) ** 4 * ph ** 2 * (1 - ph).log()).sum() / n
        w = torch.tensor([1., 1., .5, .5])[None, :, None, None]
        loss = lh + ((pr - rg).abs() * mk[:, None] * w).sum() / mk.sum().clamp(min=1)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); sch.step(); run += loss.item()
        if it % 100 == 0:
            print(it, round(run / 100, 3), f"{time.time()-t0:.0f}s", flush=True); run = 0
        if it % 500 == 0 or it == a.iters:
            net.eval(); torch.save(net.state_dict(), Path(a.out).with_suffix('.pt'))
            torch.onnx.export(net, torch.zeros(1, 1, 512, 640), a.out, input_names=["image"], output_names=["heat", "reg"], opset_version=17, dynamo=False)
            net.train()


if __name__ == "__main__":
    main()

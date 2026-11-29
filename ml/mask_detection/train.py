"""Train the face mask classifier (MobileNetV3-Small) on the team's photos, with synthetic masks.

    HAWKEYE_DRIVE_ROOT=data python ml/mask_detection/train.py            # leave-one-person-out check, then train on all
    HAWKEYE_DRIVE_ROOT=data python ml/mask_detection/train.py --cv-only  # numbers only, writes nothing

Writes ml/mask_detection/mask_detection.pt (loaded by infer.py).

Data: labels.json says which team photos show a mask (1) or a bare face (0). There are few real masks (26), so training
also draws masks on the bare faces (synthetic: surgical / cloth / N95 / gaiter shapes and colours, placed from the YuNet
landmarks, a skin-coloured one included). The check NEVER uses synthetic masks: each person's held-out photos are
real masks and bare faces only, and the person was not in training (leave-one-person-out). The old colour rule is scored
on the same photos for comparison.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(HERE))
import infer  # noqa: E402
from app.pipeline.detector import detect_faces_landmarks  # noqa: E402
from app.services import gallery as G  # noqa: E402

OUT = HERE / "mask_detection.pt"
SIZE = infer.SIZE
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
EPOCHS, STEPS, BATCH, LR = 12, 25, 32, 3e-4
P_REAL_MASK, P_SYNTH = 0.3, 0.7        # of the masked half of a batch: real masks vs masks drawn on bare faces


def load_samples():
    """[{person, name, label, crop (aligned BGR), marks (in the crop), heuristic (old colour-rule score)}]"""
    labels = json.loads((HERE / "labels.json").read_text(encoding="utf-8"))["labels"]
    root = G._enrolment_root() / "AppliedML"
    out = []
    for key, y in labels.items():
        person, name = key.split("/", 1)
        img = G._read_photo(root / person / name)
        faces = []
        for conf in (0.8, 0.5):
            faces = detect_faces_landmarks(img, conf=conf, min_size=40)
            if faces:
                break
        if not faces:
            continue
        marks = faces[0][5]
        m = infer.align_matrix(marks)
        crop_marks = np.array([m @ [x, yy, 1.0] for x, yy in marks], np.float32)
        out.append(dict(person=person, name=name, label=y, crop=infer.align(img, marks), marks=crop_marks,
                        heuristic=infer.heuristic_check(img, marks)["score"] or 0.0))   # None (no decision) counts as "no mask"
    return out


# ---- synthetic masks --------------------------------------------------------------------------------------------------

PALETTE = [(250, 250, 250), (235, 225, 190), (200, 190, 120), (215, 205, 170), (60, 60, 60), (25, 25, 25), (110, 110, 115),
           (150, 120, 90), (90, 70, 160), (200, 160, 190), (120, 160, 120), (70, 50, 40), (180, 180, 185)]   # BGR


def draw_mask(crop, marks, rng):
    """Paint a random mask on an aligned bare-face crop (BGR). marks: 5 landmarks in the crop."""
    import cv2
    re_, le, nose, rm, lm = [np.asarray(p, np.float32) for p in marks]
    iod = float(np.linalg.norm(le - re_)) or 1.0
    em, mm = (re_ + le) / 2, (rm + lm) / 2
    axis = (mm - em) / (float(np.linalg.norm(mm - em)) or 1.0)         # down the face
    u = (le - re_) / iod                                               # towards the person's left
    kind = rng.choice(["surgical", "cloth", "n95", "gaiter"], p=[0.4, 0.3, 0.15, 0.15])
    j = lambda a, b: rng.uniform(a, b)                                 # noqa: E731
    bridge = em + (nose - em) * j(0.35, 0.8)
    if kind == "gaiter":
        bridge = em + axis * iod * j(0.25, 0.45)                       # up to just under the eyes
    chin = mm + axis * iod * j(0.55, 0.85)
    half_top, half_mid = j(0.5, 0.75) * iod, j(1.0, 1.35) * iod
    pts = [bridge + u * half_top, nose + u * half_mid + axis * iod * j(-0.1, 0.1), mm + u * half_mid + axis * iod * j(0.1, 0.4),
           chin + u * 0.45 * iod, chin - u * 0.45 * iod, mm - u * half_mid + axis * iod * j(0.1, 0.4),
           nose - u * half_mid + axis * iod * j(-0.1, 0.1), bridge - u * half_top]
    if kind == "n95":                                                  # a rounder, higher cup
        pts[0], pts[-1] = bridge + u * 0.35 * iod, bridge - u * 0.35 * iod
    if kind == "gaiter":
        chin = chin + axis * iod * 0.6
        pts[3], pts[4] = chin + u * 0.7 * iod, chin - u * 0.7 * iod
    pts = np.array(pts, np.float32) + rng.normal(0, 0.03 * iod, (8, 2))
    h, w = crop.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts.astype(np.int32)], 255)
    colour = np.array(PALETTE[rng.integers(len(PALETTE))], np.float32)
    if rng.random() < 0.2:                                             # close to the person's own skin
        cheek = crop[int(max(0, nose[1])):int(min(h, nose[1] + 0.2 * iod)), int(max(0, nose[0] - 0.6 * iod)):int(nose[0] - 0.3 * iod)]
        if cheek.size:
            colour = np.median(cheek.reshape(-1, 3), axis=0) + rng.normal(0, 8, 3)
    layer = np.empty_like(crop, np.float32)
    layer[:] = colour
    layer += rng.normal(0, 6, layer.shape)                             # fabric noise
    layer *= (1 + 0.25 * np.linspace(-1, 1, h, dtype=np.float32)[:, None, None] * rng.choice([-1, 1]))   # shading
    if kind == "surgical":                                             # pleats
        for t in np.linspace(0.3, 0.8, 3):
            y = int(bridge[1] + (chin[1] - bridge[1]) * t)
            cv2.line(layer, (0, y), (w, y), tuple(float(c) * 0.82 for c in colour), 1)
    soft = cv2.GaussianBlur(mask, (0, 0), 1.2).astype(np.float32)[:, :, None] / 255
    out = crop.astype(np.float32) * (1 - soft) + np.clip(layer, 0, 255) * soft
    if kind in ("surgical", "cloth"):                                  # ear loops
        for sgn in (1, -1):
            a, b = pts[1 if sgn == 1 else 6], pts[1 if sgn == 1 else 6] + sgn * u * 0.5 * iod - axis * iod * 0.15
            cv2.line(out, tuple(int(v) for v in a), tuple(int(v) for v in b), tuple(float(c) * 0.9 for c in colour), 1)
    return np.clip(out, 0, 255).astype(np.uint8)


# ---- training ---------------------------------------------------------------------------------------------------------

def augment(crop, rng):
    import cv2
    h, w = crop.shape[:2]
    if rng.random() < 0.5:
        crop = crop[:, ::-1]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-12, 12), rng.uniform(0.92, 1.1))
    m[:, 2] += rng.uniform(-4, 4, 2)
    crop = cv2.warpAffine(np.ascontiguousarray(crop), m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    crop = crop.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-25, 25)
    crop = crop * rng.uniform(0.9, 1.1, 3)                            # colour cast
    if rng.random() < 0.3:
        crop = cv2.GaussianBlur(crop, (0, 0), rng.uniform(0.5, 1.5))
    return np.clip(crop, 0, 255).astype(np.uint8)


def to_tensor(crops):
    import cv2
    x = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops]).astype(np.float32) / 255
    x = torch.from_numpy(x).permute(0, 3, 1, 2)
    return (x - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)


def build():
    m = mobilenet_v3_small(weights="DEFAULT")
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
    return m


def train(samples, seed=0):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    bare = [s for s in samples if s["label"] == 0]
    real = [s for s in samples if s["label"] == 1]
    model = build()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * STEPS)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(EPOCHS * STEPS):
        model.train()
        crops, ys = [], []
        for _ in range(BATCH):
            if rng.random() < 0.5:                                    # masked
                if real and rng.random() < P_REAL_MASK:
                    crops.append(real[rng.integers(len(real))]["crop"])
                else:
                    s = bare[rng.integers(len(bare))]
                    crops.append(draw_mask(s["crop"], s["marks"], rng))
                ys.append(1)
            else:
                crops.append(bare[rng.integers(len(bare))]["crop"]); ys.append(0)
        x = to_tensor([augment(c, rng) for c in crops])
        loss = loss_fn(model(x), torch.tensor(ys))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return model.eval()


@torch.inference_mode()
def predict(model, samples):
    if not samples:
        return np.array([])
    return model(to_tensor([s["crop"] for s in samples])).softmax(1)[:, 1].numpy()


def auc(pos, neg):
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv-only", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()
    samples = load_samples()
    y = np.array([s["label"] for s in samples])
    print(f"photos: bare {int((y == 0).sum())}, real masks {int((y == 1).sum())}")
    held = np.zeros(len(samples))
    for person in sorted({s["person"] for s in samples}):
        te = [i for i, s in enumerate(samples) if s["person"] == person]
        model = train([s for s in samples if s["person"] != person])
        held[te] = predict(model, [samples[i] for i in te])
        print(f"  held out {person}: {len(te)} photos")
    heur = np.array([s["heuristic"] for s in samples])
    for tag, sc, thr in (("old colour rule", heur, 0.5), ("trained model", held, args.threshold)):
        pos, neg = sc[y == 1], sc[y == 0]
        print(f"[{tag}] AUC {auc(pos, neg):.3f} | at {thr}: masks found {(pos >= thr).mean():.2f}  "
              f"bare faces wrongly flagged {(neg >= thr).mean():.2f}  accuracy {((sc >= thr) == (y == 1)).mean():.2f}")
    for t in (0.3, 0.4, 0.5, 0.6, 0.7):
        print(f"  trained, held-out at {t}: masks found {(held[y == 1] >= t).mean():.2f}  bare wrongly flagged {(held[y == 0] >= t).mean():.2f}")
    per = {}
    for s, sc in zip(samples, held):
        per.setdefault(s["person"], []).append(((sc >= args.threshold) == (s["label"] == 1)))
    print("  accuracy per held-out person:", {k: round(float(np.mean(v)), 2) for k, v in per.items()})
    if args.cv_only:
        return
    model = train(samples, seed=1)
    final = predict(model, samples)
    print(f"on its own training photos (not a test): accuracy {((final >= args.threshold) == (y == 1)).mean():.2f}")
    torch.save({"architecture": "mobilenet_v3_small", "state_dict": model.state_dict(), "input_size": SIZE,
                "mean": list(MEAN), "std": list(STD), "threshold": args.threshold,
                "labels": {"0": "no mask", "1": "mask"}, "framing": {"eye_dist": infer.EYE_DIST, "eye_y": infer.EYE_Y}}, OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()

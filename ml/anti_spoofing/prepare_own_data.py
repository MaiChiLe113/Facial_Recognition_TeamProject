"""Cut the face crops for the anti-spoofing retrain (finetune_v3.py): live faces from the Kaggle "anti-spoofing-live" sample
and from the team's photos, and phone-screen spoofs from the team's photos.

    HAWKEYE_DRIVE_ROOT=<folder holding AppliedML/> python ml/anti_spoofing/prepare_own_data.py \
        --kaggle-live <folder with real_30.csv and samples/> --out <work folder outside git>

Kaggle trainingdatapro/anti-spoofing-live (CC BY-NC-ND 4.0, the free 30-person sample): per person one live selfie and one
live video. It has no spoofs; it gives live faces of 30 strangers with many cameras, rooms and lights. Every crop uses the
pipeline's YuNet detector and the app's 25 % margin.

Output (folders are named so data.scan_split reads the label from them):
    train/real  dev/real      Kaggle-live people (22 train / 8 dev, split by person) + team members Hong Minh, Mai Chi, Duc Manh
    train/spoof               phone-screen faces: fake_image* (the small phone face) and the 1795836404* batch
    test_live/<person>        team members never used for training: Minh Thanh, Thuan Minh (their real faces)
    test_spoof                the 1795842868* batch (Instagram screens, other people's faces, dark interface): a new session
The test_* folders are only for evaluation. Team photos contain people's faces: keep the output folder out of git.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))
from app.core.ml_models import crop_face  # noqa: E402
from app.pipeline.detector import detect_faces  # noqa: E402
from app.services import gallery as G  # noqa: E402

TRAIN_PEOPLE = ("Hồng Minh", "Mai Chi", "Đức Mạnh")      # real faces used for training
TEST_PEOPLE = ("Minh Thành", "Thuận Minh")               # real faces held out
FRAMES_PER_VIDEO = 10
N_DEV_PEOPLE = 8


def faces(img, many=False):
    for conf in (0.8, 0.5):
        found = detect_faces(img, conf=conf, min_size=40)
        if found:
            return found if many else found[:1]
    return []


def save(img, box, path):
    crop = crop_face(img, box, "anti_spoofing")
    if crop is None:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(crop[:, :, ::-1])).save(path, quality=95)
    return True


def kaggle_live(root, out):
    rows = list(csv.DictReader(open(root / "real_30.csv", encoding="utf-8")))
    ids = sorted(Path(r["selfie_link"]).parent.name for r in rows)
    dev = set(ids[::4][:N_DEV_PEOPLE])                                # every 4th person: 8 of 30
    n = {"train": 0, "dev": 0}
    for pid in ids:
        folder = root / "samples" / pid
        split = "dev" if pid in dev else "train"
        frames = []
        selfie = folder / "live_selfie.jpg"
        if selfie.is_file():
            frames.append(cv2.imread(str(selfie)))
        video = next(iter(folder.glob("live_video.*")), None)
        if video is not None:
            cap = cv2.VideoCapture(str(video))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            for t in np.linspace(0.05, 0.95, FRAMES_PER_VIDEO):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * t))
                ok, frame = cap.read()
                if ok:
                    frames.append(frame)
        for k, img in enumerate(frames):
            if img is None:
                continue
            for box in faces(img):
                n[split] += save(img, box, out / split / "real" / f"kaggle_{pid[-8:]}_{k}.jpg")
    print("Kaggle live crops:", n, "| dev people:", len(dev))


def team(out):
    root = G._enrolment_root() / "AppliedML"
    labels = json.loads((REPO / "ml" / "mask_detection" / "labels.json").read_text(encoding="utf-8"))["labels"]
    n = {}
    for key in labels:                                                  # 84 hand-checked face photos (masks included: they are live)
        person, name = key.split("/", 1)
        if person in TRAIN_PEOPLE:
            dest = out / "train" / "real"
        elif person in TEST_PEOPLE:
            dest = out / "test_live" / person.replace(" ", "_")
        else:
            continue
        img = G._read_photo(root / person / name)
        for box in faces(img):
            n[person] = n.get(person, 0) + save(img, box, dest / f"team_{person.replace(' ', '_')}_{Path(name).stem[:24]}.jpg")
    print("team live crops:", n)

    spoof = {"train": 0, "test": 0}
    folder = root / "Hồng Minh"
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() not in G.IMAGE_EXT:
            continue
        img = G._read_photo(f)
        if f.name.startswith("fake"):                                   # a real face (large) and a phone face (smaller)
            found = detect_faces(img, conf=0.5, min_size=24)
            phone = next((b for b in found[1:] if b[2] >= 80), None) or (found[0] if len(found) == 1 else None)
            if phone is not None:
                spoof["train"] += save(img, phone, out / "train" / "spoof" / f"phone_{f.stem}.jpg")
        elif f.name.startswith("1795836404"):                           # whole photo is a phone screen
            for box in faces(img):
                spoof["train"] += save(img, box, out / "train" / "spoof" / f"phone_{f.stem[:16]}.jpg")
        elif f.name.startswith("1795842868"):
            for k, box in enumerate(detect_faces(img, conf=0.5, min_size=24)):   # every face in these photos is on the screen
                spoof["test"] += save(img, box, out / "test_spoof" / f"phone_{f.stem[:16]}_{k}.jpg")
    print("phone-screen spoof crops:", spoof)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaggle-live", required=True, help="folder with real_30.csv and samples/")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    kaggle_live(Path(a.kaggle_live), out)
    team(out)


if __name__ == "__main__":
    main()

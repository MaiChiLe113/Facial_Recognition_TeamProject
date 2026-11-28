"""Replay the doorway faces of takes 1 and 3 through the app's own detector, crop, gallery and matching rule.

Truth: the face centre lies inside exactly one named attendance_cam track (data/tracks, names checked by eye).
"unknown" test: the true student is removed from the gallery, so any name given is a false accept.
Usage, from the repo root (needs the team videos in AppliedML/video data/ and the enrolment photos):

    python ml/face_recognition/replay_doorway.py [threshold ...]

Weights: face_recognition.pt, or the file in HAWKEYE_FACE_RECOGNITION_WEIGHTS. Without arguments the threshold stored
in the weights is used; extra thresholds show the trade-off. These takes were inspected before and no real
unregistered person is in them, so the numbers are development results.
"""
import json
import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo / "backend"))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app.core.ml_models import crop_face, load_infer, weights_file  # noqa: E402
from app.pipeline.detector import detect_faces  # noqa: E402
from app.services import gallery  # noqa: E402

config = json.loads((repo / "data" / "video_config.json").read_text(encoding="utf-8"))
gallery.load_registered()
profiles, names = gallery.registered_profiles()
infer = load_infer("face_recognition")
print("weights", weights_file("face_recognition").name, "| strategy", infer.matching_strategy(),
      "| threshold", round(infer.threshold(), 4), "| students", len(profiles[0]),
      "| photos", sum(len(v) for v in profiles[0].values()))
name_to_sid = {v: k for k, v in names.items()}


def box_at(track, t):
    k = track["keyframes"]
    if not k or t < k[0]["t"] - 0.1 or t > k[-1]["t"] + 0.1:
        return None
    return min(k, key=lambda f: abs(f["t"] - t))["box"]


thresholds = [float(a) for a in sys.argv[1:]] or [None]
samples = []          # (crop, true student id)
for take in (1, 3):
    entry = next(x for x in config["takes"] if x["take"] == take)
    video = repo / "AppliedML" / "video data" / "attendance_cam" / entry["files"]["attendance_cam"]
    tracks = json.loads((repo / "data" / "tracks" / f"take{take}" / "attendance_cam.json").read_text(encoding="utf-8"))["tracks"]
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 1 < fps < 121:
        fps = 30.0
    index, last_t = -1, -1.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        index += 1
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 or index / fps
        if t - last_t < 0.2:
            continue
        last_t = t
        height, width = frame.shape[:2]
        for x, y, w, h, *_ in detect_faces(frame):
            cx, cy = (x + w / 2) / width, (y + h / 2) / height
            inside = []
            for tr in tracks:
                b = box_at(tr, t)
                if tr.get("name") and b and b[0] <= cx <= b[0] + b[2] and b[1] <= cy <= b[1] + b[3]:
                    inside.append(tr["name"])
            if len(set(inside)) != 1 or inside[0] not in name_to_sid:
                continue
            samples.append((crop_face(frame, (x, y, w, h), "face_recognition").copy(), name_to_sid[inside[0]]))

print("labelled doorway faces:", len(samples))
for threshold in thresholds:
    c = {"correct": 0, "wrong": 0, "unknown": 0, "stranger_named": 0}
    for crop, truth in samples:
        sid = gallery.identify_face(infer, crop, profiles, threshold)[0]
        c["unknown" if sid is None else "correct" if sid == truth else "wrong"] += 1
        without = tuple(None if p is None else {k: v for k, v in p.items() if k != truth} for p in profiles)
        c["stranger_named"] += gallery.identify_face(infer, crop, without, threshold)[0] is not None
    print("threshold", infer.threshold() if threshold is None else threshold, c)

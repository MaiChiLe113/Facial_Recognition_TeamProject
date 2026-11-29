"""Compare both liveness checkpoints on the existing Group 5 demo replay."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2] / "backend")]
from app.core.ml_models import crop_face
from app.pipeline.detector import detect_faces
from infer import _preprocess
from metrics import auc, rates
from model import load_checkpoint


VIDEO_SHA256 = "c9eaca901c403581ab3b87e01252c0ee665fcc9f8205fc144cd4e04f0a49ef2b"
TILE = (1875, 184, 2211, 548)
THRESHOLDS = (0.0239, 0.4)
TIMES_S = range(0, 30, 2)


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_crops(path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError("Could not open the video")
    rows, crops = [], []
    x0, y0, x1, y1 = TILE
    try:
        for second in TIMES_S:
            capture.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
            ok, frame = capture.read()
            if not ok or frame.shape[:2] != (1380, 2560):
                raise ValueError(f"Unexpected recording frame at {second} seconds")
            camera = frame[y0:y1, x0:x1]
            faces = sorted(detect_faces(camera, min_size=36), key=lambda box: box[0])
            if len(faces) != 2:
                raise ValueError(f"Expected one live face and one phone face at {second} seconds")
            for face, kind in zip(faces, ("live", "phone_replay"), strict=True):
                crop = crop_face(camera, face, "anti_spoofing")
                if crop is None:
                    raise ValueError(f"Empty {kind} crop at {second} seconds")
                rows.append({
                    "requested_time_s": second,
                    "decoded_time_s": round(capture.get(cv2.CAP_PROP_POS_MSEC) / 1000, 6),
                    "presentation": kind,
                    "label_live": int(kind == "live"),
                    "face_box_in_tile": ",".join(f"{n:.3f}" for n in face[:4]),
                    "detector_confidence": round(float(face[4]), 6),
                })
                crops.append(crop)
    finally:
        capture.release()
    return rows, crops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    video_hash = file_hash(args.video)
    if video_hash != VIDEO_SHA256:
        raise ValueError("Expected the exact Group 5 Drive demonstration export")
    rows, crops = read_crops(args.video)
    labels = np.array([row["label_live"] for row in rows])
    torch.set_num_threads(4)
    report = {
        "recorded_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "device": "CPU FP32",
        "torch": torch.__version__,
        "source_video_sha256": video_hash,
        "camera_tile_xyxy": TILE,
        "requested_times_s": list(TIMES_S),
        "capture_protocol": "One camera-call tile without the app's bounding boxes or predicted labels. "
                            "One live face and one phone-displayed photograph, sampled every two seconds.",
        "limitations": "One subject, one continuous exposure, and a compressed screen recording. "
                       "Neighbouring frames are correlated. Printed photographs were absent from this segment.",
        "preprocessing": "YuNet, min face 36 px, app anti-spoof crop with 25% margin, "
                         "RGB bilinear 224x224 and shared normalization. No temporal averaging.",
        "models": {},
    }
    args.results.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.3, 4.4))
    for name in ("v1", "v2"):
        weight = HERE.parent / f"anti_spoofing_{name}.pt"
        before = file_hash(weight)
        model, checkpoint = load_checkpoint(weight, "cpu")
        state = {
            "size": checkpoint["img_size"],
            "mean": torch.tensor(checkpoint["mean"]).view(3, 1, 1),
            "std": torch.tensor(checkpoint["std"]).view(3, 1, 1),
        }
        batch = torch.stack([_preprocess(crop, state) for crop in crops])
        with torch.inference_mode():
            scores = model(batch).flatten().sigmoid().numpy()
        if not np.isfinite(scores).all() or file_hash(weight) != before:
            raise ValueError("Non-finite scores or unexpectedly modified checkpoint")
        for row, score in zip(rows, scores, strict=True):
            row[f"{name}_score_live"] = float(score)
        metrics = []
        model_auc = auc(labels, scores)
        for cutoff in THRESHOLDS:
            is_live = scores >= cutoff
            metrics.append({
                "threshold": cutoff,
                "n_live_frames": int((labels == 1).sum()),
                "n_spoof_frames": int((labels == 0).sum()),
                "auc": model_auc,
                **rates(labels, scores, cutoff),
                "spoof_accepted": int(((labels == 0) & is_live).sum()),
                "live_rejected": int(((labels == 1) & ~is_live).sum()),
            })
        report["models"][name] = {"weights_sha256": before, "metrics": metrics}
        fpr, tpr, _ = roc_curve(labels, scores)
        (curve,) = ax.plot(fpr, tpr, label=f"{name} (AUC {model_auc:.4f})")
        for row in metrics:
            ax.scatter(row["apcer"], 1 - row["bpcer"], color=curve.get_color(),
                       marker="o" if row["threshold"] == THRESHOLDS[0] else "x")

    with (args.results / "scores.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = json.dumps(report, indent=2)
    (args.results / "metrics.json").write_text(text + "\n", encoding="utf-8")
    ax.plot([0, 1], [0, 1], "--", color="#aaaaaa")
    ax.set(xlabel="APCER (spoof accepted)", ylabel="1 - BPCER (live accepted)",
           title="Group 5 demo replay (correlated frames)\nCircle: 0.0239, cross: 0.4",
           xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(args.results / "roc_demo.png", dpi=180)
    plt.close(fig)
    print(text)


if __name__ == "__main__":
    main()

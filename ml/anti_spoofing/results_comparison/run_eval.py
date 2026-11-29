"""Run one fixed-threshold LCC-FASD comparison checkpoint and save its raw scores."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
from sklearn.metrics import roc_curve
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import FaceLivenessDataset, eval_transform, scan_split
from metrics import auc, predict_scores, rates
from model import IMG_SIZE, MEAN, STD, load_checkpoint


THRESHOLDS = (0.0239, 0.4)
EXPECTED_LCC_COUNTS = (314, 7266)


def checkpoint_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def save_roc(labels, scores, rows, name, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fpr, tpr, _ = roc_curve(labels, scores)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot(fpr, tpr, label=f"AUC {rows[0]['auc']:.4f}")
    for row in rows:
        ax.scatter(row["apcer"], 1 - row["bpcer"], label=f"Cutoff {row['threshold']:g}")
    ax.plot([0, 1], [0, 1], "--", color="#999999", linewidth=1)
    ax.set(xlabel="APCER (spoof accepted)", ylabel="1 - BPCER (live accepted)",
           title=f"LCC-FASD evaluation | {name}", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--disable-tf32", action="store_true")
    args = parser.parse_args()

    samples = sorted(scan_split(args.eval_dir))
    live = sum(y for _, y in samples)
    spoof = len(samples) - live
    print(f"Evaluation split: {len(samples)} images ({live} live, {spoof} spoof)", flush=True)
    if (live, spoof) != EXPECTED_LCC_COUNTS:
        raise ValueError(f"Expected live/spoof counts {EXPECTED_LCC_COUNTS}")

    digest_before = checkpoint_hash(args.weights)
    torch.set_num_threads(4)
    if args.disable_tf32:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    accelerator = torch.cuda.get_device_name(0) if device == "cuda" else platform.processor()
    model, checkpoint = load_checkpoint(args.weights, device)
    input_spec = (checkpoint["img_size"], tuple(checkpoint["mean"]), tuple(checkpoint["std"]))
    if input_spec != (IMG_SIZE, MEAN, STD):
        raise ValueError("Checkpoint preprocessing differs from the shared evaluation transform")
    print(f"Scoring {args.weights.name} on {accelerator}", flush=True)

    dataset = FaceLivenessDataset(samples, eval_transform())
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device == "cuda")
    labels, scores = predict_scores(model, loader, device)
    if not np.array_equal(labels, [label for _, label in samples]) or not np.isfinite(scores).all():
        raise ValueError("Invalid predictions or mismatch with the input labels")
    if checkpoint_hash(args.weights) != digest_before:
        raise ValueError("Checkpoint changed during evaluation")

    args.results.mkdir(parents=True, exist_ok=True)
    row_auc = auc(labels, scores)
    rows = []
    for threshold in THRESHOLDS:
        is_live = scores >= threshold
        rows.append({
            "threshold": threshold, "n_live": live, "n_spoof": spoof, "auc": row_auc,
            **rates(labels, scores, threshold),
            "spoof_accepted": int(((labels == 0) & is_live).sum()),
            "live_rejected": int(((labels == 1) & ~is_live).sum()),
        })

    with (args.results / "scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("source_image", "label_live", "score_live"))
        for (name, label), score in zip(samples, scores, strict=True):
            writer.writerow((Path(name).relative_to(args.eval_dir).as_posix(), label, repr(float(score))))
    report = {
        "recorded_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "accelerator": accelerator,
        "torch": torch.__version__,
        "precision": {"dtype": "float32", "cudnn_tf32": torch.backends.cudnn.allow_tf32,
                      "cuda_matmul_tf32": torch.backends.cuda.matmul.allow_tf32},
        "dataset": "Kaggle faber24/lcc-fasd version 1, LCC_FASD_evaluation",
        "input": "Dataset image, PIL RGB, bilinear resize to 224x224, ImageNet normalization",
        "scoring": "Single-image sigmoid, no temporal averaging",
        "checkpoint": args.weights.as_posix(),
        "sha256": digest_before,
        "checkpoint_threshold": checkpoint["threshold"],
        "checkpoint_meta": checkpoint.get("meta", {}),
        "metrics": rows,
    }
    text = json.dumps(report, indent=2)
    (args.results / "metrics.json").write_text(text + "\n", encoding="utf-8")
    save_roc(labels, scores, rows, args.weights.stem, args.results / "roc_eval.png")
    print(text, flush=True)


if __name__ == "__main__":
    main()

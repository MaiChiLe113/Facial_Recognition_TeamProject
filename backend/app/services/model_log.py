"""Log of the model files the app infers with (System info page, GET /api/system/models).

For every model: the file the app loads (the same path and HAWKEYE_*_WEIGHTS override the loaders use), its last
modified time, size, a SHA-256 fingerprint, and the version label from backend/model_versions.json (edited by hand).

Change history: logs/model_changes.jsonl (git-ignored, per machine). One line is appended whenever a model's
fingerprint or version label differs from the last line for that model, checked at startup and on every request.
The first line per model is "first seen" (the date this machine started tracking it), not when it was trained.
"""
import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from ..config import REPO_DIR
from ..core.ml_models import weights_file

VERSIONS_FILE = REPO_DIR / "backend" / "model_versions.json"
LOG_FILE = REPO_DIR / "logs" / "model_changes.jsonl"

_lock = threading.Lock()
_hash_cache = {}            # path -> (size, mtime_ns, sha256): a 45 MB file is only hashed again after it changes


# System info page columns, per model key: (feature, who made it, model). The three core features are whole-team work.
TEAM = "Whole team"
ABOUT = {
    "face_recognition": ("Face recognition (core)", TEAM, "ResNet-18, 512-d embedding, triplet loss"),
    "anti_spoofing": ("Anti-spoofing (core)", TEAM, "MobileNetV2, partially fine-tuned"),
    "emotion": ("Emotion detection (core)", TEAM, "ResNet-18, fine-tuned, 7 classes"),
    "live_face_scan": ("AI enrolment scan", "Nguyen Duc Manh", "MobileNetV3-Small, face-quality score"),
    "glasses_detection": ("Glasses detection", "Do Trinh Thuan Minh", "MobileNetV3-Small, binary classifier"),
    "mask_detection": ("Face mask detection", "Nguyen Hong Minh", "MobileNetV3-Small trained on team photos + synthetic masks (colour rule if the weights are missing)"),
    "gesture": ("Hand-gesture recognition", "Do Minh Thanh", "MediaPipe Hand Landmarker (pre-trained) finds 21 hand points; our MLP (63 → 256 → 128) classifies the gesture"),
    "hand_landmarker": ("Hand-gesture recognition", "Do Minh Thanh", "MediaPipe Hand Landmarker (pre-trained)"),
    "face_detector": ("Face detection (shared)", TEAM, "YuNet (pre-trained)"),
    "person_detector": ("Multi-camera tracking", "Le Mai Chi", "YOLO11n (pre-trained, not fine-tuned)"),
}
# Files shown inside another model's row on the System info page (part key -> row key). Each is still logged on its own.
PART_OF = {"hand_landmarker": "gesture"}


def _env_path(env, default):
    value = os.getenv(env)
    return Path(value).expanduser() if value else default


def models():
    """(key, label, path) of every model file the app infers with."""
    return [
        ("face_recognition", "Face recognition", weights_file("face_recognition")),
        ("anti_spoofing", "Anti-spoofing (liveness)", weights_file("anti_spoofing")),
        ("emotion", "Emotion", weights_file("emotion")),
        ("live_face_scan", "Live face scan (frame quality)", weights_file("live_face_scan")),
        ("glasses_detection", "Glasses detection", weights_file("glasses_detection")),
        ("mask_detection", "Face mask detection", REPO_DIR / "ml" / "mask_detection" / "mask_detection.pt"),
        ("gesture", "Hand gesture", weights_file("gesture")),
        ("hand_landmarker", "Hand landmarker (MediaPipe)", REPO_DIR / "ml" / "gesture" / "hand_landmarker.task"),
        ("face_detector", "Face detector (YuNet)",
         _env_path("HAWKEYE_FACE_DETECTOR", REPO_DIR / "ml" / "face_recognition" / "models" / "face_detection_yunet_2023mar.onnx")),
        ("person_detector", "Person detector (YOLO11n)", _env_path("HAWKEYE_PERSON_DETECTOR", REPO_DIR / "ml" / "tracking" / "yolo11n.pt")),
    ]


def _versions():
    try:
        return json.loads(VERSIONS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _sha256(path, size, mtime_ns):
    key = str(path)
    hit = _hash_cache.get(key)
    if hit and hit[:2] == (size, mtime_ns):
        return hit[2]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    _hash_cache[key] = (size, mtime_ns, h.hexdigest())
    return h.hexdigest()


def _iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).astimezone().isoformat(timespec="seconds")


def _rel(path):
    try:
        return path.resolve().relative_to(REPO_DIR.resolve()).as_posix()
    except ValueError:
        return str(path)          # an override outside the repo


def current():
    """The models as they are on disk now."""
    versions = _versions()
    out = []
    for key, label, path in models():
        v = versions.get(key, {})
        feature, owner, model = ABOUT.get(key, (label, None, None))
        row = {"key": key, "label": label, "feature": feature, "owner": owner, "model": model, "file": _rel(path), "found": path.is_file(),
               "version": v.get("version"), "note": v.get("note"), "modified": None, "size": None, "sha256": None}
        if row["found"]:
            st = path.stat()
            row.update(modified=_iso(st.st_mtime), size=st.st_size, sha256=_sha256(path, st.st_size, st.st_mtime_ns))
        out.append(row)
    return sorted(out, key=lambda row: row["owner"] != TEAM)      # whole-team rows first, order kept otherwise


def page_rows(rows):
    """current() rows as the System info page shows them: each PART_OF file is folded into its row. A merged row keeps
    its own file, fingerprint, etc., is "found" only if all its files are, and adds "files" (one current() row each)."""
    out = []
    for row in rows:
        if row["key"] in PART_OF:
            continue
        parts = [part for part in rows if PART_OF.get(part["key"]) == row["key"]]
        if parts:
            files = [*parts, row]          # parts first: they run before the row's own model
            row = {**row, "found": all(f["found"] for f in files), "files": files}
        out.append(row)
    return out


def history():
    try:
        lines = LOG_FILE.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def check():
    """Compare the models on disk with the last logged state; append a line for each change. Returns current()."""
    with _lock:
        now = current()
        last = {}
        for entry in history():
            last[entry["key"]] = entry
        new = []
        for m in now:
            prev = last.get(m["key"])
            state = (m["sha256"], m["version"])
            if prev and (prev.get("sha256"), prev.get("version")) == state:
                continue
            if prev is None and not m["found"]:
                continue                       # never seen and still missing: nothing to log
            if prev is None:
                change = "first seen"
            elif not m["found"]:
                change = "file missing"
            elif prev.get("sha256") != m["sha256"]:
                change = "file replaced"
            else:
                change = "version label changed"
            new.append({"detected": datetime.now().astimezone().isoformat(timespec="seconds"), "key": m["key"],
                        "label": m["label"], "change": change, "version": m["version"], "previous_version": prev and prev.get("version"),
                        "file": m["file"], "modified": m["modified"], "size": m["size"], "sha256": m["sha256"]})
        if new:
            LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                for entry in new:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return now

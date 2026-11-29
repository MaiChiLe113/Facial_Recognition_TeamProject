"""Face mask detection for the Add person face scan, the Features demo and the cameras.

Model: MobileNetV3-Small (ImageNet weights, fine-tuned) with a 2-class head, trained by train.py in this folder.
Weights: ml/mask_detection/mask_detection.pt (override with HAWKEYE_MASK_DETECTION_WEIGHTS). The decision threshold is
stored inside the file. "Mask" means anything that covers the nose and mouth (surgical, cloth, N95, neck gaiter).

    check(image, marks) -> {"mask": bool, "score": float}    score = P(mask), 0..1
                           {"mask": None, "score": None}     when the face cannot be cut (marks missing or outside)
    THRESHOLD                                                the accept threshold (module attribute, read lazily)
    align(image, marks) -> the 112 px crop the model sees: eyes level, framed from the 5 YuNet landmarks

`marks` are YuNet's 5 landmarks in image pixels (right eye, left eye, nose tip, right and left mouth corner; subject's
sides), the same ones the other stages already compute. Without the weights file the module falls back to the old
colour rule (heuristic_check, see the end of the file), so the app keeps working.
"""
import os
import threading
from pathlib import Path

import numpy as np

_DEFAULT_WEIGHTS = Path(__file__).resolve().with_name("mask_detection.pt")
SIZE = 112
# Framing of the crop: eye distance 0.34 of the side, eye midpoint at (0.5, 0.36). Covers the forehead to below the chin
# and both ears for a frontal face.
EYE_DIST, EYE_X, EYE_Y = 0.34, 0.5, 0.36
MIN_EYE_DIST = 8.0      # pixels between the eyes in the image; smaller: no decision
_lock = threading.Lock()
_state = {}


def align_matrix(marks, size=SIZE):
    """2x3 similarity transform from image pixels to the aligned size x size crop."""
    (rx, ry), (lx, ly) = [tuple(map(float, m)) for m in marks[:2]]
    ang = np.arctan2(ly - ry, lx - rx)
    dist = float(np.hypot(lx - rx, ly - ry)) or 1.0
    s = EYE_DIST * size / dist
    c, si = s * np.cos(-ang), s * np.sin(-ang)
    m = np.array([[c, -si, 0.0], [si, c, 0.0]])
    m[:, 2] = (EYE_X * size, EYE_Y * size) - m[:, :2] @ ((rx + lx) / 2, (ry + ly) / 2)
    return m


def align(image, marks, size=SIZE):
    """The crop the model sees (BGR uint8, size x size)."""
    import cv2
    m = align_matrix(marks, size)
    scale = float(np.hypot(m[0, 0], m[1, 0]))
    return cv2.warpAffine(image, m, (size, size), flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def _weights_path():
    override = os.environ.get("HAWKEYE_MASK_DETECTION_WEIGHTS")
    return Path(override).expanduser() if override else _DEFAULT_WEIGHTS


def _load():
    """Load the model once. Returns None when there is no weights file (the colour rule is used instead)."""
    if "loaded" in _state:
        return _state.get("model_state")
    with _lock:
        if "loaded" in _state:
            return _state.get("model_state")
        path = _weights_path()
        model_state = None
        if path.is_file():
            import torch
            from torch import nn
            from torchvision.models import mobilenet_v3_small

            payload = torch.load(path, map_location="cpu", weights_only=True)
            if payload.get("architecture") != "mobilenet_v3_small":
                raise ValueError(f"{path} is not a mobilenet_v3_small mask export")
            model = mobilenet_v3_small(weights=None)
            model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
            model.load_state_dict(payload["state_dict"])
            model.eval()
            model_state = dict(model=model, size=int(payload["input_size"]), threshold=float(payload["threshold"]),
                               mean=torch.tensor(payload["mean"]).view(1, 3, 1, 1),
                               std=torch.tensor(payload["std"]).view(1, 3, 1, 1))
        _state["model_state"] = model_state
        _state["loaded"] = True
        return model_state


def __getattr__(name):                      # THRESHOLD: the weights' own threshold, else the colour rule's
    if name == "THRESHOLD":
        st = _load()
        return st["threshold"] if st else HEURISTIC_THRESHOLD
    raise AttributeError(name)


def check(image, marks):
    st = _load()
    if st is None:
        return heuristic_check(image, marks)
    try:
        (rx, ry), (lx, ly) = [tuple(map(float, m)) for m in marks[:2]]
        if np.hypot(lx - rx, ly - ry) < MIN_EYE_DIST:      # a face this small has no usable detail
            return {"mask": None, "score": None}
        crop = align(image, marks, st["size"])
    except Exception:  # noqa: BLE001 - bad landmarks: no decision
        return {"mask": None, "score": None}
    import cv2
    import torch
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
    with torch.inference_mode():
        score = float(st["model"]((x - st["mean"]) / st["std"]).softmax(1)[0, 1])
    return {"mask": score >= st["threshold"], "score": round(score, 4)}


# ---------------------------------------------------------------------------------------------------------------------
# Fallback used when mask_detection.pt is missing: a colour rule on the YuNet landmarks (no training).
#
# A mask covers the nose tip, mouth and chin, so the lower face stops looking like the person's own skin. Two patches
# placed from the landmarks are compared: the forehead just above the eyes (never covered) and the lower face between
# the mouth corners. Both go to YCrCb; the score mixes the chroma distance of their median (Cr, Cb) and how much less
# "skin like" the lower patch is than the upper one. A skin-coloured mask passes, a beard or a shadow raises the score.


HEURISTIC_THRESHOLD = 0.5
CHROMA_FULL = 18.0      # (Cr, Cb) distance that counts as a full colour change
SKIN_TOL = 10.0         # a lower-patch pixel is "skin" within this (Cr, Cb) distance of the upper median
MIN_PATCH_PX = 40       # fewer pixels than this in a patch: no decision


def _patch(ycc, x0, y0, x1, y1):
    h, w = ycc.shape[:2]
    x0, x1 = max(0, int(round(min(x0, x1)))), min(w, int(round(max(x0, x1))))
    y0, y1 = max(0, int(round(min(y0, y1)))), min(h, int(round(max(y0, y1))))
    p = ycc[y0:y1, x0:x1, 1:3].reshape(-1, 2).astype(np.float32)
    return p if len(p) >= MIN_PATCH_PX else None


def patches(image, marks):
    """The (upper, lower) (Cr, Cb) pixel arrays, or None for a patch outside the image / too small."""
    import cv2

    (rex, rey), (lex, ley), (nx, ny), (rmx, rmy), (lmx, lmy) = [tuple(map(float, m)) for m in marks[:5]]
    eye_y, eye_d = (rey + ley) / 2, max(1.0, abs(lex - rex))
    ex, mx, my = (rex + lex) / 2, (rmx + lmx) / 2, (rmy + lmy) / 2
    ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    upper = _patch(ycc, ex - 0.35 * eye_d, eye_y - 0.55 * eye_d, ex + 0.35 * eye_d, eye_y - 0.2 * eye_d)
    half = max(abs(lmx - rmx) / 2, 0.25 * eye_d)
    lower = _patch(ycc, mx - half, ny + 0.15 * (my - ny), mx + half, my + 0.45 * eye_d)
    return upper, lower


def heuristic_check(image, marks):
    upper, lower = patches(image, marks)
    if upper is None or lower is None:
        return {"mask": None, "score": None}
    ref = np.median(upper, axis=0)
    chroma = float(np.linalg.norm(np.median(lower, axis=0) - ref))
    skin_lower = float(np.mean(np.linalg.norm(lower - ref, axis=1) <= SKIN_TOL))
    skin_upper = float(np.mean(np.linalg.norm(upper - ref, axis=1) <= SKIN_TOL)) or 1.0
    covered = max(0.0, 1.0 - skin_lower / skin_upper)
    score = 0.5 * min(1.0, chroma / CHROMA_FULL) + 0.5 * covered
    return {"mask": score >= HEURISTIC_THRESHOLD, "score": round(score, 4)}

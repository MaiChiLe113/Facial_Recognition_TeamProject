"""Finds the inference code and weights of the camera features in the repo's ml/ folder.

Convention: ml/<feature>/infer.py is the code and ml/<feature>/<feature>.pt is the weights file (other names: WEIGHTS_NAME).

    FEATURES = face_recognition, anti_spoofing, emotion

    infer = load_infer("anti_spoofing")      # the module ml/anti_spoofing/infer.py (imports no torch yet)
    weights_file("anti_spoofing")            # <repo>/ml/anti_spoofing/anti_spoofing_v3.pt
    weights_status("anti_spoofing")          # {"feature", "weights", "found", "expected_file"}
    crop_face(image, box, "anti_spoofing")   # the face cut out the way that model expects (MARGIN)
    recognition_crop(image, box, landmarks)  # the face for face recognition: aligned on the 5 landmarks

Each infer.py also accepts HAWKEYE_<FEATURE>_WEIGHTS (e.g. HAWKEYE_ANTI_SPOOFING_WEIGHTS) as an override.
"""
import importlib.util
import os
from pathlib import Path

from ..config import REPO_DIR

ML_DIR = REPO_DIR / "ml"
FEATURES = ("face_recognition", "anti_spoofing", "emotion")
DEMO_FEATURES = (*FEATURES, "glasses_detection", "mask_detection", "gesture")
WEIGHTS_NAME = {"anti_spoofing": "anti_spoofing_v3.pt"}   # weights not named <feature>.pt
NO_WEIGHTS = ()   # features that run without a .pt file (none now: mask_detection has weights and a colour-rule fallback)

# Margin around a detected face box, per model, as a fraction of the box size on each side.
# anti_spoofing was trained on crops with 25 % (ml/anti_spoofing/try_liveness.py); emotion scores the same on the raw box.
MARGIN = {"face_recognition": 0.1, "anti_spoofing": 0.25, "emotion": 0.0, "glasses_detection": 0.1, "live_face_scan": 0.1}
ENROL_FEATURES = ("live_face_scan",)   # used by the Add person face scan (app/services/enrol.py), not the Features demo

_modules = {}


def crop_face(image, box, feature):
    """The face at box (x, y, w, h[, ...] in pixels) cut from a BGR image with that feature's MARGIN, clipped
    to the image. None when the image is missing or the crop is empty. Used by the Features demo and the pipeline."""
    _check(feature)
    if not hasattr(image, "shape"):
        return None
    height, width = image.shape[:2]
    x, y, w, h = (float(v) for v in box[:4])
    m = MARGIN[feature]
    x0, y0 = int(max(0, x - w * m)), int(max(0, y - h * m))
    x1, y1 = int(min(width, x + w * (1 + m))), int(min(height, y + h * (1 + m)))
    return image[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else None


# Face recognition crop: the face is rotated and scaled so its 5 landmarks land on the standard 112 x 112 template
# (eyes, nose tip, mouth corners), shrunk by ALIGN_SCALE around its centre so some forehead and chin stay in view.
# Measured on 214 labelled doorway faces of takes 1 and 3 against the team's enrolment photos: aligned crops separate
# the students better than the plain box + 10 % margin (verification AUC 0.914 vs 0.868 with the mean-embedding
# matcher), the same crop is used for enrolment photos and camera frames.
ALIGN_TEMPLATE = ((38.2946, 51.6963), (73.5318, 51.5014), (56.0252, 71.7366), (41.5493, 92.3655), (70.7299, 92.2041))
ALIGN_SIZE = 112
ALIGN_SCALE = 0.8


def align_face(image, landmarks):
    """The face warped so its 5 YuNet landmarks (as the detector returns them) fit ALIGN_TEMPLATE; None if it fails."""
    import cv2
    import numpy as np
    if not hasattr(image, "shape") or landmarks is None or len(landmarks) != 5:
        return None
    c = ALIGN_SIZE / 2
    dst = (np.float32(ALIGN_TEMPLATE) - c) * ALIGN_SCALE + c
    m, _ = cv2.estimateAffinePartial2D(np.float32(landmarks), dst, method=cv2.LMEDS)
    if m is None:
        return None
    return cv2.warpAffine(image, m, (ALIGN_SIZE, ALIGN_SIZE), borderMode=cv2.BORDER_REPLICATE)


def recognition_crop(image, box, landmarks=None):
    """The crop face recognition embeds: aligned on the landmarks when there are any, else the box + MARGIN."""
    aligned = align_face(image, landmarks) if landmarks is not None else None
    return aligned if aligned is not None else crop_face(image, box, "face_recognition")


def _check(feature):
    if feature not in DEMO_FEATURES and feature not in ENROL_FEATURES:
        raise KeyError(f"Unknown feature '{feature}'. Known: {', '.join((*DEMO_FEATURES, *ENROL_FEATURES))}")


def weights_file(feature):
    """Where the app looks for the weights: ml/<feature>/<feature>.pt (or HAWKEYE_<FEATURE>_WEIGHTS)."""
    _check(feature)
    override = os.getenv(f"HAWKEYE_{feature.upper()}_WEIGHTS")
    return Path(override).expanduser() if override else ML_DIR / feature / WEIGHTS_NAME.get(feature, f"{feature}.pt")


def weights_status(feature):
    if feature in NO_WEIGHTS:
        return {"feature": feature, "weights": None, "found": True, "expected_file": None}
    path = weights_file(feature)
    return {"feature": feature, "weights": str(path), "found": path.is_file(),
            "expected_file": f"ml/{feature}/{WEIGHTS_NAME.get(feature, feature + '.pt')}"}


def load_infer(feature):
    """Import ml/<feature>/infer.py once and return the module."""
    _check(feature)
    if feature not in _modules:
        path = ML_DIR / feature / "infer.py"
        if not path.is_file():
            raise FileNotFoundError(f"{path} does not exist")
        spec = importlib.util.spec_from_file_location(f"hawkeye_ml_{feature}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _modules[feature] = module
    return _modules[feature]

"""System-wide thresholds for face recognition and anti-spoofing, set from the Features demo page.

Saved in data/thresholds.json as {"face_recognition": float | null, "anti_spoofing": float | null}.
null means "use the model's own value" (gallery.RECOGNITION_THRESHOLD, or the threshold saved in the anti-spoofing
weights; the enrolment scan keeps its own webcam bar). A value set here is used everywhere: the Features demo,
the attendance camera pipeline and the duplicate / liveness checks of the enrolment scan.
"""
import json
import threading

from ..config import DATA_DIR

PATH = DATA_DIR / "thresholds.json"
RANGES = {"face_recognition": (-1.0, 1.0), "anti_spoofing": (0.0, 1.0)}

_lock = threading.Lock()
_cache = None


def _read():
    try:
        raw = json.loads(PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw = {}
    out = {}
    for key, (lo, hi) in RANGES.items():
        v = raw.get(key) if isinstance(raw, dict) else None
        out[key] = float(v) if isinstance(v, (int, float)) and lo <= v <= hi else None
    return out


def get_all():
    """{"face_recognition": float | None, "anti_spoofing": float | None}."""
    global _cache
    with _lock:
        if _cache is None:
            _cache = _read()
        return dict(_cache)


def get(feature):
    return get_all().get(feature)


def update(changes):
    """Set some thresholds (None = back to the model's own value). Raises ValueError on a bad key or value."""
    global _cache
    for key, v in changes.items():
        if key not in RANGES:
            raise ValueError(f"Unknown threshold: {key}. Known: {', '.join(RANGES)}")
        lo, hi = RANGES[key]
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi):
            raise ValueError(f"{key} must be null or a number between {lo:g} and {hi:g}.")
    with _lock:
        current = _cache if _cache is not None else _read()
        new = {**current, **{k: (None if v is None else float(v)) for k, v in changes.items()}}
        PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(new, indent=2), encoding="utf-8")
        tmp.replace(PATH)
        _cache = new
        return dict(new)

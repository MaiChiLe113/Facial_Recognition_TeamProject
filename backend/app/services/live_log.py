"""Live session log (Home page, Live source): saved when the host presses Stop, as CSV and to the database.

Between Start and Stop the backend keeps one row per face of every frame it processes (the Features demo log columns,
plus cam_id and the glasses / mask results), so no frame is missed by the page's once-a-second poll. At Stop the page
also sends what only it knows: its event log and the class roster (check-in, entry, exit, minutes). Three files in
logs/ (git-ignored):

    live_session_<start>_faces.csv        one row per face per processed frame
    live_session_<start>_events.csv       the page's event log, oldest first
    live_session_<start>_attendance.csv   the class roster at Stop

With the same tick, the class roster and the event log are also stored in the database as a new session, which the
History page shows (app/db/queries.save_live_session). The per-face rows are only in the CSV.
"""
import csv
import threading
import uuid
from datetime import datetime

from ..config import REPO_DIR
from ..db import queries

FEATURES = ["face_recognition", "anti_spoofing", "emotion"]
EXTRA_COLUMNS = ["glasses", "mask", "mask_score"]
EVENT_COLUMNS = ["time", "source", "event"]
ATTENDANCE_COLUMNS = ["student_id", "name", "status", "check_in", "entry", "exit", "minutes", "attended"]
MAX_ROWS = 200_000
LOG_DIR = REPO_DIR / "logs"          # root/logs/, git-ignored
DB_PATH = None                       # None = the app database (config.DB_PATH); tests point it elsewhere


def _demo():
    """The Features demo module, imported when first used: it imports live, which imports this module."""
    from . import features_demo
    return features_demo


def face_columns():
    shared = [c for c in _demo().LOG_COLUMNS if c not in ("time", "client")]
    return ["time", "cam_id", *shared, *EXTRA_COLUMNS]

_lock = threading.Lock()
_session = None        # {"id", "started": datetime, "rows": [...], "dropped": int}


def start():
    """Begin collecting. A session still open (e.g. the page was reloaded without Stop) is discarded."""
    global _session
    with _lock:
        now = datetime.now()
        _session = {"id": uuid.uuid4().hex, "started": now, "rows": [], "dropped": 0}
        return _session["id"]


def _thresholds():
    """The model defaults the pipeline uses (pipeline.json sets no override); blank when a model cannot be loaded."""
    out = {}
    for key, feature in (("threshold", "face_recognition"), ("liveness_threshold", "anti_spoofing")):
        try:
            out[key] = _demo()._default_threshold(feature)
        except Exception:  # noqa: BLE001 - the log must not stop a frame
            out[key] = None
    return out


def add_frame(cam_id, faces, width, height, frame_ms, features=None):
    """faces: the live summary's faces (boxes in pixels, after the name vote) of one processed frame."""
    with _lock:
        if _session is None or not faces:
            return
        scaled = []
        for f in faces:
            x, y, w, h = f["box"]
            row = {**f, "box": [x / width, y / height, w / width, h / height]}
            if row.get("live") is None:
                row.pop("live", None)        # anti-spoofing off: leave its columns blank
            scaled.append(row)
        rows = _demo().frame_log_rows({"faces": scaled, "ms": frame_ms, **_thresholds()},
                                            features or FEATURES, cam_id)
        for row, f in zip(rows, scaled):
            row.update(cam_id=cam_id, glasses=f.get("glasses", ""), mask=f.get("mask", ""), mask_score=f.get("mask_score", ""))
        room = MAX_ROWS - len(_session["rows"])
        _session["rows"].extend(rows[:room])
        _session["dropped"] += max(0, len(rows) - room)


def _write(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as fh:     # BOM: Excel reads Vietnamese names
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def stop(session_id, save, events=(), attendance=()):
    """End the session. save=False drops it. Returns {"saved", "files", "face_rows", "dropped",
    "db_session_id"}; a session that is no longer open (already stopped, or replaced by a newer Start) returns saved=False."""
    global _session
    with _lock:
        if _session is None or _session["id"] != session_id:
            return {"saved": False, "files": [], "face_rows": 0, "dropped": 0, "db_session_id": None}
        session, files, db_id = _session, [], None
        if save:                                      # written before forgetting it: a failed write can be retried
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            base = f"live_session_{session['started']:%Y-%m-%d_%H%M%S}"
            stem, n = base, 2
            while (LOG_DIR / f"{stem}_faces.csv").exists():
                stem, n = f"{base}_{n}", n + 1
            for kind, columns, rows in (("faces", face_columns(), session["rows"]),
                                        ("events", EVENT_COLUMNS, [e for e in events if isinstance(e, dict)]),
                                        ("attendance", ATTENDANCE_COLUMNS, [r for r in attendance if isinstance(r, dict)])):
                _write(LOG_DIR / f"{stem}_{kind}.csv", columns, rows)
                files.append(f"logs/{stem}_{kind}.csv")
            db_id = queries.save_live_session(session["started"], datetime.now(),
                                              [r for r in attendance if isinstance(r, dict)],
                                              [e for e in events if isinstance(e, dict)], DB_PATH)
        _session = None
        return {"saved": bool(save), "files": files, "face_rows": len(session["rows"]), "dropped": session["dropped"],
                "db_session_id": db_id}

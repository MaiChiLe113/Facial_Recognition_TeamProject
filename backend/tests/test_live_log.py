"""app/services/live_log.py: the live session CSV log."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.services import live_log

FACE = {"box": [64, 72, 128, 144], "name": "Lê Mai Chi", "student_id": "S1", "similarity": 0.71234, "live": True,
        "liveness_score": 0.9, "emotion": "happy", "mask": False, "mask_score": 0.1}


def read(path):
    with path.open(encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


class LiveLog(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = patch.object(live_log, "LOG_DIR", Path(self.tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        live_log._session = None

    def test_saves_faces_events_and_attendance(self):
        sid = live_log.start()
        live_log.add_frame("attendance_cam", [FACE], 640, 720, 50)
        out = live_log.stop(sid, True, [{"time": "10:00:00", "source": "attendance_cam", "event": "checked in"}],
                            [{"student_id": "S1", "name": "Lê Mai Chi", "status": "checked_in", "check_in": "10:00:00"}])
        self.assertTrue(out["saved"])
        faces, events, attendance = (read(Path(self.tmp.name) / Path(f).name) for f in out["files"])
        self.assertEqual((faces[0]["cam_id"], faces[0]["name"], faces[0]["similarity"]),
                         ("attendance_cam", "Lê Mai Chi", "0.7123"))
        self.assertEqual((faces[0]["box_x"], faces[0]["box_h"], faces[0]["mask"]), ("0.1", "0.2", "False"))
        self.assertEqual(events[0]["event"], "checked in")
        self.assertEqual(attendance[0]["status"], "checked_in")

    def test_save_off_writes_nothing(self):
        sid = live_log.start()
        live_log.add_frame("attendance_cam", [FACE], 640, 720, 50)
        self.assertFalse(live_log.stop(sid, False)["saved"])
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [])

    def test_frames_outside_a_session_and_stale_ids_are_ignored(self):
        live_log.add_frame("attendance_cam", [FACE], 640, 720, 50)
        old = live_log.start()
        new = live_log.start()
        self.assertFalse(live_log.stop(old, True)["saved"])
        self.assertEqual(live_log.stop(new, True)["face_rows"], 0)


if __name__ == "__main__":
    unittest.main()

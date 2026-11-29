"""app/services/live_log.py: the live session CSV log."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sqlalchemy import text

from app.db import connect, get_engine, init_db, queries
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
        self.db = Path(self.tmp.name) / "db" / "test.sqlite3"      # never the real database
        init_db(self.db)
        self.addCleanup(lambda: get_engine(self.db).dispose())     # Windows: close it before the folder is removed
        db_patcher = patch.object(live_log, "DB_PATH", self.db)
        db_patcher.start()
        self.addCleanup(db_patcher.stop)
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

    def test_save_stores_the_session_in_the_database(self):
        student = queries.list_students(self.db)[0]
        out = live_log.stop(live_log.start(), True,
                            [{"time": "10:00:00", "source": "Hawkeye", "event": "Session started"},
                             {"time": "10:00:05", "source": "attendance_cam", "event": f"{student['name']} checked in"}],
                            [{"student_id": student["student_id_vn"], "status": "checked_in", "check_in": "10:00:05",
                              "minutes": None, "attended": None},
                             {"student_id": "nobody", "status": "in_class"}])
        saved = next(s for s in queries.list_sessions(self.db) if s["id"] == out["db_session_id"])
        self.assertEqual([(a["student_id_vn"], a["status"], a["check_in"]) for a in saved["attendance"]],
                         [(student["student_id_vn"], "checked_in", "10:00")])
        self.assertEqual([(e["type"], e["student_id"]) for e in saved["events"]],
                         [("check_in", student["student_id_vn"])])

    def test_delete_session_removes_its_rows_but_keeps_the_last_one(self):
        student = queries.list_students(self.db)[0]
        sid = live_log.stop(live_log.start(), True,
                            [{"time": "10:00:05", "source": "attendance_cam", "event": "Unknown face at the door"}],
                            [{"student_id": student["student_id_vn"], "status": "checked_in"}])["db_session_id"]
        self.assertTrue(queries.delete_session(sid, self.db))
        self.assertNotIn(sid, [s["id"] for s in queries.list_sessions(self.db)])
        with connect(self.db) as conn:
            for table in ("attendance", "events"):
                self.assertEqual(conn.execute(text(f"SELECT COUNT(*) FROM {table} WHERE session_id = :s"),
                                              {"s": sid}).scalar(), 0)
        self.assertFalse(queries.delete_session(sid, self.db))
        *rest, last = [s["id"] for s in queries.list_sessions(self.db)]
        for other in rest:
            queries.delete_session(other, self.db)
        with self.assertRaises(PermissionError):
            queries.delete_session(last, self.db)

    def test_save_off_writes_nothing(self):
        before = len(queries.list_sessions(self.db))
        sid = live_log.start()
        live_log.add_frame("attendance_cam", [FACE], 640, 720, 50)
        self.assertFalse(live_log.stop(sid, False)["saved"])
        self.assertEqual(list(Path(self.tmp.name).glob("*.csv")), [])
        self.assertEqual(len(queries.list_sessions(self.db)), before)

    def test_frames_outside_a_session_and_stale_ids_are_ignored(self):
        live_log.add_frame("attendance_cam", [FACE], 640, 720, 50)
        old = live_log.start()
        new = live_log.start()
        self.assertFalse(live_log.stop(old, True)["saved"])
        self.assertEqual(live_log.stop(new, True)["face_rows"], 0)


if __name__ == "__main__":
    unittest.main()

"""app/services/live_features.py and the pipeline's switched-off stages."""
import unittest

from app.core.events import EventBus
from app.core.registry import register_stage
from app.core.runner import CameraPipeline
from app.core.stages.base import Stage
from app.services import live_features

calls = []


@register_stage("test_switchable")
class Switchable(Stage):
    def process(self, ctx):
        calls.append("run")

    def reset(self):
        calls.append("reset")


class Selection(unittest.TestCase):
    def setUp(self):
        live_features.reset()
        self.addCleanup(live_features.reset)

    def test_only_the_locked_features_are_on_by_default(self):
        self.assertEqual(live_features.enabled(), ["face_recognition", "anti_spoofing"])
        self.assertEqual(live_features.disabled_stages(), {"emotion", "glasses_detection", "mask_detection", "gesture"})

    def test_face_recognition_and_anti_spoofing_cannot_be_turned_off(self):
        live_features.select([])
        self.assertEqual(live_features.enabled(), ["face_recognition", "anti_spoofing"])
        self.assertEqual(live_features.disabled_stages() & {"recognize", "liveness"}, set())
        self.assertIn("emotion", live_features.disabled_stages())

    def test_unknown_feature_is_refused_and_changes_nothing(self):
        before = live_features.enabled()
        with self.assertRaises(ValueError):
            live_features.select(["nope"])
        self.assertEqual(live_features.enabled(), before)


class SwitchedOffStage(unittest.TestCase):
    def test_disabled_stage_is_reset_instead_of_run(self):
        calls.clear()
        pipeline = CameraPipeline("cam", "attendance", ["test_switchable"], {}, {}, EventBus())
        pipeline.process(None, 0.0, disabled={"test_switchable"})
        pipeline.process(None, 1.0)
        self.assertEqual(calls, ["reset", "run"])


if __name__ == "__main__":
    unittest.main()

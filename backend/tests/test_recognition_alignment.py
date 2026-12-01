"""Aligned recognition crop, mean-embedding matching and the live stage's embedding averaging."""
import unittest
from unittest.mock import patch

import numpy as np

from app.core import ml_models
from app.core.stages import attendance_cam
from app.core.stages.attendance_cam import Recognize
from app.core.types import FrameContext
from app.services import gallery


class AlignedCrop(unittest.TestCase):
    def test_landmarks_on_the_template_give_a_112px_face(self):
        img = np.random.randint(0, 255, (480, 640, 3), np.uint8)
        c = ml_models.ALIGN_SIZE / 2
        marks = (np.float32(ml_models.ALIGN_TEMPLATE) - c) * ml_models.ALIGN_SCALE + c + 200   # template, shifted
        crop = ml_models.recognition_crop(img, (180, 180, 150, 150), marks)
        self.assertEqual(crop.shape, (112, 112, 3))
        np.testing.assert_array_equal(crop[50:60, 50:60], img[250:260, 250:260])   # a pure shift, cut back exactly

    def test_without_landmarks_the_box_crop_is_used(self):
        img = np.zeros((100, 100, 3), np.uint8)
        self.assertEqual(ml_models.recognition_crop(img, (10, 10, 50, 50)).shape,
                         ml_models.crop_face(img, (10, 10, 50, 50), "face_recognition").shape)


class MeanEmbeddingMatching(unittest.TestCase):
    def test_many_photos_do_not_win_by_one_lucky_match(self):
        """best_photo picked whoever owned the single closest photo; the mean embedding does not."""
        infer = ml_models.load_infer("face_recognition")   # infer.py only; no weights are loaded here
        e = lambda *v: np.array(v + (0,) * (512 - len(v)), float) / np.linalg.norm(v)
        query = e(1, 0.2)
        profiles = ({"many": [e(1, 0.25), e(0, 1), e(-1, 1), e(0.2, 1)], "true": [e(1, 0.15), e(1, 0.3)]}, None)
        with patch.object(infer, "_state", {"threshold": 0.5, "min_score_gap": 0}):
            self.assertEqual(gallery.identify_embedding(infer, query, profiles, 0.5)[0], "true")


class FakeRecognizer:
    def __init__(self):
        self.n = 0

    def embed(self, crop):
        self.n += 1
        return np.full(512, float(crop.mean()), np.float32)

    def matching_strategy(self):
        return "best_photo"


class EmbeddingAveraging(unittest.TestCase):
    def test_one_face_averages_its_recent_frames(self):
        rec = FakeRecognizer()
        with patch.object(attendance_cam, "load_infer", lambda name: rec), \
                patch.object(attendance_cam, "identify_embedding",
                             lambda infer, emb, *a: (None, float(emb[0]), 0.7)):
            stage = Recognize("cam", "attendance", {"frames": 3}, {"gallery": {}})
            stage.setup()
            seen = []
            for v in (10, 20, 30, 40):
                ctx = FrameContext.__new__(FrameContext)
                ctx.faces = [{"box": (0, 0, 100, 100), "crops": {"recognition": np.full((4, 4, 3), v, np.uint8)}}]
                stage.process(ctx)
                seen.append((ctx.faces[0]["similarity"], ctx.faces[0]["recognition_frames"]))
        self.assertEqual(seen, [(10, 1), (15, 2), (20, 3), (30, 3)])

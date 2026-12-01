import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from app.services import gallery


class EyewearProfiles(unittest.TestCase):
    """identify_face embeds the crop, scores the chosen gallery view with gallery.MATCHING, then applies the cutoff."""
    def setUp(self):
        self.infer = Mock()
        self.infer.matching_strategy.return_value = "centroid"
        self.infer.embed.return_value = np.ones(512, np.float32)
        self.infer.similarity_scores.return_value = {"A": 0.81}
        self.infer.identify_from_scores.return_value = ("A", 0.81)
        self.crop = object()
        self.full = {"A": [np.ones(512), np.ones(512)]}
        self.bare = {"A": [self.full["A"][0]]}

    def view(self):
        return self.infer.similarity_scores.call_args.args[1]

    def test_same_identity_uses_both_gallery_views(self):
        profiles = (self.full, self.bare)
        self.assertEqual(gallery.identify_face(self.infer, self.crop, profiles, None, False),
                         ("A", 0.81, gallery.RECOGNITION_THRESHOLD))
        self.assertIs(self.view(), self.bare)
        self.assertEqual(gallery.identify_face(self.infer, self.crop, profiles, None, True)[2],
                         max(gallery.RECOGNITION_THRESHOLD, gallery.GLASSES_RECOGNITION_FLOOR))
        self.assertIs(self.view(), self.full)
        self.assertEqual(self.infer.similarity_scores.call_args.kwargs["gallery_strategy"], gallery.MATCHING)

    def test_recognition_falls_back_without_an_eyewear_label(self):
        with patch.object(gallery, "_eyewear", return_value=None):
            gallery.identify_face(self.infer, self.crop, (self.full, self.bare), None)
        self.assertIs(self.view(), self.full)

    def test_legacy_checkpoint_uses_general_gallery(self):
        self.infer.matching_strategy.return_value = "best_photo"
        _, _, cutoff = gallery.identify_face(self.infer, self.crop, (self.full, self.bare), 0.5254, True)
        self.assertIs(self.view(), self.full)
        self.assertEqual(cutoff, 0.5254)


class EyewearCache(unittest.TestCase):
    def test_original_cache_can_still_be_read(self):
        vector = np.arange(512, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "face_embeddings.npz"
            np.savez(path, keys=json.dumps(["old"]), vectors=[vector], found=[True])
            with patch.object(gallery, "EMBEDDING_CACHE", path):
                restored, glasses = gallery._read_cache()["old"]
        np.testing.assert_array_equal(restored, vector)
        self.assertIsNone(glasses)

    def test_eyewear_labels_survive_cache_round_trip(self):
        vector = np.arange(512, dtype=np.float32)
        original = {"bare": (vector, False), "glasses": (vector, True), "no_face": None}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "face_embeddings.npz"
            with patch.object(gallery, "EMBEDDING_CACHE", path):
                gallery._write_cache(original)
                restored = gallery._read_cache()
        self.assertIs(restored["bare"][1], False)
        self.assertIs(restored["glasses"][1], True)
        self.assertIsNone(restored["no_face"])

"""Add the face mask result to the attendance camera's detected faces.

ml/mask_detection is a rule on YuNet's 5 landmarks (no weights file), so it needs face["landmarks"] from detect_faces
and reads the whole frame, not a crop. Each frame is judged on its own, as on the Features demo page. The result is
shown only: it does not change recognition or check-in."""
from ..ml_models import load_infer
from ..registry import register_stage
from .base import Stage


@register_stage("mask_detection")
class MaskDetection(Stage):
    def setup(self):
        self.model = load_infer("mask_detection")

    def process(self, ctx):
        for face in ctx.faces:
            if face.get("landmarks") is None:
                continue
            result = self.model.check(ctx.image, face["landmarks"])
            if result["mask"] is not None:                      # None: a patch was outside the image / too small
                face.update(mask=bool(result["mask"]), mask_score=result["score"])

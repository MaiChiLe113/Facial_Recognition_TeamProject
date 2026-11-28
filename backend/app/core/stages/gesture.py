"""Hand gestures on the doorway camera (ml/gesture). It reads the whole frame, not face crops.

Result: ctx.extras["gesture"] = [{"label", "score", "box": [x, y, w, h], "points": 21 x [x, y]}] in pixels. It is
shown only: it does not change recognition or check-in."""
from ..ml_models import load_infer, weights_status
from ..registry import register_stage
from .base import Stage


@register_stage("gesture")
class Gesture(Stage):
    def setup(self):
        if not weights_status("gesture")["found"]:
            raise NotImplementedError("Add ml/gesture/gesture.pt to enable hand gestures")
        self.model = load_infer("gesture")

    def process(self, ctx):
        image = ctx.image
        if getattr(image, "ndim", 0) != 3 or str(getattr(image, "dtype", "")) != "uint8" or 0 in image.shape:
            return                                   # no usable picture: no hands (the model would raise)
        ctx.extras["gesture"] = self.model.predict(image)

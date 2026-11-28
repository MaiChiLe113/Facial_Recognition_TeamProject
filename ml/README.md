# Model modules

One folder per module the team built. Each has its training code, `infer.py` (loaded by the backend through
`backend/app/core/ml_models.py`) and the weights it needs. `tracking/` is the exception: it holds the tracking and
naming scripts.

| Folder | Type | What it is |
| --- | --- | --- |
| `face_recognition/` | Core (whole team) | ResNet-18 embedding: softmax classification and triplet loss, cosine vs Euclidean |
| `anti_spoofing/` | Core (whole team) | MobileNetV2, live vs spoof |
| `emotion/` | Core (whole team) | Seven emotions, small CNN and ResNet-18 |
| `tracking/` | Individual: Le Mai Chi | YOLO11n person detection, tracking, door handoff |
| `live_face_scan/` | Individual: Nguyen Duc Manh | Face-quality model for the registration scan |
| `glasses_detection/` | Individual: Do Trinh Thuan Minh | Eyeglasses classifier |
| `mask_detection/` | Individual: Nguyen Hong Minh | Landmark and colour rule, no weights |
| `gesture/` | Individual: Do Minh Thanh | Hand-gesture classifier on MediaPipe landmarks |

Floor calibration is in `backend/aruco/`. The model version labels are in `backend/model_versions.json`.

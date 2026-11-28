# Hawkeye: facial recognition attendance with emotion and liveness

COS30082 Applied Machine Learning, team project, Group 5.

Hawkeye is a class attendance system built around three models trained by the team: **face verification**,
**anti-spoofing** and **emotion detection**. The doorway camera finds a face, checks that it is live, recognises it
and reads its emotion in a web app. Two more cameras (corridor and classroom) track people, and the name confirmed at
the door is carried to their tracks.

## Where to check the code

| If you want to check | Start here |
| --- | --- |
| The three core modules (training and evaluation) | [Core modules](#core-modules-whole-team-work) below |
| How the three models run together on a camera | [`backend/pipeline.json`](backend/pipeline.json), [`backend/app/core/stages/attendance_cam.py`](backend/app/core/stages/attendance_cam.py) |
| Webcam test page for the models | [`frontend/src/pages/FeaturesDemo.vue`](frontend/src/pages/FeaturesDemo.vue), [`backend/app/services/features_demo.py`](backend/app/services/features_demo.py) |
| Registration of a new person | [`frontend/src/pages/AddPerson.vue`](frontend/src/pages/AddPerson.vue), [`backend/app/services/gallery.py`](backend/app/services/gallery.py) |
| Individual innovative features | [Individual features](#individual-features) below |

Every model folder in [`ml/`](ml/) has the same layout: training code (notebooks or scripts), `infer.py` (the only
file the app calls) and the weights it loads. [`backend/app/core/ml_models.py`](backend/app/core/ml_models.py) loads
them.

## Core modules (whole-team work)

### 1. Face verification: [`ml/face_recognition/`](ml/face_recognition/)

A ResNet-18 that outputs a 512-d embedding, trained in two ways and compared with cosine and Euclidean scoring.

| Step | File |
| --- | --- |
| (A) Classification training (softmax) | [`01_train_classification.ipynb`](ml/face_recognition/01_train_classification.ipynb) |
| (B) Metric learning (triplet loss) | [`02_train_triplet.ipynb`](ml/face_recognition/02_train_triplet.ipynb) |
| ROC/AUC, threshold, model choice, camera operating point | [`03_evaluate_verification.ipynb`](ml/face_recognition/03_evaluate_verification.ipynb) |
| Inference | [`infer.py`](ml/face_recognition/infer.py) |

| Model (cosine and Euclidean give the same AUC) | AUC, all 8,805 pairs | AUC, holdout |
| --- | --- | --- |
| Classification | 0.792 | 0.809 |
| **Triplet (selected)** | **0.954** | **0.954** |

Two weight files:

- `face_recognition.pt`: **the file the app loads**. It is the triplet model selected on the Kaggle pairs by notebook 03
  (formerly `selected_model.pt`), so the table above describes it. Threshold 0.525; a student's score is their best
  matching enrolment photo.
- `face_recognition_draft.pt`: a camera fine-tuned variant, kept for comparison, not loaded by default. To try it, set
  `HAWKEYE_FACE_RECOGNITION_WEIGHTS` to its path before starting the backend.

Doorway check on the team's own video ([`replay_doorway.py`](ml/face_recognition/replay_doorway.py)). The last column
stands in for an unregistered person: the true student is removed before matching.

| 194 labelled doorway faces, takes 1 and 3 | Correct | Wrong name | Unknown | Named although removed from the gallery |
| --- | --- | --- | --- | --- |
| `face_recognition.pt` (app default, threshold 0.525) | 114 | 73 | 7 | 178 |
| `face_recognition.pt` at threshold 0.70 | 37 | 4 | 153 | 7 |
| `face_recognition_draft.pt` (threshold 0.692) | 49 | 5 | 140 | 9 |

**With its default threshold the app's model gives a name to most unregistered doorway faces.** These takes were
inspected before, the draft's threshold was fitted on take 1, and no real unregistered person was recorded, so these
are development numbers.

### 2. Anti-spoofing: [`ml/anti_spoofing/`](ml/anti_spoofing/)

MobileNetV2 (ImageNet weights, partially fine-tuned) that classifies a face as live or spoof.

| Step | File |
| --- | --- |
| Model, data, training | [`model.py`](ml/anti_spoofing/model.py), [`data.py`](ml/anti_spoofing/data.py), [`train.py`](ml/anti_spoofing/train.py) |
| Evaluation (AUC, APCER, BPCER, ACER) | [`evaluate.py`](ml/anti_spoofing/evaluate.py), [`metrics.py`](ml/anti_spoofing/metrics.py) |
| Testing and further fine-tuning on team photos | [`liveness_train_test.ipynb`](ml/anti_spoofing/liveness_train_test.ipynb), [`finetune_team.py`](ml/anti_spoofing/finetune_team.py) |
| Inference | [`infer.py`](ml/anti_spoofing/infer.py) |

`anti_spoofing_v1.pt` is the model trained on LCC-FASD. The app loads `anti_spoofing.pt`, which has the weights of
`anti_spoofing_v2.pt` (v1 fine-tuned on team photos). LCC-FASD results do not describe the fine-tuned weights.

### 3. Emotion detection: [`ml/emotion/`](ml/emotion/)

Seven emotions. A small CNN baseline and two fine-tuned ResNet-18 models, all in
[`emotion_training.ipynb`](ml/emotion/emotion_training.ipynb). Inference: [`infer.py`](ml/emotion/infer.py), weights
`emotion.pt`.

| Model | FER2013 accuracy | FER2013 macro-F1 | AffectNet accuracy | AffectNet macro-F1 |
| --- | --- | --- | --- | --- |
| Small CNN (FER2013) | 0.666 | 0.547 | 0.484 | 0.399 |
| ResNet-18 (FER2013) | 0.706 | 0.694 | 0.460 | 0.396 |
| **ResNet-18 (FER2013 + AffectNet), used** | **0.707** | **0.698** | **0.661** | **0.632** |

## Individual features

Each member's innovative feature. Details are in the individual reports.

| Member | Feature | Where to check |
| --- | --- | --- |
| Le Mai Chi | Multi-camera tracking: follows people on the cameras and carries the check-in name between them | [`ml/tracking/`](ml/tracking/), [`backend/app/pipeline/tracker.py`](backend/app/pipeline/tracker.py), door handoff in [`backend/app/services/live.py`](backend/app/services/live.py) |
| Nguyen Duc Manh | AI enrolment scan: a guided registration scan that keeps only usable face frames, scored by a face-quality model | [`ml/live_face_scan/`](ml/live_face_scan/), [`backend/app/services/enrol.py`](backend/app/services/enrol.py), [`frontend/src/components/FaceScan.vue`](frontend/src/components/FaceScan.vue) |
| Do Trinh Thuan Minh | Glasses detection and eyewear-aware matching | [`ml/glasses_detection/`](ml/glasses_detection/), [`backend/app/services/gallery.py`](backend/app/services/gallery.py) |
| Nguyen Hong Minh | Face mask detection: a rule on face landmarks and colour (no trained weights), used in registration, the Features demo and the live doorway camera | [`ml/mask_detection/`](ml/mask_detection/), [`backend/app/core/stages/mask_detection.py`](backend/app/core/stages/mask_detection.py) |
| Do Minh Thanh | Hand-gesture recognition from MediaPipe hand landmarks, shown on the Features demo page | [`ml/gesture/`](ml/gesture/) |

## Repo layout

```
ml/                 the team's model modules, one folder each
  face_recognition/   core
  anti_spoofing/      core
  emotion/            core
  tracking/           individual feature
  live_face_scan/     individual feature
  glasses_detection/  individual feature
  mask_detection/     individual feature
  gesture/            individual feature
backend/            FastAPI server
  app/api/            routes, one file per area
  app/core/           pipeline: stage registry, event bus, runner (configured by pipeline.json)
  app/pipeline/       face and person detector, live tracker; matcher and attendance rules
  app/services/       registration, face gallery, live cameras, Features demo
  app/db/             SQLite schema and queries
  aruco/              floor calibration of the corridor and classroom cameras from ArUco markers
  tests/              unit tests
frontend/           Vue 3 + Vite web app
data/               calibration, recorded tracks, ground truth, mock data
docs/LAN_DEMO.md    using phones and laptops as cameras over Wi-Fi
```

## Run it

Needs Python 3.12 (the version the team used) and Node 18 or newer. Run the setup from the repo root.

```bash
python -m venv .venv
source .venv/bin/activate           # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cd frontend && npm install
```

Backend (first terminal, with the environment active):

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

Frontend (second terminal):

```bash
cd frontend
npm run dev                         # http://localhost:5173
```

On Windows, after the setup, `.\start.ps1` starts both in Wi-Fi mode (`https://localhost:5173`, self-signed
certificate).

| Page | Address | What it shows |
| --- | --- | --- |
| Home | `/` | Live cameras or recorded takes, roster, event log, room map |
| Features demo | `/features-demo` | The models on your own webcam, with adjustable thresholds |
| Add person | `/add` | Register a new person |
| History | `/history` | Past attendance |
| System info | `/system` | Each model the app loads: feature, who made it, architecture and file location |
| Camera | `/camera` | Turns a phone or laptop into one of the three cameras ([guide](docs/LAN_DEMO.md)) |

The quickest way to check the core modules is **Features demo**: it needs only a webcam. The enrolment photos and the recorded videos
are not in the repo (some notebook outputs and report figures do show team members). The group report links to the shared Drive.
To use them, copy [`backend/.env.example`](backend/.env.example) to `backend/.env` and set `HAWKEYE_VIDEO_ROOT` to the
`video data` folder; set `HAWKEYE_DRIVE_ROOT` if the enrolment photos are elsewhere.

**ATT features.** On Home (Live), tick which models the doorway camera runs (emotion, glasses, mask,
gesture). By default only face recognition and anti-spoofing run, and these two are always on; tick the others to use them.

**Session log.** On Home (Live), **Save log (CSV)** is ticked by default. Between Start and Stop the backend records
every processed face; Stop writes `logs/live_session_<time>_faces.csv`, `_events.csv` and `_attendance.csv`.

Tests, from `backend/`:

```bash
python -m unittest discover -s tests -t .
```

## Current limits

- The cross-camera matcher (`backend/app/pipeline/matcher.py`) and the attendance rules
  (`backend/app/pipeline/attendance.py`) are still stubs. Live names move between cameras through the door handoff,
  which gives no name when several people stand at the door.
- The Kaggle threshold of the face model is too low for the doorway camera (see the table in section 1).
- Attendance is not written to the database. A live session is saved as CSV files (below).
- Eyewear-aware matching works only with the mean-embedding matcher of the draft weights; with the default model,
  glasses are detected and shown but do not change who is recognised.
- Boxes and names in **Recorded** mode are precomputed. The names there come from an offline script that uses OpenCV's
  pre-trained SFace model (`ml/face_recognition/name_tracks.py`), not from the team's model. Live mode and the
  Features demo use the team's model.

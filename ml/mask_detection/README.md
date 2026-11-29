# Face mask detection — owner: Hồng Minh

Binary classifier: **mask (1)** vs **no mask (0)** on a face crop. "Mask" means anything covering the nose and mouth
(surgical, cloth, N95, neck gaiter). Our own model: MobileNetV3-Small (ImageNet weights, all layers fine-tuned), 112 px input.

| File | Purpose |
|---|---|
| `train.py` | builds the data, leave-one-person-out check, trains the final model |
| `labels.json` | which team photos show a mask / a bare face (labelled by eye) |
| `infer.py` | `check(image, marks)`, loaded by the backend and the Features demo; colour-rule fallback without weights |
| `mask_detection.pt` | trained weights (threshold 0.6 stored inside) |

`marks` are the 5 YuNet landmarks. The crop is aligned from them (eyes level, eye distance 0.34 of the side), so no
face box is needed.

## Data and method

- 84 team photos with a face (5 people): 26 real masks, 58 bare faces. Phone-screen photos and non-face detections are left out.
- Only 26 real masks, so training also **draws masks on bare faces** from the landmarks (surgical with pleats and ear
  loops, cloth, N95, gaiter; random colours, one in five close to the person's own skin colour).
- Augmentation: flip, small rotation/scale/shift, brightness, colour cast, blur. 12 epochs x 25 steps, batch 32, AdamW, one-cycle LR 3e-4.

## Results (leave-one-person-out: the held-out person is never in training; real masks only, no synthetic ones)

| | AUC | masks found | bare faces wrongly flagged | accuracy |
|---|---|---|---|---|
| Old colour rule (landmark patches, no training) | 0.867 | 0.88 | 0.29 | 0.76 |
| **Trained model, threshold 0.5** | **0.995** | 0.96 | 0.07 | 0.94 |

Threshold 0.6 (the one stored): same masks found, 5 % of bare faces flagged. Runs vary a little between trainings.

## Limits

- Tiny test set: 26 real masks, 5 people, mostly one room and one webcam. Treat the numbers as optimistic.
- Hoods / balaclavas that cover the mouth count as masks (label 1); a hand over the mouth is not trained for.
- Faces with eye distance under 8 px give no decision. Without `mask_detection.pt` the app falls back to the colour rule.

## Run

```bash
HAWKEYE_DRIVE_ROOT=data python ml/mask_detection/train.py --cv-only   # numbers only
HAWKEYE_DRIVE_ROOT=data python ml/mask_detection/train.py --threshold 0.6
```

`HAWKEYE_DRIVE_ROOT` is the folder that holds `AppliedML/` (the photos are not in git). Set
`HAWKEYE_MASK_DETECTION_WEIGHTS` to try another file.

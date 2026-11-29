# Anti-spoofing checkpoint comparison

The public benchmark uses the LCC-FASD evaluation split, with 314 live and 7,266 spoof images. The input tree is the evaluation portion of the version 1 Kaggle archive. The dataset is stored in the ignored `data/raw/` directory. [Kaggle dataset](https://www.kaggle.com/datasets/faber24/lcc-fasd)

Both checkpoints receive the same RGB images, bilinearly resized to 224 by 224 and normalized using the checkpoint's ImageNet statistics. Each image produces one sigmoid score. The app can average scores over ten crops. Both models are evaluated at the prespecified cutoffs of 0.0239 and 0.4.

Run these commands from the repository root after extracting the evaluation split to `data/raw/lcc_fasd_kaggle/LCC_FASD_evaluation/`.

```powershell
New-Item -ItemType Directory -Force ml/anti_spoofing/results_comparison/lcc_eval_v1, ml/anti_spoofing/results_comparison/lcc_eval_v1_fp32, ml/anti_spoofing/results_comparison/lcc_eval_v2_fp32 | Out-Null
python -u ml/anti_spoofing/results_comparison/run_eval.py --eval-dir data/raw/lcc_fasd_kaggle/LCC_FASD_evaluation --weights ml/anti_spoofing/anti_spoofing_v1.pt --results ml/anti_spoofing/results_comparison/lcc_eval_v1 --workers 2 --batch-size 64 | Tee-Object -FilePath ml/anti_spoofing/results_comparison/lcc_eval_v1/console.txt
python -u ml/anti_spoofing/results_comparison/run_eval.py --eval-dir data/raw/lcc_fasd_kaggle/LCC_FASD_evaluation --weights ml/anti_spoofing/anti_spoofing_v1.pt --results ml/anti_spoofing/results_comparison/lcc_eval_v1_fp32 --workers 2 --batch-size 64 --disable-tf32 | Tee-Object -FilePath ml/anti_spoofing/results_comparison/lcc_eval_v1_fp32/console.txt
python -u ml/anti_spoofing/results_comparison/run_eval.py --eval-dir data/raw/lcc_fasd_kaggle/LCC_FASD_evaluation --weights ml/anti_spoofing/anti_spoofing_v2.pt --results ml/anti_spoofing/results_comparison/lcc_eval_v2_fp32 --workers 2 --batch-size 64 --disable-tf32 | Tee-Object -FilePath ml/anti_spoofing/results_comparison/lcc_eval_v2_fp32/console.txt
```

The first run used the local PyTorch defaults. At 0.0239, it reproduced the reported v1 AUC and spoof acceptances, with 27 live rejections. The probe in `lcc_eval_v1/precision_check.json` shows live decisions crossing 0.0239 when inputs near the cutoff were rescored in a smaller batch or with TF32 disabled. The comparison uses the runs with TF32 disabled for both checkpoints.

The v1 result at the exact saved cutoff of 0.023884648457169533 reproduces AUC 0.9784, 465 spoof acceptances and 28 live rejections. One live score equals that exact cutoff, so the prespecified comparison cutoff of 0.0239 rejects 29 live images. The counts are recomputed directly from the saved scores in `lcc_eval_v1_fp32/sanity_check.json`.

Each run records the checkpoint SHA-256, device, library version, timestamp, class counts, AUC, APCER, BPCER, ACER and error counts in `metrics.json`. The per-image scores are in `scores.csv` and the corresponding operating points are plotted in `roc_eval.png`.

The Drive inventory records folder counts obtained from metadata. The four spoof-pattern files in those folders are part of the team fine-tuning source and are ineligible as test images for the shipped v2.

## Existing demo replay

The screen recording came from the Drive `Demonstration Video` folder. The replay samples 0 through 28 seconds at two-second intervals. The selected camera-call tile shows one live face and one face displayed on a phone in each of the 15 frames. The tile omits the app's recognition and liveness overlays. The shared YuNet detector found both faces throughout. Both checkpoints scored the same crops using the app's 25% crop margin and single-image inference on CPU.

```powershell
$source = 'data/raw/anti_spoof_demo_eval/AppliedML/Demonstration Video/DemonstrationVideo_Group5.mp4'
$result = 'ml/anti_spoofing/results_comparison/demo_replay'
New-Item -ItemType Directory -Path $result -Force | Out-Null
python -u ml/anti_spoofing/results_comparison/run_demo_replay.py --video $source --results $result | Tee-Object -FilePath (Join-Path $result 'console.txt')
```

The `demo_replay/` folder contains per-crop scores, ROC, console output and metrics at 0.0239 and 0.4. The source video hash and both checkpoint hashes are in `metrics.json`. The 30 crops come from one compressed recording of a single phone presentation. The test covers live faces and a phone display. Testing printed photographs requires a separate presentation.

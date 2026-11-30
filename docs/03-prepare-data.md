[← Back to README](../README.md)

# 3. Prepare the data

## 3.1 (Recommended) Remove known corrupted clips
A handful of CREMA-D clips are known to be corrupted or mislabeled (documented in [datasets/CremaDataset.py](../datasets/CremaDataset.py)). `CremaDataset` already drops any file that is missing its audio **or** video counterpart, but the files below exist as valid audio/video pairs and should be removed manually from `AudioWAV/`, `VideoFlash/` and from `summaryTable.csv` for data quality:

```
1076_MTI_NEU_XX  - very short, no audio (video); WAV is fine but paired video is broken
1076_MTI_SAD_XX  - error picture, no audio, very short
1064_TIE_SAD_XX  - file has no duration
1064_IEO_DIS_MD  - actually ~1 minute long, contains all emotional displays for "It's eleven o'clock"
1047_IEO_SAD_LO  - very long, no audio
1047_IEO_FEA_LO  - black frames (video only; audio is fine)
```

## 3.2 Train / validation / test split (required)
`train.py`/`test.py` load data through `CremaDataset(..., role="train"|"val"|"test")`, which expects a single CSV per split — `datasets/datasets/CREMA-D/{train,val,test}.csv` — with columns `Filename, ActorID, Sex, Emotion`.

**The split used in the paper is provided with the repository** (`datasets/datasets/CREMA-D/{train,val,test}.csv`: 72 / 9 / 10 actors, 5887 / 738 / 814 clips; 3 corrupted training clips are dropped by `CremaDataset` at loading time, hence 5884 training clips). Use it to reproduce the reported results and skip the command below, which would overwrite it.

To create a different split, use the actor-level split utility in [utils/dataset_analysis.py](../utils/dataset_analysis.py) (all clips from the same actor are kept together in one split, so no speaker leaks across train/val/test):

```bash
python -m utils.dataset_analysis --dataset_path datasets/datasets/CREMA-D --train_ratio 0.7 --val_ratio 0.2 --seed 42
```

This writes `train.csv`, `val.csv` and `test.csv` directly inside `datasets/datasets/CREMA-D/` (the remaining `1 - train_ratio - val_ratio` fraction of actors becomes the test split). No audio/video files are copied or moved — `AudioWAV/` and `VideoFlash/` are read in place.

> If you need k-fold cross-validation (`train.py --kfold N`), create `datasets/datasets/CREMA-D/kfold/kfold_<N>/{train,val,test}.csv` yourself following the same schema (e.g. by calling `cremaD_split` repeatedly with different seeds/actor partitions); this is not automated by the current scripts.

## 3.3 Face bounding boxes (required — every shipped config has `face_crop: true`)
All configuration files under `conf/` set `face_crop: true`, which means `CremaDataset` expects pre-computed face bounding boxes in `datasets/datasets/CREMA-D/face_pickle/<filename>.pkl` (one pickle per video, produced by the S3FD face detector).

1. Open the sub configuration file referenced by [models/FaceDetector/face_detector.py](../models/FaceDetector/face_detector.py) (`CONFIG_NAME`, `conf/gender/config_multimodal_freeze.yml` by default — the `faceDetector` section is identical across all sub configs, so any of them works) and update `faceDetector.dataset_path` to the **absolute path** of your local `.../CREMA-D/VideoFlash` folder (it currently points at the original author's machine, e.g. `/Users/loren/Documents/GitHub/MultiModalMultitask/...`).
2. Run the detector from the project root:

```bash
python -m models.FaceDetector.face_detector
```

The S3FD weights (`models/FaceDetector/s3fd/sfd_face.pth`) are downloaded automatically via `gdown` on first run if not already present. The script writes one `.pkl` per `.flv` file into `datasets/datasets/CREMA-D/face_pickle/`, skipping/reporting any file where more than one face is detected (printed at the end as `Errors: [...]`).

---
Previous: [2. Download the dataset](02-download-dataset.md) · Next: [4. Configuration files](04-configuration-files.md)

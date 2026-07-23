# ADAPT-MAGNET: A Multimodal Multitask Architecture for Gender and Emotion Recognition

**ADAPT-MAGNET** (efficiently **ADA**pted Audio-visual **P**arameter-efficient **T**uning for **MAGNET**) is a multi-modal, multi-task architecture for joint **emotion** and **gender** recognition from audio and video. It evolves [MAGNET](https://www.sciencedirect.com/science/article/pii/S1566253525011339) — a prior state-of-the-art architecture based on lightweight, task-specific encoders trained from scratch — by replacing those encoders with large-scale pre-trained audio (Whisper Large v3) and visual (CLIP ViT-L/14-336) foundation models, the same backbones used in the [NVIDIA AVLM model](https://docs.nvidia.com/nemo-framework/user-guide/25.07/vlms/avlm.html). These backbones are adapted to the downstream tasks with Parameter-Efficient Fine-Tuning (PEFT) — primarily LoRA, alongside a from-scratch implementation of Visual/Audio Prompt Tuning — instead of full fine-tuning, keeping the adaptation lightweight while leveraging web-scale pre-trained representations. Models are trained and evaluated on [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D), where ADAPT-MAGNET surpasses the MAGNET baseline, reaching up to 91.3% accuracy on emotion recognition (+4.4% over MAGNET) and 100% accuracy on gender recognition.

![Overall architecture of ADAPT-MAGNET](assets/overall_architecture.png)

Raw audio and video clips are independently pre-processed and passed to the modality-specific audio encoder $f_a(\cdot)$ and visual encoder $f_v(\cdot)$, both adapted via LoRA. The resulting embeddings are fused into a unified audio-visual representation, which feeds two task-specific branches — the Gender Head and the Emotion Head — producing the final predictions.

## Table of contents
- [Repository structure](#repository-structure)
- [1. Environment setup](#1-environment-setup)
- [2. Download the dataset](#2-download-the-dataset)
- [3. Prepare the data](#3-prepare-the-data)
- [4. Configuration files](#4-configuration-files)
- [5. Train](#5-train)
- [6. Test](#6-test)
- [7. Visualize results (TensorBoard)](#7-visualize-results-tensorboard)
- [8. Demo (optional)](#8-demo-optional)
- [Notes and known limitations](#notes-and-known-limitations)
- [References](#references)

## Repository structure
- **conf/**: YAML configuration files. Top-level files (e.g. `multimodal_MT_freeze.yml`) are passed to `train.py`/`test.py` via `--conf`; each one points to a "sub configuration" file under `conf/emotion/`, `conf/gender/` or `conf/multitask/` that holds the actual model/preprocessing/training hyperparameters.
- **datasets/**: `CremaDataset`, the `torch.utils.data.Dataset` used to load CREMA-D (audio + video + labels). The raw data itself is **not** versioned (see [.gitignore](.gitignore)) and must be downloaded (step 2).
- **models/**: audio/video encoders (`audio_models.py`, `video_models.py`), the single-task and multi-task heads (`single_tasks.py`, `multitask.py`), and the S3FD face detector (`FaceDetector/`) used for face cropping.
- **utils/**: config loading (`yaml_loader.py`), misc helpers (`misc.py`), audio/video pre-processing (`preprocess.py`), and dataset preparation utilities (`dataset_analysis.py`, including the train/val/test split).
- **demo/**: sample audio/video clips and a small pipeline (`demo_model.py`, `demo_run.py`, `demo_show.py`) to run inference on them with a trained checkpoint.
- **envs/**: exported Conda environments (Windows, CUDA 11.8) used on the original development machines, kept for reference/reproducibility.
- **train.py** / **test.py**: entry points for training and testing.

## 1. Environment setup

```bash
conda create -y -n multimodal python=3.10
conda activate multimodal

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install lightning torchmetrics transformers peft albumentations opencv-python pytorchvideo multipledispatch tbparse pandas matplotlib pyyaml
pip install onnx onnxruntime-gpu --extra-index-url https://download.pytorch.org/whl/cu121
pip install colorama gdown
```

Notes:
- A GPU with CUDA is strongly recommended (all provided configs default to `accelerator: gpu`); adjust `trainer.accelerator` in the sub configuration files to `cpu` otherwise.
- `onnx`/`onnxruntime-gpu` are not required for `train.py`/`test.py`, but `demo_model.py` imports them unconditionally, so install them if you plan to run the demo (step 8), even with `optimize: false`. `pip install tensorrt-cu12` is only needed if you additionally set `optimize: true`.
- If you hit `RuntimeError: Couldn't find appropriate backend to handle uri ... .wav`, install `pysoundfile` (`pip install pysoundfile`).
- Full, pinned Conda environment exports used on the original (Windows) development machines are available under [envs/](envs/) if you prefer to reproduce that exact setup instead.
- No manual model download is needed for the encoders: `openai/whisper-large-v3` and `openai/clip-vit-large-patch14-336` are pulled automatically from Hugging Face (public checkpoints, no login required) the first time you instantiate a model — expect a multi-GB download on first run.

## 2. Download the dataset

### 2.1 CREMA-D (required)
CREMA-D contains 7,442 clips from 91 actors, labeled with 6 emotions (Anger, Disgust, Fear, Happy, Neutral, Sad) and gender. Download it into `datasets/datasets/CREMA-D`:

```bash
cd datasets
mkdir -p datasets && cd datasets
pip install gdown
gdown --id 1MPiFfSiEanCNu5HSon5Y2dGHsnpsUtRm
unzip datasets_paper.zip   # produces CREMA-D/{AudioWAV, VideoFlash, VideoDemographics.csv, summaryTable.csv, ...}
cd ../..
```

You should end up with:
```
MultimodalMultitask/
└── datasets/datasets/CREMA-D/
    ├── AudioWAV/
    ├── VideoFlash/
    ├── VideoDemographics.csv
    └── summaryTable.csv
```

### 2.2 MIT Indoor (optional)
Only needed if you enable green-screen background replacement (`green_screen_train/val/test: true` in a sub configuration file — **all configuration files shipped in `conf/` have this disabled by default**, so you can safely skip this dataset unless you plan to experiment with it yourself).

```bash
mkdir -p datasets/datasets/MIT_indoor/indoorCVPR_09
cd datasets/datasets/MIT_indoor/indoorCVPR_09
wget http://groups.csail.mit.edu/vision/LabelMe/NewImages/indoorCVPR_09.tar
tar -xvf indoorCVPR_09.tar   # produces an Images/ subfolder with one folder per scene category
cd ../../../..
```

## 3. Prepare the data

### 3.1 (Recommended) Remove known corrupted clips
A handful of CREMA-D clips are known to be corrupted or mislabeled (documented in [datasets/CremaDataset.py](datasets/CremaDataset.py)). `CremaDataset` already drops any file that is missing its audio **or** video counterpart, but the files below exist as valid audio/video pairs and should be removed manually from `AudioWAV/`, `VideoFlash/` and from `summaryTable.csv` for data quality:

```
1076_MTI_NEU_XX  - very short, no audio (video); WAV is fine but paired video is broken
1076_MTI_SAD_XX  - error picture, no audio, very short
1064_TIE_SAD_XX  - file has no duration
1064_IEO_DIS_MD  - actually ~1 minute long, contains all emotional displays for "It's eleven o'clock"
1047_IEO_SAD_LO  - very long, no audio
1047_IEO_FEA_LO  - black frames (video only; audio is fine)
```

### 3.2 Train / validation / test split (required)
`train.py`/`test.py` load data through `CremaDataset(..., role="train"|"val"|"test")`, which expects a single CSV per split — `datasets/datasets/CREMA-D/{train,val,test}.csv` — with columns `Filename, ActorID, Sex, Emotion`.

Generate them with the actor-level split utility in [utils/dataset_analysis.py](utils/dataset_analysis.py) (all clips from the same actor are kept together in one split, so no speaker leaks across train/val/test):

```bash
python -m utils.dataset_analysis --dataset_path datasets/datasets/CREMA-D --train_ratio 0.7 --val_ratio 0.2 --seed 42
```

This writes `train.csv`, `val.csv` and `test.csv` directly inside `datasets/datasets/CREMA-D/` (the remaining `1 - train_ratio - val_ratio` fraction of actors becomes the test split). No audio/video files are copied or moved — `AudioWAV/` and `VideoFlash/` are read in place.

> If you need k-fold cross-validation (`train.py --kfold N`), create `datasets/datasets/CREMA-D/kfold/kfold_<N>/{train,val,test}.csv` yourself following the same schema (e.g. by calling `cremaD_split` repeatedly with different seeds/actor partitions); this is not automated by the current scripts.

### 3.3 Face bounding boxes (required — every shipped config has `face_crop: true`)
All configuration files under `conf/` set `face_crop: true`, which means `CremaDataset` expects pre-computed face bounding boxes in `datasets/datasets/CREMA-D/face_pickle/<filename>.pkl` (one pickle per video, produced by the S3FD face detector).

1. Open the sub configuration file referenced by [models/FaceDetector/face_detector.py](models/FaceDetector/face_detector.py) (`CONFIG_NAME`, `conf/gender/config_multimodal_freeze.yml` by default — the `faceDetector` section is identical across all sub configs, so any of them works) and update `faceDetector.dataset_path` to the **absolute path** of your local `.../CREMA-D/VideoFlash` folder (it currently points at the original author's machine, e.g. `/Users/loren/Documents/GitHub/MultiModalMultitask/...`).
2. Run the detector from the project root:

```bash
python -m models.FaceDetector.face_detector
```

The S3FD weights (`models/FaceDetector/s3fd/sfd_face.pth`) are downloaded automatically via `gdown` on first run if not already present. The script writes one `.pkl` per `.flv` file into `datasets/datasets/CREMA-D/face_pickle/`, skipping/reporting any file where more than one face is detected (printed at the end as `Errors: [...]`).

## 4. Configuration files
Main configuration files in `conf/` (the ones passed to `--conf`) follow the pattern `<modality>_<task>_<technique>.yml`:
- **modality**: `audio`, `video`, or `multimodal` (audio + video)
- **task**: `MT` (multitask: emotion + gender), `emo` (single-task emotion), `gen` (single-task gender)
- **technique**: `freeze` (encoders frozen), `LoRA_rank8`/`LoRA_rank16`, `VPT_shallow`/`VPT_deep`

Each main file sets `data_folder`, `checkpoint_folder`, `model_class` (`models.multitask.MultiTask` or `models.single_tasks.SingleTask`), `audio_class`/`video_class`, and `config_path` pointing to the corresponding sub configuration under `conf/emotion/`, `conf/gender/` or `conf/multitask/`, which holds the actual hyperparameters (preprocessing, optimizer, scheduler, PEFT settings, PyTorch Lightning trainer/callbacks).

## 5. Train
Run from the project root, passing the **filename** of a main configuration file (as found directly under `conf/`):

```bash
python train.py --conf multimodal_MT_freeze.yml
```

Add `--kfold N` to train/evaluate on a specific fold (requires the fold's CSVs to already exist, see [3.2](#32-train--validation--test-split-required)). Training automatically resumes from the latest matching checkpoint in `checkpoint_folder`, if any, and runs the test phase (on the best checkpoint by validation loss) right after training completes.

## 6. Test
Test phase runs the checkpoint with the lowest validation loss found in `checkpoint_folder` for the given configuration:

```bash
python test.py --conf multimodal_MT_freeze.yml
```

## 7. Visualize results (TensorBoard)
```bash
tensorboard --logdir logs
```
Run this from the same folder where training was launched (i.e. so that `logs/` — or whatever `checkpoint_folder` you configured — is reachable).

## 8. Demo (optional)
Runs inference on the sample clips in `demo/data/` using a trained checkpoint:
```bash
python demo_run.py --conf demo_config.yml
python demo_show.py --conf demo_config.yml   # visualize inputs and predictions
```
`demo_config.yml` points `checkpoint_folder` at a specific trained model (`./logs/LoRA_rank8/multimodal/MT-nvidiaVideoEnc-nvidiaAudioEnc` by default) — update it to match a checkpoint you actually trained, and set `optimize: true` if you additionally installed `onnxruntime-gpu`/`tensorrt-cu12` and want ONNX/TensorRT-optimized inference.

## Notes and known limitations
- The train/val/test split described in [3.2](#32-train--validation--test-split-required) is an **actor-level** split with configurable ratios and a fixed seed for reproducibility; it does not attempt to balance emotion/gender distribution across splits.
- k-fold cross-validation is supported by `train.py`/`test.py` (`--kfold`) but the fold CSVs must be created manually (see note in [3.2](#32-train--validation--test-split-required)).
- Green-screen background replacement (MIT Indoor) is implemented but disabled in every shipped configuration.

## References
1. Cao, H., Cooper, D. G., Keutmann, M. K., Gur, R. C., Nenkova, A., & Verma, R. (2014). Crema-d: Crowd-sourced emotional multimodal actors dataset. IEEE transactions on affective computing, 5(4), 377-390.
2. Quattoni, A., Torralba, A. [MIT Indoor Scenes](https://web.mit.edu/torralba/www/indoor.html). CVPR, 2009.
3. De Simone, G., Greco, L., Saggese, A., & Vento, M. (2025). Integrating Visual and Audio Cues for Emotion and Gender Recognition: a Multi modal and Multi task approach. Information Fusion, 104071.

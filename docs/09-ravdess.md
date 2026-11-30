[← Back to README](../README.md)

# 9. RAVDESS

RAVDESS (24 actors, 12 male / 12 female, 8 emotions) is used to evaluate ADAPT on a second dataset. Only the **speech** audio-video recordings are used (1440 clips, 60 per actor).

## 9.1 Download
```bash
python -m utils.prepare_ravdess            # add --keep_zips to keep the downloaded archives
```
Downloads from [Zenodo](https://zenodo.org/records/1188976) `Video_Speech_Actor_01..24.zip` and `Audio_Speech_Actors_01-24.zip` (≈13.5 GB, md5-checked), keeps only the audio-video `01-01-*.mp4` and the audio-only `03-01-*.wav` files and checks that every clip has both modalities (`VERIFICATION PASSED` at the end):
```
datasets/datasets/RAVDESS/
├── Video/   01-01-EE-II-SS-RR-AA.mp4
└── Audio/   03-01-EE-II-SS-RR-AA.wav
```
Labels come from the filename: `EE` is the emotion, `AA` the actor (odd = male, even = female). Emotions use the same indices as CREMA-D for the six shared classes (ANG 0, DIS 1, FEA 2, HAP 3, NEU 4, SAD 5) plus CAL 6 and SUR 7, see [datasets/RavdessDataset.py](../datasets/RavdessDataset.py).

## 9.2 Train / validation / test split
**The splits used in the paper are provided with the repository**: `datasets/datasets/RAVDESS/{train,val,test}.csv` (80/10/10 of the actors with seed 42: 19 / 2 / 3 actors, 1140 / 120 / 180 clips) and the five actor-level folds in `datasets/datasets/RAVDESS/kfold/kfold_<k>/{train,val,test}.csv` (used with `train.py --kfold <k>`). The commands below regenerate them and overwrite the provided files.

Same actor-level procedure (and same arguments) used for CREMA-D:
```bash
python -m utils.dataset_analysis --dataset ravdess --train_ratio <r_train> --val_ratio <r_val> --seed 42
```
It writes `train.csv`, `val.csv`, `test.csv` in `datasets/datasets/RAVDESS/` and prints the actors, the sex and the emotion distribution of each split, plus a warning if a split contains a single sex.

The five folds are built from the union of the three files above (each fold tests on a different group of actors, the validation actors are drawn from the remaining ones):
```bash
python -m utils.dataset_analysis --dataset ravdess --kfold 5 --seed 42
```

## 9.3 Face bounding boxes
```bash
python -m models.FaceDetector.face_detector --config conf/ravdess/gender/config_multimodal_freeze.yml --ext .mp4
```
Writes one pickle per video in `datasets/datasets/RAVDESS/face_pickle/` (already computed files are skipped; `--overwrite` to recompute).

## 9.4 Train / test
The RAVDESS configurations are under [conf/ravdess/](../conf/ravdess/) (same names as the CREMA-D ones).

```bash
# training directly on RAVDESS
python train.py --conf ravdess/multimodal_MT_LoRA_rank8.yml

# fine-tuning of a CREMA-D model: only the weights are loaded; the last layer
# of the emotion head (6 -> 8 classes) and the GradNorm weights are re-initialized
python train.py --conf ravdess/multimodal_MT_LoRA_rank8.yml \
    --init_ckpt logs/LoRA_rank8/multimodal/MT-nvidiaVideoEnc-nvidiaAudioEnc/version_0/checkpoints/<best>.ckpt \
    --checkpoint_folder ./logs/RAVDESS_ft/LoRA_rank8

python test.py --conf ravdess/multimodal_MT_LoRA_rank8.yml [--checkpoint_folder ./logs/RAVDESS_ft/LoRA_rank8]
```

Options available in `train.py` and `test.py`:
- `--seed N`: seed of the run (default 42). Runs with a seed other than 42 are saved under `<name>/seed_N`, so they never resume from each other.
- `--checkpoint_folder DIR`: overrides `checkpoint_folder` of the configuration file. Use a different folder for fine-tuned and from-scratch runs: `train.py` automatically resumes from the last checkpoint found for the same run.
- `--init_ckpt CKPT` (`train.py` only): initializes the weights from another checkpoint and prints which tensors were loaded, discarded or re-initialized.

## 9.5 Training on SLURM (automatic re-submission on timeout)
Set the cluster parameters once: copy [slurm/cluster.env.example](../slurm/cluster.env.example) to `slurm/cluster.env` (not versioned), fill in partition, account, QoS and the Python of the environment, and run `source slurm/cluster.env` before `sbatch` (the scripts also source it inside the job). Submit from the project root.

A full training does not fit in a 7h walltime. [slurm/train_autorequeue.sh](../slurm/train_autorequeue.sh) runs the training in a single job; 10 minutes before the walltime SLURM sends SIGUSR1, the script submits ONE new job (dependency `afterany` on the current one) and stops the training, which the new job resumes from `last.ckpt` (`save_last: true` in the sub configuration files). When the training and the final test end normally, a `DONE_*` marker is written in the checkpoint folder and nothing is re-submitted; if `train.py` fails, nothing is re-submitted either. `MAX_REQUEUE` (default 30) bounds the number of re-submissions.
```bash
# RAVDESS
CONF=ravdess/multimodal_MT_LoRA_rank8.yml CKPT_DIR=./logs/RAVDESS/LoRA_rank8 SEED=42 EXTRA_ARGS="" \
  sbatch --export=ALL --job-name=adapt_ravdess --output=logs/RAVDESS/slurm/%x_%j.log slurm/train_autorequeue.sh
# CREMA-D
CONF=multimodal_MT_LoRA_rank8.yml CKPT_DIR=./logs/CREMA-D/LoRA_rank8 SEED=42 EXTRA_ARGS="" \
  sbatch --export=ALL --job-name=adapt_cremad --output=logs/CREMA-D/slurm/%x_%j.log slurm/train_autorequeue.sh
```
For the fine-tuning from CREMA-D pass `EXTRA_ARGS="--init_ckpt <ckpt>"` (in the re-submitted jobs the weights are overridden by the resumed checkpoint).

Fine-tuning on RAVDESS of the best CREMA-D checkpoint: `bash slurm/submit_ravdess_ft.sh <rank>` picks the checkpoint with the lowest `val_MT_loss` in `logs/CREMA-D/LoRA_rank<rank>` and trains in `logs/RAVDESS_ft/LoRA_rank<rank>`. To start it automatically when the CREMA-D training ends, submit the CREMA-D job with `ON_DONE_SCRIPT="bash slurm/submit_ravdess_ft.sh <rank>"` (a command executed only when a training completes normally).

---
Previous: [8. Demo (optional)](08-demo.md)

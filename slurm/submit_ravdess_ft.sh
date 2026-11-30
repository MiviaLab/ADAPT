#!/bin/bash
# Fine-tuning on RAVDESS of the best CREMA-D checkpoint, for a given LoRA rank.
# Usage (from the project root): bash slurm/submit_ravdess_ft.sh <rank>     (rank: 8 or 16)
# The CREMA-D checkpoint is the one with the lowest val_MT_loss in ./logs/CREMA-D/LoRA_rank<rank>.
set -e
RANK=${1:?usage: submit_ravdess_ft.sh <rank>}
cd "$(dirname "$0")/.."
SRC=./logs/CREMA-D/LoRA_rank${RANK}
BEST=$(find "${SRC}" -name "*val_MT_loss=*.ckpt" | awk -F'val_MT_loss=' '{v=$2; sub(/\.ckpt$/,"",v); print v" "$0}' | sort -g | head -1 | cut -d' ' -f2-)
if [ -z "${BEST}" ]; then echo "[submit_ravdess_ft] no CREMA-D checkpoint found in ${SRC}"; exit 1; fi
echo "[submit_ravdess_ft] rank ${RANK}: init from ${BEST}"
mkdir -p logs/RAVDESS_ft/slurm
# ON_DONE_SCRIPT is removed from the environment, otherwise the fine-tuning would re-run it when it ends
env -u ON_DONE_SCRIPT -u REQUEUE_COUNT \
    CONF=ravdess/multimodal_MT_LoRA_rank${RANK}.yml CKPT_DIR=./logs/RAVDESS_ft/LoRA_rank${RANK} SEED=42 \
    EXTRA_ARGS="--init_ckpt ${BEST}" \
    sbatch --export=ALL --job-name=adapt_ravdess_ft${RANK} --output=logs/RAVDESS_ft/slurm/%x_%j.log slurm/train_autorequeue.sh

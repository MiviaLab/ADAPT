#!/bin/bash
#SBATCH --job-name=adapt_zeroshot
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=logs/RAVDESS_zeroshot/%x_%j.log
# Zero-shot evaluation on RAVDESS (test split and all the 24 actors) of the CREMA-D models (LoRA rank 8 and 16)
# Usage (from the project root, after `source slurm/cluster.env`; logs/RAVDESS_zeroshot/ must exist): sbatch slurm/zero_shot_ravdess.sh
# Cluster settings (partition, account, Python environment...): see slurm/cluster.env.example
[ -f "${SLURM_SUBMIT_DIR:-.}/slurm/cluster.env" ] && source "${SLURM_SUBMIT_DIR:-.}/slurm/cluster.env"
export NO_ALBUMENTATIONS_UPDATE=1
PY=${PY:-python}
cd "${SLURM_SUBMIT_DIR}"
nvidia-smi -L
for RANK in 8 16; do
    echo "===== LoRA rank ${RANK} ====="
    ${PY} zero_shot_ravdess.py --conf multimodal_MT_LoRA_rank${RANK}.yml --checkpoint_folder ./logs/CREMA-D/LoRA_rank${RANK} --split test all
done

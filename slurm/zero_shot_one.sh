#!/bin/bash
#SBATCH --job-name=adapt_zeroshot
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=logs/RAVDESS_zeroshot/%x_%j.log
# Zero-shot evaluation on RAVDESS (test split and all the 24 actors) of ONE CREMA-D run.
# Usage (from the project root, after `source slurm/cluster.env`; logs/RAVDESS_zeroshot/ must exist):
#   CONF=multimodal_MT_LoRA_rank8.yml CKPT_DIR=./logs/CREMA-D/seeds/LoRA_rank8_seed0 sbatch --export=ALL slurm/zero_shot_one.sh
# Cluster settings (partition, account, Python environment...): see slurm/cluster.env.example
[ -f "${SLURM_SUBMIT_DIR:-.}/slurm/cluster.env" ] && source "${SLURM_SUBMIT_DIR:-.}/slurm/cluster.env"
export NO_ALBUMENTATIONS_UPDATE=1
cd "${SLURM_SUBMIT_DIR}"
: "${CONF:?CONF not set}"; : "${CKPT_DIR:?CKPT_DIR not set}"
${PY:-python} zero_shot_ravdess.py --conf "${CONF}" --checkpoint_folder "${CKPT_DIR}" --split test all

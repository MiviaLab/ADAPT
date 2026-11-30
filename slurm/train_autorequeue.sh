#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=07:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --requeue                 # SLURM re-queues the job by itself if the node fails (NODE_FAIL)
#SBATCH --open-mode=append        # a re-queued job appends to the same log file
# =====================================================================================
# Training of ADAPT (CREMA-D or RAVDESS, depending on CONF) that re-submits itself on timeout.
#
# The partition walltime is 7h: 10 minutes before it SLURM sends SIGUSR1 to this script, which submits ONE new job
# (same configuration, starting after this one ends) and stops the training. The new job resumes from last.ckpt
# (save_last: true in the sub configuration files). When the training (and the final test) ends normally, a DONE
# marker is written and nothing is re-submitted. If train.py fails for any other reason, nothing is re-submitted.
#
# Usage (from the project root, after `source slurm/cluster.env`, see slurm/cluster.env.example):
#   CONF=multimodal_MT_LoRA_rank8.yml CKPT_DIR=./logs/CREMA-D/LoRA_rank8 SEED=42 EXTRA_ARGS="" \
#   sbatch --export=ALL --job-name=adapt_cremad --output=logs/CREMA-D/slurm/%x_%j.log slurm/train_autorequeue.sh
#
# Optional variables: MAX_REQUEUE (default 30) limits the number of walltime re-queues (counted in a file in CKPT_DIR,
# so the re-queues caused by a broken GPU do not count); EXCLUDE_NODES lists nodes to avoid; ON_DONE_SCRIPT is a command
# executed (from the project root) only when the training ends normally, e.g. to submit a follow-up experiment.
# A node whose GPU is not usable is appended to slurm/bad_nodes.txt: a re-queued job keeps its original exclude list
# (it cannot be changed while the job runs), so pass this list as EXCLUDE_NODES / --exclude to the jobs submitted later.
# =====================================================================================
# Cluster settings (partition, account, Python environment...): see slurm/cluster.env.example
[ -f "${SLURM_SUBMIT_DIR:-.}/slurm/cluster.env" ] && source "${SLURM_SUBMIT_DIR:-.}/slurm/cluster.env"
export NO_ALBUMENTATIONS_UPDATE=1
# Lightning saves each checkpoint (~4 GB) through a temporary file created with tempfile.mkstemp(): with the default
# TMPDIR it goes to the node-local /tmp, which can be full ("No space left on device"). Set TMPDIR_BASE to a folder on a
# shared/large file system to avoid it.
export TMPDIR=${TMPDIR_BASE:-${TMPDIR:-/tmp}}/adapt_${SLURM_JOB_ID}
mkdir -p "${TMPDIR}"
trap 'rm -rf "${TMPDIR}"' EXIT
PY=${PY:-python}
REPO=${REPO:-${SLURM_SUBMIT_DIR}}
cd "${REPO}"

: "${CONF:?CONF not set}"
: "${CKPT_DIR:?CKPT_DIR not set}"
export SEED=${SEED:-42}
MAX_REQUEUE=${MAX_REQUEUE:-30}
DONE_MARKER="${CKPT_DIR}/DONE_$(basename ${CONF} .yml)_seed${SEED}"
# walltime re-queues done so far (re-queues of this job + re-submissions as new jobs)
REQUEUE_FILE="${CKPT_DIR}/.requeue_count_$(basename ${CONF} .yml)_seed${SEED}"
RESTARTS=$(cat "${REQUEUE_FILE}" 2>/dev/null || echo 0)
BAD_NODES_FILE="${REPO}/slurm/bad_nodes.txt"
OUTPUT=$(scontrol show job "${SLURM_JOB_ID}" | grep -oP 'StdOut=\K\S+' | sed "s/${SLURM_JOB_ID}/%j/")

log() { echo "[autorequeue $(date '+%F %T')] $*"; }

log "job ${SLURM_JOB_ID} (${SLURM_JOB_NAME}) on $(hostname) | conf: ${CONF} | ckpt dir: ${CKPT_DIR} | seed: ${SEED} | walltime re-queue #${RESTARTS}/${MAX_REQUEUE} (SLURM restarts: ${SLURM_RESTART_COUNT:-0}) | extra: ${EXTRA_ARGS}"
nvidia-smi -L
if [ -f "${DONE_MARKER}" ]; then
    log "${DONE_MARKER} found: training already completed, nothing to do"
    exit 0
fi

# GPU health check: some nodes have a GPU in error state (torch: "No CUDA GPUs are available").
# In that case the job re-submits itself excluding the node (EXCLUDE_NODES: comma separated list of nodes to avoid).
if ! ${PY} -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" 2>/dev/null; then
    export EXCLUDE_NODES=${EXCLUDE_NODES:+${EXCLUDE_NODES},}$(hostname -s)
    log "GPU not usable on $(hostname -s) (excluded nodes: ${EXCLUDE_NODES})"
    grep -qx "$(hostname -s)" "${BAD_NODES_FILE}" 2>/dev/null || echo "$(hostname -s)" >> "${BAD_NODES_FILE}"
    # re-queue THIS job excluding the node (does not count against the account submit limit); fallback: new job
    if scontrol requeue "${SLURM_JOB_ID}" && scontrol update JobId="${SLURM_JOB_ID}" ExcNodeList="${EXCLUDE_NODES}"; then
        log "job ${SLURM_JOB_ID} re-queued excluding ${EXCLUDE_NODES}"
        exit 1
    fi
    for attempt in 1 2 3 4 5 6 7 8 9 10; do
        NEW_JOB=$(sbatch --parsable --export=ALL --job-name="${SLURM_JOB_NAME}" --output="${OUTPUT}" \
                  --exclude=${EXCLUDE_NODES} "${REPO}/slurm/train_autorequeue.sh") \
            && { log "re-submitted as job ${NEW_JOB}"; exit 1; }
        log "re-submission attempt ${attempt} failed, retrying in 60 s"; sleep 60
    done
    log "WARNING: could not re-queue nor re-submit this job: resubmit it manually"
    exit 1
fi

requeue() {
    log "SIGUSR1 received: walltime almost over"
    log "stopping train.py (pid ${TRAIN_PID})"
    kill -TERM "${TRAIN_PID}" 2>/dev/null
    wait "${TRAIN_PID}"
    if [ "${RESTARTS}" -ge "${MAX_REQUEUE}" ]; then
        log "MAX_REQUEUE=${MAX_REQUEUE} reached: NOT re-queuing"
        exit 0
    fi
    # 1) re-queue THIS job (no new job is created, so the account limit on the number of submitted jobs is not hit);
    #    it restarts from the beginning of this script and resumes from last.ckpt
    mkdir -p "${CKPT_DIR}"
    echo $((RESTARTS + 1)) > "${REQUEUE_FILE}"
    if scontrol requeue "${SLURM_JOB_ID}"; then
        log "job ${SLURM_JOB_ID} re-queued (restart #$((RESTARTS + 1))), it will resume from last.ckpt"
        exit 0
    fi
    # 2) fallback: submit a new job (retried, in case the account is at its submit limit)
    for attempt in 1 2 3 4 5 6 7; do
        NEW_JOB=$(sbatch --parsable --export=ALL --job-name="${SLURM_JOB_NAME}" --output="${OUTPUT}" \
                  ${EXCLUDE_NODES:+--exclude=${EXCLUDE_NODES}} --dependency=afterany:${SLURM_JOB_ID} "${REPO}/slurm/train_autorequeue.sh") \
            && { log "re-submitted as job ${NEW_JOB}, it will resume from last.ckpt"; exit 0; }
        log "re-submission attempt ${attempt} failed, retrying in 60 s"; sleep 60
    done
    log "WARNING: could not re-queue nor re-submit: resubmit manually (the training resumes from last.ckpt)"
    exit 0
}
trap requeue USR1

# train.py runs in background so that the trap can be executed while it is running
${PY} train.py --conf "${CONF}" --checkpoint_folder "${CKPT_DIR}" --seed "${SEED}" ${EXTRA_ARGS} &
TRAIN_PID=$!
wait "${TRAIN_PID}"
STATUS=$?

if [ ${STATUS} -eq 0 ]; then
    mkdir -p "${CKPT_DIR}"
    touch "${DONE_MARKER}"
    log "training completed -> ${DONE_MARKER}"
    if [ -n "${ON_DONE_SCRIPT}" ]; then
        log "running ON_DONE_SCRIPT: ${ON_DONE_SCRIPT}"
        bash -c "${ON_DONE_SCRIPT}"
    fi
else
    log "train.py exited with status ${STATUS}: NOT re-submitting (check the log)"
fi
exit ${STATUS}

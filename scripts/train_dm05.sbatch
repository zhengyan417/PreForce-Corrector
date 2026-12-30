#!/usr/bin/env bash
#SBATCH --job-name=dm05-sft
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=40
#SBATCH --time=3-00:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

MODEL_DIR=${1:?Pass the absolute path to the model directory}
TASK_NAME=${2:?Pass a task name}
: "${DM05_DATA_ROOT:?Set DM05_DATA_ROOT to an absolute path}"
export OPENDM_DATA_PATH="${SLURM_SUBMIT_DIR:?Submit from the repository root}/registry"
cd "$SLURM_SUBMIT_DIR/opendm"

exec bash script/dm05_launcher.sh \
    --exp playground/dm05_marvin_sft.py \
    --nproc_per_node "${SLURM_GPUS_ON_NODE:-8}" \
    --master_port "$((20000 + SLURM_JOB_ID % 20000))" \
    --task train \
    --data-config.dataset-name peg_in_hole \
    --model-config.model-name-or-path "$MODEL_DIR" \
    --trainer-config.model-max-length 2048 \
    --trainer-config.output-dir "user_checkpoints/${TASK_NAME}-${SLURM_JOB_ID}" \
    --trainer-config.per-device-train-batch-size "${DM05_BATCH_SIZE_PER_DEVICE:-6}"

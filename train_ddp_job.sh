#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/Datastorage/scdlds_anirudhavireddy/Unconditional_Diffusion"
RUN_DIR="${PROJECT_DIR}/runs/temp_no_era5_prior_ddp"
LOG_FILE="${RUN_DIR}/train.log"
PYTHON_BIN="/home/scdlds_anirudhavireddy/.conda/envs/diffusion/bin/python"

mkdir -p "${RUN_DIR}"
exec >> "${LOG_FILE}" 2>&1

cd "${PROJECT_DIR}"

echo "=== No-ERA5 AORC temperature prior DDP job ==="
date
hostname

export CUDA_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=4
export NCCL_DEBUG=WARN
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

nvidia-smi

echo "Running stats precheck..."
"${PYTHON_BIN}" compute_stats_temp.py
echo "Starting torchrun..."
"${PYTHON_BIN}" -m torch.distributed.run \
  --standalone \
  --nproc_per_node=2 \
  train_ddp.py

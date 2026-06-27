#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${1:-0}"
PROJECT_DIR="/Datastorage/scdlds_anirudhavireddy/Unconditional_Diffusion"
PYTHON_BIN="/home/scdlds_anirudhavireddy/.conda/envs/diffusion/bin/python"
RUN_DIR="${PROJECT_DIR}/runs/tune_temp_anomaly_128_ema_probe"
CLIM_FILE="${PROJECT_DIR}/runs/temp_anomaly_climatology_v1/linear_temp_climatology_v1.npz"
LOG_FILE="${RUN_DIR}/train.log"

mkdir -p "${RUN_DIR}"
cd "${PROJECT_DIR}"

if [[ ! -f "${CLIM_FILE}" ]]; then
  echo "Missing climatology file: ${CLIM_FILE}"
  echo "Run ./run_fit_linear_climatology.sh first."
  exit 1
fi

exec >> "${LOG_FILE}" 2>&1

echo "=== 128x128 AORC anomaly + EMA probe ==="
date
hostname
nvidia-smi

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export OMP_NUM_THREADS=4
export NCCL_DEBUG=WARN
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

"${PYTHON_BIN}" -m torch.distributed.run \
  --standalone \
  --nproc_per_node=1 \
  train_ddp.py \
  --output_dir "${RUN_DIR}" \
  --patch_size 128 \
  --index_stride 64 \
  --index_cache_version 2 \
  --target_mode linear_anomaly \
  --linear_climatology_file "${CLIM_FILE}" \
  --base_ch 64 \
  --batch_size 128 \
  --grad_accum_steps 1 \
  --lr 1.0e-4 \
  --weight_decay 1.0e-4 \
  --num_epochs 30 \
  --max_steps 30000 \
  --warmup_steps 1500 \
  --cosine_lr \
  --max_patches 150000 \
  --max_val_patches 5000 \
  --num_workers 6 \
  --val_every 2 \
  --save_every 2 \
  --ema_decay 0.9995

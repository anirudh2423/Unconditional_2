#!/usr/bin/env bash
set -euo pipefail

TRAIN_GPU="${1:-0}"
PLOT_GPU="${2:-${TRAIN_GPU}}"

PROJECT_DIR="/Datastorage/scdlds_anirudhavireddy/Unconditional_2"
SOURCE_CLIM="/Datastorage/scdlds_anirudhavireddy/Unconditional_Diffusion/runs/temp_anomaly_climatology_v1/linear_temp_climatology_v1.npz"
PYTHON_BIN="/home/scdlds_anirudhavireddy/.conda/envs/diffusion/bin/python"
RUN_DIR="${PROJECT_DIR}/runs/temp_anomaly_256_1gpu_36h"
CLIM_DIR="${PROJECT_DIR}/runs/temp_anomaly_climatology_v1"
CLIM_FILE="${CLIM_DIR}/linear_temp_climatology_v1.npz"
LOG_FILE="${RUN_DIR}/train.log"
WATCHER_LOG="${RUN_DIR}/plot_watcher_launcher.log"

mkdir -p "${RUN_DIR}" "${CLIM_DIR}" "${PROJECT_DIR}/Plots/temp_anomaly_256_1gpu_36h"
cd "${PROJECT_DIR}"

if [[ ! -f "${CLIM_FILE}" ]]; then
  if [[ -f "${SOURCE_CLIM}" ]]; then
    cp "${SOURCE_CLIM}" "${CLIM_FILE}"
  else
    echo "Missing climatology file and source copy: ${SOURCE_CLIM}" >&2
    echo "Run ./run_fit_linear_climatology.sh first." >&2
    exit 1
  fi
fi

exec >> "${LOG_FILE}" 2>&1

echo "=== 36h 1-GPU 256x256 anomaly + EMA run ==="
date
hostname
echo "TRAIN_GPU=${TRAIN_GPU}"
echo "PLOT_GPU=${PLOT_GPU}"
echo "RUN_DIR=${RUN_DIR}"
echo "CLIM_FILE=${CLIM_FILE}"
nvidia-smi

echo "Starting plot watcher..."
setsid bash -lc "cd '${PROJECT_DIR}' && ./watch_and_plot_every_10k.sh '${PLOT_GPU}' 150000 10000" \
  > "${WATCHER_LOG}" 2>&1 &
echo "plot watcher launcher pid=$!"

export CUDA_VISIBLE_DEVICES="${TRAIN_GPU}"
export OMP_NUM_THREADS=4
export NCCL_DEBUG=WARN
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

"${PYTHON_BIN}" -m torch.distributed.run \
  --standalone \
  --nproc_per_node=1 \
  train_ddp.py \
  --output_dir "${RUN_DIR}" \
  --patch_size 256 \
  --index_stride 128 \
  --index_cache_version 3 \
  --target_mode linear_anomaly \
  --linear_climatology_file "${CLIM_FILE}" \
  --base_ch 64 \
  --batch_size 48 \
  --grad_accum_steps 1 \
  --lr 7.5e-5 \
  --weight_decay 1.0e-4 \
  --num_epochs 999 \
  --max_steps 150000 \
  --warmup_steps 5000 \
  --cosine_lr \
  --max_patches 1000000 \
  --max_val_patches 20000 \
  --num_workers 6 \
  --val_every 1 \
  --save_every 1 \
  --save_steps 10000 \
  --ema_decay 0.9997

echo "Training completed."
date

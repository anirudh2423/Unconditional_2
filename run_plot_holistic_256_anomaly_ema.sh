#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${1:-0}"
PROJECT_DIR="/Datastorage/scdlds_anirudhavireddy/Unconditional_Diffusion"
PYTHON_BIN="/home/scdlds_anirudhavireddy/.conda/envs/diffusion/bin/python"
RUN_DIR="${PROJECT_DIR}/runs/tune_temp_anomaly_256_ema_holistic"
CLIM_FILE="${PROJECT_DIR}/runs/temp_anomaly_climatology_v1/linear_temp_climatology_v1.npz"
CKPT="${RUN_DIR}/last.pt"
OUT_DIR="${PROJECT_DIR}/Plots/tune_temp_anomaly_256_ema_holistic"

cd "${PROJECT_DIR}"

if [[ ! -f "${CKPT}" ]]; then
  echo "Missing checkpoint: ${CKPT}"
  exit 1
fi

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

"${PYTHON_BIN}" make_temperature_plots.py \
  --checkpoint "${CKPT}" \
  --output-dir-for-run "${RUN_DIR}" \
  --patch-size 256 \
  --index-stride 128 \
  --index-cache-version 2 \
  --target-mode linear_anomaly \
  --linear-climatology-file "${CLIM_FILE}" \
  --use-ema \
  --num-samples 64 \
  --ensemble-size 64 \
  --ensemble-batch-size 8 \
  --out-dir "${OUT_DIR}"

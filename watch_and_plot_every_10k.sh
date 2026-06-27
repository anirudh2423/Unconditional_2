#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/Datastorage/scdlds_anirudhavireddy/Unconditional_2"
PYTHON_BIN="/home/scdlds_anirudhavireddy/.conda/envs/diffusion/bin/python"
RUN_DIR="${PROJECT_DIR}/runs/temp_anomaly_256_1gpu_36h"
CLIM_FILE="${PROJECT_DIR}/runs/temp_anomaly_climatology_v1/linear_temp_climatology_v1.npz"
PLOT_ROOT="${PROJECT_DIR}/Plots/temp_anomaly_256_1gpu_36h"
GPU_ID="${1:-0}"
MAX_STEPS="${2:-150000}"
STEP_INTERVAL="${3:-10000}"
LOG_FILE="${RUN_DIR}/plot_watcher.log"

mkdir -p "${RUN_DIR}" "${PLOT_ROOT}"
cd "${PROJECT_DIR}"

exec >> "${LOG_FILE}" 2>&1

echo "=== Plot watcher ==="
date
echo "RUN_DIR=${RUN_DIR}"
echo "PLOT_ROOT=${PLOT_ROOT}"
echo "GPU_ID=${GPU_ID}"
echo "MAX_STEPS=${MAX_STEPS}"
echo "STEP_INTERVAL=${STEP_INTERVAL}"

for step in $(seq "${STEP_INTERVAL}" "${STEP_INTERVAL}" "${MAX_STEPS}"); do
  ckpt="${RUN_DIR}/ckpt_step$(printf '%06d' "${step}").pt"
  done_file="${PLOT_ROOT}/step_$(printf '%06d' "${step}")/.done"

  if [[ -f "${done_file}" ]]; then
    echo "step ${step}: plots already done"
    continue
  fi

  echo "step ${step}: waiting for ${ckpt}"
  until [[ -f "${ckpt}" ]]; do
    sleep 120
  done
  sleep 10

  out_dir="${PLOT_ROOT}/step_$(printf '%06d' "${step}")"
  mkdir -p "${out_dir}"
  echo "step ${step}: plotting -> ${out_dir}"
  date

  CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" make_temperature_plots.py \
    --checkpoint "${ckpt}" \
    --output-dir-for-run "${RUN_DIR}" \
    --patch-size 256 \
    --index-stride 128 \
    --index-cache-version 3 \
    --target-mode linear_anomaly \
    --linear-climatology-file "${CLIM_FILE}" \
    --use-ema \
    --num-samples "${PLOT_NUM_SAMPLES:-16}" \
    --ensemble-size "${PLOT_ENSEMBLE_SIZE:-16}" \
    --ensemble-batch-size 1 \
    --out-dir "${out_dir}"

  date > "${done_file}"
  echo "step ${step}: done"
done

echo "Plot watcher completed."
date

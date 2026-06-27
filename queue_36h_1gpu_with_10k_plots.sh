#!/usr/bin/env bash
set -euo pipefail

TRAIN_GPU="${1:-0}"
PLOT_GPU="${2:-${TRAIN_GPU}}"
MIN_FREE_MB="${3:-70000}"

PROJECT_DIR="/Datastorage/scdlds_anirudhavireddy/Unconditional_2"
RUN_DIR="${PROJECT_DIR}/runs/temp_anomaly_256_1gpu_36h"
QUEUE_LOG="${RUN_DIR}/queue.log"

mkdir -p "${RUN_DIR}"
cd "${PROJECT_DIR}"

exec >> "${QUEUE_LOG}" 2>&1

echo "=== Queue 36h 1-GPU run ==="
date
echo "TRAIN_GPU=${TRAIN_GPU}"
echo "PLOT_GPU=${PLOT_GPU}"
echo "MIN_FREE_MB=${MIN_FREE_MB}"

while true; do
  line=$(nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits -i "${TRAIN_GPU}")
  free_mb=$(echo "${line}" | awk -F',' '{gsub(/ /, "", $1); print $1}')
  util=$(echo "${line}" | awk -F',' '{gsub(/ /, "", $2); print $2}')
  echo "$(date '+%F %T') gpu=${TRAIN_GPU} free_mb=${free_mb} util=${util}"
  if [[ "${free_mb}" -ge "${MIN_FREE_MB}" ]]; then
    echo "GPU memory threshold met; starting run."
    break
  fi
  sleep 300
done

exec ./run_36h_1gpu_with_10k_plots.sh "${TRAIN_GPU}" "${PLOT_GPU}"

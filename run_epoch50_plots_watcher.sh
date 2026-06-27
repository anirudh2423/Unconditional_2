#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/Datastorage/scdlds_anirudhavireddy/Unconditional_Diffusion"
RUN_DIR="${PROJECT_DIR}/runs/temp_no_era5_prior_ddp"
CKPT="${RUN_DIR}/ckpt_epoch049.pt"
OUT_DIR="${PROJECT_DIR}/Plots/no_era5_epoch050_ensemble_64"
LOG_FILE="${RUN_DIR}/epoch50_plots.log"
PYTHON_BIN="/home/scdlds_anirudhavireddy/.conda/envs/diffusion/bin/python"

mkdir -p "${RUN_DIR}" "${OUT_DIR}"
exec >> "${LOG_FILE}" 2>&1

echo "=== epoch-50 plotting watcher ==="
date
echo "Waiting for ${CKPT}"

while [[ ! -f "${CKPT}" ]]; do
  sleep 60
done

echo "Checkpoint appeared; waiting for file size to stabilize..."
while true; do
  size_a=$(stat -c '%s' "${CKPT}")
  sleep 60
  size_b=$(stat -c '%s' "${CKPT}")
  if [[ "${size_a}" == "${size_b}" && "${size_b}" -gt 100000000 ]]; then
    break
  fi
done

echo "Checkpoint stable: ${CKPT} (${size_b} bytes)"
date

cd "${PROJECT_DIR}"

# Use one visible GPU and a smaller eval microbatch so the independent plotting
# job does not need to stop the ongoing two-GPU training run.
export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

"${PYTHON_BIN}" make_temperature_plots.py \
  --checkpoint "${CKPT}" \
  --out-dir "${OUT_DIR}" \
  --num-samples 4 \
  --ensemble-size 64 \
  --ensemble-batch-size 1

echo "Epoch-50 plots complete -> ${OUT_DIR}"
date

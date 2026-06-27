#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/Datastorage/scdlds_anirudhavireddy/Unconditional_Diffusion"
PYTHON_BIN="/home/scdlds_anirudhavireddy/.conda/envs/diffusion/bin/python"
OUT_DIR="${PROJECT_DIR}/runs/temp_anomaly_climatology_v1"
LOG_FILE="${OUT_DIR}/fit_linear_climatology.log"

mkdir -p "${OUT_DIR}"
cd "${PROJECT_DIR}"

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "=== Fit linear AORC temperature climatology ==="
date

"${PYTHON_BIN}" compute_linear_temp_climatology.py \
  --output "${OUT_DIR}/linear_temp_climatology_v1.npz" \
  --index-output-dir "${PROJECT_DIR}/runs/temp_no_era5_prior_ddp" \
  --patch-size 256 \
  --index-stride 128 \
  --index-cache-version 1 \
  --max-index-patches 50000 \
  --fit-patches 6000 \
  --points-per-patch 96 \
  --ridge 1.0e-3

echo "Done."

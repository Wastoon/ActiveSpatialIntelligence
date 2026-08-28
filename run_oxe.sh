#!/bin/bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

RAW_DIR="${RAW_DIR:?Set RAW_DIR to an OXE TFRecord directory, e.g. /path/to/bridge/0.1.0}"
OUT_DIR="${OUT_DIR:-assets/h5_data}"
MAX_EPISODES="${MAX_EPISODES:-1}"
PYTHON_BIN="${PYTHON_BIN:-python}"

"${PYTHON_BIN}" data_pipeline/process_oxe.py \
  --raw_dir "${RAW_DIR}" \
  --out_dir "${OUT_DIR}" \
  --save_internal_result \
  --max_episodes "${MAX_EPISODES}"

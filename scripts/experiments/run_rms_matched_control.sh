#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-0.5B-Instruct}"
SEEDS="${SEEDS:-0 1 2 3 4}"
OPTIMIZERS="${OPTIMIZERS:-adamw_1e-6 muon_3e-5 muon_rms_1e-6}"

export VERL_LOG_APPLIED_UPDATE_RMS="${VERL_LOG_APPLIED_UPDATE_RMS:-1}"
export VERL_LOG_OPTIMIZER_TIMING="${VERL_LOG_OPTIMIZER_TIMING:-1}"
export VERL_INSTRUMENT_ADAMW="${VERL_INSTRUMENT_ADAMW:-1}"

for seed in $SEEDS; do
  for optimizer in $OPTIMIZERS; do
    exp="muonrl_qwen05_gigpo_rms_control_${optimizer}_seed${seed}"
    muonrl_run_alfworld "$exp" gigpo "$optimizer" "$seed" "$MODEL_PATH"
  done
done

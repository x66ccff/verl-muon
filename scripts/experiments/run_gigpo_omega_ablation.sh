#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-0.5B-Instruct}"
SEEDS="${SEEDS:-0 1 2 3 4}"
OPTIMIZERS="${OPTIMIZERS:-adamw_1e-6 muon_3e-5}"
OMEGAS="${OMEGAS:-1.0 0.0}"

for seed in $SEEDS; do
  for omega in $OMEGAS; do
    for optimizer in $OPTIMIZERS; do
      exp="muonrl_qwen05_gigpo_omega${omega}_${optimizer}_seed${seed}"
      muonrl_run_alfworld "$exp" gigpo "$optimizer" "$seed" "$MODEL_PATH" \
        "algorithm.gigpo.step_advantage_w=$omega"
    done
  done
done

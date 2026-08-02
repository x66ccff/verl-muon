#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-0.5B-Instruct}"
SEEDS="${SEEDS:-0 1 2 3 4}"
OPTIMIZERS="${OPTIMIZERS:-adamw_1e-6 muon_1e-5 muon_3e-5}"

for seed in $SEEDS; do
  for optimizer in $OPTIMIZERS; do
    exp="muonrl_webshop_gigpo_${optimizer}_seed${seed}"
    muonrl_run_webshop "$exp" "$optimizer" "$seed" "$MODEL_PATH"
  done
done

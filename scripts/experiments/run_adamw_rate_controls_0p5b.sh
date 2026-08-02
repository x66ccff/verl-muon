#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-0.5B-Instruct}"
SEEDS="${SEEDS:-0 1 2 3 4}"
GIGPO_RATES="${GIGPO_RATES:-adamw_1e-6 adamw_3e-6 adamw_5e-6 adamw_1e-5 adamw_3e-5}"
GRPO_RATES="${GRPO_RATES:-adamw_1e-6 adamw_3e-6 adamw_5e-6 adamw_1e-5}"

for seed in $SEEDS; do
  for optimizer in $GIGPO_RATES; do
    exp="muonrl_qwen05_gigpo_${optimizer}_seed${seed}"
    muonrl_run_alfworld "$exp" gigpo "$optimizer" "$seed" "$MODEL_PATH"
  done
  for optimizer in $GRPO_RATES; do
    exp="muonrl_qwen05_grpo_${optimizer}_seed${seed}"
    muonrl_run_alfworld "$exp" grpo "$optimizer" "$seed" "$MODEL_PATH"
  done
done

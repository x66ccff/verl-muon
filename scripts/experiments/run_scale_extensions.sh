#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

SEEDS="${SEEDS:-0 1 2 3 4}"
OPTIMIZERS="${OPTIMIZERS:-adamw_1e-6 muon_1e-5 muon_3e-5}"

for seed in $SEEDS; do
  for estimator in grpo gigpo graphgpo; do
    for optimizer in $OPTIMIZERS; do
      exp="muonrl_qwen15_${estimator}_${optimizer}_seed${seed}"
      if [[ "$optimizer" == adamw_* ]]; then
        VERL_INSTRUMENT_ADAMW="${VERL_INSTRUMENT_ADAMW:-1}" \
          MUON_RL_GPU_MEMORY_UTILIZATION="${MUON_RL_GPU_MEMORY_UTILIZATION:-0.60}" \
          muonrl_run_alfworld "$exp" "$estimator" "$optimizer" "$seed" "Qwen/Qwen2.5-1.5B-Instruct"
      else
        MUON_RL_GPU_MEMORY_UTILIZATION="${MUON_RL_GPU_MEMORY_UTILIZATION:-0.60}" \
          muonrl_run_alfworld "$exp" "$estimator" "$optimizer" "$seed" "Qwen/Qwen2.5-1.5B-Instruct"
      fi
    done
  done

  for estimator in gigpo graphgpo; do
    for optimizer in $OPTIMIZERS; do
      exp="muonrl_qwen3_${estimator}_${optimizer}_seed${seed}"
      MUON_RL_GPU_MEMORY_UTILIZATION="${MUON_RL_GPU_MEMORY_UTILIZATION:-0.60}" \
        muonrl_run_alfworld "$exp" "$estimator" "$optimizer" "$seed" "Qwen/Qwen2.5-3B-Instruct"
    done
  done

  MUON_RL_GPU_MEMORY_UTILIZATION="${MUON_RL_GPU_MEMORY_UTILIZATION:-0.60}" \
    muonrl_run_alfworld "muonrl_qwen3_graphgpo_adamw_3e-6_seed${seed}" \
      graphgpo adamw_3e-6 "$seed" "Qwen/Qwen2.5-3B-Instruct"
done

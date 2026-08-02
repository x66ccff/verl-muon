#!/usr/bin/env bash
set -euo pipefail

MUON_RL_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MUON_RL_REPO_ROOT="$(cd "$MUON_RL_SCRIPT_DIR/../.." && pwd)"

muonrl_setup_env() {
  cd "$MUON_RL_REPO_ROOT"

  export PATH="$HOME/.local/bin:$PATH"
  export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"
  export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
  export HF_HOME="${HF_HOME:-${HF_HOME_DIR:-$HOME/.cache/huggingface}}"
  export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
  export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-0}"
  export WANDB_MODE="${WANDB_MODE:-offline}"
  export PROJECT_NAME="${PROJECT_NAME:-muon-agent-rl}"
  export ENGINE="${ENGINE:-vllm}"
  export RAY_NUM_CPUS="${RAY_NUM_CPUS:-140}"
  export ALFWORLD_DATA="${ALFWORLD_DATA:-${ALFWORLD_DATA_DIR:-/path/to/alfworld_data}}"
  export WEBSHOP_ENV_PREFIX="${WEBSHOP_ENV_PREFIX:-/path/to/webshop_env}"

  export MUON_RL_DATA_DIR="${MUON_RL_DATA_DIR:-$HOME/data/muon-agent-rl}"
  export MUON_RL_LOG_DIR="${MUON_RL_LOG_DIR:-$MUON_RL_REPO_ROOT/logs/muon_rl}"
  export MUON_RL_CKPT_DIR="${MUON_RL_CKPT_DIR:-$MUON_RL_REPO_ROOT/checkpoints/muon_rl}"

  mkdir -p "$MUON_RL_LOG_DIR" "$MUON_RL_CKPT_DIR"
  unset RAY_ADDRESS
}

muonrl_prepare_text_data() {
  python3 -m examples.data_preprocess.prepare \
    --mode text \
    --local_dir "$MUON_RL_DATA_DIR" \
    --train_data_size "${MUON_RL_TRAIN_BATCH_SIZE:-16}" \
    --val_data_size "${MUON_RL_VAL_BATCH_SIZE:-128}"
}

muonrl_common_args() {
  local model_path="$1"
  cat <<ARGS
data.train_files=$MUON_RL_DATA_DIR/text/train.parquet
data.val_files=$MUON_RL_DATA_DIR/text/test.parquet
data.train_batch_size=${MUON_RL_TRAIN_BATCH_SIZE:-16}
data.val_batch_size=${MUON_RL_VAL_BATCH_SIZE:-128}
data.max_prompt_length=${MUON_RL_MAX_PROMPT_LENGTH:-2048}
data.max_response_length=${MUON_RL_MAX_RESPONSE_LENGTH:-512}
data.filter_overlong_prompts=True
data.truncation=error
data.return_raw_chat=True
actor_rollout_ref.model.path=$model_path
actor_rollout_ref.actor.optim.lr=1e-6
actor_rollout_ref.model.use_remove_padding=True
actor_rollout_ref.actor.ppo_mini_batch_size=${MUON_RL_PPO_MINI_BATCH_SIZE:-128}
actor_rollout_ref.actor.use_dynamic_bsz=True
actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${MUON_RL_MAX_TOKEN_LEN_PER_GPU:-32768}
actor_rollout_ref.actor.use_kl_loss=True
actor_rollout_ref.actor.kl_loss_coef=0.01
actor_rollout_ref.actor.kl_loss_type=low_var_kl
actor_rollout_ref.model.enable_gradient_checkpointing=True
actor_rollout_ref.actor.fsdp_config.param_offload=False
actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32
actor_rollout_ref.rollout.tensor_model_parallel_size=${MUON_RL_TENSOR_MODEL_PARALLEL_SIZE:-1}
actor_rollout_ref.rollout.name=$ENGINE
actor_rollout_ref.rollout.gpu_memory_utilization=${MUON_RL_GPU_MEMORY_UTILIZATION:-0.85}
actor_rollout_ref.rollout.enable_chunked_prefill=True
actor_rollout_ref.rollout.enforce_eager=False
actor_rollout_ref.rollout.free_cache_engine=False
actor_rollout_ref.rollout.val_kwargs.temperature=0.4
actor_rollout_ref.rollout.val_kwargs.do_sample=True
actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32
actor_rollout_ref.ref.fsdp_config.param_offload=True
actor_rollout_ref.actor.use_invalid_action_penalty=True
actor_rollout_ref.actor.invalid_action_penalty_coef=0.01
algorithm.use_kl_in_reward=False
env.env_name=alfworld/AlfredTWEnv
env.history_length=2
env.max_steps=50
env.rollout.n=${MUON_RL_GROUP_SIZE:-8}
env.resources_per_worker.num_cpus=${MUON_RL_CPUS_PER_ENV_WORKER:-0.1}
trainer.logger=${MUON_RL_LOGGERS:-[console]}
trainer.project_name=$PROJECT_NAME
trainer.n_gpus_per_node=${MUON_RL_GPUS_PER_NODE:-8}
trainer.nnodes=${MUON_RL_NNODES:-1}
trainer.save_freq=-1
trainer.test_freq=5
trainer.total_epochs=200
trainer.val_before_train=True
trainer.ray_wait_register_center_timeout=900
ray_init.num_cpus=$RAY_NUM_CPUS
ARGS
}

muonrl_algorithm_args() {
  local estimator="$1"
  case "$estimator" in
    grpo)
      printf '%s\n' "algorithm.adv_estimator=grpo"
      ;;
    gigpo)
      printf '%s\n' \
        "algorithm.adv_estimator=gigpo" \
        "algorithm.gamma=0.95" \
        "algorithm.gigpo.step_advantage_w=1.0" \
        "algorithm.gigpo.mode=mean_std_norm"
      ;;
    graphgpo)
      printf '%s\n' \
        "algorithm.adv_estimator=graphgpo" \
        "algorithm.gamma=0.10" \
        "algorithm.graphgpo.step_advantage_w=1.0" \
        "algorithm.graphgpo.episode_advantage_w=1.0" \
        "algorithm.graphgpo.mode=mean_std_norm" \
        "algorithm.graphgpo.normalize_distance=False"
      ;;
    *)
      echo "Unknown estimator: $estimator" >&2
      return 2
      ;;
  esac
}

muonrl_optimizer_args() {
  local optimizer="$1"
  case "$optimizer" in
    adamw_1e-6)
      printf '%s\n' \
        "actor_rollout_ref.actor.optim.type=adamw" \
        "actor_rollout_ref.actor.optim.lr=1e-6" \
        "critic.optim.type=adamw"
      ;;
    adamw_3e-6)
      printf '%s\n' \
        "actor_rollout_ref.actor.optim.type=adamw" \
        "actor_rollout_ref.actor.optim.lr=3e-6" \
        "critic.optim.type=adamw"
      ;;
    adamw_5e-6)
      printf '%s\n' \
        "actor_rollout_ref.actor.optim.type=adamw" \
        "actor_rollout_ref.actor.optim.lr=5e-6" \
        "critic.optim.type=adamw"
      ;;
    adamw_1e-5)
      printf '%s\n' \
        "actor_rollout_ref.actor.optim.type=adamw" \
        "actor_rollout_ref.actor.optim.lr=1e-5" \
        "critic.optim.type=adamw"
      ;;
    adamw_3e-5)
      printf '%s\n' \
        "actor_rollout_ref.actor.optim.type=adamw" \
        "actor_rollout_ref.actor.optim.lr=3e-5" \
        "critic.optim.type=adamw"
      ;;
    muon_1e-5)
      printf '%s\n' \
        "actor_rollout_ref.actor.optim.type=muon" \
        "actor_rollout_ref.actor.optim.lr=1e-6" \
        "actor_rollout_ref.actor.optim.muon_lr=1e-5" \
        "critic.optim.type=adam"
      ;;
    muon_3e-5)
      printf '%s\n' \
        "actor_rollout_ref.actor.optim.type=muon" \
        "actor_rollout_ref.actor.optim.lr=1e-6" \
        "actor_rollout_ref.actor.optim.muon_lr=3e-5" \
        "critic.optim.type=adam"
      ;;
    muon_rms_1e-6)
      printf '%s\n' \
        "actor_rollout_ref.actor.optim.type=muon" \
        "actor_rollout_ref.actor.optim.lr=1e-6" \
        "actor_rollout_ref.actor.optim.muon_lr=1e-6" \
        "actor_rollout_ref.actor.optim.muon_adjust_lr_fn=match_rms_adamw" \
        "critic.optim.type=adam"
      ;;
    *)
      echo "Unknown optimizer recipe: $optimizer" >&2
      return 2
      ;;
  esac
}

muonrl_entry_module() {
  local estimator="$1"
  if [[ "$estimator" == "graphgpo" ]]; then
    printf '%s\n' "recipe.GraphGPO.main_graphgpo"
  else
    printf '%s\n' "verl.trainer.main_ppo"
  fi
}

muonrl_run_alfworld() {
  local experiment_name="$1"
  local estimator="$2"
  local optimizer="$3"
  local seed="$4"
  local model_path="$5"
  shift 5

  muonrl_setup_env
  muonrl_prepare_text_data

  local entry
  entry="$(muonrl_entry_module "$estimator")"
  local log_file="$MUON_RL_LOG_DIR/${experiment_name}.log"

  echo "===== START $experiment_name $(date '+%F %T') =====" | tee -a "$MUON_RL_LOG_DIR/queue.log"
  set -x
  python3 -m "$entry" \
    $(muonrl_common_args "$model_path") \
    $(muonrl_algorithm_args "$estimator") \
    $(muonrl_optimizer_args "$optimizer") \
    "env.seed=$seed" \
    "trainer.experiment_name=$experiment_name" \
    "trainer.default_local_dir=$MUON_RL_CKPT_DIR/$experiment_name" \
    "$@" 2>&1 | tee "$log_file"
  local rc="${PIPESTATUS[0]}"
  set +x
  echo "===== END $experiment_name rc=$rc $(date '+%F %T') =====" | tee -a "$MUON_RL_LOG_DIR/queue.log"
  return "$rc"
}

muonrl_prepare_webshop_data() {
  local python_bin="$1"
  local webshop_data_dir="${WEBSHOP_DATA_DIR:-$HOME/data/webshop_matched}"
  if [[ -s "$webshop_data_dir/text/train.parquet" && -s "$webshop_data_dir/text/test.parquet" ]]; then
    return
  fi
  "$python_bin" -m examples.data_preprocess.prepare \
    --mode text \
    --local_dir "$webshop_data_dir" \
    --train_data_size 16 \
    --val_data_size 128
}

muonrl_webshop_common_args() {
  local model_path="$1"
  local webshop_data_dir="${WEBSHOP_DATA_DIR:-$HOME/data/webshop_matched}"
  local webshop_env_prefix="${WEBSHOP_ENV_PREFIX:-/path/to/webshop_env}"
  local pythonpath="$MUON_RL_REPO_ROOT:$MUON_RL_REPO_ROOT/agent_system/environments/env_package/webshop/webshop:${PYTHONPATH:-}"
  cat <<ARGS
data.train_files=$webshop_data_dir/text/train.parquet
data.val_files=$webshop_data_dir/text/test.parquet
data.train_batch_size=16
data.val_batch_size=128
data.max_prompt_length=2048
data.max_response_length=512
data.filter_overlong_prompts=True
data.truncation=error
data.return_raw_chat=True
actor_rollout_ref.model.path=$model_path
actor_rollout_ref.actor.optim.lr=1e-6
actor_rollout_ref.model.use_remove_padding=True
actor_rollout_ref.actor.ppo_mini_batch_size=128
actor_rollout_ref.actor.use_dynamic_bsz=True
actor_rollout_ref.actor.ppo_max_token_len_per_gpu=32768
actor_rollout_ref.actor.use_kl_loss=True
actor_rollout_ref.actor.kl_loss_coef=0.01
actor_rollout_ref.actor.kl_loss_type=low_var_kl
actor_rollout_ref.model.enable_gradient_checkpointing=True
actor_rollout_ref.actor.fsdp_config.param_offload=False
actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32
actor_rollout_ref.rollout.dtype=bfloat16
actor_rollout_ref.rollout.tensor_model_parallel_size=1
actor_rollout_ref.rollout.name=$ENGINE
actor_rollout_ref.rollout.gpu_memory_utilization=${MUON_RL_GPU_MEMORY_UTILIZATION:-0.85}
actor_rollout_ref.rollout.enable_chunked_prefill=True
actor_rollout_ref.rollout.enforce_eager=False
actor_rollout_ref.rollout.free_cache_engine=False
actor_rollout_ref.rollout.val_kwargs.temperature=0.4
actor_rollout_ref.rollout.val_kwargs.do_sample=True
actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32
actor_rollout_ref.ref.fsdp_config.param_offload=True
actor_rollout_ref.actor.use_invalid_action_penalty=True
actor_rollout_ref.actor.invalid_action_penalty_coef=0.1
algorithm.adv_estimator=gigpo
algorithm.use_kl_in_reward=False
algorithm.gamma=0.95
algorithm.gigpo.step_advantage_w=1.0
algorithm.gigpo.mode=mean_std_norm
env.env_name=Webshop
env.seed=0
env.max_steps=15
env.rollout.n=8
env.resources_per_worker.num_cpus=0.05
env.webshop.use_small=True
env.webshop.human_goals=False
trainer.critic_warmup=0
trainer.logger=${MUON_RL_LOGGERS:-[console]}
trainer.project_name=$PROJECT_NAME
trainer.n_gpus_per_node=${MUON_RL_GPUS_PER_NODE:-8}
trainer.nnodes=${MUON_RL_NNODES:-1}
trainer.save_freq=-1
trainer.test_freq=5
trainer.total_epochs=200
trainer.val_before_train=True
trainer.ray_wait_register_center_timeout=900
ray_init.num_cpus=${RAY_NUM_CPUS:-32}
+ray_init.include_dashboard=False
+ray_init.runtime_env.env_vars.JAVA_HOME=$webshop_env_prefix
+ray_init.runtime_env.env_vars.PATH=$webshop_env_prefix/bin:$PATH
+ray_init.runtime_env.env_vars.PYTHONPATH=$pythonpath
+ray_init.runtime_env.env_vars.PYTHONNOUSERSITE=1
+ray_init.runtime_env.env_vars.HOME=$HOME
+ray_init.runtime_env.env_vars.WANDB_MODE=$WANDB_MODE
ARGS
}

muonrl_run_webshop() {
  local experiment_name="$1"
  local optimizer="$2"
  local seed="$3"
  local model_path="$4"
  shift 4

  muonrl_setup_env
  local webshop_env_prefix="${WEBSHOP_ENV_PREFIX:-/path/to/webshop_env}"
  local python_bin="${PYTHON_BIN:-$webshop_env_prefix/bin/python}"
  if [[ ! -x "$python_bin" ]]; then
    python_bin="${PYTHON_BIN:-python3}"
  fi

  export JAVA_HOME="$webshop_env_prefix"
  export PYTHONPATH="$MUON_RL_REPO_ROOT:$MUON_RL_REPO_ROOT/agent_system/environments/env_package/webshop/webshop:${PYTHONPATH:-}"
  export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

  muonrl_prepare_webshop_data "$python_bin"

  local log_file="$MUON_RL_LOG_DIR/${experiment_name}.log"
  echo "===== WEBSHOP START $experiment_name $(date '+%F %T') =====" | tee -a "$MUON_RL_LOG_DIR/queue.log"
  set -x
  "$python_bin" -m verl.trainer.main_ppo \
    $(muonrl_webshop_common_args "$model_path") \
    $(muonrl_optimizer_args "$optimizer") \
    "env.seed=$seed" \
    "trainer.experiment_name=$experiment_name" \
    "trainer.default_local_dir=$MUON_RL_CKPT_DIR/$experiment_name" \
    "$@" 2>&1 | tee "$log_file"
  local rc="${PIPESTATUS[0]}"
  set +x
  echo "===== WEBSHOP END $experiment_name rc=$rc $(date '+%F %T') =====" | tee -a "$MUON_RL_LOG_DIR/queue.log"
  return "$rc"
}

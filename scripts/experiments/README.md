# Experiment Launch Scripts

This directory is the recommended entry point for the supplementary code. The
scripts normalize default launch parameters to the paper setup without changing
the optimizer, loss, rollout, or environment logic.

## Scripts

- `run_0p5b_alfworld_main.sh`: main 0.5B ALFWorld GRPO/GiGPO/GraphGPO optimizer
  comparisons.
- `run_adamw_rate_controls_0p5b.sh`: AdamW rate controls for GiGPO and GRPO;
  the `3e-5` stress setting is GiGPO-only.
- `run_scale_extensions.sh`: 1.5B and 3B scale extensions.
- `run_gigpo_omega_ablation.sh`: GiGPO `omega=1` versus `omega=0` factorial.
- `run_rms_matched_control.sh`: fan-in Muon versus RMS-matched Muon control.
- `run_webshop_transfer.sh`: WebShop transfer case using the same normalized
  paper launcher helpers.

## Common Overrides

Examples:

```bash
SEEDS="0" bash scripts/experiments/run_0p5b_alfworld_main.sh
SEEDS="0 1" OPTIMIZERS="adamw_1e-6 muon_3e-5" bash scripts/experiments/run_0p5b_alfworld_main.sh
MUON_RL_LOG_DIR=/tmp/muonrl_logs bash scripts/experiments/run_rms_matched_control.sh
MUON_RL_LOGGERS='[console,wandb]' WANDB_MODE=online bash scripts/experiments/run_0p5b_alfworld_main.sh
```

The shared defaults live in `common.sh`.

The RMS control enables AdamW instrumentation for applied-update RMS and
optimizer timing. The 1.5B scale launcher enables the same numerically
equivalent AdamW instrumentation for the matched online diagnostics.

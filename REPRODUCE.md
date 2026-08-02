# Reproduction Map

Use the scripts in `scripts/experiments/` for paper-aligned launches. Each
script accepts environment overrides such as `SEEDS`, `MODEL_PATH`,
`MUON_RL_DATA_DIR`, `MUON_RL_LOG_DIR`, and `MUON_RL_CKPT_DIR`.

## Main 0.5B ALFWorld Optimizer Comparisons

Paper scope: GRPO, GiGPO, and GraphGPO at Qwen2.5-0.5B-Instruct, AdamW
`1e-6` baseline, Muon `1e-5`, and Muon `3e-5`.

```bash
bash scripts/experiments/run_0p5b_alfworld_main.sh
```

Default seeds are `0 1 2 3 4`.

## AdamW Learning-Rate Controls

Paper scope: GiGPO and GRPO AdamW rates for Appendix E.1.

```bash
bash scripts/experiments/run_adamw_rate_controls_0p5b.sh
```

Default GiGPO AdamW rates are `1e-6`, `3e-6`, `5e-6`, `1e-5`, and `3e-5`.
Default GRPO AdamW rates are `1e-6`, `3e-6`, `5e-6`, and `1e-5`; the
`3e-5` stress setting is GiGPO-only in Appendix E.1.

## Scale Extensions

Paper scope: Qwen2.5-1.5B across GRPO/GiGPO/GraphGPO and Qwen2.5-3B across
GiGPO/GraphGPO. The script also includes the tuned AdamW `3e-6` 3B GraphGPO
control used in the boundary-case table.

```bash
bash scripts/experiments/run_scale_extensions.sh
```

## GiGPO Credit-Control Ablation

Paper scope: `omega=1` versus `omega=0` under GiGPO, with AdamW and high-rate
Muon.

```bash
bash scripts/experiments/run_gigpo_omega_ablation.sh
```

## RMS-Matched Muon Control

Paper scope: full-budget RMS-matched control and optimizer diagnostics.

```bash
bash scripts/experiments/run_rms_matched_control.sh
```

This script enables:

```bash
export VERL_LOG_APPLIED_UPDATE_RMS=1
export VERL_LOG_OPTIMIZER_TIMING=1
export VERL_INSTRUMENT_ADAMW=1
```

## WebShop Transfer Case

Paper scope: matched 0.5B GiGPO optimizer comparison on WebShop.

The WebShop launcher uses a 15-step environment horizon and invalid-action
penalty coefficient `0.1`; the corresponding ALFWorld defaults are 50 and
`0.01`.

```bash
bash scripts/experiments/run_webshop_transfer.sh
```

Set `WEBSHOP_ENV_PREFIX` and `WEBSHOP_DATA_DIR` first if they differ from the
documented local paths.

## Notes On Results

The scripts define the training configurations used for the paper. This package
does not include model checkpoints, experiment-tracking histories, environment
assets, or run logs. Re-running requires the corresponding environment assets
and GPU capacity.

Given exported validation scalar curves, the reported late-window and AUC
summaries can be recomputed with `analysis/aggregate_metrics.py`; the
metric definitions are documented in `METRICS.md`.

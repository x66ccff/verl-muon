# verl-muon: When Does Muon Help Agentic Reinforcement Learning?

[![arXiv](https://img.shields.io/badge/arXiv-2607.16169-b31b1b.svg)](https://arxiv.org/abs/2607.16169)

This repository contains the official implementation and experiment code for
["When Does Muon Help Agentic Reinforcement Learning?"](https://arxiv.org/abs/2607.16169).
It is based on a veRL/HybridFlow-style agent-training stack with ALFWorld and
WebShop environments, plus a local Muon optimizer fallback for matrix
parameters.

## Muon Across Scales and Objectives

[![Figure 4: validation success across model scales and objectives](assets/figure-4-muon-scale-comparison.png)](https://arxiv.org/abs/2607.16169)

*Figure 4. Configuration-matched comparisons across model scales and objectives.
Muon reaches strong validation success earlier in several settings, while the
margin narrows as performance approaches saturation.*

## What To Read First

- `REPRODUCE.md`: maps paper figures/tables to launch scripts.
- `INSTALL.md`: gives the reference Python and pip environment.
- `THIRD_PARTY_NOTICES.md`: records included third-party source and external
  environment dependencies.
- `METRICS.md`: defines the paper metric aggregation from validation curves.
- `analysis/aggregate_metrics.py`: recomputes late-window and AUC
  summaries from exported scalar CSV files.
- `scripts/experiments/`: launch scripts with paper-aligned
  defaults.
- `verl/utils/optim.py`: Muon + AdamW fallback implementation.
- `verl/workers/fsdp_workers.py`: FSDP handling for full 2D matrix updates.
- `gigpo/core_gigpo.py` and `recipe/GraphGPO/`: credit-assignment objectives.

The recommended entry points are in `scripts/experiments/`.

## Default Paper Settings

The normalized paper scripts use these defaults unless overridden by environment
variables or Hydra arguments:

```text
model: Qwen/Qwen2.5-0.5B-Instruct for main 0.5B experiments
train batch / validation batch: 16 / 128
group size: 8
max prompt / response length: 2048 / 512
history length: 2
max environment steps: 50 (ALFWorld), 15 (WebShop)
invalid-action penalty: 0.01 (ALFWorld), 0.1 (WebShop)
training horizon / evaluation cadence: 200 updates / every 5 updates
policy KL loss: enabled, low_var_kl, coefficient 0.01
AdamW baseline and fallback lr: 1e-6
Muon lrs: 1e-5 and 3e-5
Muon momentum / Nesterov / Newton-Schulz steps: 0.95 / true / 5
hardware default: 8 GPUs on 1 node
```

## Required Local Paths

Install the Python environment first by following `INSTALL.md`.

Set these before running:

```bash
export ALFWORLD_DATA=/path/to/alfworld_data
export HF_HOME=$HOME/.cache/huggingface
export WANDB_MODE=offline
```

For WebShop transfer runs:

```bash
export WEBSHOP_ENV_PREFIX=/path/to/webshop_env
export WEBSHOP_DATA_DIR=$HOME/data/webshop_matched
```

The defaults use public model IDs, configurable local paths, and console/offline
logging. To enable Weights & Biases logging, launch with
`MUON_RL_LOGGERS='[console,wandb]'` and set `WANDB_MODE=online`.

## Static Validation

From the repository root:

```bash
python3 -m compileall -q .
find scripts -name '*.sh' -print0 | xargs -0 -n1 bash -n
python3 analysis/aggregate_metrics.py --help
```

These checks validate Python and shell syntax. Full experiment runs require the
GPU environment, model cache, and environment assets described above.

## Acknowledgements

This repository builds on [verl](https://github.com/verl-project/verl) and
[verl-agent](https://github.com/langfengQ/verl-agent). It also uses the official
implementations of [GiGPO](https://arxiv.org/abs/2505.10978)
([code](https://github.com/langfengQ/verl-agent)) and
[GraphGPO](https://arxiv.org/abs/2605.26684)
([code](https://github.com/langfengQ/verl-agent/tree/master/recipe/GraphGPO)).
We sincerely thank their authors and contributors for making these codebases
and methods publicly available.

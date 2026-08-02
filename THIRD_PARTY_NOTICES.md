# Third-Party Notices

This package includes paper-specific launchers, optimizer changes, credit
assignment code, and wrappers around public RL environments and training
infrastructure.

## Included Source Components

- The `verl/` package is derived from the Apache-2.0-licensed
  [verl](https://github.com/verl-project/verl) training stack.
- The agent training, GiGPO, and GraphGPO components are derived from the
  Apache-2.0-licensed [verl-agent](https://github.com/langfengQ/verl-agent)
  repository. The upstream attribution notice is retained in `Notice.txt`.
- The WebShop environment source is included under
  `agent_system/environments/env_package/webshop/webshop/`. Its license is
  retained at
  `agent_system/environments/env_package/webshop/webshop/LICENSE.md`.

## External Dependencies

- ALFWorld is not redistributed in this archive. Install it with `pip install
  alfworld` and download its public assets with `alfworld-download -f`, as
  described in `agent_system/environments/README.md`.
- Model checkpoints and environment assets are not included. The launch scripts
  use public model identifiers and configurable local paths.

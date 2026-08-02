# Environment Setup

The supplementary package includes the two environments used in the paper:
ALFWorld and WebShop. Other environment adapters from the development codebase
are omitted so the artifact stays focused on the reported experiments.

## ALFWorld

Install the common Python dependencies from the package root:

```bash
pip install -r requirements.txt
```

Download the ALFWorld task files:

```bash
alfworld-download -f
```

The paper-aligned launch scripts set the ALFWorld rollout horizon to 50
environment steps.

## WebShop

WebShop uses a separate environment with Python 3.10:

```bash
conda create -n muon-agent-webshop python=3.10 -y
conda activate muon-agent-webshop
pip install -r requirements.txt
```

Install the WebShop package:

```bash
cd ./agent_system/environments/env_package/webshop/webshop
./setup.sh -d all
```

If the Google Drive download helper fails, follow the WebShop setup script's
manual download instructions for the public assets. After installation, return
to the repository root before running the experiment scripts.

The paper-aligned launch scripts set the WebShop rollout horizon to 15
environment steps.

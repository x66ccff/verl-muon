# Installation

The reference environment uses Python 3.10, PyTorch 2.6.0, Transformers
4.51.1, and vLLM 0.8.5. Create a clean virtual environment from the repository
root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install flash-attn --no-build-isolation
python -m pip install -e . --no-deps
```

The pinned or bounded versions in `requirements.txt` are the canonical
dependencies for the paper launchers. `setup.py` uses the same Transformers,
TensorDict, Ray, and vLLM constraints.

ALFWorld and WebShop assets are publicly obtainable but are not redistributed
in this archive. Follow `agent_system/environments/README.md` to install those
environments, then set the paths documented in the root `README.md`.


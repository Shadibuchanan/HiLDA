#!/bin/bash
# One-time environment on PACE-ICE. Rerunnable: an existing venv is reused.
set -euo pipefail
ROOT=~/scratch/hilda
module load python/3.11.9
[ -d $ROOT/.venv ] || python -m venv $ROOT/.venv
source $ROOT/.venv/bin/activate
pip install -q --upgrade pip
pip install -q torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -q transformers==5.22.2 accelerate==1.15.0 datasets==5.1.0 huggingface_hub==2.4.0 \
    safetensors==0.8.0 tokenizers==0.23.3 einops==0.8.2 Jinja2==3.1.6 torch-einops-utils==0.2.6 \
    matplotlib==3.11.2 pytest
pip install -q -e $ROOT/declarative-attention
pip install -q -e $ROOT/code
python -c "import torch, transformers, declarative_attention, hilda; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)"
echo SETUP_OK

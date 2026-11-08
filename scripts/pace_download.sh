#!/bin/bash
set -euo pipefail
ROOT=~/scratch/hilda
module load python/3.11.9
[ -d $ROOT/.dlvenv ] || python -m venv $ROOT/.dlvenv
source $ROOT/.dlvenv/bin/activate
pip install -q huggingface_hub==2.4.0 hf_xet
export HF_HOME=$ROOT/hf
[ -s $ROOT/data/longdep_qa.jsonl ] || curl -sL -o $ROOT/data/longdep_qa.jsonl \
    https://huggingface.co/datasets/bigai-nlco/LooGLE/resolve/main/data/longdep_qa.jsonl
wc -l $ROOT/data/longdep_qa.jsonl
for m in google/gemma-4-12B-it google/gemma-4-31B-it; do
    hf download $m --exclude "*.gguf" > /dev/null && echo "DOWNLOADED $m"
done
du -sh $ROOT/hf
echo DOWNLOAD_OK

#!/bin/bash
#SBATCH -J hilda
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -o /home/hice1/sbuchanan38/scratch/hilda/logs/%x-%j.out
# Submit with a partition, GPU and time, e.g.
#   MODEL=google/gemma-4-12B-it TAG=g12 sbatch -p coc-gpu --gres=gpu:l40s:1 -t 8:00:00 scripts/pace/hilda.sbatch
# Every step resumes from its output, so resubmitting continues where a job stopped.
set -euo pipefail
: "${MODEL:?set MODEL}" "${TAG:?set TAG}"
ROOT=~/scratch/hilda
# backfill can start this before setup or the weight download has finished
for _ in $(seq 1 240); do
    grep -q SETUP_OK $ROOT/logs/setup.log 2>/dev/null && grep -q "DOWNLOADED $MODEL" $ROOT/logs/download.log 2>/dev/null && break
    sleep 30
done
module load python/3.11.9
source $ROOT/.venv/bin/activate
export HF_HOME=$ROOT/hf HF_HUB_OFFLINE=1 HILDA_LOOGLE_PATH=$ROOT/data/longdep_qa.jsonl
cd $ROOT/code
R=$ROOT/results
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

[ -s $R/pilot-$TAG.json ] || python scripts/pilot.py --model $MODEL --out $R/pilot-$TAG.json

python -m hilda.run --model $MODEL --dataset synthetic --split dev --lengths 16000,32000,64000 --docs 1 \
    --describer extractive --out $R/$TAG-synthetic-extractive.jsonl

python -m hilda.run --model $MODEL --dataset synthetic --split dev --lengths 16000,32000,64000 --docs 1 \
    --systems static_flat,static_hier --describer llm --out $R/$TAG-synthetic-llm.jsonl

python -m hilda.run --model $MODEL --dataset loogle --split dev --docs 7 \
    --describer extractive --out $R/$TAG-loogle-extractive.jsonl

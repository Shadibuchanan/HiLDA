#!/bin/bash
#SBATCH -J hilda
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -o /home/hice1/sbuchanan38/scratch/hilda/logs/%x-%j.out
# Submit with a partition, GPU and time, e.g.
#   MODEL=google/gemma-4-12B-it TAG=g12 sbatch -p coc-gpu --gres=gpu:l40s:1 -t 8:00:00 scripts/pace/hilda.sbatch
# STEPS picks a subset of pilot,synthetic,llm,loogle. DOCS is synthetic documents per length.
# Every step resumes from its output, so resubmitting continues where a job stopped.
set -euo pipefail
: "${MODEL:?set MODEL}" "${TAG:?set TAG}"
STEPS=${STEPS:-pilot,synthetic,llm,loogle}
DOCS=${DOCS:-1}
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
step() { [[ ",$STEPS," == *",$1,"* ]]; }

if step pilot && [ ! -s $R/pilot-$TAG.json ]; then
    python scripts/pilot.py --model $MODEL --out $R/pilot-$TAG.json
fi
if step synthetic; then
    python -m hilda.run --model $MODEL --dataset synthetic --split dev --lengths 16000,32000,64000 --docs $DOCS \
        --describer extractive --out $R/$TAG-synthetic-extractive.jsonl
fi
if step llm; then
    python -m hilda.run --model $MODEL --dataset synthetic --split dev --lengths 16000,32000,64000 --docs $DOCS \
        --systems static_flat,static_hier --describer llm --out $R/$TAG-synthetic-llm.jsonl
fi
if step loogle; then
    python -m hilda.run --model $MODEL --dataset loogle --split dev --docs 7 \
        --describer extractive --out $R/$TAG-loogle-extractive.jsonl
fi

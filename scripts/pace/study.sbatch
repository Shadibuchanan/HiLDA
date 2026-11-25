#!/bin/bash
#SBATCH -J hilda-study
#SBATCH -c 4
#SBATCH --mem=96G
#SBATCH -o /home/hice1/sbuchanan38/scratch/hilda/logs/%x-%j.out
# Queue placeholder: Slurm copies this file at submit time, so the real work lives in
# study_job.sh, which is read only once the code has been synced and marked ready.
#   GROUPS_SPEC="g31@0,1=study:loogle:0/2:20;g31@2,3=study:loogle:1/2:20" \
#     sbatch -J hl-g31 -p coc-gpu --gres=gpu:l40s:4 -c 8 --mem=160G -t 8:00:00 study.sbatch
set -euo pipefail
ROOT=~/scratch/hilda
for _ in $(seq 1 360); do
    [ -f $ROOT/STUDY_READY ] && break
    sleep 30
done
[ -f $ROOT/STUDY_READY ] || { echo "code was never marked ready"; exit 1; }
exec bash "${CODE_DIR:-$ROOT/code}/scripts/pace/study_job.sh"

#!/bin/bash
# Runs inside a Slurm allocation, started by study.sbatch once the code is marked ready.
#
# GROUPS_SPEC lists process groups separated by ';'. Each group is TAG@DEVICES=task,task,... and runs
# its tasks in order on its own GPUs, where DEVICES indexes this job's GPUs and TAG picks the model:
#   GROUPS_SPEC="g31@0,1=study:loogle:0/2:20,study:synthetic:0/2:2;g31@2,3=study:loogle:1/2:20"
# Tasks:
#   study:DATASET:SHARD:DOCS   held-out study on evaluation documents (resumes from its output)
#   devab:DATASET:DOCS:VIEW    static maps on the development set under input view VIEW
#   judge                      rubric judge over every study file's free-text answers
set -uo pipefail
: "${GROUPS_SPEC:?set GROUPS_SPEC}"
ROOT=~/scratch/hilda
module load python/3.11.9
source $ROOT/.venv/bin/activate
export HF_HOME=$ROOT/hf HF_HUB_OFFLINE=1 HILDA_LOOGLE_PATH=$ROOT/data/longdep_qa.jsonl
# CODE_DIR runs a job from another checkout, so queued jobs keep the code they were planned with
cd "${CODE_DIR:-$ROOT/code}"
R=$ROOT/results
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
# A script at overrides/<job name>.sh replaces the planned tasks, so a job that is already queued
# can be given new work without losing its place in the queue
OVERRIDE=$ROOT/overrides/${SLURM_JOB_NAME:-none}.sh
if [ -f "$OVERRIDE" ]; then
    echo "running $OVERRIDE $(date +%T)"
    source "$OVERRIDE"
    echo "override finished $(date +%T)"
    exit
fi
IFS=, read -ra JOB_GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
# INPUT_CHUNK lowers the tokens read per forward pass, for cards with little free memory
CHUNK_ARGS=${INPUT_CHUNK:+--input-chunk-tokens $INPUT_CHUNK}
# STUDY_ARGS passes extra options to the study, such as "--scout self --review always", and
# STUDY_NAME keeps differently configured studies in separate result files
# SEED_FROM names an earlier study whose rows for systems without refinement are copied in first
STUDY_ARGS=${STUDY_ARGS:-}
STUDY_NAME=${STUDY_NAME:-study}
SEED_FROM=${SEED_FROM:-}

model_for() {
    case $1 in
        g31) echo google/gemma-4-31B-it ;;
        g12) echo google/gemma-4-12B-it ;;
        *) echo "unknown model tag $1" >&2; return 1 ;;
    esac
}

run_task() {
    local tag=$1 model kind a b c
    model=$(model_for "$tag") || return 1
    IFS=: read -r kind a b c <<< "$2"
    case $kind in
        study)
            local shard=$tag-$a-s${b/\//of}
            if [ -n "$SEED_FROM" ]; then
                python scripts/pace/seed_rows.py "$R/$SEED_FROM-$shard.jsonl" "$R/$STUDY_NAME-$shard.jsonl"
            fi
            python -m hilda.study --model "$model" --dataset "$a" --shard "$b" --docs "$c" $CHUNK_ARGS $STUDY_ARGS \
                --out "$R/$STUDY_NAME-$shard.jsonl" ;;
        devab)
            if [ "$a" = loogle ]; then
                python -m hilda.run --model "$model" --dataset loogle --split dev --docs 7 $CHUNK_ARGS \
                    --systems static_flat,static_hier --input-view "${c:-question}" \
                    --out "$R/$tag-loogle-extractive-${c:-question}.jsonl"
            else
                python -m hilda.run --model "$model" --dataset synthetic --split dev --lengths 16000,32000,64000 \
                    --docs "${b:-1}" --systems static_flat,static_hier --input-view "${c:-question}" $CHUNK_ARGS \
                    --out "$R/$tag-synthetic-extractive-${c:-question}.jsonl"
            fi ;;
        judge)
            python -m hilda.judge --model "$model" $R/study*-g*.jsonl ;;
        *) echo "unknown task $2" >&2; return 1 ;;
    esac
}

IFS=';' read -ra GROUP_LIST <<< "$GROUPS_SPEC"
for group in "${GROUP_LIST[@]}"; do
    (
        head=${group%%=*}
        tag=${head%%@*}
        devices=""
        IFS=, read -ra wanted <<< "${head##*@}"
        for i in "${wanted[@]}"; do devices+="${devices:+,}${JOB_GPUS[$i]}"; done
        export CUDA_VISIBLE_DEVICES=$devices
        IFS=, read -ra tasks <<< "${group#*=}"
        for task in "${tasks[@]}"; do
            echo "[$tag@$devices] start $task $(date +%T)"
            run_task "$tag" "$task" 2>&1 | sed -u "s/^/[$tag@$devices] /"
            echo "[$tag@$devices] exit ${PIPESTATUS[0]} $task $(date +%T)"
        done
    ) &
done
wait
echo "all groups finished $(date +%T)"

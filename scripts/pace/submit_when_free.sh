#!/bin/bash
# Submits the commands in pending_jobs.txt, one per line and in order, whenever the account is
# under its job limit and fewer than MAX HiLDA jobs (names starting hl-) are queued or running.
# Run on a login node:  nohup bash submit_when_free.sh > /dev/null 2>&1 &
cd ~/scratch/hilda || exit 1
MAX=${MAX:-2}
LIMIT=${LIMIT:-50}
while [ -s pending_jobs.txt ]; do
    ours=$(squeue -u "$USER" -h -o %j | grep -c '^hl-')
    total=$(squeue -u "$USER" -h | wc -l)
    if [ "$total" -lt "$LIMIT" ] && [ "$ours" -lt "$MAX" ]; then
        line=$(head -1 pending_jobs.txt)
        if out=$(bash -c "$line" 2>&1); then
            echo "$(date '+%F %T') submitted $out :: $line" >> submit.log
            sed -i 1d pending_jobs.txt
        else
            echo "$(date '+%F %T') refused: $out" >> submit.log
        fi
    fi
    sleep 15
done
echo "$(date '+%F %T') nothing left to submit" >> submit.log

"""Start a study file from an earlier study's rows for systems that never used refinement.

    python scripts/pace/seed_rows.py results/study2-g12-loogle-s0of2.jsonl results/study3-g12-loogle-s0of2.jsonl

Rows of full attention, DA and static maps do not depend on how refinement works, so a study that
changes only refinement can reuse them. Nothing is copied when the target already exists.
"""
import json
import sys
from pathlib import Path

source, target = Path(sys.argv[1]), Path(sys.argv[2])
if not source.exists() or target.exists():
    print(f'{target.name}: nothing seeded')
    sys.exit(0)
kept = {}
for line in source.read_text(encoding='utf-8').splitlines():
    if line.strip():
        row = json.loads(line)
        if not row['system'].startswith('refined'):
            kept[(row['doc_id'], row['question_id'], row['system'])] = line
target.write_text(''.join(line + '\n' for line in kept.values()), encoding='utf-8')
print(f'{target.name}: seeded {len(kept)} rows from {source.name}')

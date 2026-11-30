"""Recompute the score fields of result rows with the current metrics.

    python -m hilda.rescore results/*.jsonl

Rows store the full trace but older rows lack the gold answers, so the questions are rebuilt
from the deterministic dataset loaders and matched by document and question id. A row whose
question cannot be rebuilt stops the run instead of keeping a stale score.
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import zlib
from collections import defaultdict
from pathlib import Path

from hilda.metrics import score
from hilda.types import Question, TagEvent, Trace

TRACE_FIELDS = [f.name for f in dataclasses.fields(Trace)]


def _synthetic_questions(rows: list[dict], loogle_path: str | None) -> dict:
    from transformers import AutoTokenizer

    from hilda.data import load_synthetic

    out = {}
    by_run = defaultdict(list)
    for r in rows:
        by_run[(r['model'], r.get('seed', 0), r.get('split', 'dev'))].append(r)
    for (model, seed, split), group in by_run.items():
        tokenizer = AutoTokenizer.from_pretrained(model)
        base = seed * 1_000_003 + zlib.crc32(split.encode())
        lengths = sorted({int(r['length_bucket'][:-1]) * 1000 for r in group})
        docs = 1 + max(int(r['doc_id'].rsplit('-', 1)[1]) - base for r in group)
        paired = any(r['question_id'].endswith('r') for r in group)
        for doc in load_synthetic(lengths, docs, seed, split,
                                  lambda t: len(tokenizer.encode(t, add_special_tokens=False)),
                                  filler_path=loogle_path, paired=paired):
            out.update({(doc.id, q.id): q for q in doc.questions})
    return out


def _loogle_questions(loogle_path: str | None) -> dict:
    from hilda.data import load_loogle

    return {(doc.id, q.id): q for doc in load_loogle(loogle_path, None, 'all') for q in doc.questions}


def rebuild_questions(rows: list[dict], loogle_path: str | None) -> dict[tuple[str, str], Question]:
    synthetic = [r for r in rows if r['source'] == 'synthetic']
    questions = _synthetic_questions(synthetic, loogle_path) if synthetic else {}
    if any(r['source'] == 'loogle' for r in rows):
        questions.update(_loogle_questions(loogle_path))
    missing = {(r['doc_id'], r['question_id']) for r in rows} - set(questions)
    if missing:
        raise SystemExit(f'cannot rebuild {len(missing)} questions, e.g. {sorted(missing)[:3]}')
    return questions


def rescore_row(row: dict, question: Question) -> dict:
    fields = {k: row[k] for k in TRACE_FIELDS if k in row}
    if 'input_attended' not in fields:
        # rows from before input reads were recorded all read their input with the document visible
        n = row['suffix_tokens']
        fields['input_attended'] = n * row['prefix_tokens'] + n * (n + 1) // 2
    fields['tag_events'] = [TagEvent(**{**e, 'ids': tuple(e['ids']), 'invalid_ids': tuple(e['invalid_ids'])})
                            for e in row['tag_events']]
    trace = Trace(**fields)
    return {**row, 'input_attended': trace.input_attended, **score(trace, question, frozenset(row['gold_chunks'])),
            'gold_answers': list(question.answers), 'question_kind': question.kind}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description='Recompute score fields of result rows in place.')
    ap.add_argument('results', nargs='+')
    ap.add_argument('--loogle-path', default=os.environ.get('HILDA_LOOGLE_PATH'))
    args = ap.parse_args(argv)

    paths = [Path(p) for pattern in args.results for p in sorted(glob.glob(pattern)) or [pattern]]
    rows = {p: [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines() if line.strip()] for p in paths}
    questions = rebuild_questions([r for group in rows.values() for r in group], args.loogle_path)
    for path, group in rows.items():
        rescored = [rescore_row(r, questions[r['doc_id'], r['question_id']]) for r in group]
        changed = sum(a['correct'] != b['correct'] for a, b in zip(group, rescored))
        tmp = path.with_suffix('.rescoring')
        tmp.write_text(''.join(json.dumps(r) + '\n' for r in rescored), encoding='utf-8')
        tmp.replace(path)
        print(f'{path}: {len(rescored)} rows, {changed} changed correctness')


if __name__ == '__main__':
    main()

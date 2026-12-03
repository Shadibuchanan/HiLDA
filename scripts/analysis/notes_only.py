"""What a learned map's notes hold on the synthetic documents: can the questions be answered from the notes alone?

    python scripts/analysis/notes_only.py results/study-g31-synthetic-s*of2.jsonl

For each evaluation question of `refined_flat`, a solver that knows the question templates reads only the
question and the document's final notes from the sibling `.maps.jsonl` file. It links the entities named on
each note line, follows up to two links from the entity in the question, and answers when exactly one entity
of the requested kind is reached. Two controls use another document's notes and empty notes. The script also
counts how the notes were written and how often the reference answer appears in them verbatim.
"""
from collections import Counter, defaultdict
import glob
import json
from pathlib import Path
import re
import sys

from hilda.data.synthetic import TOPICS

SYSTEM = 'refined_flat'
KINDS = sorted({topic[key] for topic in TOPICS.values() for key in ('unit', 'agent', 'product')}, key=len, reverse=True)
KIND = '|'.join(map(re.escape, KINDS))
ENTITY = re.compile(rf'\b({KIND}) ([A-Z][a-z]+)\b')
REQUESTED = re.compile(rf'^Which ({KIND})\b')


def solve(question: str, notes: str) -> str | None:
    anchors, target = ENTITY.findall(question), REQUESTED.match(question)
    if len(anchors) != 1 or target is None:
        return None
    edges = defaultdict(set)
    for line in notes.splitlines():
        pair = ENTITY.findall(line)
        if len(pair) == 2:
            a, b = pair
            edges[a].add(b)
            edges[b].add(a)
    visited = {anchors[0]}
    frontier = visited.copy()
    for _ in range(2):
        frontier = {n for v in frontier for n in edges[v]} - visited
        visited.update(frontier)
    hits = [name for kind, name in visited if kind == target[1]]
    return hits[0] if len(hits) == 1 else None


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def main(argv=None):
    paths = sorted({Path(f) for p in (sys.argv[1:] if argv is None else argv) for f in glob.glob(p)
                    if not f.endswith(('.maps.jsonl', '.judge.jsonl'))})
    attempts = [r for path in paths for r in read(path) if r['system'] == SYSTEM and r['phase'] == 'heldout']
    maps = {m['doc_id']: m for path in paths for m in read(path.with_suffix('.maps.jsonl'))
            if m['system'] == SYSTEM and m.get('input_view', 'question') == 'question'}
    documents = sorted(maps)
    other = dict(zip(documents, documents[1:] + documents[:1]))

    counts = defaultdict(Counter)
    for row in attempts:
        doc, gold = row['doc_id'], set(row['gold_answers'])
        own, rotated, empty = (solve(row['question_text'], notes) for notes in (maps[doc]['notes'], maps[other[doc]]['notes'], ''))
        quoted = any(answer.lower() in maps[doc]['notes'].lower() for answer in gold)
        for group in ('all', row['group']):
            counts[group].update(questions=1, reader_with_document=row['correct'], notes_only=own in gold,
                                 other_documents_notes=rotated in gold, empty_notes=empty in gold,
                                 answer_string_in_notes=quoted)
    print(f'{len(documents)} documents, {len(attempts)} evaluation questions')
    for group, result in counts.items():
        print(f'  {group}: {dict(result)}')

    written = Counter()
    for m in maps.values():
        lines = [line for line in m['notes'].split('\n') if line.startswith('- ')]
        written.update({
            'scout reviews': m['n_reviews'], 'scout surveys': m['n_surveys'],
            'Distiller and Cartographer runs': m['n_distilled'],
            'sentences located': sum(len(u['located'] or []) for u in m['updates']),
            'sentences surveyed': sum(len(u['surveyed']) for u in m['updates']),
            'quotation lines in final notes': sum(line.startswith('- Magic Chunk') for line in lines),
            'other lines in final notes': sum(not line.startswith('- Magic Chunk') for line in lines),
        })
    print('how the notes were written:', dict(written))


if __name__ == '__main__':
    main()

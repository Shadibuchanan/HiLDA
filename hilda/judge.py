"""Rubric judge for free-text answers: the frozen model grades each candidate against the reference.

    python -m hilda.judge --model google/gemma-4-31B-it results/study-*.jsonl

Writes `<results>.judge.jsonl` beside each results file with one grade per free-text row, and
`<results>.judge.controls.json` with two controls: the reference graded against itself, which
should be correct, and against another question's reference, which should be incorrect.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

GRADES = ('correct', 'partial', 'incorrect')
JUDGE_TOKENS = 80
CONTROL_QUESTIONS = 30

JUDGE_PROMPT = """You are grading an answer to a question about a long document.

Question:
{question}

Reference answer:
{reference}

Candidate answer:
{candidate}

Grade the candidate against the reference:
- correct: it states the facts the reference gives, even in other words or with extra detail.
- partial: it states some of those facts but misses or contradicts others.
- incorrect: it misses those facts, contradicts the reference, or does not answer.

Reply in exactly this format:
Reason: <one sentence>
Grade: <correct, partial, or incorrect>"""

_GRADE = re.compile(r'grade\s*:\W*(correct|partial|incorrect)', re.I)


def row_key(row: dict) -> tuple:
    return row['doc_id'], row['question_id'], row['system'], row.get('phase')


def parse_grade(reply: str) -> str | None:
    match = _GRADE.search(reply)
    return match.group(1).lower() if match else None


def grade(llm, question: str, reference: str, candidate: str) -> tuple[str | None, str]:
    reply = llm(JUDGE_PROMPT.format(question=question.strip(), reference=reference.strip(),
                                    candidate=candidate.strip()), JUDGE_TOKENS)
    return parse_grade(reply), reply


def judge_file(path: Path, llm) -> dict:
    """Grades every free-text row not graded yet and returns the control results."""
    rows = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get('question_kind') == 'long':
                rows[row_key(row)] = row
    out = path.with_suffix('.judge.jsonl')
    graded = set()
    if out.exists():
        graded = {tuple(json.loads(line)['key']) for line in out.read_text(encoding='utf-8').splitlines() if line.strip()}
    with out.open('a', encoding='utf-8') as sink:
        for key, row in rows.items():
            if key in graded:
                continue
            if row.get('answer') and row['answer'].strip():
                verdict, reply = grade(llm, row['question_text'], row['gold_answers'][0], row['answer'])
            else:
                verdict, reply = 'incorrect', 'no answer given'
            sink.write(json.dumps(dict(key=list(key), grade=verdict, reply=reply)) + '\n')
            sink.flush()

    questions = list({(r['doc_id'], r['question_id']): r for r in rows.values()}.values())[:CONTROL_QUESTIONS]
    controls = dict(n=len(questions), reference_marked_correct=0, other_reference_marked_incorrect=0)
    for i, row in enumerate(questions):
        other = questions[(i + 1) % len(questions)]
        same, _ = grade(llm, row['question_text'], row['gold_answers'][0], row['gold_answers'][0])
        wrong, _ = grade(llm, row['question_text'], row['gold_answers'][0], other['gold_answers'][0])
        controls['reference_marked_correct'] += same == 'correct'
        controls['other_reference_marked_incorrect'] += wrong == 'incorrect'
    path.with_suffix('.judge.controls.json').write_text(json.dumps(controls), encoding='utf-8')
    return controls


def main(argv=None):
    from hilda.maps import TextGenerator
    from hilda.run import load_model

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('results', nargs='+', help='study result .jsonl files (globs allowed)')
    p.add_argument('--model', required=True)
    p.add_argument('--dtype', default='bfloat16')
    p.add_argument('--device', default='auto')
    args = p.parse_args(argv)

    paths = sorted({Path(f) for pattern in args.results for f in glob.glob(pattern)
                    if not f.endswith(('.judge.jsonl', '.maps.jsonl'))})
    model, tokenizer = load_model(args.model, args.dtype, args.device)
    llm = TextGenerator(model, tokenizer)
    for path in paths:
        controls = judge_file(path, llm)
        print(f'{path.name}: controls {controls}', flush=True)


if __name__ == '__main__':
    main()

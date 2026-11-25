import json

from hilda.judge import judge_file, parse_grade


class Grader:
    def __init__(self):
        self.calls = 0

    def __call__(self, prompt, max_new_tokens):
        self.calls += 1
        candidate = prompt.split('Candidate answer:\n')[1].split('\n\nGrade the candidate')[0]
        reference = prompt.split('Reference answer:\n')[1].split('\n\nCandidate answer:')[0]
        return f'Reason: compared.\nGrade: {"correct" if candidate == reference else "incorrect"}'


def row(question, system, answer, kind='long', reference=None):
    return dict(doc_id='d', question_id=question, system=system, phase='heldout', question_kind=kind,
                question_text=f'What about {question}?', gold_answers=[reference or f'reference {question}'],
                answer=answer)


def test_grades_are_read_from_the_grade_line_only():
    assert parse_grade('Reason: it is not incorrect.\nGrade: Correct') == 'correct'
    assert parse_grade('Reason: x\nGrade: **partial**') == 'partial'
    assert parse_grade('The answer is correct.') is None


def test_free_text_rows_are_graded_once_and_controls_separate_right_from_wrong(tmp_path):
    path = tmp_path / 'study.jsonl'
    rows = [row('q1', 'full', 'reference q1'), row('q1', 'da', 'something else'), row('q2', 'full', None),
            row('q3', 'full', '2', kind='choice')]
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    llm = Grader()

    controls = judge_file(path, llm)

    graded = [json.loads(line) for line in path.with_suffix('.judge.jsonl').read_text().splitlines()]
    assert {(g['key'][1], g['key'][2]): g['grade'] for g in graded} == {
        ('q1', 'full'): 'correct', ('q1', 'da'): 'incorrect', ('q2', 'full'): 'incorrect'}
    assert controls == dict(n=2, reference_marked_correct=2, other_reference_marked_incorrect=2)
    assert llm.calls == 2 + 4

    judge_file(path, llm)
    assert len(path.with_suffix('.judge.jsonl').read_text().splitlines()) == 3
    assert llm.calls == 2 + 4 + 4

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location('study_report', Path(__file__).parent.parent / 'scripts' / 'study_report.py')
study_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study_report)


def row(system, question, right, reads, stop_reason='answer', answer='x'):
    return dict(doc_id='d', question_id=question, system=system, phase='heldout', right=float(right),
                total_reads=reads, stop_reason=stop_reason, answer=answer)


def test_report_lists_quick_maps_and_their_input_views():
    names = ['quick_reach2@hidden', 'quick_flat', 'full', 'quick_reach1', 'da', 'quick_reach2']
    rows = [row(name, 'q1', True, 100) for name in names]

    table = study_report.retry_table(rows, np.random.default_rng(0))

    assert [line.split('|')[1].strip() for line in table[2:]] == [
        'full', 'da', 'quick_flat', 'quick_reach1', 'quick_reach2', 'quick_reach2@hidden',
    ]


def test_a_failed_attempt_is_answered_again_with_full_attention_and_pays_for_both():
    rows = [
        row('full', 'q1', True, 100), row('full', 'q2', True, 100), row('full', 'q3', False, 100),
        row('refined_flat', 'q1', True, 30),
        row('refined_flat', 'q2', False, 60, stop_reason='max_tokens', answer=None),
        row('refined_flat', 'q3', False, 40),
        row('da', 'q1', False, 200, stop_reason='loop'),
        row('static_flat', 'q9', False, 10, answer=''),
    ]

    again = {(r['system'], r['question_id']): r for r in study_report.retried(rows)}

    assert set(again) == {('refined_flat+full', 'q1'), ('refined_flat+full', 'q2'), ('refined_flat+full', 'q3'),
                          ('da+full', 'q1')}
    kept, redone, confident = (again[('refined_flat+full', q)] for q in ('q1', 'q2', 'q3'))
    assert (kept['retried'], kept['right'], kept['total_reads']) == (False, 1.0, 30)
    assert (redone['retried'], redone['right'], redone['total_reads']) == (True, 1.0, 160)
    assert (confident['retried'], confident['right'], confident['total_reads']) == (False, 0.0, 40)
    assert again[('da+full', 'q1')]['right'] == 1.0 and again[('da+full', 'q1')]['total_reads'] == 300

    table = study_report.retry_table(rows, np.random.default_rng(0))
    refined = next(line for line in table if line.startswith('| refined_flat'))
    cells = [c.strip() for c in refined.strip('|').split('|')]
    assert cells[1] == '3' and cells[2].startswith('0.33') and cells[3].startswith('0.43')
    assert cells[4] == '1' and cells[5].startswith('0.67') and cells[6].startswith('0.77')
    assert next(line for line in table if line.startswith('| full')).count('n/a') == 3

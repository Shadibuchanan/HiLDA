import json
import subprocess
import sys

import numpy as np

from hilda.report import aggregate, bootstrap_mean


# Test fixture rows, not real results.
def row(doc, correct, system='da', bucket='16K', tokens=400, q=0, **extra):
    r = dict(doc_id=doc, question_id=f'{doc}-{q}', system=system, source='synthetic',
             length_bucket=bucket, correct=correct, em=float(correct), f1=float(correct), evidence_recall=0.5,
             attended_decode=tokens, savings_vs_full=0.6, share_global=0.75, share_focus=0.25,
             followed_protocol=True, used_global=False, invalid_refs=0)
    r.update(extra)
    return r


def fixture_rows():
    rows = []
    for q in range(10):
        rows.append(row('doc_good', True, q=q))
        rows.append(row('doc_bad', False, q=q))
        rows.append(row('doc_good', True, system='full', tokens=1000, q=q, followed_protocol=None,
                        evidence_recall=None, savings_vs_full=0.0, share_global=1.0, share_focus=0.0))
    return rows


def test_ci_resamples_documents_not_questions():
    rows = [r for r in fixture_rows() if r['system'] == 'da']
    mean, lo, hi = bootstrap_mean(rows, 'correct', 500, np.random.default_rng(0))
    assert mean == 0.5
    # question-level resampling of 20 rows would give about 0.5 +- 0.22; document resampling spans 0..1
    assert (lo, hi) == (0.0, 1.0)


def test_single_document_has_degenerate_interval():
    rows = [row('only', i % 2 == 0, q=i) for i in range(10)]
    assert bootstrap_mean(rows, 'correct', 200, np.random.default_rng(0)) == (0.5, 0.5, 0.5)


def test_none_values_are_excluded_not_zeroed():
    rec = {(r['system'], r['bucket'], r['dataset']): r for r in aggregate(fixture_rows(), 100)}
    assert rec[('full', 'all', 'all')]['protocol'] is None
    assert rec[('full', '16K', 'synthetic')]['evidence_recall'] is None
    assert rec[('da', '16K', 'synthetic')]['evidence_recall'] == 0.5


def test_aggregate_groups_by_system_bucket_dataset():
    rows = fixture_rows() + [row('doc_64', True, bucket='64K')]
    rec = {(r['system'], r['bucket'], r['dataset']): r for r in aggregate(rows, 100)}
    da = rec[('da', '16K', 'synthetic')]
    assert (da['n'], da['n_docs'], da['accuracy'], da['attended_decode']) == (20, 2, 0.5, 400)
    assert rec[('da', '64K', 'synthetic')]['n'] == 1
    assert rec[('da', 'all', 'all')]['n'] == 21
    assert rec[('full', '16K', 'synthetic')]['attended_decode'] == 1000


def test_cli_writes_summary_and_plots(tmp_path):
    (tmp_path / 'fixture.jsonl').write_text('\n'.join(json.dumps(r) for r in fixture_rows()), encoding='utf-8')
    out = tmp_path / 'out' / 'summary'
    subprocess.run([sys.executable, '-m', 'hilda.report', str(tmp_path / '*.jsonl'), '--out', str(out),
                    '--boot', '100'], check=True)
    md = (tmp_path / 'out' / 'summary.md').read_text(encoding='utf-8')
    assert md.startswith('| dataset |') and 'full' in md and 'da' in md
    assert (tmp_path / 'out' / 'summary.csv').read_text().splitlines()[0].startswith('dataset,bucket,system')
    pngs = list((tmp_path / 'out').glob('*.png'))
    assert len(pngs) == 2 and all(p.stat().st_size > 1000 for p in pngs)

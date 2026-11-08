import os

import pytest

from hilda.data import load_loogle, localization_report
from hilda.data.loogle import locate_evidence, parse_options

PATH = os.environ.get('HILDA_LOOGLE_PATH')
needs_file = pytest.mark.skipif(not PATH or not os.path.exists(PATH), reason='LooGLE file absent (set HILDA_LOOGLE_PATH)')


def test_parse_options_and_plain_questions():
    assert parse_options('How many?\n1. seven\n2. six\n3. five') == ['seven', 'six', 'five']
    assert parse_options('Order them:\n1.Alpha\n2.Beta') == ['Alpha', 'Beta']
    assert parse_options('What happened in 1963?') == []


def test_locate_evidence_exact_fuzzy_and_miss():
    ctx = 'Intro line.  He had four brothers,\none of whom died in infancy. Other text follows here. The sky was grey.'
    spans, exact, missed = locate_evidence(ctx, [
        'He had four brothers, one of whom died in infancy.',
        'He had four brothers,one of brothers died in infancy.',
        'Completely unrelated sentence about volcanoes erupting.',
    ])
    assert exact == 1 and len(spans) == 2 and len(missed) == 1
    for a, b in spans:
        assert 'brothers' in ctx[a:b]


@pytest.fixture(scope='module')
def docs():
    return load_loogle(PATH, None, 'all')


@needs_file
def test_loads_all_documents_with_parsed_choices(docs):
    assert len(docs) == 140
    assert sum(len(d.questions) for d in docs) == 1101
    choice = [q for d in docs for q in d.questions if q.kind == 'choice']
    assert 190 < len(choice) < 220
    assert all(q.answers[0].replace(',', '').isdigit() for q in choice)
    assert any(len(q.answers) == 2 for q in choice)
    assert all(q.options == tuple(parse_options(q.text)) for q in choice)
    assert {d.meta['bucket'] for d in docs} <= {'16K', '32K', '64K'}


@needs_file
def test_evidence_localization_rate_and_failures(docs, capsys):
    report = localization_report(docs)
    with capsys.disabled():
        print('\nEVIDENCE LOCALIZATION', report)
        for d in docs[:40]:
            for _, ev in d.meta['missed_evidence'][:1]:
                print('MISS', ascii(d.title[:30]), ascii(ev[:160]))
    assert report['all']['rate'] > 0.8
    for d in docs:
        for q in d.questions:
            for a, b in q.evidence:
                assert 0 <= a < b <= len(d.text)


@needs_file
def test_dev_and_eval_splits_are_disjoint_and_cover():
    dev, ev = load_loogle(PATH, None, 'dev'), load_loogle(PATH, None, 'eval')
    assert dev and {d.id for d in dev}.isdisjoint(d.id for d in ev)
    assert len(dev) + len(ev) == 140

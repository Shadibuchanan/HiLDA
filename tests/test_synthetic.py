import pytest

from hilda.data import load_synthetic, make_document
from hilda.data.synthetic import TOPICS, offline_filler

FILLER = offline_filler(700, seed=3)


def build(seed=1, tokens=16_000, chains=8, **kw):
    return make_document(seed, tokens, chains, FILLER, **kw)


def test_deterministic_for_seed_and_differs_across_seeds():
    a, b, c = build(5), build(5), build(6)
    assert a.text == b.text and a.questions == b.questions
    assert a.text != c.text


def test_evidence_spans_slice_to_unique_fact_sentences():
    doc = build()
    for q in doc.questions:
        assert len(q.evidence) == q.hops
        facts = [doc.text[a:b] for a, b in q.evidence]
        for f in facts:
            assert doc.text.count(f) == 1 and f.endswith('.') and '\n' not in f
        assert q.answers[0] in facts[-1]


def test_answers_unique_and_absent_from_filler():
    doc = build(chains=12)
    filler_text = ' '.join(FILLER).lower()
    answers = [q.answers[0] for q in doc.questions]
    assert len(set(answers)) == len(answers)
    for q in doc.questions:
        assert q.answers[0].lower() not in filler_text
        assert doc.text.count(q.answers[0]) == 1


def test_mixes_one_and_two_hop_chains_with_bridge_only_in_facts():
    doc = build(chains=8)
    assert {q.hops for q in doc.questions} == {1, 2}
    for q in doc.questions:
        if q.hops == 2:
            bridge_fact, answer_fact = (doc.text[a:b] for a, b in q.evidence)
            bridge = answer_fact.split(' later ')[0].split()[-1]
            assert bridge in bridge_fact and bridge not in q.text


def test_requested_depths_are_respected():
    requested = [[0.1], [0.5], [0.9], [0.2, 0.8], [0.45, 0.55]]
    doc = build(chains=5, depths=requested)
    for q, want in zip(doc.questions, requested):
        got = doc.meta['depths'][q.id]
        assert q.hops == len(want)
        assert got == pytest.approx(want, abs=0.03)


def test_two_hops_default_to_different_2k_token_regions():
    for seed in range(5):
        doc = build(seed=seed, tokens=32_000)
        for q in doc.questions:
            if q.hops == 2:
                assert doc.meta['hop_gap_tokens'][q.id] >= 2048


def test_topics_come_from_fixed_list_and_vocabulary_appears_in_facts():
    doc = build(chains=6)
    assert {q.topic for q in doc.questions} == set(TOPICS)
    for q in doc.questions:
        facts = ' '.join(doc.text[a:b] for a, b in q.evidence)
        assert TOPICS[q.topic]['unit'] in facts
        assert doc.meta['topics'][q.id] == q.topic


@pytest.mark.parametrize('length,bucket', [(16_000, '16K'), (32_000, '32K'), (64_000, '64K')])
def test_hits_target_length(length, bucket):
    doc = make_document(2, length, 8, FILLER)
    assert abs(doc.meta['n_tokens'] - length) / length < 0.03
    assert doc.meta['bucket'] == bucket


def test_custom_token_counter_is_used():
    doc = make_document(2, 4_000, 4, FILLER, count_tokens=lambda t: len(t.split()))
    assert abs(doc.meta['n_tokens'] - 4_000) / 4_000 < 0.08


def test_load_synthetic_splits_differ_and_are_reproducible():
    a = load_synthetic([16_000], 2, seed=0, split='dev')
    b = load_synthetic([16_000], 2, seed=0, split='dev')
    c = load_synthetic([16_000], 2, seed=0, split='eval')
    assert [d.text for d in a] == [d.text for d in b]
    assert {d.text for d in a}.isdisjoint(d.text for d in c)
    assert len(a) == 2 and all(d.source == 'synthetic' for d in a)

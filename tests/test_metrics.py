import json

import pytest

from hilda.metrics import exact_match, f1, normalize_answer, score
from hilda.types import Question, TagEvent, Trace


def make_trace(answer='Paris', system='da', focused=(1, 2), attended=None, events=(), used_global=True, full=1000):
    return Trace(
        doc_id='d', question_id='q', system=system, response='', answer=answer, stop_reason='answer',
        n_generated=12, prefix_tokens=0, suffix_tokens=0, map_tokens=0,
        attended_by_mode=attended if attended is not None else {'global': 300, 'focus': 100},
        steps_by_mode={}, attended_blocks=0, full_attention_tokens=full, tag_events=list(events),
        focused_chunks=list(focused), routed_pages=[], used_global=used_global, wall_seconds=0.0,
    )


SHORT = Question('q', 'Capital of France?', ('Paris',), 'short')
LONG = Question('q', 'Describe.', ('the red house on the hill',), 'long')
CHOICE = Question('q', 'Pick\n1. seven\n2. six\n3. five', ('3', 'five'), 'choice')
ORDER = Question('q', 'Order\n1.a\n2.b\n3.c', ('2,1,3',), 'choice')


def test_normalization_follows_squad():
    assert normalize_answer('The  Eiffel-Tower!') == 'eiffeltower'
    assert exact_match('the Paris.', ('Paris',)) == 1.0
    assert f1('red house', ('the red house on the hill',)) == pytest.approx(2 * 1 * 0.5 / 1.5)
    assert f1('blue', ('red',)) == 0.0


def test_short_correct_contains_the_answer_while_em_stays_strict():
    assert score(make_trace('Paris'), SHORT, frozenset({1}))['correct'] is True
    contained = score(make_trace('Paris, France'), SHORT, frozenset({1}))
    assert contained['correct'] is True and contained['em'] == 0.0
    assert score(make_trace('Lyon'), SHORT, frozenset({1}))['correct'] is False


def test_long_correct_uses_f1_threshold():
    assert score(make_trace('red house on hill'), LONG, frozenset())['correct'] is True
    assert score(make_trace('a green barn'), LONG, frozenset())['correct'] is False


@pytest.mark.parametrize('pred,ok', [('3', True), ('3. five', True), ('Answer: 3', True), ('five', True),
                                     ('2', False), ('seven', False), ('13', False)])
def test_choice_matches_number_or_option_text(pred, ok):
    assert score(make_trace(pred), CHOICE, frozenset())['correct'] is ok


def test_ordering_choice_compares_sequences():
    assert score(make_trace('2, 1, 3'), ORDER, frozenset())['correct'] is True
    assert score(make_trace('1,2,3'), ORDER, frozenset())['correct'] is False


def test_ordering_answered_as_a_list_of_option_texts_is_matched_by_text():
    q = Question('q', 'Order\n1. Rock\n2. DJ\n3. Jazz\n4. turbo-folk', ('3,1,4,2',), 'choice',
                 options=('Rock', 'DJ', 'Jazz', 'turbo-folk'))
    renumbered = 'The order is:\n1. Jazz (1952)\n2. Rock\n3. turbo-folk\n4. DJ'
    original_numbers = '3. Jazz\n1. Rock\n4. turbo-folk\n2. DJ'
    wrong_order = '3. Jazz\n1. Rock\n2. DJ\n4. turbo-folk'
    assert score(make_trace(renumbered), q, frozenset())['correct'] is True
    assert score(make_trace(original_numbers), q, frozenset())['correct'] is True
    assert score(make_trace(wrong_order), q, frozenset())['correct'] is False
    assert score(make_trace(renumbered), ORDER, frozenset())['correct'] is False


def test_no_answer_scores_zero_and_breaks_protocol():
    s = score(make_trace(None), SHORT, frozenset({1}))
    assert (s['has_answer'], s['correct'], s['em'], s['f1'], s['followed_protocol']) == (False, False, 0.0, 0.0, False)


def test_evidence_recall_and_precision_over_focused_chunks():
    s = score(make_trace(focused=[1, 5, 6]), SHORT, frozenset({1, 2}))
    assert s['evidence_recall'] == 0.5
    assert s['evidence_precision'] == pytest.approx(1 / 3)


def test_evidence_is_none_without_gold_and_for_full_attention():
    s = score(make_trace(), SHORT, frozenset())
    assert s['evidence_recall'] is None and s['evidence_precision'] is None
    full = score(make_trace(system='full', focused=[]), SHORT, frozenset({1}))
    assert full['evidence_recall'] is None
    assert full['followed_protocol'] is None


def test_protocol_requires_focus_and_answer():
    assert score(make_trace(focused=[3]), SHORT, frozenset())['followed_protocol'] is True
    assert score(make_trace(focused=[]), SHORT, frozenset())['followed_protocol'] is False


def test_invalid_refs_sum_over_tag_events():
    events = [TagEvent(0, 'focus', False, (1,), (99, 98)), TagEvent(1, 'focus', False, (2,), (97,))]
    assert score(make_trace(events=events), SHORT, frozenset())['invalid_refs'] == 3


def test_attention_accounting():
    s = score(make_trace(attended={'global': 300, 'focus': 100}, full=1000), SHORT, frozenset())
    assert s['attended_decode'] == 400
    assert s['savings_vs_full'] == pytest.approx(0.6)
    assert s['share_global'] == pytest.approx(0.75) and s['share_focus'] == pytest.approx(0.25)
    assert s['share_local'] == 0.0


def test_savings_none_without_baseline_and_output_is_json_serializable():
    s = score(make_trace(full=0), SHORT, frozenset({1}))
    assert s['savings_vs_full'] is None
    json.dumps(s)


def test_first_focus_precision_judges_the_first_named_focus():
    from hilda.metrics import first_focus_precision

    events = [{'tag': 'global', 'closing': False, 'ids': []},
              {'tag': 'focus', 'closing': False, 'ids': [4]},
              {'tag': 'focus', 'closing': False, 'ids': [3]}]
    every = [{'tag': 'focus', 'closing': False, 'ids': list(range(1, 9))}]
    assert first_focus_precision(events, [3]) == 0.0
    assert first_focus_precision(events, [4, 7]) == 1.0
    assert first_focus_precision(every, [3]) == 1 / 8
    assert first_focus_precision(events, []) is None
    assert first_focus_precision(events[:1], [3]) is None


def test_a_sentence_containing_the_short_answer_is_correct_but_not_an_exact_match():
    from hilda.metrics import contains_match

    sentence = 'The ensemble Quarmemen is best known for working on the symphony Zozaer.'
    assert contains_match(sentence, ('Zozaer',)) == 1.0
    assert contains_match('the symphony Zozaers', ('Zozaer',)) == 0.0
    assert contains_match('Baena', ('Baenar',)) == 0.0
    assert contains_match('Port Celandine harbor', ('Port Celandine',)) == 1.0

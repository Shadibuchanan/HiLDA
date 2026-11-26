import json

from hilda import refine
from hilda.maps import render_flat, render_root
from hilda.types import Chunk, ContextMap, DirectoryPage, MapEntry, Question, TagEvent, Trace

FACT = 'The ensemble Quarmemen is best known for its work on the symphony Zozaer.'
SHARED = 'The council met again in the spring to settle the matter.'
OTHER = 'The ensemble Brevanti is best known for its work on the symphony Lumar.'
THIRD = 'The ensemble Calderin is best known for its work on the symphony Ostrava.'


def count(text):
    return len(text.split())


def make_chunks(n=16):
    chunks = []
    for i in range(1, n + 1):
        text = f'Section {i} covers filler topic {i}. '
        if i == 6:
            text += FACT + ' '
        if i in (3, 9):
            text += SHARED + ' '
        if i == 11:
            text += OTHER + ' '
        if i == 14:
            text += THIRD + ' '
        chunks.append(Chunk(i, text, 0, len(text), count(text)))
    return chunks


def make_map(chunks):
    pages = [
        DirectoryPage(p + 1, f'page {p + 1} topics', tuple(
            MapEntry(c.id, f'keywords for chunk {c.id}', (f'Name{c.id}',)) for c in chunks[p * 8:(p + 1) * 8]
        ))
        for p in range(len(chunks) // 8)
    ]
    return ContextMap(tuple(pages))


def make_trace(opened, answer, response, stop_reason='answer'):
    events = [TagEvent(i, 'focus', False, (c,)) for i, c in enumerate(opened)]
    return Trace('doc', 'q', 'refined_flat', response, answer, stop_reason, 10, 100, 10, 5,
                 {}, {}, 0, 0, events, list(opened), [], False, 0.0)


class Scripted:
    """Stands in for the model: one reply for the Distiller prompt, one for the Cartographer prompt."""

    def __init__(self, operations=(), distiller=None, cartographer=None, located='NONE', surveyed='NONE'):
        self.surveyed = surveyed
        self.windows = []
        self.distiller = distiller or json.dumps(dict(diagnosis='found it', item_tags={}, cache_candidates=[
            dict(section='context_roadmap', value='where the ensemble is', transferability='x', rationale='y')]))
        self.cartographer = cartographer or json.dumps(dict(reasoning='keep locations', operations=list(operations)))
        self.located = located
        self.prompts = []
        self.tokens_used = 0

    def __call__(self, prompt, max_new_tokens, chunks=None):
        self.prompts.append(prompt)
        self.tokens_used += count(prompt)
        if prompt.startswith('A reader tried'):
            return self.located
        if prompt.startswith('These sentences'):
            self.windows.append(chunks)
            return self.surveyed
        return self.distiller if prompt.startswith('You are an expert analyst') else self.cartographer


QUESTION = Question('q', 'Which symphony is the ensemble Quarmemen best known for working on?', ('Zozaer',), 'short')
ADD_LOCATION = dict(type='ADD', section='context_roadmap', content='Magic Chunk 6: the ensemble Quarmemen and the symphony Zozaer')
TRANSCRIPT = f'<focus magic_chunks="2">nothing here</focus>\n<focus magic_chunks="6">\n- {FACT}\n</focus>\n<answer>Zozaer</answer>'


def test_peek_adds_what_the_reader_found_to_notes_shown_above_the_directory():
    chunks = make_chunks()
    base = make_map(chunks)
    llm = Scripted([ADD_LOCATION])
    state = refine.start(base, llm, count)

    record = refine.update(state, QUESTION, make_trace([2, 6], 'Zozaer', TRANSCRIPT), chunks)

    assert state.cmap.notes == 'Context roadmap:\n- Magic Chunk 6: the ensemble Quarmemen and the symphony Zozaer'
    assert record['operations'] == 1 and record['quotes'] == [[6, FACT]]
    assert state.cmap.pages == base.pages
    for rendered in (render_flat(state.cmap), render_root(state.cmap)):
        assert rendered.startswith('Notes from earlier questions on this document:\nContext roadmap:\n- Magic Chunk 6')
    assert render_flat(base) in render_flat(state.cmap) and render_root(base) in render_root(state.cmap)

    distiller_prompt = llm.prompts[0]
    assert f'- Magic Chunk 6: "{FACT}"' in distiller_prompt
    assert 'Magic Chunks opened with focus, in order: 2, 6' in distiller_prompt
    assert '[Ground Truth not applicable]' in distiller_prompt and 'RLM' not in distiller_prompt
    assert 'Final answer: Zozaer' in distiller_prompt


def test_an_attempt_that_never_answered_still_teaches_the_map_what_was_read():
    chunks = make_chunks()
    llm = Scripted([ADD_LOCATION])
    state = refine.start(make_map(chunks), llm, count)
    stuck = f'<focus magic_chunks="6">{FACT}</focus> Wait, let me re-read. ' * 3

    record = refine.update(state, QUESTION, make_trace([6], None, stuck, 'max_tokens'), chunks)

    assert not record['answered'] and record['quotes'] == [[6, FACT]]
    assert 'No final answer (stopped by max_tokens)' in llm.prompts[0]
    assert 'Magic Chunk 6' in state.cmap.notes


def test_only_sentences_found_in_exactly_one_chunk_count_as_copied():
    chunks = make_chunks()
    transcript = f'* "{FACT}"\n{SHARED}\nToo short here.\nThe reader invented this whole sentence about nothing at all.'
    assert refine.copied_sentences(transcript, chunks) == [(6, FACT)]


def test_replies_that_are_not_valid_json_leave_the_map_as_it_was():
    chunks = make_chunks()
    base = make_map(chunks)
    state = refine.start(base, Scripted(distiller='I could not decide.', cartographer='No edits, sorry.'), count)

    record = refine.update(state, QUESTION, make_trace([6], 'Zozaer', TRANSCRIPT), chunks)

    assert record['operations'] == 0
    assert state.cmap == base and render_flat(state.cmap) == render_flat(base)


def test_notes_over_budget_lose_their_lowest_scored_items_first():
    chunks = make_chunks()
    adds = [dict(type='ADD', section='context_roadmap', content=f'Magic Chunk {i}: ' + 'detail ' * 12) for i in range(1, 9)]
    state = refine.start(make_map(chunks), Scripted(adds), count, budget=150)
    refine.update(state, QUESTION, make_trace([6], 'Zozaer', TRANSCRIPT), chunks)
    first_ids = [item.id for item in state.policy.cmap.items()]
    assert count(state.policy.current_map_text) <= 150 and 0 < len(first_ids) < 8

    keep = first_ids[-1]
    tags = json.dumps(dict(diagnosis='', item_tags={keep: 'helpful'}, cache_candidates=[]))
    more = [dict(type='ADD', section='context_roadmap', content=f'Magic Chunk {i}: ' + 'detail ' * 12) for i in range(9, 13)]
    state.policy.client.model = Scripted(more, distiller=tags)
    refine.update(state, QUESTION, make_trace([6], 'Zozaer', TRANSCRIPT), chunks)

    assert count(state.policy.current_map_text) <= 150
    assert keep in [item.id for item in state.policy.cmap.items()]


def test_a_scout_locates_the_evidence_and_only_verified_sentences_reach_the_distiller():
    chunks = make_chunks()
    scout = Scripted(located=f'Magic Chunk 2: "{FACT}"\n**Magic Chunk 4**: "The ensemble never existed in this document at all."\n'
                             f'Magic Chunk 3: "{SHARED}"')
    analyst = Scripted([ADD_LOCATION])
    state = refine.start(make_map(chunks), analyst, count, scout=scout)

    record = refine.update(state, QUESTION, make_trace([2], None, 'nothing useful', 'max_tokens'), chunks)

    assert record['located'] == [[6, FACT], [3, SHARED]]
    assert len(scout.prompts) == 5 and scout.prompts[0].startswith('A reader tried')
    assert 'It did not finish (stopped by max_tokens).' in scout.prompts[0] and len(scout.prompts[0].split()) < 120
    distiller_prompt, cartographer_prompt = analyst.prompts
    assert distiller_prompt.startswith('You are an expert analyst') and '## Verified evidence' in distiller_prompt
    assert f'- Magic Chunk 6: "{FACT}" (the reader did not open this chunk)' in distiller_prompt
    assert 'never existed' not in distiller_prompt
    assert cartographer_prompt.startswith('You are a context map curator')
    assert 'Magic Chunk 6' in state.cmap.notes

    alone = Scripted([ADD_LOCATION])
    record = refine.update(refine.start(make_map(chunks), alone, count), QUESTION, make_trace([2], 'x', 'nothing'), chunks)
    assert record['located'] is None and 'Verified evidence' not in alone.prompts[0]
    assert 'located by a reviewer' not in alone.prompts[0]


def test_a_survey_copies_other_facts_of_the_same_kind_once_and_indexes_them_in_the_roadmap():
    chunks = make_chunks()
    scout = Scripted(located=f'Magic Chunk 6: "{FACT}"',
                     surveyed=f'Magic Chunk 11: "{OTHER}"\nMagic Chunk 6: "{FACT}"\n'
                              'Magic Chunk 2: "The ensemble Nobody is best known for nothing in this text."')
    state = refine.start(make_map(chunks), Scripted(), count, scout=scout)

    record = refine.update(state, QUESTION, make_trace([2], None, 'nothing useful', 'max_tokens'), chunks)

    assert record['surveyed'] == [[11, OTHER]] and record['indexed'] == 2
    assert state.cmap.notes == f'Context roadmap:\n- Magic Chunk 6: {FACT}\n- Magic Chunk 11: {OTHER}'
    assert scout.prompts[1].startswith('These sentences') and f'Magic Chunk 6: "{FACT}"' in scout.prompts[1]

    again = refine.update(state, QUESTION, make_trace([6], 'Zozaer', TRANSCRIPT), chunks)
    assert again['surveyed'] == [] and again['indexed'] == 0 and len(scout.prompts) == 6

    located_only = Scripted(located=f'Magic Chunk 6: "{FACT}"')
    plain = refine.start(make_map(chunks), Scripted(), count, scout=located_only, survey=False)
    record = refine.update(plain, QUESTION, make_trace([2], None, 'nothing useful', 'max_tokens'), chunks)
    assert record['surveyed'] == [] and len(located_only.prompts) == 1
    assert plain.cmap.notes == f'Context roadmap:\n- Magic Chunk 6: {FACT}'


def test_a_survey_reads_the_document_a_window_of_chunks_at_a_time():
    chunks = make_chunks()
    scout = Scripted(located=f'Magic Chunk 6: "{FACT}"', surveyed=f'Magic Chunk 11: "{OTHER}"\nMagic Chunk 14: "{THIRD}"')
    state = refine.start(make_map(chunks), Scripted(), count, scout=scout)

    record = refine.update(state, QUESTION, make_trace([2], None, 'nothing useful', 'max_tokens'), chunks)

    assert record['surveyed'] == [[11, OTHER], [14, THIRD]] and record['indexed'] == 3
    assert scout.windows == [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]
    assert 'Only Magic Chunks 9 to 12 of the document are shown above.' in scout.prompts[3]


def test_a_review_without_the_text_step_still_indexes_what_the_scout_found():
    chunks = make_chunks()
    scout, analyst = Scripted(located=f'Magic Chunk 6: "{FACT}"'), Scripted(operations=[ADD_LOCATION])
    state = refine.start(make_map(chunks), analyst, count, scout=scout, survey=False)

    record = refine.update(state, QUESTION, make_trace([6], 'Zozaer', TRANSCRIPT), chunks, distill=False)

    assert analyst.prompts == [] and not record['distilled'] and record['operations'] == 0
    assert record['indexed'] == 1 and record['notes'] == state.cmap.notes == f'Context roadmap:\n- Magic Chunk 6: {FACT}'

    record = refine.update(state, QUESTION, make_trace([6], 'Zozaer', TRANSCRIPT), chunks)
    assert len(analyst.prompts) == 2 and record['distilled'] and record['operations'] == 1


def test_a_scout_names_the_chunks_a_question_needs_and_the_question_carries_them():
    chunks = make_chunks()
    prompts = []

    def scout(prompt, max_new_tokens):
        prompts.append(prompt)
        return 'Magic Chunks 6, 11, 6 and 40'

    named = refine.nominate(scout, QUESTION, chunks)

    assert named == [6, 11]
    assert QUESTION.text in prompts[0] and len(prompts[0].split()) < 80
    asked = refine.hinted(QUESTION, named)
    assert asked.text.startswith(QUESTION.text) and asked.text.endswith('suggests opening Magic Chunks 6, 11.')
    assert (asked.id, asked.answers) == (QUESTION.id, QUESTION.answers)
    assert refine.hinted(QUESTION, []) is QUESTION


def test_sentences_the_reader_copied_can_stand_as_the_evidence_without_a_locate_call():
    chunks = make_chunks()
    scout = Scripted(located=f'Magic Chunk 6: "{FACT}"', surveyed=f'Magic Chunk 11: "{OTHER}"')
    state = refine.start(make_map(chunks), Scripted(), count, scout=scout)

    record = refine.update(state, QUESTION, make_trace([2, 6], 'Zozaer', TRANSCRIPT), chunks,
                           distill=False, reader_evidence=True)

    assert record['located'] == [[6, FACT]] and record['located_by'] == 'reader'
    assert not any(p.startswith('A reader tried') for p in scout.prompts)
    assert record['surveyed'] == [[11, OTHER]] and record['indexed'] == 2

    silent = refine.update(state, QUESTION, make_trace([2], None, 'I could not find it.', 'max_tokens'), chunks,
                           distill=False, reader_evidence=True)
    assert silent['located_by'] == 'scout' and silent['located'] == [[6, FACT]]
    assert sum(p.startswith('A reader tried') for p in scout.prompts) == 1


def test_long_sentences_are_cut_short_in_the_roadmap_and_the_budget_still_holds():
    words = ' '.join(f'word{i}' for i in range(40))
    assert refine._entry(4, words) == 'Magic Chunk 4: ' + ' '.join(f'word{i}' for i in range(24)) + ' ...'

    chunks = make_chunks()
    state = refine.start(make_map(chunks), Scripted(), count, budget=150)
    added = refine.index(state.policy, [(i, f'Section {i} holds a fact about topic number {i} of the list.') for i in range(1, 9)])
    assert added == 8 and count(state.policy.current_map_text) <= 150
    assert 0 < len(state.policy.cmap.items()) < 8


def test_only_attempts_that_visibly_struggled_need_a_review():
    assert not refine.needs_review(make_trace([6], 'Zozaer', TRANSCRIPT))
    assert refine.needs_review(make_trace([6], None, 'stuck', 'max_tokens'))
    assert refine.needs_review(make_trace([6], 'Zozaer', 'looping', 'loop'))
    assert refine.needs_review(make_trace([1, 2, 3, 4], 'Zozaer', TRANSCRIPT))
    fell_back = make_trace([6], 'Zozaer', TRANSCRIPT)
    fell_back.used_global = True
    assert refine.needs_review(fell_back)


def test_the_reader_sees_notes_without_item_ids_or_empty_sections():
    peek_map = ('## CONTEXT ROADMAP\n(Index of what the context contains)\n[cr-00001] Magic Chunk 3: the flood\n\n'
                '## DOMAIN CONSTANTS\n(Exact parameters)\n\n## REUSABLE RESULTS\n[rr-00002] Two mayors served in total\n')
    assert refine.reader_notes(peek_map) == ('Context roadmap:\n- Magic Chunk 3: the flood\n'
                                             'Reusable results:\n- Two mayors served in total')
    assert refine.reader_notes('## CONTEXT ROADMAP\n(Index)\n') == ''
    echoed = '## CONTEXT ROADMAP\n[cr-00003] [cr-00001] Magic Chunk 3: the flood\n[cr-00004] magic chunk 3: The Flood\n'
    assert refine.reader_notes(echoed) == 'Context roadmap:\n- Magic Chunk 3: the flood'

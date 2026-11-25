from hilda import refine
from hilda.maps import PAGE_BUDGET, ROOT_BUDGET, render_page, render_root
from hilda.types import Chunk, ContextMap, DirectoryPage, MapEntry, Question, TagEvent, Trace


def count(text):
    return len(text.split())


def make_chunks(n=16):
    chunks = []
    for i in range(1, n + 1):
        text = f'Section {i} covers filler topic {i}. '
        if i == 6:
            text += 'The ensemble Quarmemen is best known for its work on the symphony Zozaer. '
        if i == 11:
            text += 'The archive of the symphony Zozaer is kept by the curator Thessaly. '
        chunks.append(Chunk(i, text, 0, len(text), count(text)))
    return chunks


def make_map(chunks, description='keywords for chunk'):
    pages = [
        DirectoryPage(p + 1, f'page {p + 1} topics', tuple(
            MapEntry(c.id, f'{description} {c.id}', (f'Name{c.id}',)) for c in chunks[p * 8:(p + 1) * 8]
        ))
        for p in range(len(chunks) // 8)
    ]
    return ContextMap(tuple(pages))


def make_trace(opened, answer, used_global=False, response='transcript'):
    events = [TagEvent(i, 'focus', False, (c,)) for i, c in enumerate(opened)]
    return Trace('doc', 'q', 'refined_hier', response, answer, 'answer' if answer else 'max_tokens', 10, 100, 10, 5,
                 {}, {}, 0, 0, events, list(opened), [], used_global, 0.0)


class Scripted:
    """Stands in for the model: replies by prompt kind and records every prompt."""

    def __init__(self, distiller='', cartographer=''):
        self.replies = {'A reader answered': distiller, 'You maintain the table': cartographer}
        self.prompts = []
        self.tokens_used = 0

    def __call__(self, prompt, max_new_tokens):
        self.prompts.append(prompt)
        self.tokens_used += count(prompt)
        return next(reply for start, reply in self.replies.items() if prompt.startswith(start))


QUESTION = Question('q', 'Which symphony is the ensemble Quarmemen best known for working on?', ('Zozaer',), 'short')
DISTILLED = ('Chunk 2: unhelpful - about another ensemble\n'
             'Chunk 6: helpful - states that Quarmemen worked on the symphony Zozaer\n'
             'Terms: Quarmemen; Zozaer; Invented Name')
EDITED = ('Description: ensemble Quarmemen and its symphony Zozaer\n'
          'Aliases: Quarmemen; Mentioned Nowhere\n'
          'Shortcut: Quarmemen symphony')


def entry(state, chunk_id):
    return next(e for p in state.cmap.pages for e in p.entries if e.chunk_id == chunk_id)


def test_a_corrected_question_rewrites_the_chunk_that_answered_it():
    chunks = make_chunks()
    state = refine.start(make_map(chunks))
    llm = Scripted(DISTILLED, EDITED)

    record = refine.update(state, QUESTION, make_trace([2, 6], 'Zozaer'), chunks, llm, count)

    assert record['credited'] == [6] and record['misleading'] == [2]
    assert state.scores == {6: 1, 2: -1}
    assert entry(state, 6).description == 'ensemble Quarmemen and its symphony Zozaer'
    assert entry(state, 6).aliases == ('Name6', 'Quarmemen', 'Zozaer')
    assert state.cmap.shortcuts == ('Quarmemen symphony: Magic Chunk 6',)
    assert entry(state, 2) == MapEntry(2, 'keywords for chunk 2', ('Name2',))
    assert refine.chunk_ids(state.cmap) == [c.id for c in chunks]
    assert 'Zozaer' in llm.prompts[0] and 'gold' not in llm.prompts[0].lower()


def test_an_attempt_without_an_answer_changes_nothing_and_calls_no_model():
    chunks = make_chunks()
    base = make_map(chunks)
    state = refine.start(base)
    llm = Scripted()

    record = refine.update(state, QUESTION, make_trace([2], None), chunks, llm, count)

    assert record['outcome'] == 'no answer'
    assert state.cmap == base and state.scores == {} and state.misses == {2: 1}
    assert llm.prompts == []


def test_an_answer_found_after_reading_everything_credits_the_chunk_that_contains_it():
    chunks = make_chunks()
    state = refine.start(make_map(chunks))
    llm = Scripted('Chunk 2: unhelpful - unrelated\nTerms: Quarmemen', EDITED)
    question = Question('q', 'Which ensemble worked on the symphony with the curator Thessaly?', ('Quarmemen',), 'short')

    record = refine.update(state, question, make_trace([2], 'Quarmemen', used_global=True), chunks, llm, count)

    assert record['located'] == [6] and record['credited'] == [6]
    assert state.scores[6] == 1


def test_an_answer_string_found_in_many_chunks_locates_nothing():
    chunks = make_chunks()
    nav = refine.navigation(make_trace([], 'filler topic', used_global=True), chunks)
    assert nav.located == ()


def test_an_unjudged_attempt_only_counts_a_miss():
    chunks = make_chunks()
    state = refine.start(make_map(chunks))
    llm = Scripted('I cannot tell.', EDITED)
    long_answer = 'The council debated the matter for several months before reaching any agreement at all'

    record = refine.update(state, QUESTION, make_trace([3], long_answer), chunks, llm, count)

    assert record['outcome'] == 'no credit'
    assert state.scores == {} and state.misses == {3: 1}
    assert len(llm.prompts) == 1


def test_a_full_root_drops_its_lowest_scored_shortcut_and_keeps_every_entry():
    chunks = make_chunks()
    state = refine.start(make_map(chunks))
    filler = ' '.join(['lookup'] * 9)
    state.shortcuts = [refine.Shortcut(f'{filler} {i}', [i], score=1 if i == 3 else 0, age=i) for i in range(1, 60)]

    events = refine.evict(state, count)

    assert count(render_root(state.cmap)) <= ROOT_BUDGET
    kept = [s.chunks[0] for s in state.shortcuts]
    assert 3 in kept and 1 not in kept and kept == sorted(kept)
    assert any('dropped shortcut' in e for e in events)
    assert refine.chunk_ids(state.cmap) == [c.id for c in chunks]


def test_a_full_page_shortens_its_lowest_scored_entry_and_leaves_the_root_alone():
    chunks = make_chunks()
    long_description = ' '.join(['detail'] * 62)
    state = refine.start(make_map(chunks, long_description))
    state.shortcuts = [refine.Shortcut('Quarmemen symphony', [6])]
    state.scores = {c.id: 1 for c in chunks}
    state.scores[4] = -1

    events = refine.evict(state, count)

    first = state.cmap.pages[0]
    assert count(render_page(first)) <= PAGE_BUDGET
    assert len(next(e for e in first.entries if e.chunk_id == 4).description.split()) < 63
    assert all(len(e.description.split()) == 63 for e in first.entries if e.chunk_id != 4)
    assert [s.term for s in state.shortcuts] == ['Quarmemen symphony']
    assert any('shortened chunk 4' in e for e in events)
    assert refine.chunk_ids(state.cmap) == [c.id for c in chunks]


def test_a_phrase_that_leads_to_two_chunks_keeps_both_with_the_higher_scored_first():
    chunks = make_chunks()
    state = refine.start(make_map(chunks))
    shortcut = 'Description: symphony Zozaer\nAliases: Zozaer\nShortcut: Zozaer symphony'
    refine.update(state, QUESTION, make_trace([6], 'Zozaer'), chunks,
                  Scripted('Chunk 6: helpful - names the symphony\nTerms: Zozaer', shortcut), count)
    archive = Question('q2', 'Who keeps the archive of the symphony Zozaer?', ('Thessaly',), 'short')
    for _ in range(2):
        refine.update(state, archive, make_trace([11], 'Thessaly'), chunks,
                      Scripted('Chunk 11: helpful - names the curator\nTerms: Thessaly', shortcut), count)

    assert state.scores == {6: 1, 11: 2}
    assert state.cmap.shortcuts == ('Zozaer symphony: Magic Chunks 11, 6',)


def test_replies_wrapped_in_markdown_are_still_read():
    chunks = make_chunks()
    verdicts, terms = refine.parse_distiller(
        '**Chunk 2:** unhelpful - about another ensemble\n'
        '* **Chunk 6**: Helpful – names the symphony\n'
        '**Terms:** Quarmemen; `Zozaer`',
        (2, 6))
    assert verdicts == {2: ('unhelpful', 'about another ensemble'), 6: ('helpful', 'names the symphony')}
    assert terms == ('Quarmemen', 'Zozaer')

    entry, shortcut = refine.parse_cartographer(
        '**Description:** ensemble Quarmemen and the symphony Zozaer\n'
        '**Aliases:** Quarmemen; **Zozaer**\n'
        '**Shortcut:** "Quarmemen symphony".',
        MapEntry(6, 'old', ()), chunks[5], ())
    assert entry == MapEntry(6, 'ensemble Quarmemen and the symphony Zozaer', ('Quarmemen', 'Zozaer'))
    assert shortcut == 'Quarmemen symphony'

import pytest

from hilda.chunking import chunk_document
from hilda.maps import ExtractiveDescriber, build_map, render_flat, render_page
from hilda.prompt import build_prefix, build_suffix, user_message
from hilda.types import SYSTEMS, Layout
from tests.tiny_models import GEMMA4, SMOL, make_document, tokenizer


@pytest.fixture(params=[SMOL, GEMMA4], ids=['smollm2', 'gemma4'])
def setup(request):
    tok = tokenizer(request.param)

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    doc = make_document(n_paragraphs=40)
    chunks = chunk_document(doc, encode, target_tokens=60, max_tokens=80)
    cmap = build_map(chunks, ExtractiveDescriber(), lambda t: len(encode(t)))
    assert len(cmap.pages) >= 2
    return tok, doc, chunks, cmap


def decode(tok, ids):
    return tok.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)


def chat(tok, content):
    return tok.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True)


def test_shared_prefix_plus_each_suffix_is_the_full_chat_prompt(setup):
    tok, doc, chunks, cmap = setup
    prefix = build_prefix(tok, chunks)

    for system in SYSTEMS.values():
        for question in doc.questions:
            suffix = build_suffix(tok, len(prefix.ids), system, cmap, question)
            expected = chat(tok, user_message(chunks, system, cmap, question))
            assert decode(tok, prefix.ids + suffix.ids) == expected, system.name
            assert question.text in decode(tok, suffix.ids)


def test_prefix_does_not_depend_on_system_or_question(setup):
    tok, doc, chunks, cmap = setup
    first = build_prefix(tok, chunks)
    assert build_prefix(tok, chunks) == first
    assert all(c.text not in decode(tok, build_suffix(tok, len(first.ids), s, cmap, doc.questions[0]).ids)
               for s in SYSTEMS.values() for c in chunks)


def test_chunk_spans_decode_to_chunk_text(setup):
    tok, doc, chunks, cmap = setup
    prefix = build_prefix(tok, chunks)

    assert sorted(prefix.chunk_spans) == [c.id for c in chunks]
    for c in chunks:
        start, end = prefix.chunk_spans[c.id]
        assert decode(tok, prefix.ids[start:end]) == c.text


def test_page_spans_exist_only_for_the_hierarchical_map_and_decode_to_pages(setup):
    tok, doc, chunks, cmap = setup
    prefix = build_prefix(tok, chunks)
    question = doc.questions[0]

    for system in SYSTEMS.values():
        suffix = build_suffix(tok, len(prefix.ids), system, cmap, question)
        full = prefix.ids + suffix.ids
        if system.layout is Layout.HIERARCHICAL:
            assert sorted(suffix.page_spans) == [p.id for p in cmap.pages]
            for page in cmap.pages:
                start, end = suffix.page_spans[page.id]
                assert start >= len(prefix.ids)
                assert decode(tok, full[start:end]) == render_page(page)
        else:
            assert suffix.page_spans == {}
        assert (suffix.map_tokens > 0) == (system.layout is not Layout.NONE)


def test_the_quick_map_shows_the_same_directory_and_asks_for_the_answer_at_once(setup):
    tok, doc, chunks, cmap = setup
    question = doc.questions[0]
    careful = user_message(chunks, SYSTEMS['static_flat'], cmap, question)
    quick = user_message(chunks, SYSTEMS['quick_flat'], cmap, question)

    assert render_flat(cmap) in careful and render_flat(cmap) in quick
    assert 'copy the relevant sentences' in careful and '<local>' in careful
    assert 'Answer from their text at once' in quick
    assert 'copy the relevant sentences' not in quick and '<local>' not in quick


def test_a_map_that_opens_neighbours_says_so_and_changes_nothing_else(setup):
    tok, doc, chunks, cmap = setup
    question = doc.questions[0]
    quick = user_message(chunks, SYSTEMS['quick_flat'], cmap, question)
    wide = user_message(chunks, SYSTEMS['quick_reach1'], cmap, question)

    named = 'Those magic chunks are visible from then on'
    assert named in quick
    assert wide == quick.replace(named, 'Those magic chunks and the one on each side of each of them are visible from then on')

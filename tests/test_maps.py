import re

import pytest

from hilda.maps import (
    PAGE_BUDGET,
    ROOT_BUDGET,
    ExtractiveDescriber,
    LLMDescriber,
    READ_PAGE_BUDGET,
    ReadingDescriber,
    build_map,
    render_flat,
    render_page,
    render_root,
)
from hilda.types import Chunk, MapEntry
from tests.tiny_models import NAMES, SMOL, WORDS, tiny_llama, tokenizer


def make_chunks(n):
    chunks, start = [], 0
    for i in range(n):
        name = NAMES[i % len(NAMES)]
        text = (f'{name} met the {WORDS[i % len(WORDS)]} crew near Port Halden. '
                + ' '.join(WORDS[(i * 7 + j) % len(WORDS)] for j in range(150)) + '\n\n')
        chunks.append(Chunk(i + 1, text, start, start + len(text), len(text.split())))
        start += len(text)
    return chunks


class VerboseDescriber:
    # describes with far more text than the budgets allow, so trimming has to happen
    tokens_used = 0

    def describe_chunks(self, chunks):
        return [MapEntry(c.id, c.text, tuple(c.text.split()[:30])) for c in chunks]

    def describe_page(self, entries, chunks):
        return ' '.join(c.text for c in chunks)


def count(text):
    return len(tokenizer(SMOL).encode(text, add_special_tokens=False))


def chunk_ids_in(text):
    return {int(m) for m in re.findall(r'About chunk (\d+)', text)}


@pytest.mark.parametrize('n_chunks', [8, 16, 32])
@pytest.mark.parametrize('describer', [VerboseDescriber(), ExtractiveDescriber()], ids=['verbose', 'extractive'])
def test_budgets_hold_and_every_chunk_stays_reachable(n_chunks, describer):
    chunks = make_chunks(n_chunks)
    cmap = build_map(chunks, describer, count)

    assert [p.id for p in cmap.pages] == list(range(1, n_chunks // 8 + 1))
    assert count(render_root(cmap)) <= ROOT_BUDGET
    for page in cmap.pages:
        assert count(render_page(page)) <= PAGE_BUDGET
        assert [e.chunk_id for e in page.entries] == list(range(page.id * 8 - 7, page.id * 8 + 1))
        assert chunk_ids_in(render_page(page)) == {e.chunk_id for e in page.entries}
    for page in cmap.pages:
        assert f'Page {page.id} (Magic Chunks {page.id * 8 - 7}-{page.id * 8})' in render_root(cmap)
    assert chunk_ids_in(render_flat(cmap)) == {c.id for c in chunks}


def test_verbose_descriptions_are_trimmed_not_dropped():
    cmap = build_map(make_chunks(8), VerboseDescriber(), count)
    entries = cmap.pages[0].entries
    assert all(e.description for e in entries)
    assert all(len(e.description.split()) < 150 for e in entries)


def test_flat_rendering_carries_the_hierarchical_information():
    cmap = build_map(make_chunks(16), ExtractiveDescriber(), count)
    flat = render_flat(cmap)
    for page in cmap.pages:
        assert render_page(page) in flat
        assert page.description in flat


def test_extractive_entries_come_from_their_own_chunk_text():
    chunks = make_chunks(16)
    cmap = build_map(chunks, ExtractiveDescriber(), count)
    by_id = {c.id: c.text for c in chunks}

    assert cmap.construction_tokens == 0
    for page in cmap.pages:
        for entry in page.entries:
            text = by_id[entry.chunk_id].lower()
            keywords = entry.description.split(', ')
            assert keywords and all(k in text for k in keywords)
            assert all(alias.lower() in text for alias in entry.aliases)
    assert 'Port Halden' in cmap.pages[0].entries[0].aliases


def test_a_name_unique_to_one_chunk_becomes_its_alias():
    chunks = make_chunks(8)
    needle = 'Then the fund Frarkaer is best known for its work on the currency Baenar.'
    texts = [c.text + (f' {needle}' if c.id == 5 else '') for c in chunks]
    starts = [0]
    for t in texts:
        starts.append(starts[-1] + len(t))
    chunks = [Chunk(c.id, t, s, e, count(t)) for c, t, s, e in zip(chunks, texts, starts, starts[1:])]

    entries = {e.chunk_id: e for p in build_map(chunks, ExtractiveDescriber(), count).pages for e in p.entries}

    assert {'Frarkaer', 'Baenar'} <= set(entries[5].aliases)
    assert all('Then' not in e.aliases for e in entries.values())
    assert all('Frarkaer' not in e.aliases for i, e in entries.items() if i != 5)


def test_llm_describer_counts_construction_tokens_and_keeps_aliases_grounded():
    tok = tokenizer(SMOL)
    describer = LLMDescriber(tiny_llama(len(tok)), tok, max_new_tokens=6)
    chunks = make_chunks(8)
    cmap = build_map(chunks, describer, count)

    prompt_floor = sum(c.n_tokens for c in chunks)
    assert cmap.construction_tokens > prompt_floor
    assert cmap.construction_tokens == describer.tokens_used
    assert count(render_page(cmap.pages[0])) <= PAGE_BUDGET
    for entry, chunk in zip(cmap.pages[0].entries, chunks):
        assert all(alias.lower() in chunk.text.lower() for alias in entry.aliases)


def test_a_first_pass_map_reads_each_chunk_alone_and_keeps_only_aliases_the_chunk_holds():
    chunks = make_chunks(10)

    class Reader:
        tokens_used = 0

        def __init__(self):
            self.calls = []

        def __call__(self, prompt, max_new_tokens, chunks=None):
            self.calls.append((prompt, chunks))
            self.tokens_used += 50
            (chunk_id,) = chunks
            return f'Description: what chunk {chunk_id} states.\nAliases: Port Halden; Mount Nowhere'

    reader = Reader()
    cmap = build_map(chunks, ReadingDescriber(reader), count, READ_PAGE_BUDGET)

    assert [visible for _, visible in reader.calls] == [[c.id] for c in chunks]
    assert all(f'Magic Chunk {c.id} ' in prompt for (prompt, _), c in zip(reader.calls, chunks))
    entries = [e for page in cmap.pages for e in page.entries]
    assert [e.description for e in entries] == [f'what chunk {c.id} states.' for c in chunks]
    assert all(e.aliases == ('Port Halden',) for e in entries)
    assert cmap.construction_tokens == 500
    assert all(count(render_page(page)) <= READ_PAGE_BUDGET for page in cmap.pages)

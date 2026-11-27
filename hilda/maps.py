from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import replace
from typing import Callable, Protocol, Sequence

import torch

from hilda.types import Chunk, ContextMap, DirectoryPage, MapEntry

PAGE_SIZE = 8
PAGE_BUDGET = 512
ROOT_BUDGET = 512

CountTokens = Callable[[str], int]


class Describer(Protocol):
    tokens_used: int

    def describe_chunks(self, chunks: Sequence[Chunk]) -> list[MapEntry]: ...

    def describe_page(self, entries: Sequence[MapEntry], chunks: Sequence[Chunk]) -> str: ...


def build_map(chunks: Sequence[Chunk], describer: Describer, count_tokens: CountTokens,
              page_budget: int = PAGE_BUDGET) -> ContextMap:
    tokens_before = describer.tokens_used
    entries = describer.describe_chunks(chunks)
    assert [e.chunk_id for e in entries] == [c.id for c in chunks], 'every chunk needs exactly one entry'

    pages = []
    for start in range(0, len(chunks), PAGE_SIZE):
        group = entries[start:start + PAGE_SIZE]
        description = describer.describe_page(group, chunks[start:start + PAGE_SIZE])
        pages.append(DirectoryPage(len(pages) + 1, description, tuple(group)))

    cmap = ContextMap(tuple(pages), (), describer.tokens_used - tokens_before)
    cmap = _fit(lambda k: _cap_root(cmap, k), lambda m: count_tokens(render_root(m)), ROOT_BUDGET)
    return replace(cmap, pages=tuple(
        _fit(lambda k, p=page: _cap_page(p, k), lambda p: count_tokens(render_page(p)), page_budget)
        for page in cmap.pages
    ))


def render_page(page: DirectoryPage) -> str:
    lines = [_labelled(f'Directory page {page.id}', page.description)]
    for entry in page.entries:
        # not the heading a chunk has in the document, or a reader takes this line for the chunk's text
        line = _labelled(f'- About chunk {entry.chunk_id}', entry.description)
        if entry.aliases:
            line += f' (aliases: {"; ".join(entry.aliases)})'
        lines.append(line)
    return '\n'.join(lines)


def render_root(cmap: ContextMap) -> str:
    lines = _notes_block(cmap)
    if cmap.shortcuts:
        lines += ['Shortcuts:', *(f'- {s}' for s in cmap.shortcuts), '']
    lines.append('Directory root:')
    for page in cmap.pages:
        first, last = page.entries[0].chunk_id, page.entries[-1].chunk_id
        lines.append(_labelled(f'- Page {page.id} (Magic Chunks {first}-{last})', page.description))
    return '\n'.join(lines)


def render_flat(cmap: ContextMap) -> str:
    blocks = ['\n'.join(_notes_block(cmap)[:-1])] if cmap.notes else []
    if cmap.shortcuts:
        blocks.append('\n'.join(['Shortcuts:', *(f'- {s}' for s in cmap.shortcuts)]))
    blocks += [render_page(page) for page in cmap.pages]
    return '\n\n'.join(blocks)


def _notes_block(cmap: ContextMap) -> list[str]:
    if not cmap.notes:
        return []
    return ['Notes from earlier questions on this document:', cmap.notes, '']


def _labelled(label: str, description: str) -> str:
    return f'{label}: {description}' if description else label


def _cap_words(text: str, k: int) -> str:
    return ' '.join(text.split()[:k])


def _cap_page(page: DirectoryPage, k: int) -> DirectoryPage:
    return DirectoryPage(page.id, _cap_words(page.description, k), tuple(
        MapEntry(e.chunk_id, _cap_words(e.description, k), e.aliases[:k]) for e in page.entries
    ))


def _cap_root(cmap: ContextMap, k: int) -> ContextMap:
    return replace(
        cmap,
        pages=tuple(replace(p, description=_cap_words(p.description, k)) for p in cmap.pages),
        shortcuts=tuple(s for s in (_cap_words(s, k) for s in cmap.shortcuts) if s),
    )


def _fit(capped, cost, budget):
    # largest word cap whose rendering fits; ids and page structure are never trimmed,
    # so every chunk stays reachable
    lo, hi = 0, 10_000
    if cost(capped(hi)) <= budget:
        return capped(hi)
    assert cost(capped(lo)) <= budget, f'even bare ids exceed the {budget}-token budget'
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if cost(capped(mid)) <= budget else (lo, mid)
    return capped(lo)


STOPWORDS = frozenset('''
a about above after again against all also am an and any are as at be because been before being below between
both but by can could did do does doing down during each few for from further had has have having he her here hers
herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on once
only or other our ours ourselves out over own same she should so some such than that the their theirs them
themselves then there these they this those through to too under until up very was we were what when where which
while who whom why will with would you your yours yourself yourselves one two three may might must shall upon
however although though yet many much every within without among across along around since per via its
'''.split())

WORD = re.compile(r"[A-Za-z][A-Za-z'-]{2,}")
NAME = re.compile(r"\b[A-Z][a-z]+(?:[ -][A-Z][a-z]+)*\b")


class ExtractiveDescriber:
    tokens_used = 0

    def __init__(self, keywords: int = 8, aliases: int = 4):
        self.keywords = keywords
        self.aliases = aliases

    def describe_chunks(self, chunks: Sequence[Chunk]) -> list[MapEntry]:
        counts = [Counter(w for w in map(str.lower, WORD.findall(c.text)) if w not in STOPWORDS) for c in chunks]
        df = Counter(w for tf in counts for w in tf)
        n = len(chunks)
        entries = []
        for chunk, tf in zip(chunks, counts):
            score = {w: f * (math.log((1 + n) / (1 + df[w])) + 1) for w, f in tf.items()}
            keywords = sorted(score, key=lambda w: (-score[w], w))[:self.keywords]
            entries.append(MapEntry(chunk.id, ', '.join(keywords), ()))
        names = [_names(c.text) for c in chunks]
        name_df = Counter(a for found in names for a in found)
        # names found in the fewest chunks go first: they are what tells chunks apart
        return [
            replace(entry, aliases=tuple(sorted(found, key=lambda a: (name_df[a], -found[a], a))[:self.aliases]))
            for entry, found in zip(entries, names)
        ]

    def describe_page(self, entries: Sequence[MapEntry], chunks: Sequence[Chunk]) -> str:
        return ', '.join(dict.fromkeys(w for e in entries for w in e.description.split(', ')[:2] if w))


def _names(text: str) -> Counter:
    found = Counter()
    for m in NAME.finditer(text):
        words = m.group().split(' ')
        while words and words[0].lower() in STOPWORDS:
            words.pop(0)
        if not words or (len(words) == 1 and (len(words[0]) < 4 or _starts_sentence(text, m.start()))):
            continue
        found[' '.join(words)] += 1
    return found


def _starts_sentence(text: str, at: int) -> bool:
    before = text[:at].rstrip(' "\'([')
    return not before or before[-1] in '.!?\n:'


CHUNK_PROMPT = """Describe the passage below for a table of contents.

Passage:
{text}

Reply in exactly this format:
Description: <one sentence, at most 30 words>
Aliases: <up to 5 names or key terms copied exactly from the passage, separated by semicolons>"""

PAGE_PROMPT = """These are descriptions of consecutive sections of one document:
{descriptions}

Write one sentence of at most 40 words saying what these sections cover together. Reply with the sentence only."""


class TextGenerator:
    """Greedy chat completion on the frozen model; counts every prompt and reply token,
    and the KV reads of each call under full attention."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.tokens_used = 0
        self.reads_used = 0

    @torch.inference_mode()
    def __call__(self, prompt: str, max_new_tokens: int) -> str:
        text = self.tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True
        )
        ids = torch.tensor([self.tokenizer.encode(text, add_special_tokens=False)], device=self.model.device)
        out = self.model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        )
        self.tokens_used += out.shape[1]
        self.reads_used += out.shape[1] * (out.shape[1] + 1) // 2
        return self.tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


class LLMDescriber:
    def __init__(self, model, tokenizer, max_new_tokens: int = 96):
        self.generate = TextGenerator(model, tokenizer)
        self.max_new_tokens = max_new_tokens

    @property
    def tokens_used(self) -> int:
        return self.generate.tokens_used

    def describe_chunks(self, chunks: Sequence[Chunk]) -> list[MapEntry]:
        return [self._describe_chunk(chunk) for chunk in chunks]

    def describe_page(self, entries: Sequence[MapEntry], chunks: Sequence[Chunk]) -> str:
        listing = '\n'.join(f'- {e.description}' for e in entries)
        return first_line(self.generate(PAGE_PROMPT.format(descriptions=listing), self.max_new_tokens))

    def _describe_chunk(self, chunk: Chunk) -> MapEntry:
        return _entry(chunk, self.generate(CHUNK_PROMPT.format(text=chunk.text), self.max_new_tokens))


READ_PROMPT = """Write the index entry for Magic Chunk {chunk} of the document above. A reader who cannot see the chunk will use the entry to decide whether to open it.

Reply in exactly this format:
Description: <at most {words} words naming the specific events, people, places, dates and figures the chunk states>
Aliases: <up to {aliases} names or key terms copied exactly from the chunk, separated by semicolons>"""
READ_PAGE_BUDGET = 768


class ReadingDescriber:
    """Entries written by a model that reads each chunk once from the document's own cache.

    `reader` answers free text with only the named chunks of the document visible, so an entry
    costs the reads of one chunk and not of a second pass over its text.
    """

    def __init__(self, reader, max_new_tokens: int = 128, words: int = 40, aliases: int = 6):
        self.reader = reader
        self.max_new_tokens = max_new_tokens
        self.words = words
        self.aliases = aliases

    @property
    def tokens_used(self) -> int:
        return self.reader.tokens_used

    def describe_chunks(self, chunks: Sequence[Chunk]) -> list[MapEntry]:
        return [
            _entry(chunk, self.reader(READ_PROMPT.format(chunk=chunk.id, words=self.words, aliases=self.aliases),
                                      self.max_new_tokens, chunks=[chunk.id]))
            for chunk in chunks
        ]

    def describe_page(self, entries: Sequence[MapEntry], chunks: Sequence[Chunk]) -> str:
        return '; '.join(dict.fromkeys(a for e in entries for a in e.aliases[:2]))


def _entry(chunk: Chunk, reply: str) -> MapEntry:
    """The entry a model's reply describes; aliases the chunk does not contain are dropped."""
    description = reply_field(reply, 'Description') or first_line(reply)
    candidates = (a.strip() for a in (reply_field(reply, 'Aliases') or '').split(';'))
    lowered = chunk.text.lower()
    aliases = tuple(dict.fromkeys(a for a in candidates if a and a.lower() in lowered))
    return MapEntry(chunk.id, description, aliases)


def reply_field(reply: str, name: str) -> str | None:
    match = re.search(rf'{name}\s*:\s*(.+)', reply)
    return match.group(1).strip() if match else None


def first_line(reply: str) -> str:
    return next((line.strip() for line in reply.splitlines() if line.strip()), '')

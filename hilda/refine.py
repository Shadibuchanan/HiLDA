"""Map refinement with PEEK's cache policy, driven by the reader's trajectories.

PEEK (Gu et al., 2026) keeps a small sectioned context map for a recurring context. After each
question its Distiller reviews the trajectory, its Cartographer adds, replaces and deletes map
items under a token budget, and its Evictor drops the lowest-scored items. This module runs
that policy unchanged with a frozen model as the language model. Three things are adapted:

- The prompts describe a reader that opens numbered chunks with attention tags.
- The trajectory lists every sentence the reader copied word for word with its chunk.
- The Distiller can be a scout: a (usually cheaper) model that reviews the trajectory with the
  whole document visible from its own cache, so it can see where the reader went wrong.

No gold answer is consulted, and the chunk directory itself is never edited, so every chunk
stays reachable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol, Sequence

from hilda.maps import CountTokens
from hilda.types import Chunk, ContextMap, Question, Trace

NOTES_BUDGET = 1024
DISTILLER_TOKENS = 700
CARTOGRAPHER_TOKENS = 500
TRANSCRIPT_CHARS = 6000
MIN_QUOTE_WORDS = 6
MAX_QUOTE_WORDS = 45
MAX_QUOTES = 8
# opening more chunks than this for one question means the map did not point the reader anywhere
TARGETED_CHUNKS = 3

PROMPTS = Path(__file__).resolve().parent / 'prompts'
SCOUT_NOTE = """## What you can see

The whole document is above this message, split into the same numbered magic chunks the reader works with. Use it. Find where the evidence for the question actually is, compare that with the chunks the reader opened, and say in your diagnosis where the reader went wrong. Your cache candidates should record what the reader needed to know to go straight to the right place: which Magic Chunk holds which named entities, facts, or topics. Check every location against the document before you propose it.

"""
_SENTENCE = re.compile(r'\n+|(?<=[.!?])\s+')
_TAG = re.compile(r'<[^<>\n]{1,80}>')
_ITEM = re.compile(r'^\[[^\]]+\]\s*(.*)$')
_TRIM = ' \t-*"\'`>'


class TextModel(Protocol):
    tokens_used: int

    def __call__(self, prompt: str, max_new_tokens: int) -> str: ...


class Scout:
    """A model answering free text with a whole document visible from its own cache."""

    def __init__(self, session):
        self.session = session
        self.tokens_used = 0
        self.reads_used = 0

    def __call__(self, prompt: str, max_new_tokens: int) -> str:
        reply, tokens, reads = self.session.ask(prompt, max_new_tokens)
        self.tokens_used += tokens
        self.reads_used += reads
        return reply


class _Client:
    """PEEK's language-model interface; each role sets which model answers and for how long."""

    def __init__(self):
        self.model: TextModel | None = None
        self.max_new_tokens = 0
        self._last = 0

    def completion(self, messages) -> str:
        before = self.model.tokens_used
        reply = self.model(messages[-1]['content'], self.max_new_tokens)
        self._last = self.model.tokens_used - before
        return reply

    def last_usage(self):
        from peek.core.types import Usage

        return Usage(input_tokens=self._last)


class _Role:
    def __init__(self, inner, client: _Client, model: TextModel, limit_name: str):
        self.inner, self.client, self.model, self.limit_name = inner, client, model, limit_name

    def __call__(self, *args, **kwargs):
        self.client.model = self.model
        self.client.max_new_tokens = globals()[self.limit_name]
        return self.inner(*args, **kwargs)


@dataclass
class RefinedMap:
    base: ContextMap
    policy: object
    reviewer: str
    log: list[dict] = field(default_factory=list)

    @property
    def cmap(self) -> ContextMap:
        """The directory as built, plus the notes PEEK has learned so far."""
        return replace(self.base, notes=reader_notes(self.policy.current_map_text))


def start(base: ContextMap, analyst: TextModel, count_tokens: CountTokens, budget: int = NOTES_BUDGET,
          scout: TextModel | None = None) -> RefinedMap:
    """`analyst` writes the map edits from text alone. `scout`, when given, reviews each trajectory
    with the document visible; otherwise the analyst reviews it from the trajectory alone."""
    from peek.core.cartographer import Cartographer
    from peek.core.distiller import Distiller
    from peek.core.policy import CachePolicy

    client = _Client()
    distiller_prompt = (PROMPTS / 'distiller.txt').read_text(encoding='utf-8')
    if scout is not None:
        assert distiller_prompt.count('## Your Task\n') == 1
        distiller_prompt = distiller_prompt.replace('## Your Task\n', SCOUT_NOTE + '## Your Task\n')
    policy = CachePolicy(client=client, token_budget=budget, token_counter=count_tokens)
    policy._distiller = _Role(Distiller(client, prompt=distiller_prompt), client, scout or analyst, 'DISTILLER_TOKENS')
    policy._cartographer = _Role(
        Cartographer(client, prompt=(PROMPTS / 'cartographer.txt').read_text(encoding='utf-8')),
        client, analyst, 'CARTOGRAPHER_TOKENS')
    return RefinedMap(base, policy, 'scout' if scout is not None else 'analyst')


def needs_review(trace: Trace) -> bool:
    """True when the attempt shows, without any gold answer, that the map did not guide the reader."""
    answered = bool(trace.answer and trace.answer.strip())
    return (not answered or trace.stop_reason in ('loop', 'max_tokens') or trace.used_global
            or len(trace.focused_chunks) > TARGETED_CHUNKS)


def update(state: RefinedMap, question: Question, trace: Trace, chunks: Sequence[Chunk]) -> dict:
    """One PEEK step after an adaptation question. Returns the record added to state.log."""
    quotes = copied_sentences(trace.response, chunks)
    result = state.policy.update(trajectory=trajectory(question, trace, quotes), question=question.text.strip())
    record = dict(
        question_id=question.id, reviewer=state.reviewer, opened=list(trace.focused_chunks),
        used_global=trace.used_global, answered=bool(trace.answer and trace.answer.strip()),
        quotes=[[c, q] for c, q in quotes], diagnosis=result.distiller.diagnosis,
        candidates=result.distiller.cache_candidates, item_tags=result.distiller.item_tags,
        operations=result.operations_applied, cartographer=result.cartographer_raw,
        notes=reader_notes(result.map_text),
    )
    state.log.append(record)
    return record


def copied_sentences(transcript: str, chunks: Sequence[Chunk]) -> list[tuple[int, str]]:
    """(chunk id, sentence) for transcript sentences that occur word for word in exactly one chunk."""
    texts = {c.id: ' '.join(c.text.split()) for c in chunks}
    found, seen = [], set()
    for piece in _SENTENCE.split(_TAG.sub('\n', transcript)):
        sentence = ' '.join(piece.split()).strip(_TRIM)
        n_words = len(sentence.split())
        if sentence in seen or not MIN_QUOTE_WORDS <= n_words <= MAX_QUOTE_WORDS:
            continue
        seen.add(sentence)
        holders = [chunk_id for chunk_id, text in texts.items() if sentence in text]
        if len(holders) == 1:
            found.append((holders[0], sentence))
    return found[:MAX_QUOTES]


def trajectory(question: Question, trace: Trace, quotes: Sequence[tuple[int, str]]) -> str:
    answer = trace.answer.strip() if trace.answer and trace.answer.strip() else None
    ending = f'Final answer: {answer}' if answer else f'No final answer (stopped by {trace.stop_reason})'
    copied = '\n'.join(f'  - Magic Chunk {c}: "{q}"' for c, q in quotes) or '  (none)'
    return f"""Question:
{question.text.strip()}

Reader's transcript:
{trace.response[-TRANSCRIPT_CHARS:]}

Navigation facts:
- Directory pages shown with route, in order: {_listing(trace.routed_pages)}
- Magic Chunks opened with focus, in order: {_listing(trace.focused_chunks)}
- Read the whole document with global: {'yes' if trace.used_global else 'no'}
- {ending}
- Sentences the reader copied word for word, with the Magic Chunk each came from:
{copied}"""


def reader_notes(map_text: str) -> str:
    """PEEK's map as the reader sees it: sections that hold items, without item ids or placeholders."""
    sections: list[tuple[str, list[str]]] = []
    for line in map_text.splitlines():
        stripped = line.strip()
        if stripped.startswith('##'):
            sections.append((stripped.lstrip('#').strip().capitalize(), []))
        elif sections and (match := _ITEM.match(stripped)):
            sections[-1][1].append(f'- {match.group(1).strip()}')
    return '\n'.join(f'{title}:\n' + '\n'.join(items) for title, items in sections if items)


def _listing(ids: Sequence[int]) -> str:
    return ', '.join(map(str, ids)) or 'none'

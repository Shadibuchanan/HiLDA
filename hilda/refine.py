"""Map refinement with PEEK's cache policy, driven by the reader's trajectories.

PEEK (Gu et al., 2026) keeps a small sectioned context map for a recurring context. After each
question its Distiller reviews the trajectory, its Cartographer adds, replaces and deletes map
items under a token budget, and its Evictor drops the lowest-scored items. This module runs
that policy unchanged with a frozen model as the language model. Three things are adapted:

- The prompts describe a reader that opens numbered chunks with attention tags.
- The trajectory lists every sentence the reader copied word for word with its chunk.
- A scout can locate the evidence first. It sees the whole document from its own cache and is
  asked only to copy the sentences that answer the question, with their chunk numbers. Every
  sentence is checked against the chunk text before it is added to the trajectory, so the
  Distiller can see where the reader went wrong. Keeping this step short keeps it cheap: the
  long PEEK prompts are read without the document.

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
LOCATE_TOKENS = 160
SURVEY_TOKENS = 300
MAX_SURVEYED = 20
SURVEY_WINDOW = 4
SURVEY_LINES = 6
INDEX_WORDS = 24
TRANSCRIPT_CHARS = 6000
MIN_QUOTE_WORDS = 6
MAX_QUOTE_WORDS = 45
MAX_QUOTES = 8
MAX_LOCATED = 3
# opening more chunks than this for one question means the map did not point the reader anywhere
TARGETED_CHUNKS = 3

PROMPTS = Path(__file__).resolve().parent / 'prompts'
LOCATE_PROMPT = """A reader tried to answer the question below about the document above. {outcome} It opened these magic chunks: {opened}.

Question:
{question}

Find the sentences in the document that answer the question. Copy each one word for word, one per line, in this format:
Magic Chunk <number>: "<sentence>"
Give at most three lines. If the document does not answer the question, reply NONE."""
SURVEY_PROMPT = """These sentences from the document above answered a reader's question:
{evidence}

Later questions will ask about other facts of the same kind. Only Magic Chunks {first} to {last} of the document are shown above. Find the sentences in them that state the same kind of fact about different names. Copy each one word for word, one per line, in this format:
Magic Chunk <number>: "<sentence>"
Give at most {limit} lines and do not repeat the sentences above. If there are none, reply NONE."""
NOMINATE_TOKENS = 40
MAX_NOMINATED = 8
NOMINATE_PROMPT = """Question:
{question}

Before answering, find where the document above deals with this. Go through the question part by part and name the magic chunk that holds each part, then any other magic chunk that adds to the answer. Reply with the chunk numbers only, separated by commas, at most {limit}."""
HINT = 'A reviewer who read the whole document suggests opening Magic Chunks {chunks}.'
EVIDENCE_NOTE = """## Verified evidence

The navigation facts end with evidence located by a reviewer who can see the whole document. Each sentence was checked against the chunk it is listed under, so these locations are reliable. Compare them with the chunks the reader opened and say in your diagnosis where the reader went wrong. The verified sentences are already in the context roadmap with their Magic Chunk numbers, so do not propose them again. Propose a candidate only for knowledge the roadmap does not hold yet.

"""
_SENTENCE = re.compile(r'\n+|(?<=[.!?])\s+')
_TAG = re.compile(r'<[^<>\n]{1,80}>')
_ITEM = re.compile(r'^(?:\[[^\]]+\]\s*)+(.*)$')
_LOCATED = re.compile(r'^\W*(?:magic\s+)?chunk\s+(\d+)\W+(.+)$', re.I | re.M)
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

    def __call__(self, prompt: str, max_new_tokens: int, chunks: Sequence[int] | None = None) -> str:
        reply, tokens, reads = self.session.ask(prompt, max_new_tokens, chunks)
        self.tokens_used += tokens
        self.reads_used += reads
        return reply


class _Client:
    """PEEK's language-model interface over one text model; each role sets its reply length."""

    def __init__(self, model: TextModel):
        self.model = model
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
    def __init__(self, inner, client: _Client, limit_name: str):
        self.inner, self.client, self.limit_name = inner, client, limit_name

    def __call__(self, *args, **kwargs):
        self.client.max_new_tokens = globals()[self.limit_name]
        return self.inner(*args, **kwargs)


@dataclass
class RefinedMap:
    base: ContextMap
    policy: object
    scout: TextModel | None
    survey: bool = True
    log: list[dict] = field(default_factory=list)

    @property
    def cmap(self) -> ContextMap:
        """The directory as built, plus the notes PEEK has learned so far."""
        return replace(self.base, notes=reader_notes(self.policy.current_map_text))


def start(base: ContextMap, analyst: TextModel, count_tokens: CountTokens, budget: int = NOTES_BUDGET,
          scout: TextModel | None = None, survey: bool = True) -> RefinedMap:
    """`analyst` runs PEEK's Distiller and Cartographer from text alone. `scout`, when given, first
    locates the evidence for each reviewed question with the whole document visible. With `survey`
    it also copies other facts of the same kind whenever the map did not hold that evidence yet."""
    from peek.core.cartographer import Cartographer
    from peek.core.distiller import Distiller
    from peek.core.policy import CachePolicy

    client = _Client(analyst)
    distiller_prompt = (PROMPTS / 'distiller.txt').read_text(encoding='utf-8')
    if scout is not None:
        assert distiller_prompt.count('## Your Task\n') == 1
        distiller_prompt = distiller_prompt.replace('## Your Task\n', EVIDENCE_NOTE + '## Your Task\n')
    policy = CachePolicy(client=client, token_budget=budget, token_counter=count_tokens)
    policy._distiller = _Role(Distiller(client, prompt=distiller_prompt), client, 'DISTILLER_TOKENS')
    policy._cartographer = _Role(
        Cartographer(client, prompt=(PROMPTS / 'cartographer.txt').read_text(encoding='utf-8')),
        client, 'CARTOGRAPHER_TOKENS')
    return RefinedMap(base, policy, scout, survey)


def needs_review(trace: Trace) -> bool:
    """True when the attempt shows, without any gold answer, that the map did not guide the reader."""
    answered = bool(trace.answer and trace.answer.strip())
    return (not answered or trace.stop_reason in ('loop', 'max_tokens') or trace.used_global
            or len(trace.focused_chunks) > TARGETED_CHUNKS)


def update(state: RefinedMap, question: Question, trace: Trace, chunks: Sequence[Chunk],
           distill: bool = True, reader_evidence: bool = False) -> dict:
    """One PEEK step after an adaptation question. Returns the record added to state.log.

    Without `distill` the scout's sentences still enter the roadmap, and PEEK's Distiller and
    Cartographer are skipped. With `reader_evidence` the sentences the reader copied stand as the
    evidence, and the scout locates it only when the reader copied none.
    """
    quotes = copied_sentences(trace.response, chunks)
    located, located_by = None, None
    if state.scout is not None and reader_evidence and quotes:
        located, located_by = quotes[:MAX_LOCATED], 'reader'
    elif state.scout is not None:
        located, located_by = locate(state.scout, question, trace, chunks), 'scout'
    surveyed: list[tuple[int, str]] = []
    if located:
        # evidence the map did not hold means the map is missing this kind of fact, so the scout
        # is asked once for the others; evidence the map already held costs no survey
        missing = any(_entry(c, q) not in state.policy.current_map_text for c, q in located)
        if state.survey and missing:
            surveyed = survey(state.scout, located, chunks)
        indexed = index(state.policy, [*located, *surveyed])
    else:
        indexed = 0
    record = dict(
        question_id=question.id, opened=list(trace.focused_chunks), used_global=trace.used_global,
        answered=bool(trace.answer and trace.answer.strip()), quotes=[[c, q] for c, q in quotes],
        located=None if located is None else [[c, q] for c, q in located], located_by=located_by,
        surveyed=[[c, q] for c, q in surveyed], indexed=indexed, distilled=distill,
        diagnosis=None, candidates=[], item_tags={}, operations=0, cartographer=None,
    )
    if distill:
        result = state.policy.update(trajectory=trajectory(question, trace, quotes, located),
                                     question=question.text.strip())
        record.update(
            diagnosis=result.distiller.diagnosis, candidates=result.distiller.cache_candidates,
            item_tags=result.distiller.item_tags, operations=result.operations_applied,
            cartographer=result.cartographer_raw,
        )
    record['notes'] = reader_notes(state.policy.current_map_text)
    state.log.append(record)
    return record


def locate(scout: TextModel, question: Question, trace: Trace, chunks: Sequence[Chunk]) -> list[tuple[int, str]]:
    """Evidence the scout copied for the question, kept only where the sentence is in the chunk text.

    A sentence listed under the wrong chunk is moved to the one chunk that contains it, and a
    sentence found in no chunk, or in several, is dropped.
    """
    answered = bool(trace.answer and trace.answer.strip())
    reply = scout(LOCATE_PROMPT.format(
        outcome='It answered.' if answered else f'It did not finish (stopped by {trace.stop_reason}).',
        opened=_listing(trace.focused_chunks), question=question.text.strip(),
    ), LOCATE_TOKENS)
    return _verified(reply, chunks)[:MAX_LOCATED]


def survey(scout: TextModel, located: Sequence[tuple[int, str]], chunks: Sequence[Chunk]) -> list[tuple[int, str]]:
    """Other facts of the same kind as the located evidence, copied by the scout and verified.

    Questions tend to ask about one kind of fact, which a directory built from each chunk's most
    frequent words can miss entirely. One question's evidence shows the scout what kind that is.
    """
    evidence = '\n'.join(f'Magic Chunk {c}: "{q}"' for c, q in located)
    found: list[tuple[int, str]] = []
    # one reply over a long document leaves facts out, so the scout reads the document a few
    # chunks at a time; a call reads only its window, so the sweep costs no more than one pass
    for start in range(0, len(chunks), SURVEY_WINDOW):
        window = chunks[start:start + SURVEY_WINDOW]
        prompt = SURVEY_PROMPT.format(evidence=evidence, first=window[0].id, last=window[-1].id, limit=SURVEY_LINES)
        reply = scout(prompt, SURVEY_TOKENS, chunks=[c.id for c in window])
        found += [pair for pair in _verified(reply, window) if pair not in located and pair not in found]
    return found[:MAX_SURVEYED]


def nominate(scout: TextModel, question: Question, chunks: Sequence[Chunk]) -> list[int]:
    """Chunks the scout names as needed for a question no reader has tried yet."""
    reply = scout(NOMINATE_PROMPT.format(question=question.text.strip(), limit=MAX_NOMINATED), NOMINATE_TOKENS)
    known = {c.id for c in chunks}
    named = (int(n) for n in re.findall(r'\d+', reply))
    return list(dict.fromkeys(i for i in named if i in known))[:MAX_NOMINATED]


def hinted(question: Question, nominated: Sequence[int]) -> Question:
    """The question followed by the chunks a scout named for it, or unchanged when it named none."""
    if not nominated:
        return question
    return replace(question, text=question.text.strip() + '\n\n' + HINT.format(chunks=_listing(nominated)))


def index(policy, found: Sequence[tuple[int, str]]) -> int:
    """Adds verified sentences to PEEK's context roadmap, under its budget. Returns how many were new."""
    from peek.core.evictor import evict
    from peek.core.types import Operation

    entries = []
    for chunk_id, sentence in found:
        entry = _entry(chunk_id, sentence)
        if entry not in policy.current_map_text and entry not in entries:
            entries.append(entry)
    if entries:
        added = policy.cmap.apply([Operation('ADD', section='context_roadmap', content=e) for e in entries])
        policy.cmap = evict(added, policy.scores, policy.token_budget, policy.token_counter)
    return len(entries)


def _entry(chunk_id: int, sentence: str) -> str:
    words = sentence.split()
    return f'Magic Chunk {chunk_id}: ' + ' '.join(words[:INDEX_WORDS]) + (' ...' if len(words) > INDEX_WORDS else '')


def _verified(reply: str, chunks: Sequence[Chunk]) -> list[tuple[int, str]]:
    texts = {c.id: ' '.join(c.text.split()) for c in chunks}
    found: list[tuple[int, str]] = []
    for number, rest in _LOCATED.findall(reply):
        sentence = ' '.join(rest.split()).strip(_TRIM)
        if len(sentence.split()) < MIN_QUOTE_WORDS:
            continue
        holders = [chunk_id for chunk_id, text in texts.items() if sentence in text]
        chunk_id = int(number) if int(number) in holders else holders[0] if len(holders) == 1 else None
        if chunk_id is not None and (chunk_id, sentence) not in found:
            found.append((chunk_id, sentence))
    return found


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


def trajectory(question: Question, trace: Trace, quotes: Sequence[tuple[int, str]],
               located: Sequence[tuple[int, str]] | None = None) -> str:
    answer = trace.answer.strip() if trace.answer and trace.answer.strip() else None
    ending = f'Final answer: {answer}' if answer else f'No final answer (stopped by {trace.stop_reason})'
    copied = '\n'.join(f'  - Magic Chunk {c}: "{q}"' for c, q in quotes) or '  (none)'
    text = f"""Question:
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
    if located is not None:
        opened = set(trace.focused_chunks)
        lines = '\n'.join(
            f'  - Magic Chunk {c}: "{q}" ({"the reader opened this chunk" if c in opened else "the reader did not open this chunk"})'
            for c, q in located
        ) or '  (the reviewer found no sentence that answers the question)'
        text += f'\n- Evidence for this question located by a reviewer who can see the whole document:\n{lines}'
    return text


def reader_notes(map_text: str) -> str:
    """PEEK's map as the reader sees it: sections that hold items, without item ids, placeholders
    or repeated lines."""
    sections: list[tuple[str, list[str]]] = []
    seen = set()
    for line in map_text.splitlines():
        stripped = line.strip()
        if stripped.startswith('##'):
            sections.append((stripped.lstrip('#').strip().capitalize(), []))
        elif sections and (match := _ITEM.match(stripped)):
            item = match.group(1).strip()
            if item and item.lower() not in seen:
                seen.add(item.lower())
                sections[-1][1].append(f'- {item}')
    return '\n'.join(f'{title}:\n' + '\n'.join(items) for title, items in sections if items)


def _listing(ids: Sequence[int]) -> str:
    return ', '.join(map(str, ids)) or 'none'

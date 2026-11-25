"""Map refinement from the model's own trajectories. No gold answer is consulted.

After each adaptation question the Distiller judges which opened chunks supplied the answer,
the Cartographer rewrites those chunks' entries and may add a shortcut, and the Evictor brings
the root and every page back under budget without removing an entry.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Protocol, Sequence

from hilda.maps import (
    PAGE_BUDGET,
    ROOT_BUDGET,
    CountTokens,
    first_line,
    render_page,
    render_root,
    reply_field,
)
from hilda.metrics import normalize_answer
from hilda.types import Chunk, ContextMap, DirectoryPage, MapEntry, Question, Trace

MAX_DESCRIPTION_WORDS = 40
MAX_ALIASES = 8
MAX_ALIAS_CHARS = 60
MAX_SHORTCUT_WORDS = 10
MAX_SHORTCUT_CHUNKS = 3
MAX_CREDITED = 3
# a final answer longer than this is prose, and matching it against chunk text proves nothing
LOCATABLE_ANSWER_WORDS = 8
# an answer string found in more chunks than this does not say where the evidence was
MAX_LOCATED = 2
TRANSCRIPT_CHARS = 6000
DISTILLER_TOKENS = 200
CARTOGRAPHER_TOKENS = 160


class TextModel(Protocol):
    tokens_used: int

    def __call__(self, prompt: str, max_new_tokens: int) -> str: ...


@dataclass
class Shortcut:
    term: str
    chunks: list[int]
    score: int = 0
    age: int = 0


@dataclass
class RefinedMap:
    cmap: ContextMap
    scores: dict[int, int] = field(default_factory=dict)
    # misses record a chunk opened in an attempt that credited nothing; they never drive eviction,
    # because nothing shows the chunk was wrong for other questions
    misses: dict[int, int] = field(default_factory=dict)
    shortcuts: list[Shortcut] = field(default_factory=list)
    updates: int = 0
    log: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class Navigation:
    opened: tuple[int, ...]
    used_global: bool
    answer: str | None
    located: tuple[int, ...]


DISTILLER_PROMPT = """A reader answered a question about a long document that is split into numbered magic chunks.
The reader could see a chunk only inside a <focus> block that names it, or every chunk inside <global>.

Question:
{question}

Reader's transcript:
{transcript}

Facts about this attempt:
- Chunks opened with focus, in order: {opened}
- Read the whole document with global: {used_global}
- Final answer: {answer}
- Chunks whose text contains the final answer: {located}

For each chunk listed here, decide whether it supplied information that the final answer depends on.
Chunks to judge: {judged}

Reply in exactly this format, with one line per chunk and then the Terms line:
Chunk <number>: helpful - <what it supplied, at most 20 words>
Chunk <number>: unhelpful - <why, at most 10 words>
Terms: <up to 4 names or key terms from the question or the answer that identify the helpful chunks, separated by semicolons>"""

CARTOGRAPHER_PROMPT = """You maintain the table of contents of a long document. A reader has just found useful information in one chunk.
Update that chunk's entry so that later questions on the same material reach it directly.

Current entry for Magic Chunk {chunk}:
Description: {description}
Aliases: {aliases}

What the reader learned:
Question: {question}
Magic Chunk {chunk} supplied: {note}
Candidate terms: {terms}

Keep what is still useful in the description and add what was learned. Use at most {max_words} words.
Reply in exactly this format:
Description: <updated description>
Aliases: <names or key terms that appear in this chunk, separated by semicolons>
Shortcut: <a short phrase naming what to look up in this chunk, or none>"""

# models often wrap the label in markdown, as in '**Chunk 6:** helpful - ...'
_VERDICT = re.compile(r'^\W*(?:magic\s+)?chunk\s+(\d+)\W*(helpful|unhelpful)\b\W*(.*)$', re.I | re.M)
_MARKUP = ' *`"'


def start(cmap: ContextMap) -> RefinedMap:
    return RefinedMap(cmap)


def navigation(trace: Trace, chunks: Sequence[Chunk]) -> Navigation:
    answer = trace.answer.strip() if trace.answer and trace.answer.strip() else None
    located: tuple[int, ...] = ()
    if answer:
        target = normalize_answer(answer)
        if target and len(target.split()) <= LOCATABLE_ANSWER_WORDS:
            found = tuple(c.id for c in chunks if f' {target} ' in f' {normalize_answer(c.text)} ')
            located = found if len(found) <= MAX_LOCATED else ()
    return Navigation(tuple(trace.focused_chunks), trace.used_global, answer, located)


def update(state: RefinedMap, question: Question, trace: Trace, chunks: Sequence[Chunk],
           llm: TextModel, count_tokens: CountTokens) -> dict:
    """One refinement step after an adaptation question. Returns the record added to state.log."""
    nav = navigation(trace, chunks)
    # an answer string in a chunk the reader opened points there; in an unopened chunk it only
    # counts when the reader fell back to reading everything
    anchored = tuple(c for c in nav.located if c in nav.opened) or (nav.located if nav.used_global else ())
    judged = tuple(dict.fromkeys((*nav.opened, *anchored)))
    record = dict(question_id=question.id, opened=list(nav.opened), used_global=nav.used_global,
                  located=list(nav.located), credited=[], misleading=[], edits=[], evicted=[])
    state.updates += 1
    state.log.append(record)

    if nav.answer is None or not judged:
        record['outcome'] = 'no answer' if nav.answer is None else 'nothing to judge'
        _count_misses(state, nav.opened)
        return record

    reply = llm(DISTILLER_PROMPT.format(
        question=question.text.strip(), transcript=trace.response[-TRANSCRIPT_CHARS:],
        opened=_listing(nav.opened), used_global='yes' if nav.used_global else 'no',
        answer=nav.answer, located=_listing(anchored), judged=_listing(judged),
    ), DISTILLER_TOKENS)
    verdicts, terms = parse_distiller(reply, judged)
    record['distiller'] = reply
    credited = tuple(dict.fromkeys(
        (*anchored, *(c for c in judged if verdicts.get(c, ('', ''))[0] == 'helpful'))
    ))[:MAX_CREDITED]
    if not credited:
        record['outcome'] = 'no credit'
        _count_misses(state, nav.opened)
        return record

    misleading = tuple(c for c in nav.opened if c not in credited and verdicts.get(c, ('', ''))[0] == 'unhelpful')
    record.update(outcome='credited', credited=list(credited), misleading=list(misleading))
    for c in credited:
        state.scores[c] = state.scores.get(c, 0) + 1
    for c in misleading:
        state.scores[c] = state.scores.get(c, 0) - 1
    _score_shortcuts(state, question.text, credited)

    by_id = {c.id: c for c in chunks}
    for chunk_id in credited:
        entry = _entry(state.cmap, chunk_id)
        note = verdicts.get(chunk_id, ('', ''))[1] or f'text containing the answer "{nav.answer}"'
        reply = llm(CARTOGRAPHER_PROMPT.format(
            chunk=chunk_id, description=entry.description or '(none)',
            aliases='; '.join(entry.aliases) or '(none)', question=question.text.strip(), note=note,
            terms='; '.join(terms) or '(none)', max_words=MAX_DESCRIPTION_WORDS,
        ), CARTOGRAPHER_TOKENS)
        new_entry, shortcut = parse_cartographer(reply, entry, by_id[chunk_id], terms)
        state.cmap = _with_entry(state.cmap, new_entry)
        if shortcut:
            _add_shortcut(state, shortcut, chunk_id)
        record['edits'].append(dict(chunk=chunk_id, description=new_entry.description,
                                    aliases=list(new_entry.aliases), shortcut=shortcut))

    record['evicted'] = evict(state, count_tokens)
    return record


def parse_distiller(reply: str, judged: Sequence[int]) -> tuple[dict[int, tuple[str, str]], tuple[str, ...]]:
    """Verdict and note per judged chunk, and the terms line. Lines about other chunks are ignored."""
    verdicts = {}
    for number, verdict, note in _VERDICT.findall(reply):
        chunk_id = int(number)
        if chunk_id in judged and chunk_id not in verdicts:
            verdicts[chunk_id] = (verdict.lower(), ' '.join(note.split()).strip(_MARKUP))
    terms = tuple(dict.fromkeys(t for t in _split(reply_field(reply, 'Terms')) if len(t) <= MAX_ALIAS_CHARS))
    return verdicts, terms[:4]


def parse_cartographer(reply: str, entry: MapEntry, chunk: Chunk,
                       terms: Sequence[str]) -> tuple[MapEntry, str | None]:
    """The updated entry and an optional shortcut phrase. Aliases must occur in the chunk's own text."""
    description = _cap_words((reply_field(reply, 'Description') or '').strip(_MARKUP), MAX_DESCRIPTION_WORDS)
    description = description or entry.description
    text = chunk.text.lower()
    proposed = (*_split(reply_field(reply, 'Aliases')), *terms)
    aliases = list(entry.aliases)
    known = {a.lower() for a in aliases}
    for alias in proposed:
        if alias.lower() not in known and len(alias) <= MAX_ALIAS_CHARS and alias.lower() in text:
            aliases.append(alias)
            known.add(alias.lower())
    shortcut = first_line(reply_field(reply, 'Shortcut') or '').strip(_MARKUP + '.')
    if shortcut.lower() in ('', 'none', '(none)') or len(shortcut.split()) > MAX_SHORTCUT_WORDS:
        shortcut = None
    return MapEntry(entry.chunk_id, description, tuple(aliases[-MAX_ALIASES:])), shortcut


def evict(state: RefinedMap, count_tokens: CountTokens) -> list[str]:
    """Each budget frees its own room: shortcuts leave the root, and entries shorten on their own page."""
    events = []
    state.cmap = replace(state.cmap, shortcuts=_rendered_shortcuts(state))
    while count_tokens(render_root(state.cmap)) > ROOT_BUDGET:
        if state.shortcuts:
            victim = min(state.shortcuts, key=lambda s: (s.score, s.age))
            state.shortcuts.remove(victim)
            events.append(f'dropped shortcut "{victim.term}" (score {victim.score})')
            state.cmap = replace(state.cmap, shortcuts=_rendered_shortcuts(state))
            continue
        longest = max(state.cmap.pages, key=lambda p: len(p.description.split()))
        assert longest.description, f'bare page lines exceed the {ROOT_BUDGET}-token root budget'
        state.cmap = _with_page(state.cmap, replace(longest, description=_drop_last_word(longest.description)))
        events.append(f'shortened page {longest.id} description')

    for page_id in [p.id for p in state.cmap.pages]:
        trimmed: dict[int, int] = {}
        while count_tokens(render_page(_page(state.cmap, page_id))) > PAGE_BUDGET:
            page = _page(state.cmap, page_id)
            shrinkable = [e for e in page.entries if e.description or e.aliases]
            if not shrinkable:
                assert page.description, f'bare entries exceed the {PAGE_BUDGET}-token page budget'
                state.cmap = _with_page(state.cmap, replace(page, description=_drop_last_word(page.description)))
                continue
            entry = min(shrinkable, key=lambda e: (state.scores.get(e.chunk_id, 0), -_entry_words(e), e.chunk_id))
            if entry.description:
                entry = replace(entry, description=_drop_last_word(entry.description))
            else:
                entry = replace(entry, aliases=entry.aliases[1:])
            state.cmap = _with_entry(state.cmap, entry)
            trimmed[entry.chunk_id] = trimmed.get(entry.chunk_id, 0) + 1
        events += [f'shortened chunk {c} on page {page_id} by {n} (score {state.scores.get(c, 0)})'
                   for c, n in trimmed.items()]
    return events


def chunk_ids(cmap: ContextMap) -> list[int]:
    return [e.chunk_id for p in cmap.pages for e in p.entries]


def _count_misses(state: RefinedMap, opened: Sequence[int]) -> None:
    for c in opened:
        state.misses[c] = state.misses.get(c, 0) + 1


def _score_shortcuts(state: RefinedMap, question: str, credited: Sequence[int]) -> None:
    asked = f' {normalize_answer(question)} '
    for shortcut in state.shortcuts:
        if f' {normalize_answer(shortcut.term)} ' in asked:
            shortcut.score += 1 if set(shortcut.chunks) & set(credited) else -1


def _add_shortcut(state: RefinedMap, term: str, chunk_id: int) -> None:
    # a phrase that leads to two chunks keeps both, so the map never flips between them
    existing = next((s for s in state.shortcuts if normalize_answer(s.term) == normalize_answer(term)), None)
    if existing is None:
        state.shortcuts.append(Shortcut(term, [chunk_id], age=state.updates))
    elif chunk_id not in existing.chunks:
        existing.chunks = [*existing.chunks, chunk_id][-MAX_SHORTCUT_CHUNKS:]


def _rendered_shortcuts(state: RefinedMap) -> tuple[str, ...]:
    lines = []
    for shortcut in state.shortcuts:
        ranked = sorted(shortcut.chunks, key=lambda c: (-state.scores.get(c, 0), c))
        label = 'Magic Chunk' if len(ranked) == 1 else 'Magic Chunks'
        lines.append(f'{shortcut.term}: {label} {", ".join(map(str, ranked))}')
    return tuple(lines)


def _entry(cmap: ContextMap, chunk_id: int) -> MapEntry:
    return next(e for p in cmap.pages for e in p.entries if e.chunk_id == chunk_id)


def _page(cmap: ContextMap, page_id: int) -> DirectoryPage:
    return next(p for p in cmap.pages if p.id == page_id)


def _with_page(cmap: ContextMap, page: DirectoryPage) -> ContextMap:
    return replace(cmap, pages=tuple(page if p.id == page.id else p for p in cmap.pages))


def _with_entry(cmap: ContextMap, entry: MapEntry) -> ContextMap:
    return replace(cmap, pages=tuple(
        replace(p, entries=tuple(entry if e.chunk_id == entry.chunk_id else e for e in p.entries))
        for p in cmap.pages
    ))


def _entry_words(entry: MapEntry) -> int:
    return len(entry.description.split()) + sum(len(a.split()) for a in entry.aliases)


def _drop_last_word(text: str) -> str:
    return ' '.join(text.split()[:-1])


def _cap_words(text: str, k: int) -> str:
    return ' '.join(text.split()[:k])


def _split(value: str | None) -> list[str]:
    parts = (part.strip(_MARKUP) for part in (value or '').split(';'))
    return [part for part in parts if part and part.lower() not in ('none', '(none)')]


def _listing(ids: Sequence[int]) -> str:
    return ', '.join(map(str, ids)) or 'none'

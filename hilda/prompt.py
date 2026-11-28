from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from declarative_attention import DEFAULT_INSTRUCTIONS

from hilda.maps import render_flat, render_page, render_root
from hilda.types import Chunk, ContextMap, Layout, Protocol, Question, SystemSpec

Span = tuple[int, int]

PREAMBLE = 'Read the document below. It is split into numbered magic chunks.\n\n'

_ANSWER_BELOW = 'Answer the question below using the magic chunks above.'
_DA = DEFAULT_INSTRUCTIONS.replace('Answer the question above using the magic chunks.', _ANSWER_BELOW)
assert _DA != DEFAULT_INSTRUCTIONS, 'DEFAULT_INSTRUCTIONS wording changed upstream'

_MAP_FOCUS = '- <focus magic_chunks="K,M">: only magic chunks K and M are visible. Use to extract verbatim facts.'
_MAP_LOCAL = '- <local>: no magic chunks are visible. Use to plan and synthesize facts already extracted.'
_MAP_CLOSE = """A directory line says what a magic chunk is about. It is not the chunk's text, which is visible only inside a <focus> block that names the chunk.
You can read only visible text. Naming a hidden magic chunk does not show it.
Write each mode as a block, for example <focus magic_chunks="3">copy the relevant sentences</focus>.
Closing a block returns to the view from before it opened.
If the visible magic chunks do not contain what you need, close the block and focus on other magic chunks, or use <global>.
Use at least one <focus> block, end with a <local> block committing to the final answer,
and wrap the final answer in <answer>...</answer>."""

_REACH = {0: 'Those magic chunks', 1: 'Those magic chunks and the one on each side of each of them',
          2: 'Those magic chunks and the two on each side of each of them'}


def _quick(reach: int) -> str:
    return f"""{_ANSWER_BELOW}
The magic chunks start hidden. The directory below describes every magic chunk and stays visible,
together with the question and your response.
A directory line says what a magic chunk is about. It is not the chunk's text.
Start your response with <focus magic_chunks="K,M">, naming every magic chunk that can hold part of the answer.
{_REACH[reach]} are visible from then on, and the others stay hidden.
Answer from their text at once. Do not copy sentences from them and do not write notes.
If their text does not hold the answer, write a new <focus magic_chunks="..."> that names all the magic chunks you need.
Wrap the final answer in <answer>...</answer>."""

PROMPT_VERSION = 'v3'

INSTRUCTIONS: dict[tuple[Protocol, Layout], str] = {
    (Protocol.DIRECT, Layout.NONE): f'{_ANSWER_BELOW}\nWrap the final answer in <answer>...</answer>.',
    (Protocol.DA, Layout.NONE): _DA,
    (Protocol.MAP, Layout.FLAT): f"""{_ANSWER_BELOW}
The magic chunks start hidden. The directory below describes every magic chunk and stays visible,
together with the question and your response. Navigate with these modes:
{_MAP_FOCUS}
{_MAP_LOCAL}
- <global>: all magic chunks are visible. Use only as a fallback when the directory does not point to the evidence.
{_MAP_CLOSE}""",
    (Protocol.MAP, Layout.HIERARCHICAL): f"""{_ANSWER_BELOW}
The magic chunks and directory pages start hidden. The directory root below lists the pages and stays visible,
together with the question and your response. Navigate with these modes:
- <route page="P">: only directory page P is visible. Use to find which magic chunks to read.
{_MAP_FOCUS}
{_MAP_LOCAL}
- <global>: all magic chunks and directory pages are visible. Use only as a fallback when the map does not point to the evidence.
{_MAP_CLOSE}""",
}


@dataclass(frozen=True)
class Prefix:
    ids: tuple[int, ...]
    chunk_spans: dict[int, Span]


@dataclass(frozen=True)
class Suffix:
    ids: tuple[int, ...]
    page_spans: dict[int, Span]
    map_tokens: int
    question_start: int


def build_prefix(tokenizer, chunks: list[Chunk]) -> Prefix:
    ids, points = _encode(_chat(tokenizer, _prefix_body(chunks) + _point('suffix')), tokenizer)
    cut = points['suffix']
    return Prefix(tuple(ids[:cut]), {c.id: (points[f'c{c.id}'], points[f'/c{c.id}']) for c in chunks})


def build_suffix(tokenizer, prefix_len: int, system: SystemSpec, cmap: ContextMap | None, question: Question) -> Suffix:
    # the chat-template opening is rendered around a stand-in body; only the text after
    # the boundary is kept, and it does not depend on what precedes it
    text = _chat(tokenizer, PREAMBLE + _point('suffix') + _suffix_body(system, cmap, question))
    ids, points = _encode(text, tokenizer)
    cut = points['suffix']
    offset = prefix_len - cut
    page_spans = {
        page.id: (points[f'p{page.id}'] + offset, points[f'/p{page.id}'] + offset)
        for page in (cmap.pages if cmap else ())
        if f'p{page.id}' in points
    }
    map_tokens = points['/map'] - points['map'] if 'map' in points else 0
    return Suffix(tuple(ids[cut:]), page_spans, map_tokens, points['question'] - cut)


def build_text_suffix(tokenizer, text: str) -> tuple[int, ...]:
    """Token ids that continue the shared prefix with free text and end the user turn."""
    ids, points = _encode(_chat(tokenizer, PREAMBLE + _point('suffix') + text), tokenizer)
    return tuple(ids[points['suffix']:])


def user_message(chunks: list[Chunk], system: SystemSpec, cmap: ContextMap | None, question: Question) -> str:
    return _MARKER.sub('', _prefix_body(chunks) + _suffix_body(system, cmap, question))


def _prefix_body(chunks: list[Chunk]) -> str:
    return PREAMBLE + ''.join(
        f'Magic Chunk {c.id}:\n{_point(f"c{c.id}")}{c.text}{_point(f"/c{c.id}")}\n\n' for c in chunks
    )


def _hierarchical(cmap: ContextMap) -> str:
    pages = '\n\n'.join(f'{_point(f"p{p.id}")}{render_page(p)}{_point(f"/p{p.id}")}' for p in cmap.pages)
    return f'{render_root(cmap)}\n\nDirectory pages:\n\n{pages}'


MAP_RENDERERS: dict[Layout, Callable[[ContextMap], str] | None] = {
    Layout.NONE: None,
    Layout.FLAT: render_flat,
    Layout.HIERARCHICAL: _hierarchical,
}


def _suffix_body(system: SystemSpec, cmap: ContextMap | None, question: Question) -> str:
    parts = [_quick(system.reach) if system.quick else INSTRUCTIONS[system.protocol, system.layout]]
    render = MAP_RENDERERS[system.layout]
    if render is not None:
        parts.append(f'Map:\n{_point("map")}{render(cmap)}{_point("/map")}')
    parts.append(f'{_point("question")}Question:\n{question.text.strip()}')
    return '\n\n'.join(parts)


_MARKER = re.compile('\x00([^\x01]*)\x01')


def _point(label: str) -> str:
    return f'\x00{label}\x01'


def _chat(tokenizer, content: str) -> str:
    return tokenizer.apply_chat_template(
        [{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True
    )


def _encode(text: str, tokenizer) -> tuple[list[int], dict[str, int]]:
    # pieces between point markers are encoded separately, so each marker lands on an
    # exact token index (the same technique as format_declarative_prompt)
    ids: list[int] = []
    points: dict[str, int] = {}
    for i, piece in enumerate(_MARKER.split(text)):
        if i % 2:
            points[piece] = len(ids)
        elif piece:
            assert '\x00' not in piece and '\x01' not in piece, 'source text contains a reserved marker character'
            ids += tokenizer.encode(piece, add_special_tokens=False)
    return ids, points

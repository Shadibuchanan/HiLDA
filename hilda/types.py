from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

CharSpan = tuple[int, int]
QuestionKind = Literal['short', 'long', 'choice']


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    answers: tuple[str, ...]
    kind: QuestionKind
    evidence: tuple[CharSpan, ...] = ()
    topic: str | None = None
    hops: int = 1
    options: tuple[str, ...] = ()


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str
    questions: tuple[Question, ...]
    source: Literal['synthetic', 'loogle']
    meta: dict = field(default_factory=dict, hash=False, compare=False)


@dataclass(frozen=True)
class Chunk:
    id: int
    text: str
    char_start: int
    char_end: int
    n_tokens: int


@dataclass(frozen=True)
class MapEntry:
    chunk_id: int
    description: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class DirectoryPage:
    id: int
    description: str
    entries: tuple[MapEntry, ...]


@dataclass(frozen=True)
class ContextMap:
    pages: tuple[DirectoryPage, ...]
    shortcuts: tuple[str, ...] = ()
    construction_tokens: int = 0
    # what refinement has learned about the document, shown above the directory
    notes: str = ''


class Protocol(Enum):
    DIRECT = 'direct'
    DA = 'da'
    MAP = 'map'


class Layout(Enum):
    NONE = 'none'
    FLAT = 'flat'
    HIERARCHICAL = 'hierarchical'


@dataclass(frozen=True)
class SystemSpec:
    name: str
    protocol: Protocol
    layout: Layout
    refined: bool = False
    # answers as soon as its chunks are open, without copying sentences or writing notes first:
    # the copying is where a map answer spends twice the tokens of full attention and where it loops
    quick: bool = False
    # a focus also opens this many chunks on each side of every chunk it names: about half of the gold
    # chunks a quick answer never opened sit next to one it did, and opening costs no written tokens
    reach: int = 0


SYSTEMS: dict[str, SystemSpec] = {
    spec.name: spec
    for spec in (
        SystemSpec('full', Protocol.DIRECT, Layout.NONE),
        SystemSpec('da', Protocol.DA, Layout.NONE),
        SystemSpec('static_flat', Protocol.MAP, Layout.FLAT),
        SystemSpec('static_hier', Protocol.MAP, Layout.HIERARCHICAL),
        SystemSpec('quick_flat', Protocol.MAP, Layout.FLAT, quick=True),
        SystemSpec('quick_reach1', Protocol.MAP, Layout.FLAT, quick=True, reach=1),
        SystemSpec('quick_reach2', Protocol.MAP, Layout.FLAT, quick=True, reach=2),
        SystemSpec('refined_flat', Protocol.MAP, Layout.FLAT, refined=True),
        SystemSpec('refined_hier', Protocol.MAP, Layout.HIERARCHICAL, refined=True),
    )
}


@dataclass(frozen=True)
class TagEvent:
    step: int
    tag: str
    closing: bool
    ids: tuple[int, ...] = ()
    invalid_ids: tuple[int, ...] = ()


@dataclass
class Trace:
    doc_id: str
    question_id: str
    system: str
    response: str
    answer: str | None
    stop_reason: Literal['answer', 'eos', 'loop', 'max_tokens']
    n_generated: int
    prefix_tokens: int
    suffix_tokens: int
    map_tokens: int
    attended_by_mode: dict[str, int]
    steps_by_mode: dict[str, int]
    attended_blocks: int
    full_attention_tokens: int
    tag_events: list[TagEvent]
    focused_chunks: list[int]
    routed_pages: list[int]
    used_global: bool
    wall_seconds: float
    input_attended: int = 0
    # the log probability the model gave each token it wrote, and how many tokens were written when
    # <answer> opened: a low probability inside the answer marks an answer worth a second, fuller read
    token_logprobs: list[float] = field(default_factory=list)
    answer_step: int | None = None

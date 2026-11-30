from __future__ import annotations

from typing import Callable

from declarative_attention import DeclarativeAttention, parse_chunk_ids
from declarative_attention.declarative_attention import CHUNK_ATTRS

from hilda.types import Protocol, TagEvent

Span = tuple[int, int]
PAGE_ATTRS = ('page', 'pages', *CHUNK_ATTRS)


class _Recording:
    # records one TagEvent per completed tag that has a handler; subclasses name each
    # id-bearing tag's attributes and its valid ids in `id_spaces`

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.events: list[TagEvent] = []
        self.n_steps = 0

    def id_spaces(self) -> dict[str, tuple[tuple[str, ...], frozenset[int]]]:
        raise NotImplementedError

    def step(self, token):
        super().step(token)
        self.n_steps += 1

    def _on_tag(self, is_closing, tag, attrs):
        if tag in self.handlers:
            ids, invalid = (), ()
            space = self.id_spaces().get(tag)
            if space and not is_closing:
                names, valid = space
                ids = tuple(sorted(parse_chunk_ids(next((attrs[n] for n in names if n in attrs), ''))))
                invalid = tuple(i for i in ids if i not in valid)
            self.events.append(TagEvent(self.n_steps, tag, is_closing, ids, invalid))
        super()._on_tag(is_closing, tag, attrs)


class DAController(_Recording, DeclarativeAttention):
    def __init__(self, chunk_spans: dict[int, Span], block_size: int = 16):
        super().__init__(chunk_spans, block_size=block_size)

    def id_spaces(self):
        return {'focus': (CHUNK_ATTRS, frozenset(self.all_chunks))}


class MapController(_Recording, DeclarativeAttention):
    # source chunks keep ids 1..N; directory page P lives at internal id -P, so a page
    # number the model writes can never collide with a chunk id

    def __init__(self, chunk_spans: dict[int, Span], page_spans: dict[int, Span], block_size: int = 16,
                 reach: int = 0):
        super().__init__({**chunk_spans, **{-p: span for p, span in page_spans.items()}}, block_size=block_size)
        self.source_chunks = frozenset(chunk_spans)
        self.reach = reach
        self.pages = frozenset(page_spans)
        self.active_chunks = set()
        self.on('focus', _focus_source)
        if page_spans:
            self.on('route', _route)

    def reset(self):
        super().reset()
        self.active_chunks = set()

    def id_spaces(self):
        return {'focus': (CHUNK_ATTRS, self.source_chunks), 'route': (PAGE_ATTRS, self.pages)}

    @property
    def mode(self) -> str:
        shown = self.active_chunks & self.source_chunks
        if shown == self.source_chunks:
            return 'global'
        if shown:
            return 'focus'
        return 'route' if self.active_chunks else 'local'


def with_neighbours(ids, reach: int, valid) -> list[int]:
    """Each valid chunk id with the `reach` chunks on either side of it, in first-seen order."""
    named = (c for c in ids if c in valid)
    return list(dict.fromkeys(i for c in named for i in range(c - reach, c + reach + 1) if i in valid))


def _focus_source(machine: MapController, attrs):
    value = next((attrs[n] for n in CHUNK_ATTRS if n in attrs), '')
    machine.active_chunks = set(with_neighbours(sorted(parse_chunk_ids(value)), machine.reach, machine.source_chunks))


def _route(machine: MapController, attrs):
    value = next((attrs[n] for n in PAGE_ATTRS if n in attrs), '')
    machine.active_chunks = {-p for p in parse_chunk_ids(value) & machine.pages}


Controller = DAController | MapController

CONTROLLERS: dict[Protocol, Callable[..., Controller | None]] = {
    Protocol.DIRECT: lambda chunk_spans, page_spans, block_size, reach=0: None,
    Protocol.DA: lambda chunk_spans, page_spans, block_size, reach=0: DAController(chunk_spans, block_size),
    Protocol.MAP: MapController,
}

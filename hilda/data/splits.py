from __future__ import annotations

import hashlib

from hilda.types import Document, Question


def _unit(seed: int, key: str) -> float:
    digest = hashlib.sha256(f'{seed}:{key}'.encode()).digest()
    return int.from_bytes(digest[:8], 'big') / 2**64


def is_dev(doc_id: str, dev_fraction: float, seed: int) -> bool:
    return _unit(seed, doc_id) < dev_fraction


def split_documents(docs: list[Document], dev_fraction: float, seed: int) -> tuple[list[Document], list[Document]]:
    """Membership depends only on (seed, doc id), so adding documents never moves existing ones."""
    dev = [d for d in docs if is_dev(d.id, dev_fraction, seed)]
    held = [d for d in docs if not is_dev(d.id, dev_fraction, seed)]
    return dev, held


def split_questions(doc: Document, n_adapt: int, seed: int) -> tuple[tuple[Question, ...], tuple[Question, ...]]:
    ranked = sorted(doc.questions, key=lambda q: _unit(seed, f'{doc.id}:{q.id}'))
    return tuple(ranked[:n_adapt]), tuple(ranked[n_adapt:])

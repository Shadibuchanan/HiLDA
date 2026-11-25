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


def study_split(doc: Document, seed: int = 0) -> tuple[tuple[Question, ...], tuple[Question, ...], dict[str, str]]:
    """Adaptation questions, held-out questions, and the group of each held-out question.

    A paired synthetic document adapts on one question from half of its chains. The other question
    of those chains is held out as 'revisit' (same evidence, new question), and one question from
    each remaining chain is held out as 'shift' (evidence never visited). Directions alternate so
    both groups ask forward and reverse questions equally. Other documents split their questions
    in half by hash, and every held-out question is 'unpaired'.
    """
    chains = doc.meta.get('chains')
    if not chains:
        adapt, held = split_questions(doc, len(doc.questions) // 2, seed)
        return adapt, held, {q.id: 'unpaired' for q in held}

    by_chain: dict[int, dict[str, Question]] = {}
    for q in doc.questions:
        by_chain.setdefault(chains[q.id], {})[doc.meta['directions'][q.id]] = q
    ranked = sorted(by_chain, key=lambda c: _unit(seed, f'{doc.id}:chain{c}'))
    adapt, held, group = [], [], {}
    for i, chain in enumerate(ranked):
        first, second = ('forward', 'reverse') if i % 2 == 0 else ('reverse', 'forward')
        if i < len(ranked) // 2:
            adapt.append(by_chain[chain][first])
            held.append(by_chain[chain][second])
            group[by_chain[chain][second].id] = 'revisit'
        else:
            held.append(by_chain[chain][first])
            group[by_chain[chain][first].id] = 'shift'
    held.sort(key=lambda q: _unit(seed, f'{doc.id}:{q.id}'))
    return tuple(adapt), tuple(held), group

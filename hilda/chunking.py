from __future__ import annotations

from typing import Callable

from declarative_attention import segment_context

from hilda.types import Chunk, Document, Question


def chunk_document(
    doc: Document,
    tokenizer_encode: Callable[[str], list[int]],
    target_tokens: int = 2048,
    max_tokens: int = 2560,
) -> list[Chunk]:
    segments = segment_context(doc.text, tokenizer_encode, target_tokens, max_tokens)
    assert ''.join(segments) == doc.text, f'segmentation of {doc.id} is not a lossless partition'

    chunks, start = [], 0
    for chunk_id, text in enumerate(segments, start=1):
        chunks.append(Chunk(chunk_id, text, start, start + len(text), len(tokenizer_encode(text))))
        start += len(text)
    return chunks


def evidence_chunk_ids(question: Question, chunks: list[Chunk]) -> frozenset[int]:
    return frozenset(
        chunk.id
        for start, end in question.evidence
        for chunk in chunks
        if start < chunk.char_end and chunk.char_start < max(end, start + 1)
    )

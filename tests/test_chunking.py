import pytest

from hilda.chunking import chunk_document, evidence_chunk_ids
from hilda.types import Question
from tests.tiny_models import make_document


def words(text):
    return text.split()


@pytest.mark.parametrize('target', [40, 120, 10_000])
def test_chunks_partition_the_document_losslessly(target):
    doc = make_document()
    chunks = chunk_document(doc, words, target_tokens=target, max_tokens=target + target // 4)

    assert ''.join(c.text for c in chunks) == doc.text
    assert [c.id for c in chunks] == list(range(1, len(chunks) + 1))
    assert chunks[0].char_start == 0 and chunks[-1].char_end == len(doc.text)
    for prev, nxt in zip(chunks, chunks[1:]):
        assert prev.char_end == nxt.char_start
    for c in chunks:
        assert doc.text[c.char_start:c.char_end] == c.text
        assert c.n_tokens == len(words(c.text))
        assert c.n_tokens <= target + target // 4


def test_evidence_maps_to_every_overlapping_chunk():
    doc = make_document()
    chunks = chunk_document(doc, words, target_tokens=40, max_tokens=50)
    second, third = chunks[1], chunks[2]

    inside = Question('a', '?', ('x',), 'short', ((second.char_start + 1, second.char_start + 5),))
    straddling = Question('b', '?', ('x',), 'short', ((second.char_end - 3, third.char_start + 3),))
    two_spans = Question('c', '?', ('x',), 'short', ((0, 1), (third.char_start, third.char_start + 1)))
    no_evidence = Question('d', '?', ('x',), 'short')

    assert evidence_chunk_ids(inside, chunks) == {2}
    assert evidence_chunk_ids(straddling, chunks) == {2, 3}
    assert evidence_chunk_ids(two_spans, chunks) == {1, 3}
    assert evidence_chunk_ids(no_evidence, chunks) == frozenset()

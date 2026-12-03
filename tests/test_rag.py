import pytest

from rag import Chunk, chunk_text, cosine_similarity, rank_chunks


def test_chunk_text_preserves_content_and_adds_overlap():
    text = " ".join(f"word{i}" for i in range(40))
    chunks = chunk_text(text, source="notes.txt", chunk_size=60, overlap=12)

    assert len(chunks) > 1
    assert all(chunk.source == "notes.txt" for chunk in chunks)
    assert [chunk.index for chunk in chunks] == list(range(1, len(chunks) + 1))
    assert all(chunks[i].text.split()[0] in chunks[i - 1].text for i in range(1, len(chunks)))
    assert "word39" in chunks[-1].text


def test_chunk_text_rejects_invalid_overlap():
    with pytest.raises(ValueError, match="chunk_size"):
        chunk_text("some text", source="notes.txt", chunk_size=10, overlap=10)


def test_cosine_similarity_handles_normalized_vectors_and_zero_vectors():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([0, 0], [1, 0]) == 0.0


def test_rank_chunks_orders_by_similarity():
    chunks = [Chunk("first", "a.txt", 1), Chunk("second", "b.txt", 1)]

    ranked = rank_chunks(chunks, [[0, 1], [1, 0]], [1, 0], top_k=1)

    assert ranked == [(chunks[1], 1.0)]

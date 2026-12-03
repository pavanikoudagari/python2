"""Document parsing, chunking, retrieval, and Ollama API helpers."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import math
from typing import Sequence

import requests
from pypdf import PdfReader


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    index: int


def extract_text(filename: str, content: bytes) -> str:
    """Extract text from a supported upload."""
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if suffix in {"txt", "md"}:
        text = content.decode("utf-8", errors="replace")
    elif suffix == "pdf":
        reader = PdfReader(BytesIO(content))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        raise ValueError(f"Unsupported file type for {filename!r}. Upload PDF, TXT, or MD.")

    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not text:
        raise ValueError(f"No readable text found in {filename!r}.")
    return text


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 900,
    overlap: int = 150,
) -> list[Chunk]:
    """Split text into overlapping chunks, preferring word boundaries."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be smaller than chunk_size.")

    normalized = " ".join(text.split())
    chunks: list[Chunk] = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind(" ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary
        piece = normalized[start:end].strip()
        if piece:
            chunks.append(Chunk(text=piece, source=source, index=len(chunks) + 1))
        if end >= len(normalized):
            break
        start = max(start + 1, end - overlap)
    return chunks


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or len(left) != len(right):
        raise ValueError("Embedding vectors must have the same non-zero length.")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def rank_chunks(
    chunks: Sequence[Chunk],
    embeddings: Sequence[Sequence[float]],
    query_embedding: Sequence[float],
    top_k: int = 4,
) -> list[tuple[Chunk, float]]:
    if len(chunks) != len(embeddings):
        raise ValueError("Each chunk must have exactly one embedding.")
    if top_k <= 0:
        raise ValueError("top_k must be positive.")
    scored = [
        (chunk, cosine_similarity(embedding, query_embedding))
        for chunk, embedding in zip(chunks, embeddings)
    ]
    return sorted(scored, key=lambda item: item[1], reverse=True)[:top_k]


def embed_texts(
    texts: Sequence[str],
    base_url: str,
    model: str,
    batch_size: int = 32,
) -> list[list[float]]:
    """Create embeddings using the local Ollama server."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    vectors: list[list[float]] = []
    endpoint = f"{base_url.rstrip('/')}/api/embed"
    for offset in range(0, len(texts), batch_size):
        response = requests.post(
            endpoint,
            json={"model": model, "input": list(texts[offset : offset + batch_size])},
            timeout=120,
        )
        response.raise_for_status()
        batch = response.json().get("embeddings")
        if not isinstance(batch, list) or len(batch) != len(texts[offset : offset + batch_size]):
            raise ValueError("Ollama returned an unexpected embedding response.")
        if any(not isinstance(vector, list) or not vector for vector in batch):
            raise ValueError("Ollama returned an empty or invalid embedding.")
        vectors.extend(batch)
    return vectors


def generate_answer(
    question: str,
    retrieved: Sequence[tuple[Chunk, float]],
    base_url: str,
    model: str,
) -> str:
    """Ask the configured Ollama chat model to answer from retrieved context."""
    context = "\n\n".join(
        f"[{chunk.source}, chunk {chunk.index}]\n{chunk.text}"
        for chunk, _score in retrieved
    )
    prompt = (
        "You are a patient educational tutor. Answer the student's question using only "
        "the supplied course context. Explain concepts clearly at an introductory level. "
        "If the context does not contain enough information, say so and do not invent facts. "
        "Cite relevant material inline using the exact format [source, chunk N].\n\n"
        f"Course context:\n{context}\n\nStudent question: {question}"
    )
    response = requests.post(
        f"{base_url.rstrip('/')}/api/chat",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        },
        timeout=180,
    )
    response.raise_for_status()
    answer = response.json().get("message", {}).get("content")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Ollama returned an empty or invalid answer.")
    return answer.strip()

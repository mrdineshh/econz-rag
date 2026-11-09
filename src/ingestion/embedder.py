"""
src/ingestion/embedder.py

Converts chunk text into dense vectors using Google's
embedding models via the modern google.genai SDK.

Returns the same chunk dicts with an added 'vector' field (768 dimensions).
"""

import os
import time
from google import genai
from google.genai import types

# ── Config ────────────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "models/gemini-embedding-001"
EMBEDDING_DIM   = 768          # 768 output dimension
BATCH_SIZE      = 20           # Batch size for embedding
RETRY_DELAY_S   = 4            # seconds to wait on transient errors
MAX_RETRIES     = 3


def _get_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable is not set.\n"
            "Set it in your terminal or in the .env file."
        )
    return genai.Client(api_key=api_key)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embed a list of strings into 768-dimensional float vectors.
    """
    client = _get_client()
    all_vectors = []

    for batch_start in range(0, len(texts), BATCH_SIZE):
        batch = texts[batch_start : batch_start + BATCH_SIZE]
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                result = client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        output_dimensionality=EMBEDDING_DIM
                    ),
                )
                for emb in result.embeddings:
                    all_vectors.append(emb.values)
                break
            except Exception as e:
                if attempt == MAX_RETRIES:
                    raise RuntimeError(
                        f"Embedding failed after {MAX_RETRIES} attempts: {e}"
                    ) from e
                print(f"  [RETRY {attempt}] Embedding warning: {e}. Waiting {RETRY_DELAY_S}s...")
                time.sleep(RETRY_DELAY_S)

        time.sleep(0.3)

    return all_vectors


def embed_chunks(chunks: list[dict], verbose: bool = True) -> list[dict]:
    """
    Adds a 'vector' field to each chunk dict in-place.
    """
    texts = [c["text"] for c in chunks]

    if verbose:
        print(f"  Embedding {len(texts)} chunks in batches of {BATCH_SIZE}...")

    vectors = embed_texts(texts)

    for chunk, vector in zip(chunks, vectors):
        chunk["vector"] = vector

    if verbose:
        print(f"  Done. Vector dim = {len(vectors[0]) if vectors else 0}")

    return chunks

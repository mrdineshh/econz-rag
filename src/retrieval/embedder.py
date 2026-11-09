"""
src/retrieval/embedder.py

Embeds a user query into a 768-dim vector using the same
model used during ingestion (gemini-embedding-001).

Kept separate from src/ingestion/embedder.py because:
  - Ingestion uses task_type="RETRIEVAL_DOCUMENT" (for chunks)
  - Query embedding uses task_type="RETRIEVAL_QUERY"
  Both use the same model and dimension — critical for cosine similarity to work.
"""

import os
import time
from google.genai import types
from src.utils.gemini_client import get_gemini_client

EMBEDDING_MODEL = "models/gemini-embedding-001"
EMBEDDING_DIM   = 768


def embed_query(query: str, max_retries: int = 3) -> list[float]:
    """
    Embed a single user query string into a 768-dim float vector.
    Uses RETRIEVAL_QUERY task type — semantically matched to RETRIEVAL_DOCUMENT
    used during ingestion.
    """
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    client = get_gemini_client()
    for attempt in range(max_retries):
        try:
            result = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=[query.strip()],
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY",
                    output_dimensionality=EMBEDDING_DIM,
                ),
            )
            return result.embeddings[0].values
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            sleep_s = 1.5 * (attempt + 1)
            print(f"[embedder] Warning: Embedding call failed ({e}), retrying in {sleep_s}s...")
            time.sleep(sleep_s)

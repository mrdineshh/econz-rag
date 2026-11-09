"""
src/ingestion/chunker.py

Splits a document's full_text into overlapping chunks.
Each chunk carries the parent document's metadata so every
piece is independently traceable to its source.

Chunk dict:
{
    "chunk_id":   str,    # "{doc_id}_chunk_{n:04d}"
    "doc_id":     str,
    "filename":   str,
    "industry":   str,
    "doc_type":   str,
    "source_path": str,
    "text":       str,    # the chunk content
    "chunk_index": int,   # position within the document
}
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Tuneable constants ────────────────────────────────────────────────────────
CHUNK_SIZE    = 600    # characters (~150 tokens) — keeps chunks under context limits
CHUNK_OVERLAP = 80     # character overlap between consecutive chunks

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n--- PAGE BREAK ---\n\n", "\n\n", "\n", ". ", " ", ""],
)


def chunk_document(doc: dict) -> list[dict]:
    """
    Split a loaded document dict into chunk dicts.
    doc must have 'full_text' populated (call pdf_loader.load_pdf first).
    """
    if not doc.get("full_text"):
        raise ValueError(f"Document {doc['doc_id']} has no text loaded. Call load_pdf() first.")

    raw_chunks = _splitter.split_text(doc["full_text"])

    chunks = []
    for i, text in enumerate(raw_chunks):
        text = text.strip()
        if not text:          # skip blank chunks
            continue
        chunks.append({
            "chunk_id":    f"{doc['doc_id']}_chunk_{i:04d}",
            "doc_id":      doc["doc_id"],
            "filename":    doc["filename"],
            "industry":    doc["industry"],
            "doc_type":    doc["doc_type"],
            "source_path": doc["source_path"],
            "text":        text,
            "chunk_index": i,
        })
    return chunks


def chunk_all_documents(docs: list[dict], verbose: bool = True) -> list[dict]:
    """
    Chunk a list of loaded document dicts.
    Returns a flat list of all chunk dicts across all documents.
    """
    all_chunks = []
    for doc in docs:
        doc_chunks = chunk_document(doc)
        all_chunks.extend(doc_chunks)
        if verbose:
            print(f"  {doc['doc_id']:15s}  ->  {len(doc_chunks):3d} chunks")
    return all_chunks

"""
src/retrieval/postgres_retriever.py

Phase 5: PostgreSQL Content & Lineage Hydrator

Fetches authoritative chunk content, canonical metadata, and source lineage
from the PostgreSQL `chunks` table using primary key `chunk_id`.
"""

import json
from typing import Any, Dict, List, Optional

from src.ingestion.postgres_persistence import _is_sqlite_conn, _adapt_sql


def hydrate_chunks_from_postgres(
    conn: Any,
    chunk_ids: List[str],
) -> Dict[str, Dict[str, Any]]:
    """
    Hydrates full chunk content and canonical metadata from PostgreSQL for the given chunk IDs.

    Args:
        conn: PostgreSQL (or SQLite test) database connection.
        chunk_ids: List of chunk_id strings to fetch.

    Returns:
        Dict[chunk_id, chunk_dict] with authoritative content and complete lineage.
    """
    if not chunk_ids:
        return {}

    is_sqlite = _is_sqlite_conn(conn)
    cur = conn.cursor()

    try:
        # Build parameterized query for IN clause
        placeholders = ", ".join(["%s"] * len(chunk_ids))
        sql = f"""
            SELECT
                chunk_id, document_id, section_id, industry, doc_type, chunk_type,
                chunk_index, document_title, section_heading_original, section,
                parent_section, section_order, primary_audience, tags,
                source_uri, source_relative_path, content_hash, chunk_content_hash,
                source_start_line, source_end_line, content
            FROM chunks
            WHERE chunk_id IN ({placeholders});
        """
        adapted_sql = _adapt_sql(sql, is_sqlite)

        cur.execute(adapted_sql, tuple(chunk_ids))
        rows = cur.fetchall()

        hydrated: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            if hasattr(r, "keys"):
                c = dict(r)
            else:
                c = {
                    "chunk_id": r[0],
                    "document_id": r[1],
                    "section_id": r[2],
                    "industry": r[3],
                    "doc_type": r[4],
                    "chunk_type": r[5],
                    "chunk_index": r[6],
                    "document_title": r[7],
                    "section_heading_original": r[8],
                    "section": r[9],
                    "parent_section": r[10],
                    "section_order": r[11],
                    "primary_audience": r[12],
                    "tags": r[13],
                    "source_uri": r[14],
                    "source_relative_path": r[15],
                    "content_hash": r[16],
                    "chunk_content_hash": r[17],
                    "source_start_line": r[18],
                    "source_end_line": r[19],
                    "content": r[20],
                }

            if isinstance(c.get("tags"), str):
                try:
                    c["tags"] = json.loads(c["tags"])
                except Exception:
                    pass

            hydrated[c["chunk_id"]] = c

        # Check if any chunk_ids remain unhydrated (e.g. from document_chunks table)
        missing_ids = [cid for cid in chunk_ids if cid not in hydrated]
        if missing_ids:
            try:
                dc_placeholders = ", ".join(["%s"] * len(missing_ids))
                dc_sql = f"""
                    SELECT
                        chunk_id, doc_id, chunk_index, chunk_type, content,
                        section_header, filename, industry, doc_type, source_uri, source_path
                    FROM document_chunks
                    WHERE chunk_id IN ({dc_placeholders});
                """
                adapted_dc_sql = _adapt_sql(dc_sql, is_sqlite)
                cur.execute(adapted_dc_sql, tuple(missing_ids))
                dc_rows = cur.fetchall()
                for r in dc_rows:
                    if hasattr(r, "keys"):
                        r = r if hasattr(r, "get") else dict(r)      # a SQLite row has keys but no .get
                        cid = r["chunk_id"]
                        doc_id = r.get("doc_id", "")
                        c = {
                            "chunk_id": cid,
                            "document_id": doc_id,
                            "section_id": f"{doc_id}_sec",
                            "industry": r.get("industry", ""),
                            "doc_type": r.get("doc_type", "use_case"),
                            "chunk_type": r.get("chunk_type", "section"),
                            "chunk_index": r.get("chunk_index", 0),
                            "document_title": r.get("filename") or doc_id,
                            "section_heading_original": r.get("section_header") or "",
                            "section": r.get("section_header") or "",
                            "parent_section": None,
                            "section_order": r.get("chunk_index", 0),
                            "primary_audience": None,
                            "tags": [],
                            "source_uri": r.get("source_uri") or "",
                            "source_relative_path": r.get("source_path") or r.get("filename") or "",
                            "content_hash": "",
                            "chunk_content_hash": "",
                            "source_start_line": None,
                            "source_end_line": None,
                            "content": r.get("content") or "",
                        }
                    else:
                        cid = r[0]
                        doc_id = r[1]
                        c = {
                            "chunk_id": cid,
                            "document_id": doc_id,
                            "section_id": f"{doc_id}_sec",
                            "industry": r[7],
                            "doc_type": r[8],
                            "chunk_type": r[3],
                            "chunk_index": r[2],
                            "document_title": r[6] or doc_id,
                            "section_heading_original": r[5] or "",
                            "section": r[5] or "",
                            "parent_section": None,
                            "section_order": r[2],
                            "primary_audience": None,
                            "tags": [],
                            "source_uri": r[9] or "",
                            "source_relative_path": r[10] or r[6] or "",
                            "content_hash": "",
                            "chunk_content_hash": "",
                            "source_start_line": None,
                            "source_end_line": None,
                            "content": r[4] or "",
                        }
                    hydrated[cid] = c
            except Exception:
                pass

        return hydrated
    finally:
        cur.close()

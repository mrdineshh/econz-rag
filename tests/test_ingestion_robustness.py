"""
tests/test_ingestion_robustness.py

The cases that used to stop an ingestion: a long section, a repeated heading, a replaced file (sections added, renamed or removed), one
unusable file among good ones; and the new inputs (Word files, long PDFs). The real chunker, the real Phase 3 and Phase 4 code on a
throwaway SQLite database and an in-memory Qdrant, with fake embeddings. Nothing leaves the machine.
"""
import hashlib
import io
import json
import sqlite3
from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient

from src.ingestion import docx_to_markdown as d2m
from src.ingestion import markdown_chunker as mc
from src.ingestion import orchestrator as orc
from src.ingestion import pdf_to_markdown as p2m
from src.ingestion import phase2_pipeline as p2
from src.ingestion import postgres_persistence as pp
from src.ingestion import qdrant_indexer as qi
from src.ingestion import web_sources

COLLECTION = "robustness"


def source(body, doc_type="technical-overview"):
    return (f"---\nindustry: IT/ITES\ndoc_type: {doc_type}\ntitle: T\nprimary_audience: Sales\ntags: []\n"
            f"last_updated: '2026-11-27'\n---\n\n# T\n\n{body}")


def record(name, text):
    return {"document_id": f"doc_{name}", "object_name": f"sources/it-ites/{name}.md", "source_uri": f"gs://b/sources/it-ites/{name}.md",
            "industry": "IT/ITES", "doc_type": "technical-overview", "title": "T", "primary_audience": "Sales", "tags": [],
            "last_updated": "2026-11-27", "content_hash": hashlib.sha256(text.encode()).hexdigest(), "status": "VALID"}


def chunks_for(files):
    out = []
    for name, body in files.items():
        text = source(body)
        out += mc.chunk_document(record(name, text), text)[0]
    return out


def manifest(files):
    chunks = chunks_for(files)
    return {"chunks": chunks, "chunks_generated": len(chunks), "documents_processed": len({c["document_id"] for c in chunks})}


class Library:
    """A database and an index that are ingested into, one manifest after another."""

    def __init__(self):
        self.db = sqlite3.connect(":memory:")
        self.index = QdrantClient(":memory:")

    def ingest(self, files):
        stored = pp.persist_manifest_to_postgres(self.db, manifest(files))
        assert stored["status"] == "SUCCESS", stored["validation_errors"]
        indexed = qi.index_chunks_to_qdrant(self.db, self.index, collection_name=COLLECTION,
                                            embedder_fn=lambda texts: [[1.0] + [0.0] * 767 for _ in texts])
        assert indexed["status"] == "SUCCESS", indexed["validation_errors"]
        return stored, indexed

    def active(self):
        return {row[0] for row in self.db.execute("SELECT content FROM chunks WHERE chunk_index >= 0")}

    def indexed_ids(self):
        return {p.payload["chunk_id"] for p in self.index.scroll(COLLECTION, limit=500)[0]}

    def active_ids(self):
        return {row[0] for row in self.db.execute("SELECT chunk_id FROM chunks WHERE chunk_index >= 0")}


THREE = "## A\n\nalpha text\n\n## B\n\nbravo text\n\n## C\n\ncharlie text\n"
LONG = "## One\n\n" + ("This is a sentence about the product. " * 20 + "\n\n") * 30


@pytest.mark.parametrize("body", [LONG, "## Notes\n\nfirst\n\n## Notes\n\nsecond\n"], ids=["long section", "repeated heading"])
def test_a_section_split_into_several_chunks_is_stored_once_and_ingests(body):
    lib = Library()
    stored, _ = lib.ingest({"base": THREE, "big": body})
    assert stored["chunks"]["total"] > stored["sections"]["total"]
    assert lib.indexed_ids() == lib.active_ids()


@pytest.mark.parametrize("edited", [
    THREE.replace("## B", "## New\n\nnovember text\n\n## B"),
    THREE.replace("## B", "## Bee"),
    THREE.replace("## C\n\ncharlie text\n", ""),
    THREE.replace("## A\n\nalpha text\n\n", "") + "\n## A\n\nalpha text\n",
], ids=["added in the middle", "renamed", "removed", "reordered"])
def test_a_replaced_file_keeps_the_database_and_the_index_aligned(edited):
    lib = Library()
    lib.ingest({"base": THREE, "other": "## X\n\nother text\n"})
    rows_before = lib.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    _, indexed = lib.ingest({"base": edited, "other": "## X\n\nother text\n"})
    assert lib.indexed_ids() == lib.active_ids()
    assert lib.active() == {c["content"] for c in chunks_for({"base": edited, "other": "## X\n\nother text\n"})}
    assert lib.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] >= rows_before          # nothing was deleted
    assert indexed["stale_points_count"] == 0

    # putting the old version back brings the retired chunks back
    lib.ingest({"base": THREE, "other": "## X\n\nother text\n"})
    assert lib.indexed_ids() == lib.active_ids()
    assert lib.active() == {c["content"] for c in chunks_for({"base": THREE, "other": "## X\n\nother text\n"})}


def test_a_file_that_is_no_longer_in_the_manifest_does_not_block_or_lose_anything():
    lib = Library()
    lib.ingest({"base": THREE, "gone": "## G\n\ngolf text\n"})
    _, indexed = lib.ingest({"base": THREE, "new": "## N\n\nnew text\n"})
    assert indexed["points_retired"] == 0 and any("golf" in c for c in lib.active())


def test_a_failed_embedding_removes_nothing_from_the_index():
    lib = Library()
    lib.ingest({"base": THREE})
    before = lib.indexed_ids()
    pp.persist_manifest_to_postgres(lib.db, manifest({"base": THREE.replace("## B", "## Bee")}))

    def broken(_texts):
        raise RuntimeError("embedding service down")

    result = qi.index_chunks_to_qdrant(lib.db, lib.index, collection_name=COLLECTION, embedder_fn=broken)
    assert result["status"] == "FAILED" and lib.indexed_ids() == before


def test_one_unusable_file_is_skipped_and_the_others_are_chunked(tmp_path, monkeypatch):
    good, bad = source(THREE), source("Just text, no sections at all.\n")
    records = [record("good", good), record("bad", bad)]
    (tmp_path / "inventory.json").write_text(json.dumps(records))
    monkeypatch.setattr(p2, "read_text", lambda uri, encoding="utf-8": bad if "bad" in uri else good)
    stats = p2.run_phase2(tmp_path / "inventory.json", tmp_path)
    data = json.loads((tmp_path / "chunk_manifest.json").read_text(encoding="utf-8"))
    assert stats["validation"]["is_valid"] and stats["documents_with_errors"] == 0
    assert [s["document_id"] for s in data["skipped_documents"]] == ["doc_bad"] and data["documents_processed"] == 1
    assert pp.persist_manifest_to_postgres(sqlite3.connect(":memory:"), data)["status"] == "SUCCESS"


def test_a_skipped_file_keeps_its_earlier_state_in_the_baseline(tmp_path):
    paths = orc.Paths(root=tmp_path)
    run_dir = paths.runs_dir / "r1"
    run_dir.mkdir(parents=True)
    old = [{"document_id": "kept", "status": "VALID", "content_hash": "old"}]
    (paths.baseline_dir / "source_inventory.json").write_text(json.dumps(old))
    (paths.baseline_dir / "chunk_manifest.json").write_text(json.dumps({"chunks": [{"chunk_id": "k1", "document_id": "kept"}]}))
    (run_dir / "source_inventory.json").write_text(json.dumps([
        {"document_id": "kept", "status": "VALID", "content_hash": "broken"}, {"document_id": "never", "status": "VALID"},
        {"document_id": "fine", "status": "VALID"}]))
    (run_dir / "chunk_manifest.json").write_text(json.dumps({"chunks": [{"chunk_id": "f1", "document_id": "fine"}], "skipped_documents": [
        {"document_id": "kept", "file": "k.md", "reason": "x"}, {"document_id": "never", "file": "n.md", "reason": "x"}]}))
    orc.Ingestion(paths)._move_baseline(run_dir)
    inventory = orc.load_inventory(paths.baseline_dir / "source_inventory.json")
    assert set(inventory) == {"kept", "fine"} and inventory["kept"]["content_hash"] == "old"
    assert set(orc.load_chunks(paths.baseline_dir / "chunk_manifest.json")) == {"f1", "k1"}


class Bucket:
    def __init__(self):
        self.objects = {}

    def list_prefixes(self, prefix):
        return ["it-ites"]

    def list_names(self, prefix, limit=50):
        return []

    def read(self, name):
        return self.objects.get(name)

    def exists(self, name):
        return name in self.objects

    def write(self, name, data, content_type="", only_if_absent=False):
        self.objects[name] = data


@pytest.mark.parametrize("body", ["Just text.\n", "### Only a sub-heading\n\ntext\n"])
def test_a_file_that_would_add_nothing_is_refused_at_upload_and_not_stored(body):
    bucket = Bucket()
    with pytest.raises(web_sources.SourceError, match="would add nothing"):
        web_sources.upload(bucket, "a.md", source(body).encode(), "it-ites")
    assert not bucket.objects


def test_text_above_the_first_section_is_accepted_with_a_warning():
    result = web_sources.upload(Bucket(), "a.md", source("An introduction nobody should lose.\n\n## One\n\ntext\n").encode(), "it-ites")
    assert result["stored"] and any("not be searchable" in w for w in result["warnings"])


def word_file():
    from docx import Document
    doc = Document()
    doc.add_paragraph("Pulse Guide", style="Title")
    doc.add_paragraph("An introduction that sits above every heading.")
    doc.add_heading("Capabilities", level=1)
    doc.add_paragraph("It tracks work and approvals.")
    doc.add_paragraph("Tasks", style="List Bullet")
    doc.add_paragraph("Time clocks", style="List Bullet")
    doc.add_heading("Details", level=2)
    table = doc.add_table(rows=2, cols=2)
    for row, values in zip(table.rows, (("Role", "Keys"), ("Admin", "41"))):
        for cell, value in zip(row.cells, values):
            cell.text = value
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def test_a_word_file_becomes_a_draft_the_pipeline_accepts():
    draft = d2m.convert(word_file(), "pulse.docx")
    md = draft["markdown"]
    assert md.startswith("# Pulse Guide\n") and "## Introduction" in md and "## Capabilities" in md and "### Details" in md
    assert "- Tasks\n- Time clocks" in md and "| Admin | 41 |" in md
    assert draft["pages"] is None and draft["fidelity"]["status"] == "review"
    text = source(md.split("\n", 1)[1])
    chunks, warnings = mc.chunk_document(record("pulse", text), text)
    assert chunks and not warnings


@pytest.mark.parametrize("data, why", [(b"\xd0\xcf\x11\xe0old", "Save As"), (b"not a zip at all", "not a readable Word")])
def test_old_or_broken_word_files_are_refused_with_the_reason(data, why):
    with pytest.raises(p2m.PdfError, match=why):
        d2m.convert(data, "a.docx")


def blank_pdf(pages):
    from pypdf import PdfWriter
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class Model:
    """Answers each part with a section named after its part number."""

    def __init__(self):
        self.notes = []
        self.models = self

    def generate_content(self, model, contents, config):
        note = contents[1]
        self.notes.append(note)
        number = int(note.split("part ")[1].split(" of")[0])
        return SimpleNamespace(text=f"# Title\n\n## Section {number}\n\nText of part number {number}.",
                               candidates=[SimpleNamespace(finish_reason="STOP")])


def test_fifty_pages_are_converted_in_parts_and_joined_in_order():
    from pypdf import PdfReader
    data = blank_pdf(50)
    assert [len(PdfReader(io.BytesIO(p)).pages) for p in p2m.split_pdf(data, p2m.BATCH_PAGES)] == [8, 8, 8, 8, 8, 8, 2]
    model = Model()
    out = p2m.convert(data, "long.pdf", client=model, model="m")
    headings = [line for line in out["markdown"].splitlines() if line.startswith("#")]
    assert headings == ["# Title"] + [f"## Section {n}" for n in range(1, 8)]
    assert out["pages"] == 50 and len(model.notes) == 7


def test_the_page_limit_covers_at_least_fifty():
    assert p2m.MAX_PAGES >= 50
    with pytest.raises(p2m.PdfError, match="limit"):
        p2m.extract_text(blank_pdf(p2m.MAX_PAGES + 1))

"""Methodology document indexer using pypdf (BSD-3) and DuckDB FLOAT[384] storage (T5.5 / ADR-021).

Supports PDF (via ``pypdf.PdfReader``, preserving 1-based ``page_number``) and Markdown/text files
(preserving section headings). Records the exact ``rag_embedder_name`` in ``schema_meta`` so
retrieval never mixes incompatible embedding spaces.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict
from pypdf import PdfReader

from popintel.config import AgentConfig, load_agent_config, resolve_repo_root
from popintel.db.store import PopIntelStore
from popintel.exceptions import InputOutOfBoundsError
from popintel.rag.embedder import TextEmbedder, resolve_embedder

RAG_EMBEDDER_META_KEY = "rag_embedder_name"

_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_REPO_ROOT = resolve_repo_root()


class _FrozenRagModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DocumentSpec(_FrozenRagModel):
    """Metadata descriptor for one methodology document to index."""

    doc_id: str
    path: Path
    title: str
    publisher: str
    source_id: str | None = None
    publication_date: str | None = None
    source_url: str | None = None


class IndexSummary(_FrozenRagModel):
    """Summary returned after indexing methodology documents into DuckDB."""

    documents_indexed: int
    chunks_indexed: int
    embedder_name: str
    embedding_dim: int
    doc_ids: tuple[str, ...]


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 checksum of a file on disk."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def parse_pdf_pages(path: Path) -> list[tuple[int, str]]:
    """Extract non-empty text per 1-based page from a PDF using BSD-3 pypdf."""
    reader = PdfReader(str(path))
    pages: list[tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = " ".join(raw_text.split()).strip()
        if cleaned:
            pages.append((idx, cleaned))
    return pages


def parse_markdown_sections(text: str) -> list[tuple[str | None, str]]:
    """Split Markdown or plain text into (section_heading, body_text) pairs."""
    sections: list[tuple[str | None, str]] = []
    current_heading: str | None = None
    buf: list[str] = []

    def _flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append((current_heading, body))
        buf.clear()

    for line in text.splitlines():
        match = _MD_HEADING_RE.match(line.strip())
        if match is not None:
            _flush()
            current_heading = match.group(2).strip()
        else:
            buf.append(line)
    _flush()
    return sections


def chunk_text(
    text: str,
    *,
    chunk_size_chars: int = 1000,
    chunk_overlap_chars: int = 150,
) -> list[str]:
    """Deterministically slice text into overlapping character chunks aligned on whitespace."""
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        return []
    if chunk_size_chars <= 0:
        raise ValueError("chunk_size_chars must be positive.")
    if chunk_overlap_chars < 0 or chunk_overlap_chars >= chunk_size_chars:
        raise ValueError("chunk_overlap_chars must satisfy 0 <= overlap < chunk_size_chars.")
    if len(cleaned) <= chunk_size_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    n = len(cleaned)
    while start < n:
        end = min(start + chunk_size_chars, n)
        if end < n:
            # Prefer breaking on the last whitespace inside the upper half of the window.
            split_at = cleaned.rfind(" ", start + chunk_size_chars // 2, end)
            if split_at > start:
                end = split_at
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        next_start = max(end - chunk_overlap_chars, start + 1)
        # Advance to the next word boundary if we landed mid-word.
        if next_start > 0 and next_start < n and cleaned[next_start - 1] != " ":
            ws = cleaned.find(" ", next_start)
            if ws != -1 and ws < end:
                next_start = ws + 1
        start = next_start
    return chunks


def default_curated_methodology_specs(repo_root: Path | None = None) -> tuple[DocumentSpec, ...]:
    """Return curated in-repo PopIntel & UN/WB methodology documents for local RAG indexing."""
    root = repo_root or resolve_repo_root()
    candidates: tuple[tuple[str, str, str, str], ...] = (
        (
            "popintel_database_schema",
            "docs/DATABASE_SCHEMA.md",
            "PopIntel Canonical Database Schema & Table Contracts",
            "PopIntel Documentation",
        ),
        (
            "popintel_data_governance_and_lineage",
            "docs/DATA_GOVERNANCE_AND_LINEAGE.md",
            "PopIntel Data Governance, UN WPP 2024 & World Bank WDI Lineage",
            "PopIntel Documentation",
        ),
        (
            "popintel_trd_methodology",
            "docs/TRD.md",
            "PopIntel Technical Requirements & Demographic/ML Methodology",
            "PopIntel Documentation",
        ),
        (
            "popintel_agent_architecture",
            "docs/AI_AGENT_ARCHITECTURE.md",
            "PopIntel AI Agent, Claim Auditor & Hybrid RAG Architecture",
            "PopIntel Documentation",
        ),
        (
            "popintel_system_architecture",
            "docs/ARCHITECTURE.md",
            "PopIntel System Architecture & Provenance Design",
            "PopIntel Documentation",
        ),
    )
    specs: list[DocumentSpec] = []
    for doc_id, rel_path, title, publisher in candidates:
        full_path = root / rel_path
        if full_path.is_file():
            specs.append(
                DocumentSpec(
                    doc_id=doc_id,
                    path=full_path,
                    title=title,
                    publisher=publisher,
                    source_id=None,
                    publication_date="2026-12",
                    source_url=rel_path,
                )
            )
    return tuple(specs)


def _extract_doc_chunks(
    spec: DocumentSpec,
    *,
    chunk_size_chars: int,
    chunk_overlap_chars: int,
) -> list[tuple[int | None, str | None, str]]:
    """Extract (page_number, section_heading, chunk_text) tuples from PDF or Markdown/text."""
    if not spec.path.is_file():
        raise FileNotFoundError(f"Methodology document not found: {spec.path}")

    suffix = spec.path.suffix.lower()
    raw_chunks: list[tuple[int | None, str | None, str]] = []

    if suffix == ".pdf":
        for page_num, page_text in parse_pdf_pages(spec.path):
            for piece in chunk_text(
                page_text,
                chunk_size_chars=chunk_size_chars,
                chunk_overlap_chars=chunk_overlap_chars,
            ):
                raw_chunks.append((page_num, None, piece))
    elif suffix in (".md", ".markdown", ".txt"):
        content = spec.path.read_text(encoding="utf-8")
        for heading, body in parse_markdown_sections(content):
            for piece in chunk_text(
                body,
                chunk_size_chars=chunk_size_chars,
                chunk_overlap_chars=chunk_overlap_chars,
            ):
                raw_chunks.append((None, heading, piece))
    else:
        raise InputOutOfBoundsError(
            f"Unsupported methodology document extension {suffix!r} for {spec.path.name}; "
            "supported extensions are .pdf, .md, .markdown, .txt.",
            details={"path": str(spec.path), "extension": suffix},
        )
    return raw_chunks


def index_documents(
    store: PopIntelStore,
    specs: Sequence[DocumentSpec],
    *,
    embedder: TextEmbedder | None = None,
    clear_existing: bool = False,
    agent_cfg: AgentConfig | None = None,
) -> IndexSummary:
    """Parse, chunk, embed, and transactionally upsert methodology documents into DuckDB."""
    ret_cfg = (agent_cfg or load_agent_config()).retrieval
    eff_embedder = embedder or resolve_embedder(ret_cfg.embedding_model, dim=ret_cfg.embedding_dim)

    if eff_embedder.dim != ret_cfg.embedding_dim:
        raise InputOutOfBoundsError(
            f"Embedder dim={eff_embedder.dim} != schema FLOAT[{ret_cfg.embedding_dim}].",
            details={"embedder_dim": eff_embedder.dim, "expected_dim": ret_cfg.embedding_dim},
        )

    existing_meta = store.get_schema_meta()
    prev_embedder = existing_meta.get(RAG_EMBEDDER_META_KEY)
    if (
        not clear_existing
        and prev_embedder is not None
        and prev_embedder != eff_embedder.name
        and int(store.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0]) > 0  # type: ignore[index]
    ):
        raise InputOutOfBoundsError(
            f"Existing document_chunks were indexed with {prev_embedder!r}, which conflicts with "
            f"{eff_embedder.name!r}. Pass clear_existing=True to rebuild the index consistently.",
            details={
                "existing_embedder": prev_embedder,
                "requested_embedder": eff_embedder.name,
            },
        )

    prepared: list[tuple[DocumentSpec, str, list[tuple[int | None, str | None, str]]]] = []
    all_texts: list[str] = []
    for spec in specs:
        sha256 = compute_file_sha256(spec.path)
        doc_chunks = _extract_doc_chunks(
            spec,
            chunk_size_chars=ret_cfg.chunk_size_chars,
            chunk_overlap_chars=ret_cfg.chunk_overlap_chars,
        )
        prepared.append((spec, sha256, doc_chunks))
        all_texts.extend(text for _, _, text in doc_chunks)

    embeddings = eff_embedder.embed_documents(all_texts)
    now_utc = datetime.now(UTC).replace(tzinfo=None)

    conn = store.connection
    # Commit child deletions before parent updates to satisfy DuckDB's ART FK constraint checks.
    if clear_existing:
        conn.execute("DELETE FROM document_chunks")
        conn.execute("DELETE FROM documents")
    else:
        for spec, _, _ in prepared:
            conn.execute("DELETE FROM document_chunks WHERE doc_id = ?", [spec.doc_id])

    conn.execute("BEGIN TRANSACTION")
    try:
        cursor = 0
        total_chunks = 0
        indexed_doc_ids: list[str] = []

        for spec, sha256, doc_chunks in prepared:
            if not clear_existing:
                conn.execute("DELETE FROM documents WHERE doc_id = ?", [spec.doc_id])
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, source_id, title, publisher, publication_date,
                    source_url, file_sha256, ingested_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    spec.doc_id,
                    spec.source_id,
                    spec.title,
                    spec.publisher,
                    spec.publication_date,
                    spec.source_url,
                    sha256,
                    now_utc,
                ],
            )
            for idx, (page_num, heading, text_piece) in enumerate(doc_chunks):
                vec_list = [float(x) for x in embeddings[cursor].tolist()]
                cursor += 1
                chunk_id = f"{spec.doc_id}__c{idx:04d}"
                conn.execute(
                    """
                    INSERT INTO document_chunks (
                        chunk_id, doc_id, page_number, section_heading, chunk_text, embedding
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [chunk_id, spec.doc_id, page_num, heading, text_piece, vec_list],
                )
                total_chunks += 1
            indexed_doc_ids.append(spec.doc_id)

        store.set_schema_meta(RAG_EMBEDDER_META_KEY, eff_embedder.name)
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise

    return IndexSummary(
        documents_indexed=len(indexed_doc_ids),
        chunks_indexed=total_chunks,
        embedder_name=eff_embedder.name,
        embedding_dim=eff_embedder.dim,
        doc_ids=tuple(indexed_doc_ids),
    )


def index_builtin_methodology_docs(
    store: PopIntelStore,
    *,
    embedder: TextEmbedder | None = None,
    repo_root: Path | None = None,
    clear_existing: bool = True,
    agent_cfg: AgentConfig | None = None,
) -> IndexSummary:
    """Index the curated in-repo PopIntel & UN/WB methodology docs into DuckDB."""
    specs = default_curated_methodology_specs(repo_root=repo_root)
    if not specs:
        raise FileNotFoundError("No curated methodology documents found to index.")
    return index_documents(
        store,
        specs,
        embedder=embedder,
        clear_existing=clear_existing,
        agent_cfg=agent_cfg,
    )

"""Hybrid Methodology RAG package (T5.5 / AGENT-01 / ADR-021)."""

from __future__ import annotations

from popintel.rag.embedder import (
    FastEmbedEmbedder,
    HashingEmbedder,
    TextEmbedder,
    default_fastembed_cache_dir,
    l2_normalize_rows,
    resolve_embedder,
)
from popintel.rag.indexer import (
    RAG_EMBEDDER_META_KEY,
    DocumentSpec,
    IndexSummary,
    chunk_text,
    compute_file_sha256,
    default_curated_methodology_specs,
    index_builtin_methodology_docs,
    index_documents,
    parse_markdown_sections,
    parse_pdf_pages,
)
from popintel.rag.retriever import (
    UNTRUSTED_DATA_NOTICE,
    HybridMethodologyRetriever,
    RetrievalMode,
    RetrievedChunk,
    bm25_scores,
    build_rag_search_fn,
)

__all__ = [
    "DocumentSpec",
    "FastEmbedEmbedder",
    "HashingEmbedder",
    "HybridMethodologyRetriever",
    "IndexSummary",
    "RAG_EMBEDDER_META_KEY",
    "RetrievalMode",
    "RetrievedChunk",
    "TextEmbedder",
    "UNTRUSTED_DATA_NOTICE",
    "bm25_scores",
    "build_rag_search_fn",
    "chunk_text",
    "compute_file_sha256",
    "default_curated_methodology_specs",
    "default_fastembed_cache_dir",
    "index_builtin_methodology_docs",
    "index_documents",
    "l2_normalize_rows",
    "parse_markdown_sections",
    "parse_pdf_pages",
    "resolve_embedder",
]

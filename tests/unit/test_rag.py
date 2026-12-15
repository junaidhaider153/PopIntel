"""Offline unit tests for Hybrid Methodology RAG (T5.5 / AGENT-01 / ADR-021).

Verifies:
1. Real multi-page text-bearing PDF extraction via BSD-3 ``pypdf.PdfReader`` with ``page_number``.
2. Markdown heading & overlap chunking + deterministic ``HashingEmbedder`` + zero-norm L2 safety.
3. Persistent FastEmbed cache dir resolution via ``FASTEMBED_CACHE_PATH``.
4. Idempotent DuckDB ``documents`` & ``document_chunks`` indexing + ``rag_embedder_name`` tracking.
5. Index/query embedder consistency (BM25-only safe fallback vs strict error on mismatch).
6. In-process pure-Python BM25 + cosine + RRF (``rrf_k=60``) ranking + untrusted-data framing.
7. End-to-end ``PopIntelAgentToolset.search_methodology_docs()`` integration.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tests.fixtures.synthetic_panel import seed_synthetic_store

from popintel.agent.tools import PopIntelAgentToolset
from popintel.db.store import PopIntelStore
from popintel.exceptions import InputOutOfBoundsError
from popintel.rag.embedder import (
    FastEmbedEmbedder,
    HashingEmbedder,
    default_fastembed_cache_dir,
    l2_normalize_rows,
)
from popintel.rag.indexer import (
    RAG_EMBEDDER_META_KEY,
    DocumentSpec,
    chunk_text,
    default_curated_methodology_specs,
    index_documents,
    parse_pdf_pages,
)
from popintel.rag.retriever import (
    UNTRUSTED_DATA_NOTICE,
    HybridMethodologyRetriever,
    bm25_scores,
    build_rag_search_fn,
)


def _write_minimal_text_pdf(path: Path, page_texts: list[str]) -> None:
    """Build a valid minimal multi-page PDF 1.4 with genuine Helvetica text streams (zero deps)."""

    def _pdf_escape(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Font (Helvetica)
    n_pages = len(page_texts)
    page_obj_ids = [4 + 2 * i for i in range(n_pages)]
    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)

    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {n_pages} >>\nendobj\n".encode("ascii")
    )
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

    for i, text in enumerate(page_texts):
        page_id = 4 + 2 * i
        content_id = 5 + 2 * i
        stream_str = f"BT /F1 12 Tf 72 720 Td ({_pdf_escape(text)}) Tj ET"
        stream_bytes = stream_str.encode("latin-1")
        page_obj = (
            f"{page_id} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\n"
            f"endobj\n"
        ).encode("ascii")
        content_obj = (
            f"{content_id} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        )
        objects.append(page_obj)
        objects.append(content_obj)

    header = b"%PDF-1.4\n"
    offsets: list[int] = [0]
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_pos = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    body.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        body.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    body.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    path.write_bytes(bytes(body))


def test_hashing_embedder_determinism_and_zero_norm_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify HashingEmbedder determinism, zero-norm L2 guard, and persistent FastEmbed cache."""
    emb = HashingEmbedder(dim=384)
    assert emb.name == "hashing_embedder_384"

    mat1 = emb.embed_documents(["Demographic momentum age structure", "", "   "])
    mat2 = emb.embed_documents(["Demographic momentum age structure", "", "   "])
    assert mat1.dtype == np.float32
    assert mat1.shape == (3, 384)
    assert np.allclose(mat1, mat2)
    assert np.isfinite(mat1).all()
    assert float(np.linalg.norm(mat1[0])) == pytest.approx(1.0, abs=1e-5)
    # Empty strings produce clean zero-norm rows with zero NaNs
    assert float(np.linalg.norm(mat1[1])) == 0.0
    assert float(np.linalg.norm(mat1[2])) == 0.0

    # Direct zero-norm matrix guard
    zeros = np.zeros((2, 4), dtype=np.float32)
    normed = l2_normalize_rows(zeros)
    assert np.all(normed == 0.0)
    assert np.isfinite(normed).all()

    # Persistent FastEmbed cache respects FASTEMBED_CACHE_PATH
    custom_cache = tmp_path / "persistent_fastembed_cache"
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(custom_cache))
    resolved = default_fastembed_cache_dir()
    assert resolved == custom_cache
    assert custom_cache.is_dir()


def test_pdf_text_extraction_markdown_chunking_and_hybrid_rrf_retrieval(tmp_path: Path) -> None:
    """Real multi-page PDF + Markdown indexing, BM25+cosine+RRF ranking, and toolset integration."""
    pdf_path = tmp_path / "un_wpp_methodology.pdf"
    _write_minimal_text_pdf(
        pdf_path,
        [
            (
                "UN WPP 2024 historical demographic estimates end in calendar year 2023. "
                "Values from 2024 onward are medium variant projections."
            ),
            (
                "Demographic momentum isolates population growth attributable to a youthful "
                "age structure by holding total fertility rate at replacement level."
            ),
        ],
    )

    pages = parse_pdf_pages(pdf_path)
    assert len(pages) == 2
    assert pages[0][0] == 1 and "2023" in pages[0][1]
    assert pages[1][0] == 2 and "momentum" in pages[1][1].lower()

    md_path = tmp_path / "embargo_notes.md"
    md_path.write_text(
        "# Embargo Protocol\n"
        "For five year population growth forecasting, PopIntel enforces a mandatory five year "
        "embargo gap between training origins and evaluation origins.\n\n"
        "# Conformal Uncertainty\n"
        "MAPIE split conformal prediction intervals calibrate empirical coverage on held out "
        "calibration origins without leakage.\n",
        encoding="utf-8",
    )

    # Verify chunk overlap math
    long_text = " ".join(f"word{i}" for i in range(400))
    pieces = chunk_text(long_text, chunk_size_chars=300, chunk_overlap_chars=60)
    assert len(pieces) >= 4
    assert all(len(p) <= 300 for p in pieces)

    # Pure-Python BM25 sanity
    b_scores = bm25_scores(
        ["demographic", "momentum"],
        [["demographic", "momentum", "age"], ["gdp", "inflation", "trade"]],
    )
    assert b_scores[0] > b_scores[1] == 0.0

    emb = HashingEmbedder(dim=384)
    specs = (
        DocumentSpec(
            doc_id="un_wpp_pdf_doc",
            path=pdf_path,
            title="UN WPP 2024 Methodology Brief",
            publisher="UN DESA",
        ),
        DocumentSpec(
            doc_id="embargo_md_doc",
            path=md_path,
            title="PopIntel Embargo & Conformal Notes",
            publisher="PopIntel",
        ),
    )

    with PopIntelStore(":memory:") as store:
        seed_synthetic_store(store)
        summary = index_documents(store, specs, embedder=emb, clear_existing=True)
        assert summary.documents_indexed == 2
        assert summary.chunks_indexed == 4
        assert summary.embedder_name == "hashing_embedder_384"
        assert store.get_schema_meta()[RAG_EMBEDDER_META_KEY] == "hashing_embedder_384"

        # Re-indexing same docs is idempotent (no duplicate chunks)
        summary2 = index_documents(store, specs, embedder=emb, clear_existing=False)
        assert summary2.chunks_indexed == 4
        row_cnt = store.execute("SELECT COUNT(*) FROM document_chunks").fetchone()
        assert row_cnt is not None and int(row_cnt[0]) == 4

        # Hybrid RRF query should rank Page 2 of the PDF first for "demographic momentum"
        retriever = HybridMethodologyRetriever(store, embedder=emb)
        hits = retriever.search("demographic momentum youthful age structure", top_k=3)
        assert len(hits) >= 1
        assert hits[0].doc_id == "un_wpp_pdf_doc"
        assert hits[0].page_number == 2
        assert hits[0].retrieval_mode == "hybrid_rrf"
        assert hits[0].bm25_score > 0.0
        assert hits[0].vector_score > 0.0
        assert hits[0].rrf_score > 0.0
        assert hits[0].untrusted_data_notice == UNTRUSTED_DATA_NOTICE

        # Auto-resolution (embedder=None) + shared non-reentrant threading.Lock must NEVER deadlock
        import threading

        shared_lock = threading.Lock()
        rag_fn = build_rag_search_fn(store, store_lock=shared_lock)
        toolset = PopIntelAgentToolset(store, rag_search_fn=rag_fn, store_lock=shared_lock)
        tool_resp = toolset.search_methodology_docs("conformal prediction intervals", top_k=2)
        assert not shared_lock.locked()
        assert tool_resp["status"] == "ok"
        assert tool_resp["data"]["protocol_boundaries"] == {
            "historical_start_year": 1950,
            "historical_cutoff_year": 2023,
            "projection_start_year": 2024,
            "projection_end_year": 2100,
        }
        assert tool_resp["data"]["total_passages"] >= 1
        top_passage = tool_resp["data"]["passages"][0]
        assert top_passage["doc_id"] == "embargo_md_doc"
        assert top_passage["section_heading"] == "Conformal Uncertainty"
        assert top_passage["retrieval_mode"] == "hybrid_rrf"

    curated_ids = {s.doc_id for s in default_curated_methodology_specs()}
    assert {
        "popintel_database_schema",
        "popintel_data_governance_and_lineage",
        "popintel_trd_methodology",
        "popintel_agent_architecture",
        "popintel_system_architecture",
    }.issubset(curated_ids)


def test_embedder_mismatch_never_mixes_vector_spaces(tmp_path: Path) -> None:
    """Mismatched query embedder falls back cleanly to BM25-only (or fails if strict)."""
    md_path = tmp_path / "cutoff.md"
    md_path.write_text(
        "# Cutoff\nHistorical UN WPP estimates end in 2023; 2024 onward are projections.\n",
        encoding="utf-8",
    )
    spec = DocumentSpec(
        doc_id="cutoff_doc",
        path=md_path,
        title="Cutoff Policy",
        publisher="PopIntel",
    )

    with PopIntelStore(":memory:") as store:
        seed_synthetic_store(store)
        index_documents(store, [spec], embedder=HashingEmbedder(dim=384), clear_existing=True)

        # Attempting incremental index with a different embedder without clear_existing=True fails
        fast_emb = FastEmbedEmbedder(model_name="BAAI/bge-small-en-v1.5", dim=384)
        with pytest.raises(InputOutOfBoundsError):
            index_documents(store, [spec], embedder=fast_emb, clear_existing=False)

        # Non-strict retriever falls back to BM25-only (never calls FastEmbed or mixes spaces)
        safe_ret = HybridMethodologyRetriever(store, embedder=fast_emb, strict_embedder_match=False)
        hits = safe_ret.search("historical estimates 2023 projections", top_k=3)
        assert len(hits) == 1
        assert hits[0].retrieval_mode == "bm25_only_embedder_mismatch"
        assert hits[0].vector_score == 0.0
        assert hits[0].bm25_score > 0.0

        # Strict retriever raises clear InputOutOfBoundsError
        strict_ret = HybridMethodologyRetriever(
            store, embedder=fast_emb, strict_embedder_match=True
        )
        with pytest.raises(InputOutOfBoundsError):
            strict_ret.search("historical estimates 2023 projections", top_k=3)


def test_embedder_fastembed_mock_and_edge_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise FastEmbedEmbedder, cache_dir override, shape/dim guards, and zero-norm safety."""
    import sys
    import types

    import numpy as np

    from popintel.rag.embedder import (
        default_fastembed_cache_dir,
        l2_normalize_rows,
        resolve_embedder,
    )

    # 1. l2_normalize_rows edge cases
    with pytest.raises(ValueError, match="Expected 2D"):
        l2_normalize_rows(np.array([1.0, 2.0], dtype=np.float32))
    empty = l2_normalize_rows(np.zeros((0, 4), dtype=np.float32))
    assert empty.shape == (0, 4)

    # 2. HashingEmbedder edge cases
    with pytest.raises(ValueError, match="positive"):
        HashingEmbedder(dim=0)
    h = HashingEmbedder(dim=16)
    assert h.embed_documents([]).shape == (0, 16)
    single_tok = h.embed_query("onlyone")
    assert single_tok.shape == (16,)
    assert np.isclose(float(np.linalg.norm(single_tok)), 1.0, atol=1e-5)

    # 3. FASTEMBED_CACHE_PATH override + resolve_embedder
    custom_cache = tmp_path / "fe_cache"
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(custom_cache))
    assert default_fastembed_cache_dir() == custom_cache
    assert custom_cache.is_dir()

    resolved_h = resolve_embedder("hashing_embedder_384", dim=384)
    assert isinstance(resolved_h, HashingEmbedder)
    resolved_f = resolve_embedder("BAAI/bge-small-en-v1.5", dim=8, cache_dir=custom_cache)
    assert isinstance(resolved_f, FastEmbedEmbedder)
    assert resolved_f.cache_dir == custom_cache

    # 4. FastEmbedEmbedder with mocked fastembed.TextEmbedding (offline, zero download)
    class _FakeTextEmbedding:
        def __init__(self, model_name: str, cache_dir: str) -> None:
            self.model_name = model_name
            self.cache_dir = cache_dir

        def embed(self, texts: list[str]) -> list[np.ndarray]:
            out = []
            for idx, txt in enumerate(texts):
                if txt == "bad_dim":
                    out.append(np.ones(3, dtype=np.float32))
                elif txt == "zero":
                    out.append(np.zeros(8, dtype=np.float32))
                else:
                    v = np.arange(1, 9, dtype=np.float32) + float(idx)
                    out.append(v)
            return out

    fake_mod = types.ModuleType("fastembed")
    fake_mod.TextEmbedding = _FakeTextEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", fake_mod)

    fe = FastEmbedEmbedder(model_name="BAAI/bge-small-en-v1.5", dim=8, cache_dir=custom_cache)
    assert fe.embed_documents([]).shape == (0, 8)
    mat = fe.embed_documents(["hello world", "zero"])
    assert mat.shape == (2, 8)
    assert np.isclose(float(np.linalg.norm(mat[0])), 1.0, atol=1e-5)
    assert float(np.linalg.norm(mat[1])) == 0.0  # zero-norm guarded against NaN
    qvec = fe.embed_query("hello world")
    assert qvec.shape == (8,)
    assert np.isclose(float(np.linalg.norm(qvec)), 1.0, atol=1e-5)

    with pytest.raises(ValueError, match="returned shape"):
        fe.embed_documents(["bad_dim"])

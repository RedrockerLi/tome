"""Tests for KB build (incremental + full), SQLite FTS5 BM25 + dense RRF, neighbors, prefetch."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from tome.config import init_kb, load_global_config, load_kb_profile, set_yaml_value
from tome.embeddings.base import EmbeddingBackend, l2_normalize
from tome.kb.builder import build_kb
from tome.kb.retriever import HybridRetriever
from tome.kb.store import KnowledgeStore
from tome.question import parse_question


class HashEmbeddingBackend(EmbeddingBackend):
    """Deterministic offline mock embedder that hashes tokens into a small vector."""

    def __init__(self, dim: int = 32, tag: str = "mock:v1") -> None:
        self.dim = dim
        self.tag = tag
        self.calls: list[list[str]] = []

    @property
    def model_id(self) -> str:
        return self.tag

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in text.lower().replace("\n", " ").split():
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
                mat[i, h % self.dim] += 1.0
        return l2_normalize(mat)


def test_build_incremental_and_hybrid_retrieval(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text(
        "models:\n"
        "  solver_text: mock\n"
        "  vision: ''\n"
        "  embedding: emb\n"
        "  profiles:\n"
        "    mock:\n"
        "      kind: chat\n"
        "      base_url: https://example.com/v1\n"
        "      model: mock\n"
        "    emb:\n"
        "      kind: embedding\n"
        "      base_url: http://127.0.0.1:3034/v1\n"
        "      model: mock:v1\n"
        "runtime:\n"
        "  kb_root: kb\n"
        "  runs_dir: runs\n",
        encoding="utf-8",
    )
    gcfg = load_global_config(root=tmp_path)
    profile = init_kb("net_exam", domain="Computer Networks", global_cfg=gcfg)
    set_yaml_value(profile.profile_path, "collections.slides.chunker", "record")
    set_yaml_value(profile.profile_path, "collections.slides.neighbor_window", 1)
    set_yaml_value(profile.profile_path, "collections.slides.weight", 1.0)
    set_yaml_value(profile.profile_path, "collections.cards.chunker", "section")
    set_yaml_value(profile.profile_path, "collections.cards.neighbor_window", 0)
    set_yaml_value(profile.profile_path, "collections.cards.weight", 1.2)

    slides_dir = profile.sources_dir / "slides"
    slides_dir.mkdir(parents=True)
    slide_rows = [
        {"id": "s1", "doc_id": "ch1", "seq": 1, "title": "TCP Setup", "body": "Three-way handshake uses SYN SYN-ACK ACK.", "source": "ch1 p1"},
        {"id": "s2", "doc_id": "ch1", "seq": 2, "title": "Congestion Window", "body": "Slow start doubles cwnd every RTT until ssthresh.", "source": "ch1 p2"},
        {"id": "s3", "doc_id": "ch1", "seq": 3, "title": "Fast Retransmit", "body": "Three duplicate ACKs trigger fast retransmit without timeout.", "source": "ch1 p3"},
    ]
    (slides_dir / "ch1.jsonl").write_text("\n".join(json.dumps(r) for r in slide_rows), encoding="utf-8")

    cards_dir = profile.sources_dir / "cards"
    cards_dir.mkdir(parents=True)
    (cards_dir / "formulas.md").write_text(
        "# Network Formulas\n\n## bdp | Bandwidth Delay Product\n\nBDP equals bandwidth times RTT.\n",
        encoding="utf-8",
    )

    emb = HashEmbeddingBackend()
    stats1 = build_kb("net_exam", gcfg, full=True, embedding_backend=emb)
    assert stats1["chunk_count"] == 4
    assert stats1["embedded_chunks"] == 4
    assert stats1["collections"] == {"cards": 1, "slides": 3}

    # Incremental rebuild with no changes must reuse all 4 vectors.
    stats2 = build_kb("net_exam", gcfg, full=False, embedding_backend=emb)
    assert stats2["reused_chunks"] == 4
    assert stats2["embedded_chunks"] == 0

    # Add one card and verify only 1 chunk is embedded.
    (cards_dir / "formulas.md").write_text(
        "# Network Formulas\n\n## bdp | Bandwidth Delay Product\n\nBDP equals bandwidth times RTT.\n\n"
        "## throughput | Effective Throughput\n\nThroughput = window_size / RTT.\n",
        encoding="utf-8",
    )
    stats3 = build_kb("net_exam", gcfg, full=False, embedding_backend=emb)
    assert stats3["chunk_count"] == 5
    assert stats3["reused_chunks"] == 4
    assert stats3["embedded_chunks"] == 1

    # Verify hybrid retrieval, collection filtering, neighbor expansion, and batched prefetch.
    reloaded = load_kb_profile("net_exam", global_cfg=gcfg)
    store = KnowledgeStore(reloaded.index_dir)
    try:
        retriever = HybridRetriever(reloaded, store, emb)
        hits = retriever.retrieve("cwnd RTT slow start", top_k=3, collection="slides")
        assert hits
        assert all(h.chunk.collection == "slides" for h in hits)
        top = hits[0]
        assert top.chunk.chunk_id == "s2"
        assert {nb.chunk_id for nb in top.neighbors} == {"s1", "s3"}

        card_hits = retriever.retrieve("bandwidth delay product RTT", top_k=2, collection="cards")
        assert card_hits and card_hits[0].chunk.collection == "cards"
        assert card_hits[0].neighbors == []

        emb.calls.clear()
        pq = parse_question(
            "Which statements about TCP are true?\n"
            "A. Three-way handshake uses SYN and ACK\n"
            "B. Slow start doubles cwnd every RTT\n"
            "C. BDP equals bandwidth times RTT"
        )
        ctx, p_hits = retriever.prefetch(pq)
        assert ctx
        assert p_hits
        # All prefetch queries must be batched into a single embed_batch call.
        assert len(emb.calls) == 1
        assert len(emb.calls[0]) >= 3
    finally:
        store.close()

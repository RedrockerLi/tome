"""Hybrid BM25 + Dense RRF retriever with neighbor expansion and batched prefetch."""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any

import numpy as np

from tome.config import KBProfile
from tome.embeddings.base import EmbeddingBackend
from tome.models import DocumentChunk, ParsedQuestion, RetrievalHit

from .store import KnowledgeStore
from .tokenizer import build_fts5_query, expand_with_synonyms, tokenize


class HybridRetriever:
    """Combines SQLite FTS5 BM25 and dense cosine similarity via Reciprocal Rank Fusion."""

    def __init__(
        self,
        kb_profile: KBProfile,
        store: KnowledgeStore,
        embedding_backend: EmbeddingBackend | None = None,
        *,
        cache_size: int = 512,
    ) -> None:
        self.profile = kb_profile
        self.store = store
        self.embedding_backend = embedding_backend
        self._cache_size = max(16, int(cache_size))
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_lock = threading.Lock()

    def _format_query_for_embed(self, query: str) -> str:
        prefix = self.profile.query_instruction or ""
        return (prefix + query.strip())[:1400]

    def embed_queries(self, queries: list[str]) -> list[np.ndarray | None]:
        """Batch-embed uncached queries in one backend call, preserving order."""
        if not queries or self.embedding_backend is None:
            return [None for _ in queries]

        results: list[np.ndarray | None] = [None] * len(queries)
        missing_keys: list[str] = []
        missing_texts: list[str] = []
        missing_positions: dict[str, list[int]] = {}

        with self._cache_lock:
            for idx, q in enumerate(queries):
                norm_q = (q or "").strip()
                if not norm_q:
                    continue
                if norm_q in self._cache:
                    self._cache.move_to_end(norm_q)
                    results[idx] = self._cache[norm_q]
                else:
                    if norm_q not in missing_positions:
                        missing_keys.append(norm_q)
                        missing_texts.append(self._format_query_for_embed(norm_q))
                        missing_positions[norm_q] = []
                    missing_positions[norm_q].append(idx)

        if missing_texts:
            mat = self.embedding_backend.embed_batch(missing_texts)
            with self._cache_lock:
                for key, vec in zip(missing_keys, mat):
                    arr = np.asarray(vec, dtype=np.float32)
                    self._cache[key] = arr
                    self._cache.move_to_end(key)
                    while len(self._cache) > self._cache_size:
                        self._cache.popitem(last=False)
                    for pos in missing_positions[key]:
                        results[pos] = arr
        return results

    def _build_hits(
        self,
        ranked_ids: list[tuple[str, float, str]],
        *,
        expand_neighbors: bool = True,
    ) -> list[RetrievalHit]:
        if not ranked_ids:
            return []
        chunk_map = self.store.get_chunks([cid for cid, _, _ in ranked_ids])
        hits: list[RetrievalHit] = []
        for cid, score, via in ranked_ids:
            chunk = chunk_map.get(cid)
            if chunk is None:
                continue
            neighbors: list[DocumentChunk] = []
            if expand_neighbors:
                col_cfg = self.profile.collection_config(chunk.collection)
                if col_cfg.neighbor_window > 0:
                    neighbors = self.store.get_neighbors(
                        chunk.doc_id, chunk.seq, col_cfg.neighbor_window
                    )
            hits.append(RetrievalHit(chunk=chunk, score=score, via=via, neighbors=neighbors))
        return hits

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        collection: str = "all",
        query_vec: np.ndarray | None = None,
        expand_neighbors: bool = True,
    ) -> list[RetrievalHit]:
        q = (query or "").strip()
        if not q or top_k <= 0:
            return []

        ret_cfg = self.profile.tools.get("search_knowledge") or {}
        rrf_k = float(ret_cfg.get("rrf_k", 40))
        lex_w = float(ret_cfg.get("lexical_weight", 1.0))
        dense_w = float(ret_cfg.get("dense_weight", 1.15))
        cand_k = max(40, int(top_k) * 4)

        # Lexical branch (BM25 over FTS5).
        q_tokens = tokenize(q)
        syn_tokens = expand_with_synonyms(q, self.profile.synonyms)
        fts_query = build_fts5_query(q_tokens + syn_tokens, max_terms=36)
        lex_hits = self.store.lexical_search(fts_query, collection=collection, top_k=cand_k)

        # Dense branch.
        dense_hits: list[tuple[str, float]] = []
        vec = query_vec
        if vec is None and self.embedding_backend is not None:
            try:
                vec = self.embed_queries([q])[0]
            except Exception:
                vec = None
        if vec is not None:
            dense_hits = self.store.dense_search(vec, collection=collection, top_k=cand_k)

        # Fetch collections only for candidate chunk_ids to apply per-collection weights.
        cand_ids = list({cid for cid, _ in lex_hits} | {cid for cid, _ in dense_hits})
        chunk_meta = self.store.get_chunks(cand_ids)

        fused: dict[str, float] = {}
        via_map: dict[str, set[str]] = {}
        for rank, (cid, _) in enumerate(lex_hits, 1):
            chunk = chunk_meta.get(cid)
            if chunk is None:
                continue
            w = self.profile.collection_config(chunk.collection).weight
            fused[cid] = fused.get(cid, 0.0) + (lex_w * w) / (rrf_k + rank)
            via_map.setdefault(cid, set()).add("lexical")

        for rank, (cid, _) in enumerate(dense_hits, 1):
            chunk = chunk_meta.get(cid)
            if chunk is None:
                continue
            w = self.profile.collection_config(chunk.collection).weight
            fused[cid] = fused.get(cid, 0.0) + (dense_w * w) / (rrf_k + rank)
            via_map.setdefault(cid, set()).add("dense")

        top_items = sorted(fused.items(), key=lambda kv: -kv[1])[: int(top_k)]
        ranked_with_via = [
            (cid, score, "hybrid" if len(via_map[cid]) == 2 else next(iter(via_map[cid])))
            for cid, score in top_items
        ]
        return self._build_hits(ranked_with_via, expand_neighbors=expand_neighbors)

    def _clip_text(self, text: str, max_chars: int) -> str:
        t = (text or "").strip()
        if len(t) <= max_chars:
            return t
        frag = t[: max_chars - 1]
        cut = max(frag.rfind("。"), frag.rfind("！"), frag.rfind("？"), frag.rfind(". "))
        if cut > max_chars * 0.55:
            return frag[: cut + 1]
        return frag + "…"

    def _format_hit_snippet(self, hit: RetrievalHit, per_snippet_chars: int) -> str:
        header = f"【{hit.chunk.collection} · {hit.chunk.title}】" if hit.chunk.title else f"【{hit.chunk.collection}】"
        parts = [hit.chunk.body]
        if hit.neighbors:
            nb_texts = [
                f"[邻近 {nb.title or nb.seq}] {self._clip_text(nb.body, max(120, per_snippet_chars // 4))}"
                for nb in hit.neighbors[:2]
            ]
            parts.extend(nb_texts)
        full = "\n".join(p for p in parts if p).strip()
        return f"{header}\n{self._clip_text(full, per_snippet_chars)}"

    def prefetch(self, parsed_q: ParsedQuestion) -> tuple[str, list[RetrievalHit]]:
        """Single batched prefetch combining main stem query and substantive option sub-queries."""
        ret_cfg = self.profile.tools.get("search_knowledge") or {}
        top_k = int(ret_cfg.get("prefetch_top_k", 8))
        char_budget = int(ret_cfg.get("prefetch_char_budget", 6000))
        per_snippet = int(ret_cfg.get("per_snippet_chars", 1000))
        per_option = bool(ret_cfg.get("per_option_prefetch", True))
        rrf_k = float(ret_cfg.get("rrf_k", 40))

        main_query = parsed_q.stem.strip() or parsed_q.raw_text.strip()
        if not main_query:
            return "", []

        queries: list[tuple[str, float, int]] = [(main_query, 1.35, max(top_k, 8))]
        if parsed_q.is_choice and per_option:
            stem_short = parsed_q.stem.strip()[:160]
            for opt in parsed_q.options:
                otoks = tokenize(opt.text)
                if len(otoks) < 2:
                    continue
                opt_q = opt.text.strip() if len(otoks) >= 3 else f"{stem_short}\n{opt.text.strip()}".strip()
                queries.append((opt_q, 0.85, 4))

        vecs: list[np.ndarray | None] = [None] * len(queries)
        if self.embedding_backend is not None:
            try:
                vecs = self.embed_queries([q for q, _, _ in queries])
            except Exception:
                vecs = [None] * len(queries)

        # Fuse rankings across main + option queries using RRF, while guaranteeing top hits.
        hit_scores: dict[str, float] = {}
        hit_objects: dict[str, RetrievalHit] = {}
        ordered_priority: list[str] = []

        for idx, ((q_text, weight, sub_k), q_vec) in enumerate(zip(queries, vecs)):
            sub_hits = self.retrieve(
                q_text,
                top_k=sub_k,
                collection="all",
                query_vec=q_vec,
                expand_neighbors=(idx == 0),
            )
            for rank, hit in enumerate(sub_hits, 1):
                cid = hit.chunk.chunk_id
                hit_scores[cid] = hit_scores.get(cid, 0.0) + weight / (rrf_k + rank)
                if cid not in hit_objects or (hit.neighbors and not hit_objects[cid].neighbors):
                    hit_objects[cid] = hit
                if idx == 0 and rank <= 2 and cid not in ordered_priority:
                    ordered_priority.append(cid)
                elif idx > 0 and rank == 1 and cid not in ordered_priority:
                    ordered_priority.append(cid)

        ranked_rest = [
            cid for cid, _ in sorted(hit_scores.items(), key=lambda kv: -kv[1]) if cid not in ordered_priority
        ]
        final_ids = (ordered_priority + ranked_rest)[:top_k]

        selected_hits: list[RetrievalHit] = []
        blocks: list[str] = []
        remaining = char_budget
        for cid in final_ids:
            if remaining < 80:
                break
            hit = hit_objects[cid]
            limit = min(per_snippet, remaining - 12)
            snippet = self._format_hit_snippet(hit, limit)
            piece = f"[{len(selected_hits) + 1}] {snippet}"
            if len(piece) > remaining and selected_hits:
                break
            blocks.append(piece)
            selected_hits.append(hit)
            remaining -= len(piece) + 1

        return "\n\n".join(blocks), selected_hits

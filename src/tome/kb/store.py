"""Atomic SQLite (chunks + FTS5 BM25) and NumPy dense vector index store."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any

import numpy as np

from tome.embeddings.base import l2_normalize
from tome.models import DocumentChunk

DB_FILENAME = "kb.sqlite3"
VECTORS_FILENAME = "vectors.npz"
MANIFEST_FILENAME = "manifest.json"


def _row_to_chunk(row: tuple[Any, ...]) -> DocumentChunk:
    chunk_id, content_hash, collection, doc_id, seq, title, body, source, meta_json = row
    meta = json.loads(meta_json) if meta_json else {}
    return DocumentChunk(
        chunk_id=chunk_id,
        content_hash=content_hash,
        collection=collection,
        doc_id=doc_id,
        seq=int(seq),
        title=title,
        body=body,
        source=source,
        meta=meta if isinstance(meta, dict) else {},
    )


def load_existing_vectors(index_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load existing content_hash -> float16 vector mapping and manifest for incremental builds."""
    db_path = index_dir / DB_FILENAME
    vec_path = index_dir / VECTORS_FILENAME
    manifest_path = index_dir / MANIFEST_FILENAME
    if not (db_path.is_file() and vec_path.is_file() and manifest_path.is_file()):
        return {}, {}

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        chunk_ids = list(manifest.get("chunk_ids") or [])
        with np.load(vec_path) as data:
            mat = data["vectors"].astype(np.float16)
        if len(chunk_ids) != mat.shape[0]:
            return {}, {}

        id_to_row = {cid: i for i, cid in enumerate(chunk_ids)}
        hash_map: dict[str, np.ndarray] = {}
        with sqlite3.connect(db_path) as conn:
            for cid, content_hash in conn.execute("SELECT chunk_id, content_hash FROM chunks"):
                pos = id_to_row.get(cid)
                if pos is not None and content_hash not in hash_map:
                    hash_map[content_hash] = mat[pos]
        return hash_map, manifest
    except Exception:
        return {}, {}


def save_index(
    index_dir: Path,
    chunks: list[DocumentChunk],
    vectors_f16: np.ndarray,
    manifest: dict[str, Any],
    *,
    tokenized_rows: list[tuple[str, str]],
) -> None:
    """Atomically write kb.sqlite3, vectors.npz, and manifest.json."""
    index_dir.mkdir(parents=True, exist_ok=True)
    db_path = index_dir / DB_FILENAME
    vec_path = index_dir / VECTORS_FILENAME
    manifest_path = index_dir / MANIFEST_FILENAME

    tmp_db = index_dir / (DB_FILENAME + ".tmp")
    tmp_vec = index_dir / (VECTORS_FILENAME + ".tmp.npz")
    tmp_manifest = index_dir / (MANIFEST_FILENAME + ".tmp")

    for p in (tmp_db, tmp_vec, tmp_manifest):
        p.unlink(missing_ok=True)

    conn = sqlite3.connect(tmp_db)
    try:
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute(
            """
            CREATE TABLE chunks (
                rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_id TEXT UNIQUE NOT NULL,
                content_hash TEXT NOT NULL,
                collection TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                source TEXT NOT NULL,
                meta_json TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX idx_chunks_collection ON chunks(collection)")
        conn.execute("CREATE INDEX idx_chunks_doc_seq ON chunks(doc_id, seq)")
        conn.execute("CREATE INDEX idx_chunks_hash ON chunks(content_hash)")
        conn.execute(
            """
            CREATE VIRTUAL TABLE chunks_fts USING fts5(
                title_tokens,
                body_tokens,
                tokenize='unicode61 remove_diacritics 0'
            )
            """
        )
        conn.execute("CREATE TABLE index_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")

        for idx, (ch, (t_tok, b_tok)) in enumerate(zip(chunks, tokenized_rows), 1):
            conn.execute(
                """
                INSERT INTO chunks(
                    rowid, chunk_id, content_hash, collection, doc_id, seq,
                    title, body, source, meta_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    idx,
                    ch.chunk_id,
                    ch.content_hash,
                    ch.collection,
                    ch.doc_id,
                    ch.seq,
                    ch.title,
                    ch.body,
                    ch.source,
                    json.dumps(ch.meta, ensure_ascii=False),
                ),
            )
            conn.execute(
                "INSERT INTO chunks_fts(rowid, title_tokens, body_tokens) VALUES (?, ?, ?)",
                (idx, t_tok, b_tok),
            )

        for k, v in manifest.items():
            if k == "chunk_ids":
                continue
            conn.execute(
                "INSERT INTO index_meta(key, value) VALUES (?, ?)",
                (k, json.dumps(v, ensure_ascii=False)),
            )
        conn.commit()
    finally:
        conn.close()

    np.savez_compressed(tmp_vec, vectors=np.asarray(vectors_f16, dtype=np.float16))
    tmp_manifest.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    os.replace(tmp_db, db_path)
    os.replace(tmp_vec, vec_path)
    os.replace(tmp_manifest, manifest_path)


class KnowledgeStore:
    """Thread-safe read-only handle over a built KB index (SQLite FTS5 + NumPy vectors)."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)
        self.db_path = self.index_dir / DB_FILENAME
        self.vec_path = self.index_dir / VECTORS_FILENAME
        self.manifest_path = self.index_dir / MANIFEST_FILENAME

        if not self.db_path.is_file():
            raise FileNotFoundError(f"KB SQLite index not found: {self.db_path}")
        if not self.vec_path.is_file():
            raise FileNotFoundError(f"KB vector index not found: {self.vec_path}")
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"KB manifest not found: {self.manifest_path}")

        self.manifest: dict[str, Any] = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.chunk_ids: list[str] = list(self.manifest.get("chunk_ids") or [])
        with np.load(self.vec_path) as data:
            raw_vecs = data["vectors"]
        if raw_vecs.size == 0:
            self._vecs = np.empty((0, 0), dtype=np.float32)
        else:
            self._vecs = l2_normalize(raw_vecs)

        if len(self.chunk_ids) != self._vecs.shape[0]:
            raise RuntimeError(
                f"Index mismatch in {self.index_dir}: "
                f"chunk_ids={len(self.chunk_ids)} vs vectors={self._vecs.shape[0]}"
            )

        self._id_to_row = {cid: idx for idx, cid in enumerate(self.chunk_ids)}
        self._local = threading.local()
        self._conns: list[sqlite3.Connection] = []
        self._conns_lock = threading.Lock()

        # Precompute collection -> numpy row indices for fast filtered dense search.
        self._collection_rows: dict[str, np.ndarray] = {}
        self._collection_counts: dict[str, int] = {}
        col_buckets: dict[str, list[int]] = {}
        conn = self._get_conn()
        for cid, col in conn.execute("SELECT chunk_id, collection FROM chunks"):
            row = self._id_to_row.get(cid)
            if row is not None:
                col_buckets.setdefault(col, []).append(row)
        for col, rows in sorted(col_buckets.items()):
            self._collection_rows[col] = np.asarray(rows, dtype=np.intp)
            self._collection_counts[col] = len(rows)

    def _get_conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            uri = f"file:{self.db_path}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            self._local.conn = conn
            with self._conns_lock:
                self._conns.append(conn)
        return conn

    def close(self) -> None:
        with self._conns_lock:
            for conn in self._conns:
                try:
                    conn.close()
                except Exception:
                    pass
            self._conns.clear()
        self._local = threading.local()

    def list_collections(self) -> dict[str, int]:
        return dict(self._collection_counts)

    def lexical_search(
        self,
        fts_query: str,
        *,
        collection: str = "all",
        top_k: int = 40,
    ) -> list[tuple[str, float]]:
        if not fts_query or top_k <= 0:
            return []
        conn = self._get_conn()
        if collection and collection != "all":
            sql = """
                SELECT c.chunk_id, bm25(chunks_fts, 2.0, 1.0) AS rank_score
                FROM chunks_fts
                JOIN chunks c ON c.rowid = chunks_fts.rowid
                WHERE chunks_fts MATCH ? AND c.collection = ?
                ORDER BY rank_score ASC
                LIMIT ?
            """
            params = (fts_query, collection, int(top_k))
        else:
            sql = """
                SELECT c.chunk_id, bm25(chunks_fts, 2.0, 1.0) AS rank_score
                FROM chunks_fts
                JOIN chunks c ON c.rowid = chunks_fts.rowid
                WHERE chunks_fts MATCH ?
                ORDER BY rank_score ASC
                LIMIT ?
            """
            params = (fts_query, int(top_k))
        try:
            rows = conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []
        # SQLite bm25() returns more negative values for better matches; negate for display.
        return [(cid, float(-score)) for cid, score in rows]

    def dense_search(
        self,
        query_vec: np.ndarray,
        *,
        collection: str = "all",
        top_k: int = 40,
    ) -> list[tuple[str, float]]:
        if self._vecs.shape[0] == 0 or top_k <= 0:
            return []
        qv = l2_normalize(query_vec).reshape(-1)
        if qv.shape[0] != self._vecs.shape[1]:
            raise ValueError(
                f"Embedding dim mismatch: query={qv.shape[0]} vs index={self._vecs.shape[1]}"
            )

        if collection and collection != "all":
            row_subset = self._collection_rows.get(collection)
            if row_subset is None or row_subset.size == 0:
                return []
            sub_scores = self._vecs[row_subset] @ qv
            k = min(top_k, sub_scores.shape[0])
            if k < sub_scores.shape[0]:
                part = np.argpartition(-sub_scores, k - 1)[:k]
                order = part[np.argsort(-sub_scores[part])]
            else:
                order = np.argsort(-sub_scores)
            return [(self.chunk_ids[int(row_subset[i])], float(sub_scores[i])) for i in order]

        scores = self._vecs @ qv
        k = min(top_k, scores.shape[0])
        if k < scores.shape[0]:
            part = np.argpartition(-scores, k - 1)[:k]
            order = part[np.argsort(-scores[part])]
        else:
            order = np.argsort(-scores)
        return [(self.chunk_ids[int(i)], float(scores[i])) for i in order]

    def get_chunks(self, chunk_ids: list[str]) -> dict[str, DocumentChunk]:
        if not chunk_ids:
            return {}
        conn = self._get_conn()
        out: dict[str, DocumentChunk] = {}
        # SQLite has a parameter limit; batch lookups safely.
        for start in range(0, len(chunk_ids), 500):
            batch = chunk_ids[start : start + 500]
            placeholders = ",".join("?" for _ in batch)
            sql = (
                "SELECT chunk_id, content_hash, collection, doc_id, seq, title, body, source, meta_json "
                f"FROM chunks WHERE chunk_id IN ({placeholders})"
            )
            for row in conn.execute(sql, batch):
                ch = _row_to_chunk(row)
                out[ch.chunk_id] = ch
        return out

    def get_neighbors(self, doc_id: str, seq: int, window: int) -> list[DocumentChunk]:
        if window <= 0 or not doc_id:
            return []
        conn = self._get_conn()
        sql = (
            "SELECT chunk_id, content_hash, collection, doc_id, seq, title, body, source, meta_json "
            "FROM chunks WHERE doc_id = ? AND seq BETWEEN ? AND ? AND seq != ? "
            "ORDER BY seq ASC"
        )
        rows = conn.execute(sql, (doc_id, seq - window, seq + window, seq)).fetchall()
        return [_row_to_chunk(r) for r in rows]

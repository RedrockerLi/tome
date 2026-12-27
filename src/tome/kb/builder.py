"""Generic KB index builder supporting incremental hash reuse and full rebuilds."""

from __future__ import annotations

import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from tome.config import GlobalConfig, KBProfile, load_kb_profile
from tome.embeddings import EmbeddingBackend, create_embedding_backend
from tome.models import DocumentChunk

from .chunkers import SUPPORTED_EXTENSIONS, ingest_file
from .store import load_existing_vectors, save_index
from .tokenizer import tokenize_to_fts


def _discover_source_files(sources_dir: Path) -> list[tuple[str, Path]]:
    """Discover supported files and map top-level subdirectory name to collection."""
    if not sources_dir.is_dir():
        return []
    found: list[tuple[str, Path]] = []
    for entry in sorted(sources_dir.iterdir()):
        if entry.name.startswith("."):
            continue
        if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTENSIONS:
            found.append(("general", entry))
        elif entry.is_dir():
            col_name = entry.name
            for sub in sorted(entry.rglob("*")):
                if any(part.startswith(".") for part in sub.relative_to(sources_dir).parts):
                    continue
                if sub.is_file() and sub.suffix.lower() in SUPPORTED_EXTENSIONS:
                    found.append((col_name, sub))
    return found


def _deduplicate_ids(chunks: list[DocumentChunk]) -> list[DocumentChunk]:
    seen: dict[str, int] = {}
    for ch in chunks:
        if ch.chunk_id not in seen:
            seen[ch.chunk_id] = 1
        else:
            seen[ch.chunk_id] += 1
            ch.chunk_id = f"{ch.chunk_id}-dup{seen[ch.chunk_id]}"
    return chunks


def build_kb(
    kb_name: str,
    global_cfg: GlobalConfig,
    *,
    full: bool = False,
    embedding_backend: EmbeddingBackend | None = None,
    backend_override: str | None = None,
    embed_step_size: int = 32,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Ingest kb/<kb_name>/sources and build SQLite FTS5 + NumPy vector index."""
    t0 = time.monotonic()
    profile: KBProfile = load_kb_profile(kb_name, global_cfg=global_cfg)
    sources = _discover_source_files(profile.sources_dir)
    if not sources:
        raise FileNotFoundError(
            f"No supported source files found in {profile.sources_dir}. "
            f"Supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    log = progress_cb or (lambda msg: print(msg, flush=True))
    chunks: list[DocumentChunk] = []
    for col_name, path in sources:
        col_cfg = profile.collection_config(col_name)
        file_chunks = ingest_file(path, col_name, col_cfg)
        chunks.extend(file_chunks)
        log(f"[build] Parsed {col_name}/{path.name}: {len(file_chunks)} chunks")

    chunks = _deduplicate_ids(chunks)
    if not chunks:
        raise RuntimeError(f"Zero chunks extracted from {profile.sources_dir}")

    owns_backend = embedding_backend is None
    backend = embedding_backend or create_embedding_backend(
        global_cfg, backend_override=backend_override
    )

    try:
        model_id = backend.model_id
        reused_map: dict[str, np.ndarray] = {}
        if not full:
            prev_map, prev_manifest = load_existing_vectors(profile.index_dir)
            if prev_manifest.get("embedding_model") == model_id:
                reused_map = prev_map
            elif prev_manifest:
                log(
                    f"[build] Embedding model changed "
                    f"({prev_manifest.get('embedding_model')} -> {model_id}); forcing full rebuild."
                )

        # Deduplicate embedding work for identical content hashes within this build too.
        vec_by_hash: dict[str, np.ndarray] = dict(reused_map)
        to_embed_hashes: list[str] = []
        to_embed_texts: list[str] = []
        seen_new: set[str] = set()
        for ch in chunks:
            if ch.content_hash not in vec_by_hash and ch.content_hash not in seen_new:
                seen_new.add(ch.content_hash)
                to_embed_hashes.append(ch.content_hash)
                to_embed_texts.append(ch.embed_text)

        reused_count = sum(1 for ch in chunks if ch.content_hash in reused_map)
        log(
            f"[build] KB={profile.name} | total_chunks={len(chunks)} | "
            f"reused={reused_count} | to_embed={len(to_embed_texts)} | model={model_id}"
        )

        if to_embed_texts:
            embed_t0 = time.monotonic()
            step = max(1, int(embed_step_size))
            done = 0
            for start in range(0, len(to_embed_texts), step):
                sub_texts = to_embed_texts[start : start + step]
                sub_hashes = to_embed_hashes[start : start + step]
                arr = backend.embed_batch(sub_texts).astype(np.float16)
                for h, row in zip(sub_hashes, arr):
                    vec_by_hash[h] = row
                done += len(sub_texts)
                if done == len(to_embed_texts) or done % 256 < step:
                    el = time.monotonic() - embed_t0
                    rate = done / max(el, 0.01)
                    eta = (len(to_embed_texts) - done) / max(rate, 0.001)
                    log(
                        f"[build] Embedded {done}/{len(to_embed_texts)} "
                        f"({done * 100.0 / len(to_embed_texts):.1f}%) | "
                        f"rate={rate:.1f}/s | elapsed={el:.1f}s | eta={eta:.0f}s"
                    )

        vectors_f16 = np.vstack([vec_by_hash[ch.content_hash] for ch in chunks]).astype(np.float16)
        tokenized_rows = [
            (tokenize_to_fts(ch.title), tokenize_to_fts(ch.body)) for ch in chunks
        ]
        col_counts = dict(sorted(Counter(ch.collection for ch in chunks).items()))
        manifest: dict[str, Any] = {
            "kb_name": profile.name,
            "embedding_model": model_id,
            "chunk_count": len(chunks),
            "dim": int(vectors_f16.shape[1]),
            "collections": col_counts,
            "built_at": datetime.now(timezone.utc).isoformat(),
            "chunk_ids": [ch.chunk_id for ch in chunks],
        }
        save_index(profile.index_dir, chunks, vectors_f16, manifest, tokenized_rows=tokenized_rows)
    finally:
        if owns_backend:
            backend.close()

    elapsed = round(time.monotonic() - t0, 2)
    stats = {
        "kb_name": profile.name,
        "chunk_count": len(chunks),
        "dim": int(vectors_f16.shape[1]),
        "reused_chunks": reused_count,
        "embedded_chunks": len(to_embed_texts),
        "collections": col_counts,
        "embedding_model": model_id,
        "elapsed_sec": elapsed,
        "index_dir": str(profile.index_dir),
    }
    log(
        f"[build] Done in {elapsed:.2f}s | shape=({len(chunks)}, {vectors_f16.shape[1]}) | "
        f"collections={col_counts}"
    )
    return stats

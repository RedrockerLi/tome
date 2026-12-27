"""Four generic document chunkers and file readers (MD, TXT, PDF, EPUB, JSONL)."""

from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from tome.config import CollectionConfig
from tome.models import DocumentChunk

SUPPORTED_EXTENSIONS = frozenset({".md", ".txt", ".pdf", ".epub", ".jsonl"})


def compute_content_hash(title: str, body: str) -> str:
    embed_text = f"{title}\n{body}".strip() if title else body.strip()
    embed_text = embed_text[:1200]
    return hashlib.sha256(embed_text.encode("utf-8")).hexdigest()


def _clean_text(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _make_chunk(
    *,
    chunk_id: str,
    collection: str,
    doc_id: str,
    seq: int,
    title: str,
    body: str,
    source: str,
    meta: dict[str, Any] | None = None,
) -> DocumentChunk:
    clean_title = title.strip()
    clean_body = body.strip()
    return DocumentChunk(
        chunk_id=chunk_id,
        content_hash=compute_content_hash(clean_title, clean_body),
        collection=collection,
        doc_id=doc_id,
        seq=int(seq),
        title=clean_title,
        body=clean_body,
        source=source.strip(),
        meta=dict(meta or {}),
    )


def _split_sliding_text(text: str, chunk_size: int = 900, overlap: int = 120) -> list[str]:
    text = _clean_text(text)
    if len(text) < 20:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    pos = 0
    step_floor = max(1, chunk_size // 4)
    min_cut = int(chunk_size * 0.6)
    while pos < len(text):
        end = min(len(text), pos + chunk_size)
        if end < len(text):
            cut = max(
                text.rfind("\n", pos + min_cut, end),
                text.rfind("。", pos + min_cut, end),
                text.rfind(". ", pos + min_cut, end),
            )
            if cut > pos:
                end = cut + 1
        frag = text[pos:end].strip()
        if len(frag) >= 20:
            chunks.append(frag)
        if end >= len(text):
            break
        pos = max(end - overlap, pos + step_floor)
    return chunks


def _extract_epub_sections(path: Path) -> list[tuple[str, str]]:
    """Extract ordered (section_title, text) pairs from an EPUB archive using stdlib."""

    class _Extractor(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.parts: list[str] = []
            self.skip = 0
            self.title = ""
            self.in_h = False

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            t = tag.lower()
            if t in ("script", "style", "head", "nav"):
                self.skip += 1
            elif t in ("h1", "h2", "h3") and not self.title:
                self.in_h = True
            elif t in ("p", "div", "br", "li", "tr", "pre", "h1", "h2", "h3", "h4"):
                self.parts.append("\n")

        def handle_endtag(self, tag: str) -> None:
            t = tag.lower()
            if t in ("script", "style", "head", "nav") and self.skip > 0:
                self.skip -= 1
            elif t in ("h1", "h2", "h3"):
                self.in_h = False

        def handle_data(self, data: str) -> None:
            if self.skip:
                return
            if self.in_h and not self.title:
                s = data.strip()
                if s:
                    self.title = s[:80]
            self.parts.append(data)

    sections: list[tuple[str, str]] = []
    with zipfile.ZipFile(path) as zf:
        ordered_files: list[str] = []
        try:
            container = ET.fromstring(zf.read("META-INF/container.xml"))
            rootfile = container.find(".//{*}rootfile")
            if rootfile is not None:
                opf_path = rootfile.attrib["full-path"]
                opf_dir = str(Path(opf_path).parent).replace("\\", "/")
                if opf_dir == ".":
                    opf_dir = ""
                opf = ET.fromstring(zf.read(opf_path))
                manifest = {
                    el.attrib["id"]: el.attrib["href"]
                    for el in opf.findall(".//{*}manifest/{*}item")
                    if "id" in el.attrib and "href" in el.attrib
                }
                for itemref in opf.findall(".//{*}spine/{*}itemref"):
                    href = manifest.get(itemref.attrib.get("idref", ""), "")
                    if href:
                        ordered_files.append(f"{opf_dir}/{href}" if opf_dir else href)
        except Exception:
            ordered_files = []

        if not ordered_files:
            ordered_files = sorted(
                n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm"))
            )

        for idx, name in enumerate(ordered_files, 1):
            if name not in zf.namelist():
                continue
            raw_html = zf.read(name).decode("utf-8", errors="ignore")
            parser = _Extractor()
            parser.feed(raw_html)
            text = _clean_text("".join(parser.parts))
            if len(text) < 60:
                continue
            sec_title = parser.title or f"Section {idx}"
            sections.append((sec_title, text))
    return sections


def _read_plain_or_doc_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in (".md", ".txt"):
        return path.read_text(encoding="utf-8", errors="ignore")
    if ext == ".pdf":
        import pymupdf

        parts: list[str] = []
        with pymupdf.open(path) as doc:
            for pno in range(len(doc)):
                raw = doc[pno].get_text("text") or ""
                if raw.strip():
                    parts.append(raw.strip())
        return "\n\n".join(parts)
    if ext == ".epub":
        return "\n\n".join(f"{t}\n{body}" for t, body in _extract_epub_sections(path))
    raise ValueError(f"Unsupported text document format: {path}")


def chunk_sliding(
    path: Path,
    collection: str,
    *,
    chunk_size: int = 900,
    overlap: int = 120,
) -> list[DocumentChunk]:
    ext = path.suffix.lower()
    stem = path.stem
    doc_id = f"{collection}:{stem}"
    chunks: list[DocumentChunk] = []

    if ext == ".epub":
        seq = 0
        for sec_idx, (sec_title, sec_text) in enumerate(_extract_epub_sections(path), 1):
            for frag in _split_sliding_text(sec_text, chunk_size=chunk_size, overlap=overlap):
                seq += 1
                chunks.append(
                    _make_chunk(
                        chunk_id=f"{collection}:{stem}:{seq}",
                        collection=collection,
                        doc_id=doc_id,
                        seq=seq,
                        title=f"{stem} · {sec_title}",
                        body=frag,
                        source=f"{path.name} ({sec_title})",
                        meta={"section": sec_idx},
                    )
                )
        return chunks

    text = _read_plain_or_doc_text(path)
    for seq, frag in enumerate(_split_sliding_text(text, chunk_size=chunk_size, overlap=overlap), 1):
        chunks.append(
            _make_chunk(
                chunk_id=f"{collection}:{stem}:{seq}",
                collection=collection,
                doc_id=doc_id,
                seq=seq,
                title=f"{stem} · #{seq}",
                body=frag,
                source=path.name,
            )
        )
    return chunks


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff_-]+", "-", text.strip()).strip("-_")
    return slug[:64] or "card"


def chunk_section(
    path: Path,
    collection: str,
    *,
    heading_level: int = 2,
    max_section_chars: int = 3000,
) -> list[DocumentChunk]:
    raw = path.read_text(encoding="utf-8", errors="ignore").replace("\r\n", "\n")
    stem = path.stem
    level = max(1, min(6, int(heading_level)))
    pattern = re.compile(rf"(?m)^{'#' * level}\s+(.+?)\s*$")
    matches = list(pattern.finditer(raw))
    if not matches:
        return chunk_sliding(path, collection, chunk_size=max_section_chars, overlap=120)

    # Extract optional top-level document title for metadata context.
    doc_title = stem
    top_m = re.search(r"(?m)^#\s+(.+?)\s*$", raw[: matches[0].start()])
    if top_m:
        doc_title = top_m.group(1).strip()

    chunks: list[DocumentChunk] = []
    used_slugs: set[str] = set()
    for idx, match in enumerate(matches, 1):
        heading = match.group(1).strip()
        start = match.end()
        end = matches[idx].start() if idx < len(matches) else len(raw)
        body = _clean_text(re.sub(r"(?m)^---\s*$", "", raw[start:end]))
        if not body:
            continue

        slug: str
        card_title: str
        if "|" in heading:
            left, right = heading.split("|", 1)
            slug = _slugify(left)
            card_title = f"{left.strip()} | {right.strip()}"
        else:
            slug = _slugify(f"{idx}-{heading}")
            card_title = heading

        base_slug = slug
        suffix = 2
        while slug in used_slugs:
            slug = f"{base_slug}-{suffix}"
            suffix += 1
        used_slugs.add(slug)

        if len(body) <= max_section_chars:
            cid = f"{collection}:{stem}:{slug}"
            chunks.append(
                _make_chunk(
                    chunk_id=cid,
                    collection=collection,
                    doc_id=f"{collection}:{stem}:{slug}",
                    seq=0,
                    title=card_title,
                    body=body,
                    source=f"{path.name}#{slug}",
                    meta={"doc_title": doc_title, "heading": heading},
                )
            )
        else:
            parts = _split_sliding_text(body, chunk_size=max_section_chars, overlap=120)
            for p_idx, part in enumerate(parts, 1):
                cid = f"{collection}:{stem}:{slug}-{p_idx}"
                chunks.append(
                    _make_chunk(
                        chunk_id=cid,
                        collection=collection,
                        doc_id=f"{collection}:{stem}:{slug}",
                        seq=p_idx,
                        title=f"{card_title} ({p_idx}/{len(parts)})",
                        body=part,
                        source=f"{path.name}#{slug}",
                        meta={"doc_title": doc_title, "heading": heading},
                    )
                )
    return chunks


def chunk_page(
    path: Path,
    collection: str,
    *,
    chunk_size: int = 1400,
    overlap: int = 120,
) -> list[DocumentChunk]:
    ext = path.suffix.lower()
    stem = path.stem
    doc_id = f"{collection}:{stem}"
    chunks: list[DocumentChunk] = []

    if ext == ".pdf":
        import pymupdf

        with pymupdf.open(path) as doc:
            for pno in range(len(doc)):
                raw = _clean_text(doc[pno].get_text("text") or "")
                if len(raw) < 20:
                    continue
                page_no = pno + 1
                frags = (
                    [raw]
                    if len(raw) <= chunk_size
                    else _split_sliding_text(raw, chunk_size=chunk_size, overlap=overlap)
                )
                for f_idx, frag in enumerate(frags):
                    cid = (
                        f"{collection}:{stem}:p{page_no}"
                        if len(frags) == 1
                        else f"{collection}:{stem}:p{page_no}-{f_idx + 1}"
                    )
                    title = (
                        f"{stem} · P{page_no}"
                        if len(frags) == 1
                        else f"{stem} · P{page_no} ({f_idx + 1}/{len(frags)})"
                    )
                    chunks.append(
                        _make_chunk(
                            chunk_id=cid,
                            collection=collection,
                            doc_id=doc_id,
                            seq=page_no,
                            title=title,
                            body=frag,
                            source=f"{path.name} P{page_no}",
                            meta={"page": page_no},
                        )
                    )
        return chunks

    if ext in (".md", ".txt"):
        raw_all = path.read_text(encoding="utf-8", errors="ignore")
        pages = [p.strip() for p in re.split(r"(?m)^---\s*$", raw_all) if p.strip()]
        for page_no, page_text in enumerate(pages, 1):
            chunks.append(
                _make_chunk(
                    chunk_id=f"{collection}:{stem}:p{page_no}",
                    collection=collection,
                    doc_id=doc_id,
                    seq=page_no,
                    title=f"{stem} · P{page_no}",
                    body=_clean_text(page_text),
                    source=f"{path.name} P{page_no}",
                    meta={"page": page_no},
                )
            )
        return chunks

    return chunk_sliding(path, collection, chunk_size=chunk_size, overlap=overlap)


def chunk_record(path: Path, collection: str) -> list[DocumentChunk]:
    stem = path.stem
    chunks: list[DocumentChunk] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if not isinstance(rec, dict):
            raise ValueError(f"{path}:{line_no}: expected JSON object")
        body = str(rec.get("body") or rec.get("content") or "").strip()
        title = str(rec.get("title") or "").strip()
        if not body and not title:
            continue
        rid = str(rec.get("id") or f"{collection}:{stem}:{line_no}").strip()
        doc_id = str(rec.get("doc_id") or f"{collection}:{stem}").strip()
        seq_val = rec.get("seq", line_no)
        try:
            seq = int(seq_val)
        except (TypeError, ValueError):
            seq = line_no
        source = str(rec.get("source") or path.name).strip()
        meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
        chunks.append(
            _make_chunk(
                chunk_id=rid,
                collection=collection,
                doc_id=doc_id,
                seq=seq,
                title=title,
                body=body,
                source=source,
                meta=meta,
            )
        )
    return chunks


def infer_chunker(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".jsonl":
        return "record"
    if ext == ".pdf":
        return "page"
    return "sliding"


def ingest_file(path: Path, collection: str, col_cfg: CollectionConfig) -> list[DocumentChunk]:
    chunker = (col_cfg.chunker or infer_chunker(path)).strip().lower()
    if chunker == "record":
        return chunk_record(path, collection)
    if chunker == "section":
        return chunk_section(
            path,
            collection,
            heading_level=col_cfg.heading_level,
            max_section_chars=col_cfg.max_section_chars,
        )
    if chunker == "page":
        return chunk_page(
            path,
            collection,
            chunk_size=col_cfg.chunk_size,
            overlap=col_cfg.overlap,
        )
    if chunker == "sliding":
        return chunk_sliding(
            path,
            collection,
            chunk_size=col_cfg.chunk_size,
            overlap=col_cfg.overlap,
        )
    raise ValueError(
        f"Unknown chunker {chunker!r} for collection '{collection}'. "
        "Expected one of: sliding, section, page, record."
    )

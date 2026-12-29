"""Atomic persistence layer for exam sessions (`runs/exam_<kb>_<timestamp>/`)."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from tome.ocr import PageDraft

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def create_session_dir(runs_dir: Path, kb_name: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = Path(runs_dir) / f"exam_{kb_name}_{stamp}"
    cand = base
    suffix = 1
    while cand.exists():
        cand = Path(runs_dir) / f"exam_{kb_name}_{stamp}_{suffix}"
        suffix += 1
    cand.mkdir(parents=True, exist_ok=True)
    return cand


class ExamStore:
    """Manages files inside one exam session directory with atomic JSON writes."""

    def __init__(self, session_dir: Path) -> None:
        self.root = Path(session_dir).resolve()
        self.images_dir = self.root / "images"
        self.ocr_dir = self.root / "ocr"
        self.logs_dir = self.root / "logs"
        self.state_path = self.root / "session.json"
        self.results_path = self.root / "results.jsonl"

        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.ocr_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def save_image_bytes(self, image_id: str, filename: str, raw_bytes: bytes) -> str:
        ext = Path(filename or "image.png").suffix.lower()
        if ext not in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            ext = ".png"
        stem = _SAFE_NAME_RE.sub("_", Path(filename or "image").stem).strip("_")[:48] or "page"
        dest_name = f"{image_id}_{stem}{ext}"
        dest = self.images_dir / dest_name
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(raw_bytes)
        os.replace(tmp, dest)
        return f"images/{dest_name}"

    def resolve_image_path(self, stored_path: str) -> Path:
        p = (self.root / stored_path).resolve()
        if self.root not in p.parents:
            raise ValueError(f"Image path escapes session directory: {stored_path!r}")
        return p

    def delete_image_file(self, stored_path: str) -> None:
        try:
            p = self.resolve_image_path(stored_path)
            if p.is_file():
                p.unlink()
        except Exception:
            pass

    def save_ocr_draft(self, draft: PageDraft) -> Path:
        dest = self.ocr_dir / f"{draft.image_id}.json"
        tmp = dest.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(draft.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, dest)
        return dest

    def save_state(self, state: dict[str, Any]) -> None:
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(state, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, self.state_path)

    def load_state(self) -> dict[str, Any] | None:
        if not self.state_path.is_file():
            return None
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def append_result(self, entry: dict[str, Any]) -> None:
        line = json.dumps(entry, ensure_ascii=False)
        with open(self.results_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

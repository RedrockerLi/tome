"""Core abstractions and data models for pluggable OCR backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

BlockKind = Literal["context", "question"]


class OcrError(RuntimeError):
    """Raised when an OCR backend fails to process an image."""


@dataclass
class DraftBlock:
    kind: BlockKind
    text: str
    label: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "text": self.text,
            "label": self.label,
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DraftBlock:
        kind = str(data.get("kind") or "question").strip().lower()
        if kind not in ("context", "question"):
            kind = "question"
        return cls(
            kind=kind,  # type: ignore[arg-type]
            text=str(data.get("text") or ""),
            label=str(data.get("label") or ""),
            warnings=[str(w) for w in (data.get("warnings") or []) if str(w).strip()],
        )


@dataclass
class PageDraft:
    image_id: str
    raw_text: str
    blocks: list[DraftBlock] = field(default_factory=list)
    backend: str = ""
    parser: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id,
            "raw_text": self.raw_text,
            "blocks": [b.to_dict() for b in self.blocks],
            "backend": self.backend,
            "parser": self.parser,
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PageDraft:
        return cls(
            image_id=str(data.get("image_id") or ""),
            raw_text=str(data.get("raw_text") or ""),
            blocks=[
                DraftBlock.from_dict(b)
                for b in (data.get("blocks") or [])
                if isinstance(b, dict)
            ],
            backend=str(data.get("backend") or ""),
            parser=str(data.get("parser") or ""),
            warnings=[str(w) for w in (data.get("warnings") or []) if str(w).strip()],
        )


class OCRBackend(Protocol):
    name: str
    service_name: str
    exclusive_gpu: bool

    def recognize(self, image_path: Path, *, image_id: str) -> PageDraft: ...

    def close(self) -> None: ...

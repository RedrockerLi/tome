"""Core abstractions and data models for pluggable OCR backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

BlockKind = Literal["context", "question"]
ContextUseHint = Literal["auto", "current", "previous", "none"]


class OcrError(RuntimeError):
    """Raised when an OCR backend fails to process an image."""


@dataclass
class DraftBlock:
    kind: BlockKind
    text: str
    label: str = ""
    warnings: list[str] = field(default_factory=list)
    scope_range: tuple[int, int] | None = None
    scope_count: int | None = None
    uses_context: ContextUseHint = "auto"
    breaks_context: bool = False
    is_global: bool = False
    has_figure: bool = False
    source_image_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "text": self.text,
            "label": self.label,
            "warnings": list(self.warnings),
            "scope_range": list(self.scope_range) if self.scope_range is not None else None,
            "scope_count": self.scope_count,
            "uses_context": self.uses_context,
            "breaks_context": self.breaks_context,
            "is_global": self.is_global,
            "has_figure": self.has_figure,
            "source_image_ids": list(self.source_image_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DraftBlock:
        kind = str(data.get("kind") or "question").strip().lower()
        if kind not in ("context", "question"):
            kind = "question"
        raw_range = data.get("scope_range")
        scope_range: tuple[int, int] | None = None
        if isinstance(raw_range, (list, tuple)) and len(raw_range) == 2:
            try:
                s, e = int(raw_range[0]), int(raw_range[1])
                if 1 <= s <= e:
                    scope_range = (s, e)
            except (TypeError, ValueError):
                pass
        raw_cnt = data.get("scope_count")
        scope_count: int | None = None
        if raw_cnt is not None:
            try:
                val = int(raw_cnt)
                if val >= 1:
                    scope_count = val
            except (TypeError, ValueError):
                pass
        raw_use = str(data.get("uses_context") or "auto").strip().lower()
        if raw_use not in ("auto", "current", "previous", "none"):
            raw_use = "auto"
        return cls(
            kind=kind,  # type: ignore[arg-type]
            text=str(data.get("text") or ""),
            label=str(data.get("label") or ""),
            warnings=[str(w) for w in (data.get("warnings") or []) if str(w).strip()],
            scope_range=scope_range,
            scope_count=scope_count,
            uses_context=raw_use,  # type: ignore[arg-type]
            breaks_context=bool(data.get("breaks_context", False)),
            is_global=bool(data.get("is_global", False)),
            has_figure=bool(data.get("has_figure", False)),
            source_image_ids=[str(x) for x in (data.get("source_image_ids") or []) if str(x)],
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

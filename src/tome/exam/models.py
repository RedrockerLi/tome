"""Strongly-typed state models for the exam pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

StreamEntryKind = Literal["context", "question"]

_VALID_RISK_LEVELS = frozenset({"none", "medium", "high"})


def _normalize_risk_level(raw: Any) -> str:
    val = str(raw or "none").strip().lower()
    return val if val in _VALID_RISK_LEVELS else "none"


def _normalize_risk_flags(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    return [dict(item) for item in raw if isinstance(item, dict)]


def _normalize_diagnostics(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return dict(raw)
    return None


@dataclass
class ImageCrop:
    """A cropped visual region from an uploaded exam photo attached to a ContextBlock or QuestionItem."""

    id: str
    source_image_id: str
    stored_path: str
    bbox: list[float]  # [x, y, w, h] normalized in [0.0, 1.0]
    label: str = ""
    width: int = 0
    height: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source_image_id": self.source_image_id,
            "stored_path": self.stored_path,
            "bbox": [round(float(v), 5) for v in self.bbox[:4]],
            "label": self.label,
            "width": self.width,
            "height": self.height,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ImageCrop:
        raw_bbox = data.get("bbox") or [0.0, 0.0, 1.0, 1.0]
        bbox = [float(v) for v in raw_bbox[:4]] if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) >= 4 else [0.0, 0.0, 1.0, 1.0]
        return cls(
            id=str(data["id"]),
            source_image_id=str(data.get("source_image_id") or ""),
            stored_path=str(data.get("stored_path") or ""),
            bbox=bbox,
            label=str(data.get("label") or ""),
            width=int(data.get("width", 0)),
            height=int(data.get("height", 0)),
        )


@dataclass
class ExamImage:
    id: str
    filename: str
    stored_path: str
    order: int
    status: str = "uploaded"  # uploaded | queued_ocr | ocr_running | done | error
    error: str = ""
    warnings: list[str] = field(default_factory=list)
    backend: str = ""
    parser: str = ""
    source_kind: str = "image"  # "image" | "pdf_page"
    pdf_path: str = ""  # relative path inside session dir, e.g. "pdfs/pdf_001_exam.pdf"
    pdf_page_index: int | None = None
    pdf_has_text: bool | None = None
    revision: int = 0
    force_image_ocr: bool = False
    pending_ocr_backend: str = ""
    rebuild_stream_on_done: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "filename": self.filename,
            "stored_path": self.stored_path,
            "order": self.order,
            "status": self.status,
            "error": self.error,
            "warnings": list(self.warnings),
            "backend": self.backend,
            "parser": self.parser,
            "source_kind": self.source_kind,
            "pdf_path": self.pdf_path,
            "pdf_page_index": self.pdf_page_index,
            "pdf_has_text": self.pdf_has_text,
            "revision": self.revision,
            "force_image_ocr": self.force_image_ocr,
            "pending_ocr_backend": self.pending_ocr_backend,
            "rebuild_stream_on_done": self.rebuild_stream_on_done,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExamImage:
        raw_kind = str(data.get("source_kind") or "image").strip().lower()
        source_kind = "pdf_page" if raw_kind == "pdf_page" else "image"
        raw_page_index = data.get("pdf_page_index")
        pdf_page_index: int | None = None
        if raw_page_index is not None:
            try:
                val = int(raw_page_index)
                if val >= 0:
                    pdf_page_index = val
            except (TypeError, ValueError):
                pass
        raw_has_text = data.get("pdf_has_text")
        pdf_has_text = bool(raw_has_text) if raw_has_text is not None else None
        return cls(
            id=str(data["id"]),
            filename=str(data.get("filename") or ""),
            stored_path=str(data.get("stored_path") or ""),
            order=int(data.get("order", 0)),
            status=str(data.get("status") or "uploaded"),
            error=str(data.get("error") or ""),
            warnings=[str(w) for w in (data.get("warnings") or []) if str(w).strip()],
            backend=str(data.get("backend") or ""),
            parser=str(data.get("parser") or ""),
            source_kind=source_kind,
            pdf_path=str(data.get("pdf_path") or ""),
            pdf_page_index=pdf_page_index,
            pdf_has_text=pdf_has_text,
            revision=max(0, int(data.get("revision", 0) or 0)),
            force_image_ocr=bool(data.get("force_image_ocr", False)),
            pending_ocr_backend=str(data.get("pending_ocr_backend") or ""),
            rebuild_stream_on_done=bool(data.get("rebuild_stream_on_done", False)),
        )


@dataclass
class ContextBlock:
    id: str
    title: str
    content: str
    version: int = 1
    source_image_ids: list[str] = field(default_factory=list)
    scope_range: list[int] | None = None
    scope_count: int | None = None
    is_global: bool = False
    has_figure: bool = False
    crops: list[ImageCrop] = field(default_factory=list)
    user_edited: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "content": self.content,
            "version": self.version,
            "source_image_ids": list(self.source_image_ids),
            "scope_range": list(self.scope_range) if self.scope_range is not None else None,
            "scope_count": self.scope_count,
            "is_global": self.is_global,
            "has_figure": self.has_figure,
            "crops": [c.to_dict() for c in self.crops],
            "user_edited": self.user_edited,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ContextBlock:
        raw_range = data.get("scope_range")
        scope_range: list[int] | None = None
        if isinstance(raw_range, (list, tuple)) and len(raw_range) == 2:
            try:
                s, e = int(raw_range[0]), int(raw_range[1])
                if 1 <= s <= e:
                    scope_range = [s, e]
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
        crops = [
            ImageCrop.from_dict(c)
            for c in (data.get("crops") or [])
            if isinstance(c, dict) and c.get("id")
        ]
        return cls(
            id=str(data["id"]),
            title=str(data.get("title") or data["id"]),
            content=str(data.get("content") or ""),
            version=max(1, int(data.get("version", 1))),
            source_image_ids=[str(x) for x in (data.get("source_image_ids") or [])],
            scope_range=scope_range,
            scope_count=scope_count,
            is_global=bool(data.get("is_global", False)),
            has_figure=bool(data.get("has_figure", False)),
            crops=crops,
            user_edited=bool(data.get("user_edited", False)),
        )


@dataclass
class QuestionResultRecord:
    pick: str = ""
    answer: str = ""
    reasoning: str = ""
    warning: str = ""
    error: str = ""
    elapsed_sec: float = 0.0
    tool_rounds: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    wrapup_reason: str = ""
    python_calc_exposed: bool = False
    used_vision: bool = False
    needs_review: bool = False
    risk_level: str = "none"
    risk_score: int = 0
    risk_flags: list[dict[str, Any]] = field(default_factory=list)
    solve_diagnostics: dict[str, Any] | None = None
    user_edited: bool = False

    def apply_risk_assessment(
        self,
        assessment: Any,
        diagnostics: dict[str, Any] | None = None,
    ) -> None:
        """Populate risk fields from a RiskAssessment (or equivalent dict)."""
        data = assessment.to_dict() if hasattr(assessment, "to_dict") else dict(assessment)
        self.needs_review = bool(data.get("needs_review", False))
        self.risk_level = _normalize_risk_level(data.get("risk_level"))
        self.risk_score = max(0, int(data.get("risk_score", 0)))
        raw_flags = data.get("flags") if "flags" in data else data.get("risk_flags")
        self.risk_flags = _normalize_risk_flags(raw_flags)
        if diagnostics is not None:
            self.solve_diagnostics = dict(diagnostics)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pick": self.pick,
            "answer": self.answer,
            "reasoning": self.reasoning,
            "warning": self.warning,
            "error": self.error,
            "elapsed_sec": self.elapsed_sec,
            "tool_rounds": self.tool_rounds,
            "tool_calls": list(self.tool_calls),
            "sources": list(self.sources),
            "usage": dict(self.usage),
            "wrapup_reason": self.wrapup_reason,
            "python_calc_exposed": self.python_calc_exposed,
            "used_vision": self.used_vision,
            "needs_review": self.needs_review,
            "risk_level": self.risk_level,
            "risk_score": self.risk_score,
            "risk_flags": [dict(f) for f in self.risk_flags],
            "solve_diagnostics": dict(self.solve_diagnostics) if self.solve_diagnostics is not None else None,
            "user_edited": self.user_edited,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> QuestionResultRecord | None:
        if not isinstance(data, dict):
            return None
        return cls(
            pick=str(data.get("pick") or ""),
            answer=str(data.get("answer") or ""),
            reasoning=str(data.get("reasoning") or ""),
            warning=str(data.get("warning") or ""),
            error=str(data.get("error") or ""),
            elapsed_sec=float(data.get("elapsed_sec", 0.0)),
            tool_rounds=int(data.get("tool_rounds", 0)),
            tool_calls=list(data.get("tool_calls") or []),
            sources=list(data.get("sources") or []),
            usage={str(k): int(v) for k, v in (data.get("usage") or {}).items()},
            wrapup_reason=str(data.get("wrapup_reason") or ""),
            python_calc_exposed=bool(data.get("python_calc_exposed", False)),
            used_vision=bool(data.get("used_vision", False)),
            needs_review=bool(data.get("needs_review", False)),
            risk_level=_normalize_risk_level(data.get("risk_level")),
            risk_score=max(0, int(data.get("risk_score", 0) or 0)),
            risk_flags=_normalize_risk_flags(data.get("risk_flags")),
            solve_diagnostics=_normalize_diagnostics(data.get("solve_diagnostics")),
        )


@dataclass
class QuestionItem:
    id: str
    text: str
    label: str = ""
    context_id: str | None = None
    binding_source: str = "auto"  # scope | vlm | auto | manual
    solved_context_id: str | None = None
    solved_context_version: int | None = None
    solved_crop_ids: list[str] = field(default_factory=list)
    source_image_ids: list[str] = field(default_factory=list)
    status: str = "draft"  # draft | queued | solving | done | error
    priority: int = 0
    queue_seq: int = 0
    parse_warnings: list[str] = field(default_factory=list)
    has_figure: bool = False
    crops: list[ImageCrop] = field(default_factory=list)
    result: QuestionResultRecord | None = None
    needs_review: bool = False
    risk_level: str = "none"
    risk_score: int = 0
    risk_flags: list[dict[str, Any]] = field(default_factory=list)
    solve_diagnostics: dict[str, Any] | None = None
    user_edited: bool = False

    def apply_risk_assessment(
        self,
        assessment: Any,
        diagnostics: dict[str, Any] | None = None,
    ) -> None:
        """Populate risk fields on this item (and attached result if present)."""
        data = assessment.to_dict() if hasattr(assessment, "to_dict") else dict(assessment)
        self.needs_review = bool(data.get("needs_review", False))
        self.risk_level = _normalize_risk_level(data.get("risk_level"))
        self.risk_score = max(0, int(data.get("risk_score", 0)))
        raw_flags = data.get("flags") if "flags" in data else data.get("risk_flags")
        self.risk_flags = _normalize_risk_flags(raw_flags)
        if diagnostics is not None:
            self.solve_diagnostics = dict(diagnostics)
        if self.result is not None:
            self.result.apply_risk_assessment(data, diagnostics=diagnostics)

    def effective_crops(self, contexts: dict[str, ContextBlock] | None = None) -> list[ImageCrop]:
        """Return ordered unique crops attached via global contexts, bound context, and the item itself."""
        out: list[ImageCrop] = []
        seen: set[str] = set()
        if contexts:
            for ctx in contexts.values():
                if ctx.is_global and ctx.id != self.context_id:
                    for c in ctx.crops:
                        if c.id not in seen:
                            out.append(c)
                            seen.add(c.id)
            if self.context_id and self.context_id in contexts:
                for c in contexts[self.context_id].crops:
                    if c.id not in seen:
                        out.append(c)
                        seen.add(c.id)
        for c in self.crops:
            if c.id not in seen:
                out.append(c)
                seen.add(c.id)
        return out

    def needs_vision(self, contexts: dict[str, ContextBlock] | None = None) -> bool:
        return bool(self.effective_crops(contexts))

    def is_stale(self, contexts: dict[str, ContextBlock]) -> bool:
        if self.status != "done":
            return False
        if self.solved_context_id != self.context_id:
            return True
        if self.context_id is not None:
            ctx = contexts.get(self.context_id)
            if ctx is None or self.solved_context_version != ctx.version:
                return True
        current_crop_ids = [c.id for c in self.effective_crops(contexts)]
        if current_crop_ids != list(self.solved_crop_ids):
            return True
        return False

    def to_dict(self, contexts: dict[str, ContextBlock] | None = None) -> dict[str, Any]:
        stale = self.is_stale(contexts) if contexts is not None else False
        eff_crops = self.effective_crops(contexts)
        return {
            "id": self.id,
            "label": self.label,
            "text": self.text,
            "context_id": self.context_id,
            "binding_source": self.binding_source,
            "solved_context_id": self.solved_context_id,
            "solved_context_version": self.solved_context_version,
            "solved_crop_ids": list(self.solved_crop_ids),
            "stale": stale,
            "source_image_ids": list(self.source_image_ids),
            "status": self.status,
            "priority": self.priority,
            "queue_seq": self.queue_seq,
            "parse_warnings": list(self.parse_warnings),
            "has_figure": self.has_figure,
            "crops": [c.to_dict() for c in self.crops],
            "needs_vision": bool(eff_crops),
            "effective_crop_count": len(eff_crops),
            "result": self.result.to_dict() if self.result is not None else None,
            "needs_review": self.needs_review,
            "risk_level": self.risk_level,
            "risk_score": self.risk_score,
            "risk_flags": [dict(f) for f in self.risk_flags],
            "solve_diagnostics": dict(self.solve_diagnostics) if self.solve_diagnostics is not None else None,
            "user_edited": self.user_edited,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuestionItem:
        raw_ctx = data.get("context_id")
        raw_solved_ctx = data.get("solved_context_id")
        raw_solved_ver = data.get("solved_context_version")
        crops = [
            ImageCrop.from_dict(c)
            for c in (data.get("crops") or [])
            if isinstance(c, dict) and c.get("id")
        ]
        result = QuestionResultRecord.from_dict(data.get("result"))
        has_top_risk = any(
            k in data for k in ("needs_review", "risk_level", "risk_score", "risk_flags", "solve_diagnostics")
        )
        if has_top_risk:
            needs_review = bool(data.get("needs_review", False))
            risk_level = _normalize_risk_level(data.get("risk_level"))
            risk_score = max(0, int(data.get("risk_score", 0) or 0))
            risk_flags = _normalize_risk_flags(data.get("risk_flags"))
            solve_diagnostics = _normalize_diagnostics(data.get("solve_diagnostics"))
        elif result is not None:
            needs_review = result.needs_review
            risk_level = result.risk_level
            risk_score = result.risk_score
            risk_flags = [dict(f) for f in result.risk_flags]
            solve_diagnostics = dict(result.solve_diagnostics) if result.solve_diagnostics is not None else None
        else:
            needs_review = False
            risk_level = "none"
            risk_score = 0
            risk_flags = []
            solve_diagnostics = None
        return cls(
            id=str(data["id"]),
            text=str(data.get("text") or ""),
            label=str(data.get("label") or ""),
            context_id=str(raw_ctx) if raw_ctx else None,
            binding_source=str(data.get("binding_source") or "auto"),
            solved_context_id=str(raw_solved_ctx) if raw_solved_ctx else None,
            solved_context_version=int(raw_solved_ver) if raw_solved_ver is not None else None,
            solved_crop_ids=[str(x) for x in (data.get("solved_crop_ids") or [])],
            source_image_ids=[str(x) for x in (data.get("source_image_ids") or [])],
            status=str(data.get("status") or "draft"),
            priority=int(data.get("priority", 0)),
            queue_seq=int(data.get("queue_seq", 0)),
            parse_warnings=[str(w) for w in (data.get("parse_warnings") or []) if str(w).strip()],
            has_figure=bool(data.get("has_figure", False)),
            crops=crops,
            result=result,
            needs_review=needs_review,
            risk_level=risk_level,
            risk_score=risk_score,
            risk_flags=risk_flags,
            solve_diagnostics=solve_diagnostics,
            user_edited=bool(data.get("user_edited", False)),
        )


@dataclass
class StreamEntry:
    kind: StreamEntryKind
    id: str

    def to_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "id": self.id}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StreamEntry:
        kind = "context" if str(data.get("kind")) == "context" else "question"
        return cls(kind=kind, id=str(data["id"]))

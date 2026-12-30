"""Lightweight offline CPU OCR backend powered by RapidOCR (rapidocr v3 or rapidocr-onnxruntime)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

from .base import OcrError, PageDraft
from .layout import VisualLine, reconstruct_visual_rows
from .preprocess import prepare_image
from .splitter import split_page_text


def normalize_rapidocr_output(raw_out: Any) -> list[tuple[Any, str, float]]:
    """Normalize outputs from both `rapidocr` v3 (RapidOCROutput) and legacy `rapidocr_onnxruntime`."""
    if raw_out is None:
        return []

    # rapidocr v3 returns a RapidOCROutput object with .boxes, .txts, .scores
    if hasattr(raw_out, "boxes") and hasattr(raw_out, "txts"):
        boxes = getattr(raw_out, "boxes", None)
        txts = getattr(raw_out, "txts", None)
        scores = getattr(raw_out, "scores", None)
        if boxes is None or txts is None:
            return []
        box_list = boxes.tolist() if hasattr(boxes, "tolist") else list(boxes)
        txt_list = list(txts)
        score_list = (
            scores.tolist()
            if hasattr(scores, "tolist")
            else (list(scores) if scores is not None else [1.0] * len(txt_list))
        )
        out: list[tuple[Any, str, float]] = []
        for idx, (box, txt) in enumerate(zip(box_list, txt_list)):
            sc = float(score_list[idx]) if idx < len(score_list) else 1.0
            out.append((box, str(txt or ""), sc))
        return out

    # Legacy rapidocr_onnxruntime returns (records, elapse)
    records = raw_out[0] if isinstance(raw_out, tuple) and len(raw_out) >= 1 else raw_out
    if not records:
        return []
    out = []
    for rec in records:
        if isinstance(rec, (list, tuple)) and len(rec) >= 2:
            sc = float(rec[2]) if len(rec) >= 3 and rec[2] is not None else 1.0
            out.append((rec[0], str(rec[1] or ""), sc))
    return out


def reconstruct_lines_from_boxes(
    records: Sequence[Any],
    *,
    page_size: tuple[float, float] | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> str:
    """Reconstruct readable text with approximate indentation from RapidOCR detections."""
    items: list[VisualLine] = []
    for rec in records or []:
        if not isinstance(rec, (list, tuple)) or len(rec) < 2:
            continue
        box, text = rec[0], str(rec[1] or "").strip()
        if not text:
            continue
        try:
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            items.append(VisualLine(min(xs), min(ys), max(xs), max(ys), text))
        except Exception:
            continue

    return reconstruct_visual_rows(
        items,
        min_line_tol=6.0,
        line_tol_ratio=0.55,
        min_char_w=4.0,
        allow_tight_join=False,
        page_size=page_size,
        diagnostics=diagnostics,
    )


class RapidOcrBackend:
    """Offline CPU OCR backend using RapidOCR (ONNX Runtime) + generic rule splitter."""

    name = "cpu"
    service_name = ""
    exclusive_gpu = False

    def __init__(
        self,
        *,
        max_image_side: int = 2560,
        replacements: Sequence[tuple[str, str]] | None = None,
        engine_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.max_image_side = max_image_side
        self.replacements = list(replacements or [])
        self._engine_factory = engine_factory
        self._engine: Any = None

    def _get_engine(self) -> Any:
        if self._engine is not None:
            return self._engine
        if self._engine_factory is not None:
            self._engine = self._engine_factory()
            return self._engine
        try:
            from rapidocr import RapidOCR
            # Exam photos are already EXIF-transposed upright by prepare_image().
            # - Disabling the 180-degree line angle classifier prevents false flips on
            #   short ASCII code lines (e.g. `for (...)`, `#pragma unroll`).
            # - Polygon contour scoring (`Det.score_mode="slow"`) prevents DBNet from
            #   dropping long curved/slanted lines near page-corner curls where the
            #   min-area rectangle (`fast`) dilutes the box mean below `box_thresh`.
            try:
                self._engine = RapidOCR(
                    params={
                        "Global.use_cls": False,
                        "Det.score_mode": "slow",
                    }
                )
            except TypeError:
                self._engine = RapidOCR()
            return self._engine
        except ImportError:
            try:
                from rapidocr_onnxruntime import RapidOCR  # type: ignore[no-redef]
            except ImportError as exc:
                raise OcrError(
                    "未安装 CPU OCR 依赖 rapidocr。"
                    "请运行 `tome init --skip-model` 或 `pip install rapidocr`。"
                ) from exc
            try:
                self._engine = RapidOCR(use_cls=False, det_score_mode="slow")
            except TypeError:
                try:
                    self._engine = RapidOCR(use_cls=False)
                except TypeError:
                    self._engine = RapidOCR()
            return self._engine

    def recognize(self, image_path: Path, *, image_id: str) -> PageDraft:
        prepared = prepare_image(image_path, max_side=self.max_image_side, prefer_jpeg=False)
        engine = self._get_engine()
        try:
            raw_out = engine(prepared.data)
        except Exception as exc:
            raise OcrError(f"RapidOCR 识别失败: {exc}") from exc

        records = normalize_rapidocr_output(raw_out)
        diag: dict[str, Any] = {}
        text = reconstruct_lines_from_boxes(
            records,
            page_size=(prepared.width, prepared.height),
            diagnostics=diag,
        )
        draft = split_page_text(
            text,
            image_id=image_id,
            backend="cpu",
            parser="rapidocr_rules",
            replacements=self.replacements,
            extra_warnings=prepared.warnings,
        )
        # Attach lightweight non-serialized diagnostics for event logging when present.
        if diag:
            setattr(draft, "_diagnostics", diag)
        return draft

    def close(self) -> None:
        self._engine = None

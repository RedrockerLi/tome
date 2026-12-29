"""Lightweight offline CPU OCR backend powered by rapidocr-onnxruntime."""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any, Callable, Sequence

from .base import OcrError, PageDraft
from .preprocess import prepare_image
from .splitter import split_page_text


def reconstruct_lines_from_boxes(records: Sequence[Any]) -> str:
    """Reconstruct readable text with approximate indentation from RapidOCR detections."""
    items: list[tuple[float, float, float, float, str]] = []
    for rec in records or []:
        if not isinstance(rec, (list, tuple)) or len(rec) < 2:
            continue
        box, text = rec[0], str(rec[1] or "").strip()
        if not text:
            continue
        try:
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            y_mid = (y0 + y1) / 2.0
            height = max(1.0, y1 - y0)
        except Exception:
            continue
        items.append((y_mid, x0, x1, height, text))

    if not items:
        return ""

    items.sort(key=lambda it: (it[0], it[1]))
    med_h = statistics.median(it[3] for it in items)
    line_tol = max(6.0, med_h * 0.55)
    min_x = min(it[1] for it in items)
    char_w = max(4.0, med_h * 0.55)

    rows: list[list[tuple[float, float, float, float, str]]] = []
    for it in items:
        if not rows:
            rows.append([it])
            continue
        prev_y = statistics.mean(x[0] for x in rows[-1])
        if abs(it[0] - prev_y) <= line_tol:
            rows[-1].append(it)
        else:
            rows.append([it])

    out_lines: list[str] = []
    prev_bottom: float | None = None
    for row in rows:
        row.sort(key=lambda it: it[1])
        row_top = min(it[0] - it[3] / 2.0 for it in row)
        row_bottom = max(it[0] + it[3] / 2.0 for it in row)
        if prev_bottom is not None and (row_top - prev_bottom) > med_h * 1.1:
            out_lines.append("")
        prev_bottom = row_bottom

        indent_px = max(0.0, row[0][1] - min_x)
        indent_spaces = min(16, int(round(indent_px / char_w)))
        # Suppress 1-2 space jitter from camera perspective skew.
        prefix = " " * indent_spaces if indent_spaces >= 3 else ""

        parts: list[str] = [row[0][4]]
        for prev_it, cur_it in zip(row, row[1:]):
            gap = cur_it[1] - prev_it[2]
            sep = "  " if gap > char_w * 2.2 else " "
            parts.append(sep + cur_it[4])
        out_lines.append(prefix + "".join(parts))

    return "\n".join(out_lines).strip()


class RapidOcrBackend:
    """Offline CPU OCR backend using rapidocr-onnxruntime + generic rule splitter."""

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
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as exc:
            raise OcrError(
                "未安装 CPU OCR 依赖 rapidocr-onnxruntime。"
                "请安装: pip install rapidocr-onnxruntime（或 pip install -e '.[cpu-ocr]'）。"
            ) from exc
        self._engine = RapidOCR()
        return self._engine

    def recognize(self, image_path: Path, *, image_id: str) -> PageDraft:
        prepared = prepare_image(image_path, max_side=self.max_image_side, prefer_jpeg=False)
        engine = self._get_engine()
        try:
            result, _ = engine(prepared.data)
        except Exception as exc:
            raise OcrError(f"RapidOCR 识别失败: {exc}") from exc

        text = reconstruct_lines_from_boxes(result or [])
        return split_page_text(
            text,
            image_id=image_id,
            backend="cpu",
            parser="rapidocr_rules",
            replacements=self.replacements,
            extra_warnings=prepared.warnings,
        )

    def close(self) -> None:
        self._engine = None

"""PDF page probing, visual-line text extraction, rendering, and OCR fallback helpers."""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pymupdf

from .base import PageDraft
from .splitter import (
    _QUESTION_LABEL_RE,
    _line_option_letters,
    has_math_matrix_cue,
    split_page_text,
    strip_page_chrome,
)

MAX_PDF_BYTES = 100 * 1024 * 1024
MAX_PDF_PAGES = 200
SUPPORTED_IMAGE_EXTS = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
)

_LEFT_INLINE_OPT_RE = re.compile(
    r"^\s*(?:\([ACEGaceg]\)|\[[ACEGaceg]\]|[ACEGaceg][.、:：．)\]])\s*\S"
)
_RIGHT_INLINE_OPT_RE = re.compile(
    r"^\s*(?:\([BDFHbdfh]\)|\[[BDFHbdfh]\]|[BDFHbdfh][.、:：．)\]])\s*\S"
)


def is_pdf_upload(filename: str, raw_bytes: bytes) -> bool:
    """Return True if the uploaded file has a `.pdf` suffix or PDF magic header."""
    if Path(filename or "").suffix.lower() == ".pdf":
        return True
    return bool(raw_bytes) and raw_bytes.lstrip().startswith(b"%PDF-")


def is_supported_upload_file(filename: str, raw_bytes: bytes) -> bool:
    """Return True if the uploaded file is a PDF or a supported image format."""
    if is_pdf_upload(filename, raw_bytes):
        return True
    suffix = Path(filename or "").suffix.lower()
    return suffix == "" or suffix in SUPPORTED_IMAGE_EXTS


class PdfPasswordRequiredError(ValueError):
    """Raised when an encrypted PDF needs a password or the supplied password is incorrect."""

    def __init__(self, *, filename: str = "", wrong_password: bool = False) -> None:
        self.filename = str(filename or "")
        self.wrong_password = bool(wrong_password)
        name_part = f"「{self.filename}」" if self.filename else ""
        if self.wrong_password:
            msg = f"PDF 文件{name_part}密码错误，请重新输入。"
        else:
            msg = f"PDF 文件{name_part}已加密，请输入打开密码。"
        super().__init__(msg)


def _unlock_pdf_document(
    doc: Any,
    *,
    password: str | None = None,
    filename: str = "",
) -> bool:
    """Authenticate an encrypted PyMuPDF document. Returns True if decryption was performed."""
    if not doc.needs_pass:
        return False
    if password is None or password == "":
        raise PdfPasswordRequiredError(filename=filename, wrong_password=False)
    if not doc.authenticate(password):
        raise PdfPasswordRequiredError(filename=filename, wrong_password=True)
    return True


@dataclass
class PdfPageProbe:
    page_index: int
    extractable: bool
    reason: str  # "ok" | "blank_page" | "empty_text" | "too_short" | "scanned_image_dominant" | "garbled_encoding"
    text: str
    char_count: int
    has_images: bool
    image_coverage: float


@dataclass
class RenderedPdfPage:
    page_index: int
    image_bytes: bytes  # JPEG bytes
    width: int
    height: int
    probe: PdfPageProbe


@dataclass
class _PdfLine:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    had_leading_space: bool = False
    had_trailing_space: bool = False

    @property
    def y_mid(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def height(self) -> float:
        return max(1.0, self.y1 - self.y0)


_CJK_PROSE_RE = re.compile(r"[\u4e00-\u9fff]{2,}")


def _reorder_inline_matrix_rows(
    rows: list[list[_PdfLine]],
    *,
    min_x: float,
    char_w: float,
    med_h: float,
) -> list[list[_PdfLine]]:
    """Keep upper rows of tall inline math matrices anchored below their numbered question line."""
    ordered_rows = [sorted(r, key=lambda it: it.x0) for r in rows]
    idx = 1
    while idx < len(ordered_rows):
        anchor = ordered_rows[idx]
        first_item = anchor[0]
        if (
            first_item.x0 <= min_x + char_w * 3.0
            and _QUESTION_LABEL_RE.match(first_item.text)
        ):
            anchor_top = min(it.y0 for it in anchor)
            anchor_text = " ".join(it.text for it in anchor)
            first_j = idx
            for j in range(idx - 1, max(-1, idx - 5), -1):
                cand = ordered_rows[j]
                cand_bottom = max(it.y1 for it in cand)
                if (anchor_top - cand_bottom) > med_h * 2.5:
                    break
                if cand[0].x0 < first_item.x1 - 2.0:
                    break
                cand_text = " ".join(it.text for it in cand)
                if _CJK_PROSE_RE.search(cand_text) or _line_option_letters(cand_text):
                    break
                first_j = j

            if first_j < idx:
                lifted = ordered_rows[first_j:idx]
                combined_text = anchor_text + " " + " ".join(
                    it.text for r in lifted for it in r
                )
                if (
                    "=" in anchor_text
                    or has_math_matrix_cue(combined_text)
                    or ("(" in combined_text and ")" in combined_text)
                    or ("[" in combined_text and "]" in combined_text)
                ):
                    ordered_rows[first_j : idx + 1] = [anchor, *lifted]
        idx += 1
    return ordered_rows


def _reconstruct_rows(items: list[_PdfLine]) -> str:
    """Cluster PDF text lines into visual rows preserving indentation and paragraph spacing."""
    if not items:
        return ""

    ordered = sorted(items, key=lambda it: (it.y_mid, it.x0))
    med_h = statistics.median(it.height for it in ordered)
    line_tol = max(1.5, med_h * 0.45)
    min_x = min(it.x0 for it in ordered)
    char_w = max(2.5, med_h * 0.55)

    rows: list[list[_PdfLine]] = []
    for it in ordered:
        if not rows:
            rows.append([it])
            continue
        prev_y = statistics.mean(x.y_mid for x in rows[-1])
        if abs(it.y_mid - prev_y) <= line_tol:
            rows[-1].append(it)
        else:
            rows.append([it])

    rows = _reorder_inline_matrix_rows(rows, min_x=min_x, char_w=char_w, med_h=med_h)

    out_lines: list[str] = []
    prev_bottom: float | None = None
    for row in rows:
        row_top = min(it.y0 for it in row)
        row_bottom = max(it.y1 for it in row)
        if prev_bottom is not None and (row_top - prev_bottom) > med_h * 1.1:
            out_lines.append("")
        prev_bottom = row_bottom

        indent_pt = max(0.0, row[0].x0 - min_x)
        indent_spaces = min(16, int(round(indent_pt / char_w)))
        prefix = " " * indent_spaces if indent_spaces >= 3 else ""

        parts: list[str] = [row[0].text]
        for prev_it, cur_it in zip(row, row[1:]):
            gap = cur_it.x0 - prev_it.x1
            if gap > char_w * 2.2:
                sep = "  "
            elif gap > 0.5 or prev_it.had_trailing_space or cur_it.had_leading_space:
                sep = " "
            else:
                sep = ""
            parts.append(sep + cur_it.text)
        out_lines.append(prefix + "".join(parts))

    return "\n".join(out_lines).strip()


def _split_two_columns(
    items: list[_PdfLine],
    page_rect: Any,
) -> tuple[list[_PdfLine], list[_PdfLine], list[_PdfLine], list[_PdfLine]] | None:
    """Detect clean two-column layouts and return (header, left, right, footer), or None."""
    if len(items) < 6 or page_rect is None:
        return None
    page_w = float(getattr(page_rect, "width", 0.0) or 0.0)
    page_h = float(getattr(page_rect, "height", 0.0) or 0.0)
    if page_w <= 0.0 or page_h <= 0.0:
        return None

    page_x0 = float(getattr(page_rect, "x0", 0.0) or 0.0)
    page_x1 = float(getattr(page_rect, "x1", page_x0 + page_w) or (page_x0 + page_w))
    page_y0 = float(getattr(page_rect, "y0", 0.0) or 0.0)
    page_y1 = float(getattr(page_rect, "y1", page_y0 + page_h) or (page_y0 + page_h))

    mid_x = (page_x0 + page_x1) / 2.0
    gutter_tol = max(2.0, page_w * 0.015)
    top_band = page_y0 + page_h * 0.10
    bottom_band = page_y1 - page_h * 0.10

    header: list[_PdfLine] = []
    footer: list[_PdfLine] = []
    left: list[_PdfLine] = []
    right: list[_PdfLine] = []
    body_spanning: list[_PdfLine] = []

    for it in items:
        center_x = (it.x0 + it.x1) / 2.0
        is_left = it.x1 <= mid_x + gutter_tol and center_x < mid_x
        is_right = it.x0 >= mid_x - gutter_tol and center_x >= mid_x
        if is_left:
            left.append(it)
        elif is_right:
            right.append(it)
        else:
            if it.y_mid <= top_band:
                header.append(it)
            elif it.y_mid >= bottom_band:
                footer.append(it)
            else:
                body_spanning.append(it)

    if len(left) < 3 or len(right) < 3 or body_spanning:
        return None

    left_y0 = min(it.y0 for it in left)
    left_y1 = max(it.y1 for it in left)
    right_y0 = min(it.y0 for it in right)
    right_y1 = max(it.y1 for it in right)
    overlap = min(left_y1, right_y1) - max(left_y0, right_y0)
    min_col_h = min(left_y1 - left_y0, right_y1 - right_y0)
    if overlap <= 0.0 or (min_col_h > 0.0 and overlap < min_col_h * 0.25):
        return None

    left_max_x1 = max(it.x1 for it in left)
    right_min_x0 = min(it.x0 for it in right)
    if right_min_x0 < left_max_x1 - gutter_tol:
        return None

    # Guard against 2-per-row inline choice options (A/C on left paired with B/D on right).
    med_h = statistics.median(it.height for it in items)
    line_tol = max(1.5, med_h * 0.45)
    paired_opt_rows = 0
    for r_it in right:
        if _RIGHT_INLINE_OPT_RE.match(r_it.text):
            if any(
                abs(l_it.y_mid - r_it.y_mid) <= line_tol
                and _LEFT_INLINE_OPT_RE.match(l_it.text)
                for l_it in left
            ):
                paired_opt_rows += 1
    if paired_opt_rows >= 2 and paired_opt_rows / len(right) >= 0.4:
        return None

    return header, left, right, footer


def _reconstruct_pdf_lines(page: Any) -> str:
    """Reconstruct visual text lines from a PyMuPDF page dictionary."""
    raw_dict = page.get_text("dict") or {}
    items: list[_PdfLine] = []
    for block in raw_dict.get("blocks", []):
        if not isinstance(block, dict) or block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            if not isinstance(line, dict):
                continue
            spans = line.get("spans") or []
            raw_text = "".join(str(span.get("text") or "") for span in spans)
            stripped = raw_text.strip()
            if not stripped:
                continue
            bbox = line.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            x0, y0, x1, y1 = (
                float(bbox[0]),
                float(bbox[1]),
                float(bbox[2]),
                float(bbox[3]),
            )
            items.append(
                _PdfLine(
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    text=stripped,
                    had_leading_space=raw_text[0].isspace(),
                    had_trailing_space=raw_text[-1].isspace(),
                )
            )

    if not items:
        return ""

    page_rect = getattr(page, "rect", None)
    two_col = _split_two_columns(items, page_rect)
    if two_col is None:
        return _reconstruct_rows(items)

    header, left, right, footer = two_col
    sections = [
        _reconstruct_rows(sec)
        for sec in (header, left, right, footer)
        if sec
    ]
    return "\n\n".join(s for s in sections if s).strip()


def _is_garbled_char(ch: str) -> bool:
    cp = ord(ch)
    return ch == "\ufffd" or (0xE000 <= cp <= 0xF8FF) or (cp < 32 and ch not in "\n\r\t")


def _compute_image_coverage(page: Any) -> float:
    page_rect = getattr(page, "rect", None)
    if page_rect is None:
        return 0.0
    try:
        page_area = float(page_rect.get_area())
    except Exception:
        page_area = 0.0
    if page_area <= 0.0:
        return 0.0

    try:
        image_infos = page.get_image_info(xrefs=True) or []
    except Exception:
        image_infos = []

    covered_area = 0.0
    rect_obj = pymupdf.Rect(page_rect)
    for info in image_infos:
        bbox = info.get("bbox") if isinstance(info, dict) else None
        if not bbox or len(bbox) != 4:
            continue
        clipped = pymupdf.Rect(bbox) & rect_obj
        if not clipped.is_empty and not clipped.is_infinite:
            covered_area += max(0.0, float(clipped.get_area()))

    return min(1.0, max(0.0, covered_area / page_area))


def inspect_pdf_page(page: Any, *, page_index: int | None = None) -> PdfPageProbe:
    """Inspect a PDF page and decide whether direct text extraction is reliable or OCR is needed."""
    idx = int(getattr(page, "number", 0) or 0) if page_index is None else int(page_index)
    raw_text = _reconstruct_pdf_lines(page)
    body_lines = strip_page_chrome(raw_text.splitlines())
    body_text = "\n".join(body_lines).strip()

    non_ws_chars = sum(1 for c in body_text if not c.isspace())
    garbled_chars = sum(1 for c in body_text if _is_garbled_char(c))
    meaningful_chars = sum(1 for c in body_text if c.isalnum() and not _is_garbled_char(c))

    image_coverage = _compute_image_coverage(page)
    try:
        has_images = bool(page.get_images(full=True)) or image_coverage > 0.0
    except Exception:
        has_images = image_coverage > 0.0

    try:
        has_drawings = bool(page.get_drawings())
    except Exception:
        has_drawings = False
    try:
        has_xobjects = bool(page.get_xobjects())
    except Exception:
        has_xobjects = False
    has_visuals = has_images or has_drawings or has_xobjects

    if non_ws_chars == 0:
        if not has_visuals:
            return PdfPageProbe(
                page_index=idx,
                extractable=True,
                reason="blank_page",
                text="",
                char_count=0,
                has_images=has_images,
                image_coverage=image_coverage,
            )
        return PdfPageProbe(
            page_index=idx,
            extractable=False,
            reason="empty_text",
            text="",
            char_count=0,
            has_images=has_images,
            image_coverage=image_coverage,
        )

    garbled_ratio = garbled_chars / non_ws_chars
    if (garbled_chars >= 3 and garbled_ratio > 0.08) or garbled_ratio > 0.15:
        return PdfPageProbe(
            page_index=idx,
            extractable=False,
            reason="garbled_encoding",
            text="",
            char_count=non_ws_chars,
            has_images=has_images,
            image_coverage=image_coverage,
        )

    if meaningful_chars < 15:
        return PdfPageProbe(
            page_index=idx,
            extractable=False,
            reason="too_short",
            text="",
            char_count=non_ws_chars,
            has_images=has_images,
            image_coverage=image_coverage,
        )

    if image_coverage >= 0.45 and meaningful_chars < 80:
        return PdfPageProbe(
            page_index=idx,
            extractable=False,
            reason="scanned_image_dominant",
            text="",
            char_count=non_ws_chars,
            has_images=has_images,
            image_coverage=image_coverage,
        )

    return PdfPageProbe(
        page_index=idx,
        extractable=True,
        reason="ok",
        text=raw_text,
        char_count=non_ws_chars,
        has_images=has_images,
        image_coverage=image_coverage,
    )


def decrypt_and_render_pdf(
    raw_bytes: bytes,
    *,
    max_side: int = 2048,
    max_pages: int = MAX_PDF_PAGES,
    password: str | None = None,
    filename: str = "",
) -> tuple[bytes, list[RenderedPdfPage]]:
    """Validate, decrypt (if password-protected), probe, and render each PDF page as JPEG bytes.

    Returns `(clean_pdf_bytes, rendered_pages)` where `clean_pdf_bytes` has encryption removed
    when the document required a password so persisted session PDFs need no stored passwords.
    """
    if not raw_bytes:
        raise ValueError("PDF 文件为空。")
    if len(raw_bytes) > MAX_PDF_BYTES:
        raise ValueError(
            f"PDF 文件过大（上限 {MAX_PDF_BYTES // (1024 * 1024)} MB）。"
        )

    try:
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"无法解析 PDF 文件: {exc}") from exc

    try:
        was_encrypted = _unlock_pdf_document(doc, password=password, filename=filename)
        if len(doc) == 0:
            raise ValueError("PDF 文件不包含任何页面。")
        if len(doc) > max_pages:
            raise ValueError(
                f"PDF 页数超过上限（最多支持 {max_pages} 页，当前 {len(doc)} 页）。"
            )

        clean_pdf_bytes = (
            doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_NONE) if was_encrypted else raw_bytes
        )

        rendered: list[RenderedPdfPage] = []
        target_side = max(512, int(max_side))
        for pno in range(len(doc)):
            page = doc[pno]
            probe = inspect_pdf_page(page, page_index=pno)
            scale = min(
                2.5,
                target_side / max(1.0, float(page.rect.width), float(page.rect.height)),
            )
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            image_bytes = pix.tobytes("jpeg", jpg_quality=92)
            rendered.append(
                RenderedPdfPage(
                    page_index=pno,
                    image_bytes=image_bytes,
                    width=int(pix.width),
                    height=int(pix.height),
                    probe=probe,
                )
            )
        return clean_pdf_bytes, rendered
    finally:
        doc.close()


def render_and_probe_pdf(
    raw_bytes: bytes,
    *,
    max_side: int = 2048,
    max_pages: int = MAX_PDF_PAGES,
    password: str | None = None,
    filename: str = "",
) -> list[RenderedPdfPage]:
    """Validate, probe extractability, and render each PDF page as JPEG bytes."""
    _, rendered = decrypt_and_render_pdf(
        raw_bytes,
        max_side=max_side,
        max_pages=max_pages,
        password=password,
        filename=filename,
    )
    return rendered


def extract_pdf_page_draft(
    pdf_path: Path,
    *,
    page_index: int,
    image_id: str,
    replacements: Sequence[tuple[str, str]] | None = None,
    password: str | None = None,
) -> PageDraft | None:
    """Directly parse a PDF page into a PageDraft if extractable, else return None for OCR fallback."""
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as exc:
        raise ValueError(f"无法解析 PDF 文件: {exc}") from exc

    try:
        _unlock_pdf_document(doc, password=password, filename=Path(pdf_path).name)
        if page_index < 0 or page_index >= len(doc):
            raise ValueError(f"PDF 页码越界: {page_index}（总页数 {len(doc)}）。")

        probe = inspect_pdf_page(doc[page_index], page_index=page_index)
        if not probe.extractable:
            return None

        return split_page_text(
            probe.text,
            image_id=image_id,
            backend="pdf_text",
            parser="pymupdf_rules",
            replacements=replacements,
        )
    finally:
        doc.close()

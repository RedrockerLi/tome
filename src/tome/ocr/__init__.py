"""Pluggable OCR module supporting Vision LLMs and lightweight CPU RapidOCR."""

from __future__ import annotations

from tome.config import GlobalConfig, KBProfile, resolve_ocr_config, resolve_service_specs

from .base import BlockKind, DraftBlock, OCRBackend, OcrError, PageDraft
from .cpu_rapidocr import RapidOcrBackend, reconstruct_lines_from_boxes
from .installer import ensure_cpu_ocr_installed, is_cpu_ocr_installed
from .layout import VisualLine, reconstruct_visual_rows
from .pdf import (
    MAX_PDF_BYTES,
    MAX_PDF_PAGES,
    SUPPORTED_IMAGE_EXTS,
    PdfPageProbe,
    PdfPasswordRequiredError,
    RenderedPdfPage,
    decrypt_and_render_pdf,
    extract_pdf_page_draft,
    inspect_pdf_page,
    is_pdf_upload,
    is_supported_upload_file,
    render_and_probe_pdf,
)
from .preprocess import PreparedImage, prepare_image
from .splitter import (
    apply_ocr_replacements,
    extract_context_scope,
    extract_numeric_label,
    has_math_matrix_cue,
    has_section_break,
    reconcile_question_warnings,
    split_page_text,
    split_pages_text,
    validate_question_block,
)
from .vlm import VlmOcrBackend, parse_vlm_structured_response


def create_ocr_backend(
    global_cfg: GlobalConfig,
    kb_profile: KBProfile | None = None,
    *,
    backend_override: str | None = None,
    vision_profile_override: str | None = None,
) -> OCRBackend:
    """Instantiate the configured OCR backend ('vlm' or 'cpu')."""
    ocr_cfg = resolve_ocr_config(
        global_cfg,
        backend_override=backend_override,
        vision_profile_override=vision_profile_override,
    )
    replacements = kb_profile.ocr_replacements if kb_profile is not None else []
    if ocr_cfg.backend == "cpu":
        return RapidOcrBackend(
            max_image_side=max(ocr_cfg.max_image_side, 2048),
            replacements=replacements,
        )
    if ocr_cfg.backend == "vlm":
        if ocr_cfg.vision is None:
            raise OcrError("未配置多模态模型 Profile（models.vision），无法启用 VLM 识图。")
        specs = resolve_service_specs(global_cfg)
        svc_spec = specs.get(ocr_cfg.vision.service) if ocr_cfg.vision.service else None
        exclusive_gpu = svc_spec.exclusive_gpu if svc_spec is not None else True
        return VlmOcrBackend(
            ocr_cfg.vision,
            max_image_side=ocr_cfg.max_image_side,
            replacements=replacements,
            exclusive_gpu=exclusive_gpu,
        )
    raise OcrError(f"不支持的 OCR 后端: {ocr_cfg.backend!r}")


__all__ = [
    "BlockKind",
    "DraftBlock",
    "MAX_PDF_BYTES",
    "MAX_PDF_PAGES",
    "OCRBackend",
    "OcrError",
    "PageDraft",
    "PdfPageProbe",
    "PdfPasswordRequiredError",
    "PreparedImage",
    "RapidOcrBackend",
    "RenderedPdfPage",
    "SUPPORTED_IMAGE_EXTS",
    "VisualLine",
    "VlmOcrBackend",
    "apply_ocr_replacements",
    "create_ocr_backend",
    "decrypt_and_render_pdf",
    "ensure_cpu_ocr_installed",
    "extract_context_scope",
    "extract_numeric_label",
    "extract_pdf_page_draft",
    "has_math_matrix_cue",
    "has_section_break",
    "inspect_pdf_page",
    "is_cpu_ocr_installed",
    "is_pdf_upload",
    "is_supported_upload_file",
    "parse_vlm_structured_response",
    "prepare_image",
    "reconcile_question_warnings",
    "reconstruct_lines_from_boxes",
    "reconstruct_visual_rows",
    "render_and_probe_pdf",
    "split_page_text",
    "split_pages_text",
    "validate_question_block",
]

"""Unit tests for pluggable OCR backends, preprocessing, and generic rule splitter."""

from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
import pymupdf
import pytest
from PIL import Image

from tome.config import GlobalConfig, LLMProfileConfig
from tome.ocr import (
    MAX_PDF_BYTES,
    MAX_PDF_PAGES,
    SUPPORTED_IMAGE_EXTS,
    PdfPageProbe,
    PdfPasswordRequiredError,
    RapidOcrBackend,
    RenderedPdfPage,
    VisualLine,
    VlmOcrBackend,
    decrypt_and_render_pdf,
    ensure_cpu_ocr_installed,
    extract_context_scope,
    extract_pdf_page_draft,
    has_math_matrix_cue,
    has_section_break,
    inspect_pdf_page,
    is_pdf_upload,
    is_supported_upload_file,
    parse_vlm_structured_response,
    prepare_image,
    reconcile_question_warnings,
    reconstruct_lines_from_boxes,
    reconstruct_visual_rows,
    render_and_probe_pdf,
    split_page_text,
    split_pages_text,
    validate_question_block,
)


def _make_png(path: Path, size: tuple[int, int] = (320, 200), mode: str = "RGBA") -> Path:
    img = Image.new(mode, size, (255, 255, 255, 128) if mode == "RGBA" else (255, 255, 255))
    img.save(path, format="PNG")
    return path


def test_prepare_image_flattens_alpha_and_downscales(tmp_path: Path) -> None:
    src = _make_png(tmp_path / "big.png", size=(3000, 1500), mode="RGBA")
    prepared = prepare_image(src, max_side=1024, prefer_jpeg=True)
    assert prepared.mime_type == "image/jpeg"
    assert max(prepared.width, prepared.height) == 1024
    assert prepared.width == 1024
    assert prepared.height == 512
    assert prepared.warnings


def test_rule_splitter_separates_shared_code_and_consecutive_questions() -> None:
    raw = """\
下列代码实现矩阵逐元素加倍（m = 599, n = 799，块大小 32x32）：
```c
__global__ void PictureKernel(float* d_Pin, float* d_Pout, int n, int m) {
    int Row = blockIdx.y * blockDim.y + threadldx.y;
    int Col = blockIdx.x * blockDim.x + threadldx.x;
    if (Row < m && Col < n) {
        d_Pout[Row * n + Col] = 2 * d_Pin[Row * n + Col];
    }
}
```

9. PictureKernel 的线程块数量可以是多少？
A. 432
B. 450
C. 456
D. 475

10. 总共生成多少个 warp？
A. 7600
B. 13824
C. 14592
D. 15200
"""
    draft = split_page_text(
        raw,
        image_id="img_001",
        backend="cpu",
        replacements=[("threadldx", "threadIdx")],
    )
    assert len(draft.blocks) == 3
    assert draft.blocks[0].kind == "context"
    assert "threadIdx.y" in draft.blocks[0].text
    assert "threadldx" not in draft.blocks[0].text
    assert draft.blocks[1].kind == "question"
    assert draft.blocks[1].label == "9"
    assert draft.blocks[1].warnings == []
    assert draft.blocks[2].kind == "question"
    assert draft.blocks[2].label == "10"
    assert "15200" in draft.blocks[2].text


def test_rule_splitter_handles_inline_options_and_trailing_fragment() -> None:
    raw = """\
1. 下列关于分页的说法正确的是？
A. 页表存放在磁盘  B. 页表支持非连续分配  C. 不会产生内碎片  D. 只能用于 64 位系统

2. 跨页被截断的一道题干，选项在下一页？
"""
    draft = split_page_text(raw, image_id="img_002")
    assert len(draft.blocks) == 2
    assert draft.blocks[0].kind == "question"
    assert draft.blocks[0].warnings == []
    assert draft.blocks[1].kind == "question"
    assert draft.blocks[1].warnings


def test_rule_splitter_whole_page_code_becomes_context() -> None:
    raw = """\
import tilelang
def matmul(M, N, K):
    for k in range(K):
        acc += a[k] * b[k]
    return acc
"""
    draft = split_page_text(raw, image_id="img_003")
    assert len(draft.blocks) == 1
    assert draft.blocks[0].kind == "context"


def test_vlm_structured_json_parsing_and_fallback() -> None:
    vlm_out = (
        "<think>transcribing page...</think>\n"
        "```json\n"
        + json.dumps(
            {
                "blocks": [
                    {"kind": "context", "label": "代码段1", "text": "int x = threadldx.x;"},
                    {
                        "kind": "question",
                        "label": "14",
                        "text": "14. x 的含义是？\nA. 线程号\nB. 块号\nC. 网格大小\nD. 无意义",
                    },
                ]
            },
            ensure_ascii=False,
        )
        + "\n```"
    )
    draft = parse_vlm_structured_response(
        vlm_out,
        image_id="img_001",
        replacements=[("threadldx", "threadIdx")],
    )
    assert draft.parser == "vlm_json"
    assert len(draft.blocks) == 2
    assert draft.blocks[0].kind == "context"
    assert "threadIdx.x" in draft.blocks[0].text
    assert draft.blocks[1].kind == "question"
    assert draft.blocks[1].warnings == []

    # Non-JSON plain text falls back to generic rule splitter.
    fallback = parse_vlm_structured_response(
        "1. Test?\nA. Yes\nB. No\nC. Maybe\nD. None",
        image_id="img_002",
    )
    assert fallback.parser == "vlm_fallback_rules"
    assert len(fallback.blocks) == 1
    assert fallback.blocks[0].kind == "question"


def test_vlm_backend_sends_openai_vision_request(tmp_path: Path) -> None:
    img = _make_png(tmp_path / "p1.png", size=(400, 300), mode="RGB")
    captured: dict = {}

    def _handler(req: httpx.Request) -> httpx.Response:
        captured["url"] = str(req.url)
        captured["auth"] = req.headers.get("authorization")
        captured["body"] = json.loads(req.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "blocks": [
                                        {
                                            "kind": "question",
                                            "label": "1",
                                            "text": "1. Demo?\nA. 1\nB. 2\nC. 3\nD. 4",
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    backend = VlmOcrBackend(
        LLMProfileConfig(
            name="ocr_vlm",
            base_url="http://localhost:8800/v1",
            model="qwen4-35b-a3b",
            api_key="test-key",
            service="ocr_vlm",
        ),
        http_client=client,
    )
    try:
        draft = backend.recognize(img, image_id="img_001")
    finally:
        client.close()

    assert captured["url"] == "http://localhost:8800/v1/chat/completions"
    assert captured["auth"] == "Bearer test-key"
    user_parts = captured["body"]["messages"][1]["content"]
    assert user_parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert len(draft.blocks) == 1
    assert draft.blocks[0].kind == "question"


def test_rapidocr_line_reconstruction_and_backend(tmp_path: Path) -> None:
    img = _make_png(tmp_path / "p1.png", size=(400, 300), mode="RGB")
    fake_boxes = [
        ([[10, 10], [200, 10], [200, 30], [10, 30]], "1. 下列哪项正确？", 0.99),
        ([[12, 42], [120, 42], [120, 62], [12, 62]], "A. 选项一", 0.99),
        ([[12, 70], [120, 70], [120, 90], [12, 90]], "B. 选项二", 0.99),
        ([[12, 98], [120, 98], [120, 118], [12, 118]], "C. 选项三", 0.99),
        ([[12, 126], [120, 126], [120, 146], [12, 146]], "D. 选项四", 0.99),
    ]
    text = reconstruct_lines_from_boxes(fake_boxes)
    assert "A. 选项一" in text and "D. 选项四" in text

    backend = RapidOcrBackend(engine_factory=lambda: (lambda _img: (fake_boxes, None)))
    draft = backend.recognize(img, image_id="img_001")
    assert draft.backend == "cpu"
    assert len(draft.blocks) == 1
    assert draft.blocks[0].kind == "question"
    assert draft.blocks[0].warnings == []

    # Also verify rapidocr v3 object output + zero-space option labels (e.g. "A.2112").
    class _V3Out:
        boxes = [
            [[10, 10], [200, 10], [200, 30], [10, 30]],
            [[10, 42], [120, 42], [120, 62], [10, 62]],
            [[10, 70], [120, 70], [120, 90], [10, 90]],
            [[10, 98], [120, 98], [120, 118], [10, 118]],
            [[10, 126], [120, 126], [120, 146], [10, 146]],
        ]
        txts = ("两个共享数组合计占用多少字节？", "A.2112", "B.2048", "C.2240", "D.1024")
        scores = (0.99, 0.99, 0.99, 0.99, 0.99)

    v3_backend = RapidOcrBackend(engine_factory=lambda: (lambda _img: _V3Out()))
    v3_draft = v3_backend.recognize(img, image_id="img_002")
    assert len(v3_draft.blocks) == 1
    assert v3_draft.blocks[0].kind == "question"
    assert v3_draft.blocks[0].warnings == []


def test_context_scope_and_section_break_detection() -> None:
    assert extract_context_scope("根据下列代码回答第 9–13 题：") == ((9, 13), None)
    assert extract_context_scope("Questions 14 to 22 refer to the following snippet:") == ((14, 22), None)
    assert extract_context_scope("阅读下列材料，回答以下 3 道选择题：") == (None, 3)
    # Years like 2023-2025 must not be misread as question ranges.
    assert extract_context_scope("2023-2025 历年考试代码片段") == (None, None)

    assert has_section_break("二、概念选择题\n14. 下列正确的是？") is True
    assert has_section_break("Part II: Conceptual Questions") is True
    assert has_section_break("10. 总共生成多少个 warp？") is False


def test_vlm_parses_question_range_and_uses_context() -> None:
    vlm_out = json.dumps(
        {
            "blocks": [
                {
                    "kind": "context",
                    "label": "9-13",
                    "text": "int x = 1;",
                    "question_range": [9, 13],
                    "question_count": None,
                },
                {
                    "kind": "question",
                    "label": "9",
                    "text": "9. 值？\nA. 1\nB. 2\nC. 3\nD. 4",
                    "uses_context": "current",
                },
                {
                    "kind": "question",
                    "label": "14",
                    "text": "14. 独立概念题？\nA. 1\nB. 2\nC. 3\nD. 4",
                    "uses_context": "none",
                },
            ]
        },
        ensure_ascii=False,
    )
    draft = parse_vlm_structured_response(vlm_out, image_id="img_001")
    assert draft.blocks[0].scope_range == (9, 13)
    assert draft.blocks[1].uses_context == "current"
    assert draft.blocks[2].uses_context == "none"


def test_ensure_cpu_ocr_installed_invokes_pip_when_forced(tmp_path: Path) -> None:
    calls: list[list[str]] = []
    cfg = GlobalConfig(
        root=tmp_path,
        config_path=tmp_path / "config.yaml",
        models={"solver_text": "", "vision": "", "embedding": "", "profiles": {}},
        kb_root=tmp_path / "kb",
        runs_dir=tmp_path / "runs",
        ocr={"cpu": {"engine": "rapidocr", "package": "rapidocr"}},
    )
    installed = ensure_cpu_ocr_installed(
        cfg,
        force=True,
        pip_index="https://pypi.tuna.tsinghua.edu.cn/simple",
        warmup=False,
        progress_cb=lambda _m: None,
        runner=lambda cmd, check=True: calls.append(list(cmd)),
    )
    assert installed is True
    assert len(calls) == 1
    assert "--force-reinstall" in calls[0]
    assert "rapidocr" in calls[0]



def test_rule_splitter_strips_headers_footers_splits_material_headings_and_cross_page_fragments() -> None:
    page1 = """\
《GPU架构与编程》考试模拟试卷  不定项选择题（共50题，满分100分）

考生须知：
1. 默认 Warp 大小为 32 线程，float 占 4 字节。
2. 全卷包含单选与多选。

3. 下列分支语句会导致发散的是（ ）。
A. if (blockIdx.x % 2 == 0)
B. if (threadIdx.x < 32)
C. if ((threadIdx.x / 32) % 2 == 0)
D. if (threadIdx.x % 2 == 0)
【参考材料一】控制流图（CFG）
某核函数经基本块划分后得到如下有向控制流图（CFG），图中所有有向边均已标出。

第1页/共16页
"""
    d1 = split_page_text(page1, image_id="img_001")
    assert len(d1.blocks) == 3
    assert d1.blocks[0].kind == "context"
    assert d1.blocks[0].is_global is True
    assert d1.blocks[1].kind == "question"
    assert d1.blocks[1].label == "3"
    assert "【参考材料一】" not in d1.blocks[1].text
    assert d1.blocks[2].kind == "context"
    assert d1.blocks[2].label.startswith("【参考材料一】")
    assert d1.blocks[2].has_figure is True
    assert "第1页" not in d1.blocks[2].text

    page_cont = """\
《GPU架构与编程》考试模拟试卷  不定项选择题（共50题，满分100分）

C. 第三个跨页选项
D. 第四个跨页选项
11. 下一道完整题？
A. 1
B. 2
C. 3
D. 4
30. 页尾跨页残缺题干，请问占用率分别为（ ）？
A. 4 个块、50.0%

第6页/共16页
"""
    d2 = split_page_text(page_cont, image_id="img_006")
    assert len(d2.blocks) == 3
    assert d2.blocks[0].kind == "question"
    assert d2.blocks[0].text.startswith("C. 第三个跨页选项")
    assert d2.blocks[1].kind == "question"
    assert d2.blocks[1].label == "11"
    assert d2.blocks[2].kind == "question"
    assert d2.blocks[2].label == "30"
    assert "A. 4 个块" in d2.blocks[2].text


def test_vlm_backend_recognize_crop_streams_sse_and_disables_thinking(tmp_path: Path) -> None:
    img = _make_png(tmp_path / "crop.png", size=(300, 150), mode="RGB")
    captured: dict = {}

    def _handler(req: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(req.content.decode("utf-8"))
        sse_lines = [
            'data: {"choices":[{"delta":{"content":"$A = \\\\begin{pmatrix}1 & 2\\\\end{pmatrix}$"}}]}\n\n',
            'data: {"choices":[{"delta":{"content":"\\nA. 1\\nB. 2"}}]}\n\n',
            "data: [DONE]\n\n",
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content="".join(sse_lines).encode("utf-8"),
        )

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    backend = VlmOcrBackend(
        LLMProfileConfig(name="vlm", base_url="http://localhost:8800/v1", model="qwen4-35b-a3b", api_key="k"),
        http_client=client,
    )
    try:
        out = backend.recognize_crop(img, hint="矩阵题")
    finally:
        client.close()

    assert captured["body"]["stream"] is True
    assert captured["body"]["chat_template_kwargs"]["enable_thinking"] is False
    assert "\\begin{pmatrix}" in out
    assert "A. 1" in out


def _make_jpeg_bytes(size: tuple[int, int] = (400, 560), color: tuple[int, int, int] = (230, 230, 230)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_pdf_upload_detection_and_constants() -> None:
    assert MAX_PDF_BYTES == 100 * 1024 * 1024
    assert MAX_PDF_PAGES == 200
    assert {".png", ".jpg", ".jpeg", ".webp"}.issubset(SUPPORTED_IMAGE_EXTS)

    assert is_pdf_upload("exam.PDF", b"") is True
    assert is_pdf_upload("upload.bin", b"  %PDF-1.7\n...") is True
    assert is_pdf_upload("photo.jpg", b"\xff\xd8\xff\xe0") is False

    assert is_supported_upload_file("exam.pdf", b"") is True
    assert is_supported_upload_file("scan.bin", b"%PDF-1.4\n") is True
    assert is_supported_upload_file("page.PNG", b"") is True
    assert is_supported_upload_file("blob_without_ext", b"raw") is True
    assert is_supported_upload_file("notes.docx", b"PK\x03\x04") is False


def test_pdf_pure_text_render_probe_and_direct_draft(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    lines = [
        (50, 60, "《GPU架构与编程》考试模拟试卷  不定项选择题（共50题，满分100分）"),
        (50, 100, "1. 下列关于 CUDA 线程索引 threadldx.x 的说法正确的是？"),
        (50, 120, "A. 表示当前线程在块内的 X 坐标"),
        (50, 134, "B. 表示当前线程块的编号"),
        (50, 148, "C. 表示网格的总宽度"),
        (50, 162, "D. 恒等于 0"),
        (50, 200, "2. 下列两列选项测试哪一项正确？"),
        (50, 218, "A. 1024"),
        (260, 218, "B. 2048"),
        (50, 232, "C. 4096"),
        (260, 232, "D. 8192"),
        (250, 815, "第 1 页 / 共 2 页"),
    ]
    for x, y, txt in lines:
        page.insert_text((x, y), txt, fontname="china-s", fontsize=9)
    raw_pdf = doc.tobytes()
    doc.close()

    pages = render_and_probe_pdf(raw_pdf, max_side=1024)
    assert len(pages) == 1
    p0 = pages[0]
    assert isinstance(p0, RenderedPdfPage)
    assert p0.page_index == 0
    assert p0.image_bytes[:2] == b"\xff\xd8"
    assert max(p0.width, p0.height) == 1024
    assert isinstance(p0.probe, PdfPageProbe)
    assert p0.probe.extractable is True
    assert p0.probe.reason == "ok"
    assert p0.probe.has_images is False
    assert p0.probe.image_coverage == 0.0
    assert "A. 1024  B. 2048" in p0.probe.text

    pdf_path = tmp_path / "pure_text.pdf"
    pdf_path.write_bytes(raw_pdf)
    draft = extract_pdf_page_draft(
        pdf_path,
        page_index=0,
        image_id="img_001",
        replacements=[("threadldx", "threadIdx")],
    )
    assert draft is not None
    assert draft.backend == "pdf_text"
    assert draft.parser == "pymupdf_rules"
    assert len(draft.blocks) == 2
    assert draft.blocks[0].kind == "question"
    assert draft.blocks[0].label == "1"
    assert "threadIdx.x" in draft.blocks[0].text
    assert draft.blocks[0].warnings == []
    assert draft.blocks[1].kind == "question"
    assert draft.blocks[1].label == "2"
    assert draft.blocks[1].warnings == []


def test_pdf_two_column_and_indentation_reconstruction() -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    # Spanning running header & footer + clean two-column body
    page.insert_text((80, 36), "University Exam Paper  Section A  Two-Column Layout", fontname="helv", fontsize=9)
    left_lines = [
        (40, 80, "1. Left column question one?"),
        (40, 96, "A. Left alpha"),
        (40, 112, "B. Left beta"),
        (40, 128, "C. Left gamma"),
        (40, 144, "D. Left delta"),
    ]
    right_lines = [
        (320, 80, "2. Right column question two?"),
        (320, 96, "A. Right one"),
        (320, 112, "B. Right two"),
        (320, 128, "C. Right three"),
        (320, 144, "D. Right four"),
    ]
    for x, y, txt in left_lines + right_lines:
        page.insert_text((x, y), txt, fontname="helv", fontsize=10)
    page.insert_text((260, 815), "Page 1 of 4", fontname="helv", fontsize=9)

    probe = inspect_pdf_page(page, page_index=0)
    doc.close()
    assert probe.extractable is True
    assert probe.reason == "ok"
    pos_left_end = probe.text.index("D. Left delta")
    pos_right_start = probe.text.index("2. Right column question two?")
    assert pos_left_end < pos_right_start

    # Dense 8pt code lines with indentation must not merge rows and must preserve indentation
    doc2 = pymupdf.open()
    p2 = doc2.new_page(width=595, height=842)
    code_lines = [
        (50, 80, "int compute_sum(int n) {"),
        (74, 90, "int total = 0;"),
        (74, 100, "for (int i = 0; i < n; ++i) {"),
        (98, 110, "total += i;"),
        (74, 120, "}"),
        (74, 130, "return total;"),
        (50, 140, "}"),
    ]
    for x, y, txt in code_lines:
        p2.insert_text((x, y), txt, fontname="cour", fontsize=8)
    probe2 = inspect_pdf_page(p2, page_index=0)
    doc2.close()
    assert probe2.extractable is True
    out_lines = probe2.text.splitlines()
    assert len(out_lines) == len(code_lines)
    assert out_lines[1].startswith("   ")
    assert len(out_lines[3]) - len(out_lines[3].lstrip()) > len(out_lines[1]) - len(out_lines[1].lstrip())


def test_pdf_scanned_image_only_and_footer_watermark_fallback(tmp_path: Path) -> None:
    img_bytes = _make_jpeg_bytes()

    # Case 1: Pure scanned image page (no text layer at all)
    doc1 = pymupdf.open()
    p1 = doc1.new_page(width=595, height=842)
    p1.insert_image(pymupdf.Rect(0, 0, 595, 842), stream=img_bytes)
    raw1 = doc1.tobytes()
    doc1.close()

    res1 = render_and_probe_pdf(raw1, max_side=800)
    assert len(res1) == 1
    assert res1[0].probe.extractable is False
    assert res1[0].probe.reason == "empty_text"
    assert res1[0].probe.has_images is True
    assert res1[0].probe.image_coverage >= 0.45

    pdf1 = tmp_path / "scanned.pdf"
    pdf1.write_bytes(raw1)
    assert extract_pdf_page_draft(pdf1, page_index=0, image_id="img_scan") is None

    # Case 2: Scanned full-page image + running footer only -> stripped to empty_text
    doc2 = pymupdf.open()
    p2 = doc2.new_page(width=595, height=842)
    p2.insert_image(pymupdf.Rect(0, 0, 595, 842), stream=img_bytes)
    p2.insert_text((250, 820), "第 1 页 / 共 10 页", fontname="china-s", fontsize=10)
    raw2 = doc2.tobytes()
    doc2.close()

    res2 = render_and_probe_pdf(raw2, max_side=800)
    assert res2[0].probe.extractable is False
    assert res2[0].probe.reason == "empty_text"

    # Case 3: Scanned full-page image + watermark text (15 <= meaningful_chars < 80)
    doc3 = pymupdf.open()
    p3 = doc3.new_page(width=595, height=842)
    p3.insert_image(pymupdf.Rect(0, 0, 595, 842), stream=img_bytes)
    p3.insert_text((100, 420), "CONFIDENTIAL EXAM WATERMARK DO NOT COPY", fontname="helv", fontsize=12)
    raw3 = doc3.tobytes()
    doc3.close()

    res3 = render_and_probe_pdf(raw3, max_side=800)
    assert res3[0].probe.extractable is False
    assert res3[0].probe.reason == "scanned_image_dominant"
    assert res3[0].probe.image_coverage >= 0.45

    # Case 4: Scanned image + very short watermark (< 15 meaningful chars) -> too_short
    doc_short = pymupdf.open()
    p_short = doc_short.new_page(width=595, height=842)
    p_short.insert_image(pymupdf.Rect(0, 0, 595, 842), stream=img_bytes)
    p_short.insert_text((100, 420), "DRAFT COPY", fontname="helv", fontsize=12)
    raw_short = doc_short.tobytes()
    doc_short.close()

    res_short = render_and_probe_pdf(raw_short, max_side=800)
    assert res_short[0].probe.extractable is False
    assert res_short[0].probe.reason == "too_short"

    # Case 5: Truly blank page (no text, no visuals) -> extractable blank_page (skip OCR)
    doc4 = pymupdf.open()
    doc4.new_page(width=595, height=842)
    raw4 = doc4.tobytes()
    doc4.close()

    res4 = render_and_probe_pdf(raw4, max_side=800)
    assert res4[0].probe.extractable is True
    assert res4[0].probe.reason == "blank_page"
    assert res4[0].probe.text == ""


def test_pdf_garbled_encoding_detection() -> None:
    # 1. Direct probe on U+FFFD replacement characters
    class _StubGarbledPage:
        number = 0
        rect = pymupdf.Rect(0, 0, 595, 842)

        def get_text(self, mode: str) -> dict:
            assert mode == "dict"
            return {
                "blocks": [
                    {
                        "type": 0,
                        "lines": [
                            {
                                "bbox": (50.0, 80.0, 300.0, 92.0),
                                "spans": [{"text": "1. Question \ufffd\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd broken text"}],
                            }
                        ],
                    }
                ]
            }

        def get_image_info(self, xrefs: bool = True) -> list:
            return []

        def get_images(self, full: bool = True) -> list:
            return []

        def get_drawings(self) -> list:
            return []

        def get_xobjects(self) -> list:
            return []

    probe = inspect_pdf_page(_StubGarbledPage())
    assert probe.extractable is False
    assert probe.reason == "garbled_encoding"
    assert probe.text == ""

    # 2. Real PDF with corrupted ToUnicode CMap mapping glyphs into PUA (0xE001)
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    font = pymupdf.Font("cjk")
    tw = pymupdf.TextWriter(page.rect)
    tw.append((50, 80), "Question ABCDEFGHIJKLMNOPQRSTUVWXYZ", font=font, fontsize=11)
    tw.write_text(page)
    bfchars = "\n".join(f"<{cid:04x}> <E001>" for cid in range(0x0002, 0x0060))
    cmap = (
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
        "/CIDSystemInfo <</Registry(Adobe)/Ordering(UCS)/Supplement 0>> def\n"
        "/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n"
        "1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
        f"{0x0060 - 0x0002} beginbfchar\n{bfchars}\nendbfchar\n"
        "endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
    )
    for f in page.get_fonts():
        tu_val = doc.xref_get_key(f[0], "ToUnicode")
        if tu_val[0] == "xref":
            doc.update_stream(int(tu_val[1].split()[0]), cmap.encode("latin1"))
    raw_garbled = doc.tobytes()
    doc.close()

    res = render_and_probe_pdf(raw_garbled, max_side=800)
    assert len(res) == 1
    assert res[0].probe.extractable is False
    assert res[0].probe.reason == "garbled_encoding"


def test_pdf_mixed_two_page_direct_and_ocr_fallback(tmp_path: Path) -> None:
    img_bytes = _make_jpeg_bytes()
    doc = pymupdf.open()

    # Page 0: extractable text question
    p0 = doc.new_page(width=595, height=842)
    p0.insert_text((50, 80), "1. Which statement about GPU warps is correct?", fontname="helv", fontsize=11)
    p0.insert_text((50, 100), "A. 32 threads per warp", fontname="helv", fontsize=11)
    p0.insert_text((50, 116), "B. 16 threads per warp", fontname="helv", fontsize=11)
    p0.insert_text((50, 132), "C. 64 threads per warp on NVIDIA", fontname="helv", fontsize=11)
    p0.insert_text((50, 148), "D. 8 threads per warp", fontname="helv", fontsize=11)

    # Page 1: scanned image only
    p1 = doc.new_page(width=595, height=842)
    p1.insert_image(pymupdf.Rect(0, 0, 595, 842), stream=img_bytes)

    raw_pdf = doc.tobytes()
    doc.close()

    rendered = render_and_probe_pdf(raw_pdf, max_side=1024)
    assert len(rendered) == 2
    assert rendered[0].probe.extractable is True
    assert rendered[0].probe.reason == "ok"
    assert rendered[1].probe.extractable is False
    assert rendered[1].probe.reason == "empty_text"

    pdf_path = tmp_path / "mixed.pdf"
    pdf_path.write_bytes(raw_pdf)

    draft0 = extract_pdf_page_draft(pdf_path, page_index=0, image_id="img_001")
    assert draft0 is not None
    assert draft0.backend == "pdf_text"
    assert len(draft0.blocks) == 1
    assert draft0.blocks[0].kind == "question"
    assert draft0.blocks[0].warnings == []

    draft1 = extract_pdf_page_draft(pdf_path, page_index=1, image_id="img_002")
    assert draft1 is None

    with pytest.raises(ValueError, match="页码越界"):
        extract_pdf_page_draft(pdf_path, page_index=2, image_id="img_003")


def test_pdf_encrypted_corrupt_and_limits(tmp_path: Path) -> None:
    # Encrypted PDF
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text(
        (50, 80),
        "1. Secret exam question content here?\nA. 1\nB. 2\nC. 3\nD. 4",
        fontname="helv",
        fontsize=11,
    )
    enc_bytes = doc.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="secret",
        owner_pw="owner",
    )
    doc.close()

    with pytest.raises(PdfPasswordRequiredError) as exc_missing:
        render_and_probe_pdf(enc_bytes, filename="locked.pdf")
    assert exc_missing.value.wrong_password is False
    assert exc_missing.value.filename == "locked.pdf"
    assert "加密" in str(exc_missing.value)

    with pytest.raises(PdfPasswordRequiredError) as exc_wrong:
        render_and_probe_pdf(enc_bytes, password="wrong", filename="locked.pdf")
    assert exc_wrong.value.wrong_password is True
    assert exc_wrong.value.filename == "locked.pdf"

    clean_bytes, pages = decrypt_and_render_pdf(enc_bytes, password="secret", filename="locked.pdf")
    assert len(pages) == 1
    assert pages[0].probe.extractable is True
    assert "Secret exam question" in pages[0].probe.text

    # Decrypted bytes saved to disk open without needing any password.
    dec_path = tmp_path / "decrypted.pdf"
    dec_path.write_bytes(clean_bytes)
    draft = extract_pdf_page_draft(dec_path, page_index=0, image_id="img_001")
    assert draft is not None
    assert draft.backend == "pdf_text"
    assert "Secret exam question" in draft.raw_text

    # extract_pdf_page_draft can also unlock an encrypted PDF on disk when given password.
    enc_path = tmp_path / "encrypted.pdf"
    enc_path.write_bytes(enc_bytes)
    with pytest.raises(PdfPasswordRequiredError):
        extract_pdf_page_draft(enc_path, page_index=0, image_id="img_001")
    draft_pw = extract_pdf_page_draft(enc_path, page_index=0, image_id="img_001", password="secret")
    assert draft_pw is not None
    assert "Secret exam question" in draft_pw.raw_text

    # Corrupt PDF
    with pytest.raises(ValueError, match="无法解析 PDF 文件"):
        render_and_probe_pdf(b"%PDF-1.7\nnot valid pdf data")

    # Empty bytes
    with pytest.raises(ValueError):
        render_and_probe_pdf(b"")

    # Max pages limit
    doc2 = pymupdf.open()
    for i in range(3):
        p = doc2.new_page(width=595, height=842)
        p.insert_text((50, 80), f"Page {i + 1} with enough content to be valid", fontname="helv", fontsize=11)
    raw3 = doc2.tobytes()
    doc2.close()

    with pytest.raises(ValueError, match="页数超过上限"):
        render_and_probe_pdf(raw3, max_pages=2)


def test_pdf_gpu_mock_exam_reference_if_present() -> None:
    ref_pdf = Path(__file__).resolve().parents[1] / "ref" / "gpu_mock_exam.pdf"
    if not ref_pdf.exists():
        pytest.skip("ref/gpu_mock_exam.pdf not present in workspace")

    raw_bytes = ref_pdf.read_bytes()
    rendered = render_and_probe_pdf(raw_bytes, max_side=1024)
    assert len(rendered) > 0
    assert all(p.probe.extractable for p in rendered)

    draft1 = extract_pdf_page_draft(ref_pdf, page_index=0, image_id="img_001")
    assert draft1 is not None
    assert draft1.backend == "pdf_text"
    assert draft1.parser == "pymupdf_rules"
    assert any(b.kind == "context" and b.is_global for b in draft1.blocks)
    assert any(b.kind == "question" for b in draft1.blocks)
    assert any(
        b.kind == "context" and ("CFG" in b.text or "控制流图" in b.text)
        for b in draft1.blocks
    )

    # Continuous split across the 12 question pages yields all 50 numbered questions without truncation.
    pages = [(f"img_{p.page_index + 1:03d}", p.probe.text) for p in rendered[:12]]
    blocks = split_pages_text(pages)
    qs = [b for b in blocks if b.kind == "question"]
    ctxs = [b for b in blocks if b.kind == "context"]
    assert len(ctxs) == 7
    assert [q.label for q in qs] == [str(n) for n in range(1, 51)]
    q9 = qs[8]
    assert "for (int iter" in q9.text and "51.56%" in q9.text
    assert q9.warnings == []
    q27 = qs[26]
    assert "D." in q27.text and q27.warnings == []
    q28 = qs[27]
    assert q28.has_figure is True
    assert any("矩阵" in w for w in q28.warnings)


def test_split_pages_text_cross_page_continuations_and_source_tracking() -> None:
    p1 = """\
《测试试卷》模拟试卷  共50题

【参考材料一】控制流图（CFG）（适用于第4–5 题）
某核函数经基本块划分后得到如下有向控制流图。

4. 统计该控制流图的边总数，正确的是（ ）。
A. 共13 条边

第1 页/ 共4 页
"""
    p2 = """\
《测试试卷》模拟试卷  共50题

B. 共12 条边
C. 共11 条边
D. 共10 条边

5. 题干在页尾被中途截断（此处 x =

第2 页/ 共4 页
"""
    p3 = """\
《测试试卷》模拟试卷  共50题

blockIdx.x * 32 + tx）进行对比，结果为（ ）。
A. 1 次事务
B. 4 次事务
C. 8 次事务
D. 32 次事务

6. 题干完全在页尾，四个选项全部在下一页，说法准确的是（ ）。

第3 页/ 共4 页
"""
    p4 = """\
《测试试卷》模拟试卷  共50题

A. 选项一
B. 选项二
C. 选项三
D. 选项四

第4 页/ 共4 页
"""
    blocks = split_pages_text(
        [("img_001", p1), ("img_002", p2), ("img_003", p3), ("img_004", p4)]
    )
    assert [(b.kind, b.label) for b in blocks] == [
        ("context", "【参考材料一】控制流图（CFG）（适用于第4–5 题）"),
        ("question", "4"),
        ("question", "5"),
        ("question", "6"),
    ]
    assert blocks[0].source_image_ids == ["img_001"]
    assert "4. 统计" not in blocks[0].text
    assert blocks[1].source_image_ids == ["img_001", "img_002"]
    assert "A. 共13" in blocks[1].text and "D. 共10" in blocks[1].text
    assert blocks[1].warnings == []
    assert blocks[2].source_image_ids == ["img_002", "img_003"]
    assert "blockIdx.x * 32 + tx" in blocks[2].text and "D. 32 次事务" in blocks[2].text
    assert blocks[2].warnings == []
    assert blocks[3].source_image_ids == ["img_003", "img_004"]
    assert "A. 选项一" in blocks[3].text and "D. 选项四" in blocks[3].text
    assert blocks[3].warnings == []


def test_rule_splitter_keeps_embedded_code_inside_numbered_question() -> None:
    raw_plain = """\
9. 一个包含32 个线程的Warp 执行如下循环片段，且线程k 执行k + 1 次迭代：
for (int iter = 0; iter <= (threadIdx.x & 31); ++iter) {
    val = fmaf(val, a, b);
}

在标准SIMT 锁步执行模式下，执行完该循环体时该Warp 的SIMD 利用率约为（ ）。
A. 25.00%
B. 50.00%
C. 51.56%
D. 62.50%
"""
    draft = split_page_text(raw_plain, image_id="img_002")
    assert len(draft.blocks) == 1
    assert draft.blocks[0].kind == "question"
    assert draft.blocks[0].label == "9"
    assert "for (int iter = 0;" in draft.blocks[0].text
    assert "D. 62.50%" in draft.blocks[0].text
    assert draft.blocks[0].warnings == []

    raw_fenced = """\
10. 考察如下代码片段：
```c
for (int i = 0; i < 32; ++i) {
    acc += a[i];
}
```

该循环的访存模式为（ ）。
A. 合并访存
B. 跨步访存
C. 广播访存
D. 随机访存
"""
    draft2 = split_page_text(raw_fenced, image_id="img_002")
    assert len(draft2.blocks) == 1
    assert draft2.blocks[0].kind == "question"
    assert draft2.blocks[0].label == "10"


def test_rule_splitter_option_continuation_starting_with_else_or_type_keyword() -> None:
    raw = """\
27. 考察右下角线程块的控制流发散情况，下列判断准确的是（ ）。
A. 全部8 个Warp 均发生控制流发散
B. 仅Warp 0 发生控制流发散（16 线程走if、16 线程走else），其余Warp 1–7 全部32 个线程一致走
else 分支，不发散
C. Warp 0 与Warp 1 发生发散，且使用
int 型变量保存结果
D. 全部8 个Warp 均不发生发散
"""
    draft = split_page_text(raw, image_id="img_006")
    assert len(draft.blocks) == 1
    assert draft.blocks[0].kind == "question"
    assert draft.blocks[0].label == "27"
    assert "else 分支，不发散" in draft.blocks[0].text
    assert "D. 全部8 个Warp 均不发生发散" in draft.blocks[0].text
    assert draft.blocks[0].warnings == []


def test_context_scope_enumerated_and_prefixed_ranges() -> None:
    assert extract_context_scope(
        "注：以上分块矩阵乘法核函数及调用参数供第22、23、24、25、26、27 题共用。"
    ) == ((22, 27), None)
    assert extract_context_scope(
        "根据上述分块矩阵转置代码，回答下面4 道小题（题39–42）："
    ) == ((39, 42), 4)
    # Non-consecutive list should not fabricate a continuous range.
    assert extract_context_scope("参考第1、3、5 题") == (None, None)


def test_pdf_inline_matrix_row_ordering_and_matrix_warning() -> None:
    from tome.ocr.pdf import _PdfLine, _reconstruct_rows

    items = [
        _PdfLine(58.0, 629.0, 210.0, 640.0, "D. 全部8 个Warp 均不发生发散"),
        _PdfLine(246.0, 644.5, 255.0, 654.5, "\uf8eb"),
        _PdfLine(290.0, 644.5, 299.0, 654.5, "\uf8f6"),
        _PdfLine(142.0, 650.5, 150.0, 660.4, "("),
        _PdfLine(200.0, 650.5, 208.0, 660.4, ")"),
        _PdfLine(259.0, 655.1, 286.0, 663.9, "1  5"),
        _PdfLine(56.7, 666.7, 139.6, 677.9, "28. 已知矩阵A ="),
        _PdfLine(211.8, 666.7, 243.6, 677.4, "与B ="),
        _PdfLine(290.6, 666.7, 540.0, 678.4, "\uf8f8，计算矩阵乘积P = AB。"),
        _PdfLine(58.0, 700.0, 200.0, 711.0, "A. 11"),
        _PdfLine(58.0, 714.0, 200.0, 725.0, "B. 17"),
        _PdfLine(58.0, 728.0, 200.0, 739.0, "C. 19"),
        _PdfLine(58.0, 742.0, 200.0, 753.0, "D. 22"),
    ]
    reconstructed = _reconstruct_rows(items)
    idx_d = reconstructed.index("D. 全部8 个Warp")
    idx_28 = reconstructed.index("28. 已知矩阵A =")
    idx_pua = reconstructed.index("\uf8eb")
    assert idx_d < idx_28 < idx_pua
    assert has_math_matrix_cue(reconstructed) is True

    draft = split_page_text("27. 前一题？\nA. 1\nB. 2\nC. 3\n" + reconstructed, image_id="img_006")
    assert len(draft.blocks) == 2
    assert draft.blocks[0].label == "27"
    assert "\uf8eb" not in draft.blocks[0].text
    assert draft.blocks[1].label == "28"
    assert draft.blocks[1].has_figure is True
    assert any("矩阵" in w for w in draft.blocks[1].warnings)


def test_reconstruct_visual_rows_shared_inline_matrix_reordering_for_rapidocr() -> None:
    def _box(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    records = [
        (_box(60, 500, 420, 524), "D. 全部8 个Warp 均不发生发散", 0.99),
        (_box(480, 540, 560, 564), "1 5", 0.99),
        (_box(60, 574, 240, 598), "28. 已知矩阵 A =", 0.99),
        (_box(260, 574, 340, 598), "2 -1 3", 0.99),
        (_box(360, 574, 460, 598), "与 B =", 0.99),
        (_box(480, 574, 580, 598), "-3 2", 0.99),
        (_box(260, 606, 560, 630), "4 0 -2  4 -1", 0.99),
        (_box(60, 646, 220, 670), "A. 11", 0.99),
        (_box(60, 676, 220, 700), "B. 17", 0.99),
        (_box(60, 706, 220, 730), "C. 19", 0.99),
        (_box(60, 736, 220, 760), "D. 22", 0.99),
    ]
    reconstructed = reconstruct_lines_from_boxes(records)
    idx_d = reconstructed.index("D. 全部8 个Warp")
    idx_28 = reconstructed.index("28. 已知矩阵 A =")
    idx_upper = reconstructed.index("1 5")
    assert idx_d < idx_28 < idx_upper

    draft = split_page_text("27. 前一题？\nA. 1\nB. 2\nC. 3\n" + reconstructed, image_id="img_006")
    assert len(draft.blocks) == 2
    assert draft.blocks[0].label == "27"
    assert "1 5" not in draft.blocks[0].text
    assert draft.blocks[1].label == "28"
    assert "1 5" in draft.blocks[1].text
    assert draft.blocks[1].has_figure is True
    assert any("矩阵" in w for w in draft.blocks[1].warnings)

    # Direct public API check for VisualLine & reconstruct_visual_rows.
    direct = reconstruct_visual_rows(
        [
            VisualLine(10, 10, 100, 30, "hello"),
            VisualLine(105, 10, 180, 30, "world"),
        ],
        min_line_tol=6.0,
        line_tol_ratio=0.55,
        min_char_w=4.0,
        allow_tight_join=False,
    )
    assert direct == "hello world"


def test_has_math_matrix_cue_covers_rapidocr_matrices_and_clears_on_latex() -> None:
    q28_rapid = """\
28. 已知矩阵 A = 2 -1 3 与B= -3 1 2 5 ，计算矩阵乘积 P = AB。元素 P0,0 与 P1,1 的精确值分别为（ ）。
           4 0 -2  4 -1
A. P0,0 = 11, P1,1 = 22
B. P0,0 = 17, P1,1 = 18
C. P0,0 = 17, P1,1 = 22
D. P0,0 = 17, P1,1 = 22
"""
    q35_rapid = """\
35. 将上述补零边界卷积思想推广至二维3×3卷积（不翻转掩码)，已知4×4输入矩阵I与3×3掩码K为：
                0 2 3 2  0 1
                I = 2  0 1  K= 1 2
                1 0 2 3  0 1 0
则输出矩阵元素O[0][1]与O[1][2]的精确数值分别为（ ）。
A. 5, 9
B. 6, 8
C. 6, 9
D. 6, 7
"""
    q_en = "1. Given matrix A = 1 2\n3 4\nFind det(A).\nA. -2\nB. 2\nC. 0\nD. 1"

    for sample in (q28_rapid, q35_rapid, q_en):
        assert has_math_matrix_cue(sample) is True
        draft = split_page_text(sample, image_id="img_m")
        assert len(draft.blocks) == 1
        assert draft.blocks[0].has_figure is True
        assert any("矩阵" in w for w in draft.blocks[0].warnings)

    # Ordinary 1D array, dimension specs, and scalar equations must not false-positive.
    q34_ordinary = """\
34. 设一维输入数组前 8 项为 N[0..7] = {1, 2, 3, 4, 5, 6, 7, 8} (Width = 8)，卷积掩码为 M = {1, 2, 3, 2, 1}。
A. P[1] = 18, P[3] = 36
B. P[1] = 17, P[3] = 36
C. P[1] = 18, P[3] = 27
D. P[1] = 10, P[3] = 36
"""
    q22_dims = """\
22. 在给定调用参数（M = 50, K = 40, N = 35）下，启动网格维度与不写回有效输出矩阵P的无效线程数为（ ）。
A. (4, 3, 1), 1322
B. (3, 4, 1), 1750
C. (3, 3, 1), 554
D. (3, 4, 1), 1322
"""
    assert has_math_matrix_cue(q34_ordinary) is False
    assert has_math_matrix_cue(q22_dims) is False

    # Rewriting to standard LaTeX matrix environments clears the matrix cue and warning.
    for env in ("pmatrix", "bmatrix", "vmatrix", "matrix", "array"):
        latex_q28 = (
            f"28. 已知矩阵 $A = \\begin{{{env}}} 2 & -1 & 3 \\\\ 4 & 0 & -2 \\end{{{env}}}$，"
            "计算矩阵乘积。\nA. 11\nB. 17\nC. 19\nD. 22"
        )
        assert has_math_matrix_cue(latex_q28) is False
        assert validate_question_block(latex_q28) == []


def test_question_warning_reconciliation_respects_expected_type() -> None:
    open_text = "1. 请证明该结论。"
    missing = "未检测到完整选择题选项（A/B/...），可能跨页截断或需人工补充"
    specific = "题目选项不完整（可能跨页截断），请与下一页页首合并"
    structural = "页尾题目不完整（可能跨页截断），请与下一页页首合并"
    existing = [missing, specific, structural, "CUSTOM_WARNING"]

    assert validate_question_block(open_text, expect_choice=False) == []
    assert validate_question_block(open_text, expect_choice=True) == [missing]
    assert reconcile_question_warnings(open_text, existing, expect_choice=False) == [
        structural,
        "CUSTOM_WARNING",
    ]

    choice_warnings = reconcile_question_warnings(open_text, existing, expect_choice=True)
    assert structural in choice_warnings
    assert "CUSTOM_WARNING" in choice_warnings
    assert specific in choice_warnings
    assert missing not in choice_warnings
    assert len(choice_warnings) == len(set(choice_warnings))
    assert reconcile_question_warnings(open_text, choice_warnings, expect_choice=True) == choice_warnings

    complete = "1. 哪项正确？\nA. 一\nB. 二\nC. 三\nD. 四"
    assert reconcile_question_warnings(complete, existing, expect_choice=True) == [structural, "CUSTOM_WARNING"]
    two_options = "1. 哪项正确？\nA. 对\nB. 错"
    few = validate_question_block(two_options, expect_choice=False)
    assert len(few) == 1 and "仅检测到 2 个选项" in few[0]

    matrix_text = "1. 请推导矩阵结果：\n 1 2 "
    matrix_warnings = reconcile_question_warnings(matrix_text, [missing], expect_choice=False)
    assert len(matrix_warnings) == 1 and "矩阵" in matrix_warnings[0]
    assert reconcile_question_warnings("", existing, expect_choice=True) == []


def test_margin_bleed_footer_option_whitespace_and_section_label() -> None:
    # Simulate img_013 / img_024 real RapidOCR coordinates with left/right margin bleed.
    boxes_13 = [
        ([[0, 103], [41, 103], [41, 183], [0, 183]], "数。", 1.0),
        ([[156, 98], [971, 98], [971, 190], [156, 190]], "22. 把 PITCH 改为 33 能缓解冲突的原因？", 0.95),
        ([[206, 186], [657, 186], [657, 246], [206, 246]], "(A) 合并读取", 0.97),
        ([[203, 259], [900, 259], [900, 317], [203, 317]], "(B) 改变 bank 映射", 0.97),
        ([[201, 330], [482, 330], [482, 381], [201, 381]], "(C) 线程数减半", 0.99),
        ([[201, 403], [491, 403], [491, 453], [201, 453]], "(D) 同步 grid", 0.99),
        ([[554, 2312], [707, 2312], [707, 2361], [554, 2361]], "共 26 页", 0.9),
        ([[831, 2312], [981, 2312], [981, 2361], [831, 2361]], "第 13 页", 0.92),
    ]
    diag: dict = {}
    text = reconstruct_lines_from_boxes(boxes_13, page_size=(1799, 2560), diagnostics=diag)
    assert "数。" in diag.get("dropped_margin_boxes", [])
    assert not text.startswith("数。")
    draft = split_page_text(text, image_id="img_013", backend="cpu")
    assert len(draft.blocks) == 1
    blk = draft.blocks[0]
    assert blk.kind == "question"
    assert blk.label == "22"
    assert "共 26 页" not in blk.text
    for ln in blk.text.splitlines():
        if "(A)" in ln or "(B)" in ln or "(C)" in ln or "(D)" in ln:
            assert ln == ln.lstrip(), f"Unexpected leading whitespace: {ln!r}"

    # Simulate img_024 right-edge bleed X and 49.
    boxes_24 = [
        ([[1727, 9], [1766, 9], [1766, 54], [1727, 54]], "X", 0.92),
        ([[1756, 92], [1814, 92], [1814, 168], [1756, 168]], "49.", 0.70),
        ([[171, 213], [1400, 213], [1400, 267], [171, 267]], "44. 该控制流图中共有多少条边？", 1.0),
        ([[222, 359], [321, 359], [321, 410], [222, 410]], "(A) 7", 0.97),
        ([[222, 430], [322, 430], [322, 483], [222, 483]], "(B) 8", 0.95),
        ([[222, 501], [321, 501], [321, 552], [222, 552]], "(C) 9", 0.96),
        ([[222, 572], [334, 572], [334, 622], [222, 622]], "(D) 10", 0.98),
    ]
    diag2: dict = {}
    text2 = reconstruct_lines_from_boxes(boxes_24, page_size=(1815, 2560), diagnostics=diag2)
    assert set(diag2.get("dropped_margin_boxes", [])) >= {"X", "49."}
    draft2 = split_page_text(text2, image_id="img_024", backend="cpu")
    assert len(draft2.blocks) == 1
    assert draft2.blocks[0].label == "44"

    # Section heading directly above numbered question (img_025 / img_026).
    sec_raw = (
        "出边与\n"
        "       十二、AI Coding 编程工具\n"
        "     49. 【多选】关于 AI Coding 工具，正确的有哪些？\n"
        "      (A) 选项一\n"
        "      (B) 选项二\n"
        "      (C) 选项三\n"
        "      (D) 选项四\n"
        "                共 26页  第 25页"
    )
    sec_draft = split_page_text(sec_raw, image_id="img_025", backend="cpu")
    assert len(sec_draft.blocks) == 1
    sblk = sec_draft.blocks[0]
    assert sblk.label == "49"
    assert "出边与" not in sblk.text
    assert "共 26页" not in sblk.text
    for ln in sblk.text.splitlines():
        if ln.strip():
            assert ln == ln.lstrip(), f"Unexpected leading whitespace: {ln!r}"


def test_rapidocr_backend_initializes_with_slow_det_score_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    v3_calls: list[tuple[tuple, dict]] = []

    class _FakeV3RapidOCR:
        def __init__(self, *args, **kwargs):
            v3_calls.append((args, kwargs))

    fake_v3_mod = types.ModuleType("rapidocr")
    fake_v3_mod.RapidOCR = _FakeV3RapidOCR  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rapidocr", fake_v3_mod)

    backend_v3 = RapidOcrBackend()
    eng_v3 = backend_v3._get_engine()
    assert isinstance(eng_v3, _FakeV3RapidOCR)
    assert v3_calls == [
        ((), {"params": {"Global.use_cls": False, "Det.score_mode": "slow"}})
    ]

    # Legacy rapidocr_onnxruntime: supports use_cls + det_score_mode directly.
    legacy_calls: list[tuple[tuple, dict]] = []

    class _FakeLegacyRapidOCR:
        def __init__(self, *args, **kwargs):
            legacy_calls.append((args, kwargs))

    fake_legacy_mod = types.ModuleType("rapidocr_onnxruntime")
    fake_legacy_mod.RapidOCR = _FakeLegacyRapidOCR  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rapidocr", None)
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", fake_legacy_mod)

    backend_legacy = RapidOcrBackend()
    eng_legacy = backend_legacy._get_engine()
    assert isinstance(eng_legacy, _FakeLegacyRapidOCR)
    assert legacy_calls == [((), {"use_cls": False, "det_score_mode": "slow"})]

    # Legacy rapidocr_onnxruntime fallback: rejects det_score_mode -> falls back to use_cls=False.
    fallback_calls: list[tuple[tuple, dict]] = []

    class _FakeLegacyNoScoreMode:
        def __init__(self, *args, **kwargs):
            fallback_calls.append((args, kwargs))
            if "det_score_mode" in kwargs:
                raise TypeError("unexpected keyword argument 'det_score_mode'")

    fake_legacy_mod.RapidOCR = _FakeLegacyNoScoreMode  # type: ignore[attr-defined]
    backend_fb = RapidOcrBackend()
    eng_fb = backend_fb._get_engine()
    assert isinstance(eng_fb, _FakeLegacyNoScoreMode)
    assert fallback_calls == [
        ((), {"use_cls": False, "det_score_mode": "slow"}),
        ((), {"use_cls": False}),
    ]

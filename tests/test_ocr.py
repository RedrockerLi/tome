"""Unit tests for pluggable OCR backends, preprocessing, and generic rule splitter."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from PIL import Image

from tome.config import VlmOcrConfig
from tome.ocr import (
    RapidOcrBackend,
    VlmOcrBackend,
    extract_context_scope,
    has_section_break,
    parse_vlm_structured_response,
    prepare_image,
    reconstruct_lines_from_boxes,
    split_page_text,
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
        VlmOcrConfig(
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

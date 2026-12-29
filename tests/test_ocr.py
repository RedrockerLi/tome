"""Unit tests for pluggable OCR backends, preprocessing, and generic rule splitter."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from PIL import Image

from tome.config import GlobalConfig, LLMProfileConfig
from tome.ocr import (
    RapidOcrBackend,
    VlmOcrBackend,
    ensure_cpu_ocr_installed,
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

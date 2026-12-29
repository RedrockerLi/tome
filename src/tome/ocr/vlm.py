"""Local or remote OpenAI-compatible Vision LLM OCR backend with structured block extraction."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlsplit

import httpx

from tome.config import VlmOcrConfig
from tome.llm.client import extract_think_blocks

from .base import DraftBlock, OcrError, PageDraft
from .preprocess import prepare_image
from .splitter import (
    apply_ocr_replacements,
    extract_context_scope,
    extract_question_label,
    has_section_break,
    split_page_text,
    validate_question_block,
)

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

_VLM_SYSTEM_PROMPT = (
    "你是一个高精度试卷 OCR 与版面结构化转录器。你的唯一任务是逐字还原图片中的文字、代码、公式和选项，并按阅读顺序切分为区块。\n"
    "严格要求：\n"
    "1. 只转录原图内容，绝不解题、绝不给出答案、绝不改写或补全原图未出现的文字。\n"
    "2. 完整保留代码缩进、大小写、运算符、下标、标点、数学符号和选项字母（A/B/C/D 等）。\n"
    "3. 仅输出一个 JSON 对象，格式如下：\n"
    '{"blocks": [\n'
    '  {"kind": "context", "label": "材料标识(可空)", "text": "完整原文", "question_range": [起始题号, 结束题号]或null, "question_count": 题数或null},\n'
    '  {"kind": "question", "label": "题号(可空)", "text": "完整题干与选项", "uses_context": "current" | "previous" | "none"}\n'
    "]}\n"
    "4. 分类与绑定标注规则：\n"
    '   - "context"：供多道选择题共用的公共背景材料、代码段、参数说明或表格；若图中有题号范围提示（如“回答第9-13题”“Questions 9 to 13”）或题数提示（如“回答以下3题”），填入 question_range 或 question_count。\n'
    '   - "question"：单道题目（含题干与选项；仅服务于本题的简短代码保留在本题内；跨页残缺题按原样输出）。\n'
    '   - "uses_context"：\n'
    '       * "current"：依赖本页上方出现的共享材料/代码（注意：即使题干简短未复述函数名，但明显依赖上文参数/代码才能作答的连续小题，也必须标 "current"）。\n'
    '       * "previous"：位于页首且明显承接上一页共享材料/代码的连续小题。\n'
    '       * "none"：题干完整自洽的独立概念题，或位于新大题/新分节标题之后、不依赖前文共享材料的题目。\n'
    "5. 不要输出 JSON 之外的任何说明文字。"
)


def _normalize_base_url(raw: str) -> str:
    base = str(raw or "").strip().rstrip("/")
    for suffix in ("/chat/completions", "/models"):
        if base.endswith(suffix):
            base = base[: -len(suffix)].rstrip("/")
            break
    if not base.startswith(("http://", "https://")):
        raise OcrError(f"无效的 VLM OCR base_url: {raw!r}")
    return base


def _is_loopback(url: str) -> bool:
    host = (urlsplit(url).hostname or "").strip().lower()
    return host in _LOOPBACK_HOSTS or host.endswith(".localhost")


def _extract_json_object(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if not s:
        return None
    for candidate in (s,):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    m = _JSON_FENCE_RE.search(s)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(s[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def parse_vlm_structured_response(
    raw_response: str,
    *,
    image_id: str,
    replacements: Sequence[tuple[str, str]] | None = None,
    extra_warnings: Sequence[str] | None = None,
) -> PageDraft:
    """Parse VLM JSON block output; fall back to rule-based splitter if JSON is invalid."""
    clean_content, _ = extract_think_blocks(raw_response or "", allow_unclosed=True)
    clean_content = clean_content.strip()
    warnings = [str(w) for w in (extra_warnings or []) if str(w).strip()]

    payload = _extract_json_object(clean_content)
    raw_blocks = payload.get("blocks") if isinstance(payload, dict) else None
    if isinstance(raw_blocks, list) and raw_blocks:
        blocks: list[DraftBlock] = []
        raw_parts: list[str] = []
        for entry in raw_blocks:
            if not isinstance(entry, dict):
                continue
            raw_kind = str(entry.get("kind") or "question").strip().lower()
            kind = "context" if raw_kind in ("context", "material", "passage", "code") else "question"
            text = apply_ocr_replacements(str(entry.get("text") or ""), replacements).strip()
            if not text:
                continue
            label = str(entry.get("label") or "").strip()
            if kind == "context":
                scope_range: tuple[int, int] | None = None
                raw_range = entry.get("question_range")
                if isinstance(raw_range, (list, tuple)) and len(raw_range) == 2:
                    try:
                        s, e = int(raw_range[0]), int(raw_range[1])
                        if 1 <= s <= e and (e - s) <= 50:
                            scope_range = (s, e)
                    except (TypeError, ValueError):
                        pass
                scope_count: int | None = None
                raw_cnt = entry.get("question_count")
                if raw_cnt is not None:
                    try:
                        val = int(raw_cnt)
                        if 1 <= val <= 30:
                            scope_count = val
                    except (TypeError, ValueError):
                        pass
                if scope_range is None or scope_count is None:
                    inferred_range, inferred_cnt = extract_context_scope(f"{label}\n{text}")
                    scope_range = scope_range or inferred_range
                    scope_count = scope_count or inferred_cnt
                blocks.append(
                    DraftBlock(
                        kind="context",
                        text=text,
                        label=label,
                        scope_range=scope_range,
                        scope_count=scope_count,
                        breaks_context=has_section_break(f"{label}\n{text}"),
                    )
                )
            else:
                if not label:
                    label = extract_question_label(text)
                b_warnings = validate_question_block(text)
                raw_use = str(entry.get("uses_context") or "auto").strip().lower()
                if raw_use not in ("current", "previous", "none", "auto"):
                    raw_use = "auto"
                breaks = has_section_break(text)
                if breaks and raw_use == "auto":
                    raw_use = "none"
                blocks.append(
                    DraftBlock(
                        kind="question",
                        text=text,
                        label=label,
                        warnings=b_warnings,
                        uses_context=raw_use,  # type: ignore[arg-type]
                        breaks_context=breaks,
                    )
                )
            raw_parts.append(text)
        if blocks:
            return PageDraft(
                image_id=image_id,
                raw_text="\n\n".join(raw_parts),
                blocks=blocks,
                backend="vlm",
                parser="vlm_json",
                warnings=warnings,
            )

    # Graceful fallback: strip possible code fences and run generic rule splitter.
    fallback_text = re.sub(r"^```[a-zA-Z0-9_-]*\s*|\s*```$", "", clean_content).strip()
    warnings.append("VLM 未返回标准 JSON 结构，已自动回退到通用规则拆分。")
    return split_page_text(
        fallback_text,
        image_id=image_id,
        backend="vlm",
        parser="vlm_fallback_rules",
        replacements=replacements,
        extra_warnings=warnings,
    )


class VlmOcrBackend:
    """OpenAI-compatible Vision LLM OCR backend."""

    name = "vlm"

    def __init__(
        self,
        cfg: VlmOcrConfig,
        *,
        max_image_side: int = 2048,
        replacements: Sequence[tuple[str, str]] | None = None,
        exclusive_gpu: bool = True,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.cfg = cfg
        self.max_image_side = max_image_side
        self.replacements = list(replacements or [])
        self.service_name = cfg.service
        self.exclusive_gpu = exclusive_gpu
        self._base_url = _normalize_base_url(cfg.base_url)
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(
            timeout=httpx.Timeout(cfg.timeout_sec, connect=15.0),
            trust_env=not _is_loopback(self._base_url),
        )

    def recognize(self, image_path: Path, *, image_id: str) -> PageDraft:
        if not self.cfg.model:
            raise OcrError("VLM OCR 未配置 model，请在 config.yaml 的 ocr.vlm.model 中设置。")
        prepared = prepare_image(image_path, max_side=self.max_image_side, prefer_jpeg=True)
        b64 = base64.b64encode(prepared.data).decode("ascii")
        data_url = f"data:{prepared.mime_type};base64,{b64}"

        body: dict[str, Any] = {
            "model": self.cfg.model,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "messages": [
                {"role": "system", "content": _VLM_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "请完整转录这张试卷页面，并按 JSON blocks 格式划分共享材料与独立题目。",
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": data_url},
                        },
                    ],
                },
            ],
        }
        if self.cfg.extra_body:
            body.update(self.cfg.extra_body)

        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"

        try:
            resp = self._http.post(
                f"{self._base_url}/chat/completions",
                headers=headers,
                json=body,
            )
        except httpx.HTTPError as exc:
            raise OcrError(f"VLM OCR 请求失败 ({self._base_url}): {exc}") from exc

        if resp.status_code >= 400:
            snippet = " ".join(resp.text.split())[:300]
            raise OcrError(f"VLM OCR 接口返回 HTTP {resp.status_code}: {snippet}")

        try:
            data = resp.json()
        except ValueError as exc:
            raise OcrError(f"VLM OCR 返回非 JSON 响应: {exc}") from exc

        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise OcrError("VLM OCR 响应缺少 choices 字段。")
        msg = choices[0].get("message") or {}
        content = msg.get("content", "")
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict)
            )
        return parse_vlm_structured_response(
            str(content or ""),
            image_id=image_id,
            replacements=self.replacements,
            extra_warnings=prepared.warnings,
        )

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

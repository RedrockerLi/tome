"""Local or remote OpenAI-compatible Vision LLM OCR backend with structured block extraction and crop OCR."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlsplit

import httpx

from tome.config import LLMProfileConfig
from tome.llm.client import extract_think_blocks

from .base import DraftBlock, OcrError, PageDraft
from .preprocess import prepare_image
from .splitter import (
    apply_ocr_replacements,
    extract_context_scope,
    extract_question_label,
    has_figure_cue,
    has_section_break,
    looks_like_global_instructions,
    split_page_text,
    validate_question_block,
)

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

_VLM_SYSTEM_PROMPT = (
    "你是一个高精度试卷 OCR 与版面结构化转录器。你的唯一任务是逐字还原图片中的文字、代码、公式和选项，并按阅读顺序切分为区块。\n"
    "严格要求：\n"
    "1. 只转录原图正文，绝不解题、绝不给出答案、绝不改写或省略任何选项；忽略重复的页眉（如试卷标题栏）与页脚（如“第 X 页 / 共 Y 页”）。\n"
    "2. 每道选择题的 text 字段必须同时包含完整题干和全部选项（A. / B. / C. / D. ...），严禁只抄题干而漏掉选项。\n"
    "3. 完整保留代码缩进、大小写、运算符、下标、标点、数学矩阵/公式和选项字母。\n"
    "4. 仅输出一个 JSON 对象，格式如下：\n"
    '{"blocks": [\n'
    '  {"kind": "context", "label": "材料标识(可空)", "text": "完整原文", "question_range": [起始题号, 结束题号]或null, "question_count": 题数或null, "is_global": false, "has_figure": false},\n'
    '  {"kind": "question", "label": "题号(可空)", "text": "完整题干与全部选项", "uses_context": "current" | "previous" | "none", "has_figure": false}\n'
    "]}\n"
    "5. 分类与绑定标注规则：\n"
    '   - "context"：供多道选择题共用的公共背景材料、代码段、流程图/控制流图或考生须知；若为全卷通用的“考生须知/常量约定”，置 "is_global": true；若包含图示/表格，在 text 中客观描述图结构并置 "has_figure": true。\n'
    '   - "question"：单道题目（含题干与全部选项；仅服务于本题的简短代码保留在本题内；跨页残缺题按原样输出）。\n'
    '   - "uses_context"：\n'
    '       * "current"：依赖本页上方出现的共享材料/代码。\n'
    '       * "previous"：位于页首且明显承接上一页共享材料/代码的连续小题。\n'
    '       * "none"：题干完整自洽的独立题，或位于新大题/新分节标题之后、不依赖前文共享材料的题目。\n'
    "6. 不要输出 JSON 之外的任何说明文字。"
)

_CROP_SYSTEM_PROMPT = (
    "你是一个高精度试卷局部区域 OCR 转录器。请严格逐字转录用户裁剪的这张试卷局部截图中的全部内容：\n"
    "1. 只转录原图内容，绝不解题、绝不给出答案、绝不添加多余说明。\n"
    "2. 若为代码，严格保留每一行的缩进、变量名、运算符、分号与注释（不要保留左侧印刷行号，除非代码本身引用行号）。\n"
    "3. 若为数学公式或矩阵，使用清晰的 LaTeX（如 \\begin{pmatrix}...\\end{pmatrix}）准确还原所有元素与正负号。\n"
    "4. 若为流程图、控制流图、电路图或表格，先抄录图中文字，再用简洁准确的结构化列表列出节点、有向边/连线或表格单元格。\n"
    "5. 若为选择题，完整保留题干与 A/B/C/D 全部选项。"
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


def _extract_text_part(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, list):
        return "".join(str(part.get("text", "")) for part in raw if isinstance(part, dict))
    return str(raw)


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
            has_fig = bool(entry.get("has_figure", False))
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
                is_glob = bool(entry.get("is_global", False)) or looks_like_global_instructions(
                    f"{label}\n{text}"
                )
                fig = (not is_glob) and (has_fig or has_figure_cue(text))
                ctx_warns = (
                    ["本材料含图示/图表，建议在右侧「原图对照」框选原图附加给模型查看"]
                    if fig
                    else []
                )
                blocks.append(
                    DraftBlock(
                        kind="context",
                        text=text,
                        label=label,
                        warnings=ctx_warns,
                        scope_range=scope_range,
                        scope_count=scope_count,
                        breaks_context=has_section_break(f"{label}\n{text}"),
                        is_global=is_glob,
                        has_figure=fig,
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
                        has_figure=has_fig or has_figure_cue(text),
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
    """OpenAI-compatible Vision LLM OCR backend supporting full-page and cropped-region OCR."""

    name = "vlm"

    def __init__(
        self,
        cfg: LLMProfileConfig,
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

    def _post_chat_text(self, body: dict[str, Any], *, stream: bool = True) -> str:
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"

        req_body = dict(body)
        if stream:
            req_body["stream"] = True
            headers["Accept"] = "text/event-stream"
        else:
            req_body["stream"] = False
            headers["Accept"] = "application/json"

        url = f"{self._base_url}/chat/completions"
        if not stream:
            try:
                resp = self._http.post(url, headers=headers, json=req_body)
            except httpx.HTTPError as exc:
                raise OcrError(f"VLM OCR 请求失败 ({self._base_url}): {exc}") from exc
            if resp.status_code >= 400:
                snippet = " ".join(resp.text.split())[:300]
                raise OcrError(f"VLM OCR 接口返回 HTTP {resp.status_code}: {snippet}")
            try:
                data = resp.json()
            except ValueError as exc:
                raise OcrError(f"VLM OCR 返回非 JSON 响应: {exc}") from exc
            return self._extract_sync_content(data)

        # Streaming mode avoids client read-timeout during long local VLM generations,
        # while seamlessly handling JSON responses (e.g. mock transports or non-streaming proxies).
        content_parts: list[str] = []
        try:
            with self._http.stream("POST", url, headers=headers, json=req_body) as resp:
                if resp.status_code >= 400:
                    resp.read()
                    snippet = " ".join(resp.text.split())[:300]
                    raise OcrError(f"VLM OCR 接口返回 HTTP {resp.status_code}: {snippet}")
                ctype = resp.headers.get("content-type", "").lower()
                if "application/json" in ctype and "text/event-stream" not in ctype:
                    resp.read()
                    try:
                        data = resp.json()
                    except ValueError as exc:
                        raise OcrError(f"VLM OCR 返回非 JSON 响应: {exc}") from exc
                    return self._extract_sync_content(data)
                for raw_line in resp.iter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    payload_str = line[5:].strip()
                    if payload_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload_str)
                    except ValueError:
                        continue
                    if not isinstance(chunk, dict):
                        continue
                    if chunk.get("error"):
                        raise OcrError(f"VLM OCR 流式返回错误: {chunk['error']}")
                    choices = chunk.get("choices") or []
                    if not choices or not isinstance(choices[0], dict):
                        continue
                    delta = choices[0].get("delta") or {}
                    piece = _extract_text_part(delta.get("content"))
                    if piece:
                        content_parts.append(piece)
        except OcrError:
            raise
        except httpx.HTTPError as exc:
            raise OcrError(f"VLM OCR 请求失败 ({self._base_url}): {exc}") from exc

        return "".join(content_parts)

    @staticmethod
    def _extract_sync_content(data: Any) -> str:
        if not isinstance(data, dict):
            raise OcrError("VLM OCR 返回格式异常。")
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise OcrError("VLM OCR 响应缺少 choices 字段。")
        msg = choices[0].get("message") or {}
        return _extract_text_part(msg.get("content"))

    def recognize(self, image_path: Path, *, image_id: str) -> PageDraft:
        if not self.cfg.model:
            raise OcrError("VLM OCR 未配置 model，请在模型配置中设置多模态模型 (models.vision)。")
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
                            "text": "请完整转录这张试卷页面，并按 JSON blocks 格式划分共享材料与独立题目（切勿漏掉选项 A/B/C/D）。",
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

        content = self._post_chat_text(body, stream=True)
        return parse_vlm_structured_response(
            content,
            image_id=image_id,
            replacements=self.replacements,
            extra_warnings=prepared.warnings,
        )

    def recognize_crop(self, image_path: Path, *, hint: str = "") -> str:
        """Fast focused transcription of a user-cropped exam region (code, matrix, diagram, question)."""
        if not self.cfg.model:
            raise OcrError("VLM OCR 未配置 model，请在模型配置中设置多模态模型 (models.vision)。")
        prepared = prepare_image(image_path, max_side=min(1536, self.max_image_side), prefer_jpeg=True)
        b64 = base64.b64encode(prepared.data).decode("ascii")
        data_url = f"data:{prepared.mime_type};base64,{b64}"

        user_prompt = "请逐字精准转录这张局部截图中的内容："
        if hint.strip():
            user_prompt = f"{user_prompt}（区域说明：{hint.strip()}）"

        body: dict[str, Any] = {
            "model": self.cfg.model,
            "temperature": 0.0,
            "max_tokens": min(4096, self.cfg.max_tokens),
            "messages": [
                {"role": "system", "content": _CROP_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
        }
        # Disable long thinking for focused single-crop transcription unless explicitly configured.
        extra = dict(self.cfg.extra_body or {})
        ctk = dict(extra.get("chat_template_kwargs") or {}) if isinstance(extra.get("chat_template_kwargs"), dict) else {}
        ctk.setdefault("enable_thinking", False)
        extra["chat_template_kwargs"] = ctk
        body.update(extra)

        raw = self._post_chat_text(body, stream=True)
        clean, _ = extract_think_blocks(raw, allow_unclosed=True)
        clean = apply_ocr_replacements(clean.strip(), self.replacements)
        return clean.strip()

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

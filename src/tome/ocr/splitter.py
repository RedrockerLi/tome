"""Domain-agnostic rule-based splitter turning page OCR text into Context/Question drafts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from tome.question import parse_question

from .base import DraftBlock, PageDraft

_OPT_LINE_RE = re.compile(
    r"^[ \t]*(?:\(([A-Ha-h])\)|\[([A-Ha-h])\]|([A-Ha-h])[.、:：．)\]])[ \t]+"
)
_INLINE_OPT_RE = re.compile(
    r"(?:^|(?<=[\s?:;。！？]))(?:\(([A-Ha-h])\)|\[([A-Ha-h])\]|([A-Ha-h])[.、:：．)\]])[ \t]+"
)
_QUESTION_LABEL_RE = re.compile(
    r"^\s*(?:第\s*(\d+(?:\.\d+)?)\s*题|([A-Za-z]?\d+(?:\.\d+)?)\s*[.、．:：)）]|[（(\[【]\s*(\d+(?:\.\d+)?)\s*[）)\]】])"
)
_CODE_FENCE_RE = re.compile(r"^\s*```")
_CODE_LINE_HINT_RE = re.compile(
    r"^\s*(?:#include\b|import\s+\w|from\s+\w+\s+import\b|def\s+\w+|class\s+\w+|"
    r"struct\s+\w+|void\s+\w+|int\s+\w+|float\s+\w+|double\s+\w+|@\w+|"
    r"for\s*\(|while\s*\(|if\s*\(|else\b|return\b|[{}];?\s*$)"
)
_QUESTION_CUE_RE = re.compile(r"[？?]|下列|以下|哪一?项|哪[些个种]|是多少|应为|正确的是|错误的是|which\b|what\b|how\s+many\b", re.IGNORECASE)

_RANGE_PATTERNS = (
    re.compile(r"(?:第\s*)?(\d{1,3})\s*[-~～–—至到]\s*(\d{1,3})\s*题"),
    re.compile(r"回答\s*第?\s*(\d{1,3})\s*[-~～–—至到]\s*(\d{1,3})(?:\s*小题|\s*题|\b)"),
    re.compile(
        r"\b(?:questions?|items?|problems?)\s+(\d{1,3})\s*(?:[-~–—]|to|through)\s*(\d{1,3})\b",
        re.IGNORECASE,
    ),
    re.compile(r"^\s*#{1,4}\s*(\d{1,3})\s*[-~～–—]\s*(\d{1,3})(?:\s|$)", re.MULTILINE),
    re.compile(r"[（(\[【]\s*第?\s*(\d{1,3})\s*[-~～–—至到]\s*(\d{1,3})\s*题?[）)\]】]"),
)
_COUNT_PATTERNS = (
    re.compile(r"(?:以下|下列|下面|后面|接下来)\s*(\d{1,2})\s*(?:道|个)?\s*(?:小题|选择题|题)"),
    re.compile(r"\b(?:next|following)\s+(\d{1,2})\s+questions?\b", re.IGNORECASE),
)
_SECTION_BREAK_RE = re.compile(
    r"^\s*(?:"
    r"[一二三四五六七八九十]+[、.．]\s*\S|"
    r"第[一二三四五六七八九十\d]+[大部节章]\s*|"
    r"(?:Part|Section)\s+[A-Z0-9IVX]+(?:[.:：\s]|$)|"
    r"#{2,3}\s+\S"
    r")",
    re.IGNORECASE | re.MULTILINE,
)
_PURE_INT_LABEL_RE = re.compile(r"^\s*[Qq第]?\s*(\d{1,4})\s*题?\s*$")


def extract_numeric_label(label: str) -> int | None:
    """Extract an integer question number when the label represents a flat question number."""
    m = _PURE_INT_LABEL_RE.match(label or "")
    if not m:
        return None
    return int(m.group(1))


def extract_context_scope(text: str) -> tuple[tuple[int, int] | None, int | None]:
    """Detect explicit question-number range (start, end) or question count from material text."""
    raw = text or ""
    scope_range: tuple[int, int] | None = None
    for pat in _RANGE_PATTERNS:
        m = pat.search(raw)
        if not m:
            continue
        start, end = int(m.group(1)), int(m.group(2))
        if 1 <= start <= end and (end - start) <= 50:
            scope_range = (start, end)
            break

    scope_count: int | None = None
    for pat in _COUNT_PATTERNS:
        m = pat.search(raw)
        if not m:
            continue
        cnt = int(m.group(1))
        if 1 <= cnt <= 30:
            scope_count = cnt
            break

    return scope_range, scope_count


def has_section_break(text: str) -> bool:
    """Return True if text contains a major section/part heading that resets prior shared context."""
    return bool(_SECTION_BREAK_RE.search(text or ""))


def apply_ocr_replacements(
    text: str,
    replacements: Sequence[tuple[str, str]] | None = None,
) -> str:
    out = text or ""
    if not replacements:
        return out
    for src, dst in replacements:
        if src:
            out = out.replace(src, dst)
    return out


def extract_question_label(text: str) -> str:
    first_line = next((ln.strip() for ln in (text or "").splitlines() if ln.strip()), "")
    m = _QUESTION_LABEL_RE.match(first_line)
    if not m:
        return ""
    return (m.group(1) or m.group(2) or m.group(3) or "").strip()


def validate_question_block(text: str) -> list[str]:
    """Return non-fatal UI warnings for a question draft block."""
    warnings: list[str] = []
    parsed = parse_question(text)
    if not parsed.is_choice:
        warnings.append("未检测到完整选择题选项（A/B/...），可能跨页截断或需人工补充")
    elif len(parsed.options) < 3:
        warnings.append(f"仅检测到 {len(parsed.options)} 个选项（{parsed.labels}），请核对是否漏识别")
    return warnings


@dataclass
class _OptionGroup:
    start_line: int
    end_line: int  # exclusive
    letters: list[str]


def _line_option_letters(line: str) -> list[str]:
    m = _OPT_LINE_RE.match(line)
    if m:
        first = (m.group(1) or m.group(2) or m.group(3)).upper()
        # Check if multiple options sit inline on the same row (e.g. "A. 1   B. 2   C. 3   D. 4")
        inline = [
            (im.group(1) or im.group(2) or im.group(3)).upper()
            for im in _INLINE_OPT_RE.finditer(line)
        ]
        if len(inline) >= 2 and inline[0] == first:
            return inline
        return [first]
    return []


def _find_option_groups(lines: list[str]) -> list[_OptionGroup]:
    """Locate sequential A..H option blocks across page lines."""
    groups: list[_OptionGroup] = []
    in_fence = False
    cur_start: int | None = None
    cur_letters: list[str] = []
    cur_last_opt_line: int = -1

    def _flush(end_idx: int) -> None:
        nonlocal cur_start, cur_letters, cur_last_opt_line
        if cur_start is not None and len(cur_letters) >= 2 and cur_letters[0] == "A":
            groups.append(_OptionGroup(cur_start, end_idx, list(cur_letters)))
        cur_start = None
        cur_letters = []
        cur_last_opt_line = -1

    for idx, line in enumerate(lines):
        if _CODE_FENCE_RE.match(line):
            in_fence = not in_fence
            if cur_start is not None:
                _flush(idx)
            continue
        if in_fence:
            continue

        letters = _line_option_letters(line)
        if not letters:
            if cur_start is not None:
                stripped = line.strip()
                if not stripped:
                    # Blank line terminates option block once we already have >= 2 options.
                    if len(cur_letters) >= 2:
                        _flush(idx)
                elif _QUESTION_LABEL_RE.match(stripped) and len(cur_letters) >= 2:
                    _flush(idx)
                elif _CODE_LINE_HINT_RE.match(line) and len(cur_letters) >= 2:
                    _flush(idx)
                else:
                    # Multi-line continuation of previous option text.
                    cur_last_opt_line = idx
            continue

        # We found option letter(s) on this line.
        if letters[0] == "A":
            if cur_start is not None:
                _flush(idx)
            # Validate consecutive sequence within the single line (e.g. A B C D)
            expected = "ABCDEFGH"[: len(letters)]
            if "".join(letters) == expected:
                cur_start = idx
                cur_letters = list(letters)
                cur_last_opt_line = idx
            continue

        if cur_start is not None:
            next_idx = len(cur_letters)
            expected_seq = "ABCDEFGH"[next_idx : next_idx + len(letters)]
            if expected_seq and "".join(letters) == expected_seq:
                cur_letters.extend(letters)
                cur_last_opt_line = idx
            else:
                _flush(idx)

    if cur_start is not None:
        _flush(cur_last_opt_line + 1 if cur_last_opt_line >= cur_start else len(lines))

    return groups


def _looks_like_context_material(text: str) -> bool:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    if "```" in text:
        return True
    code_hits = sum(1 for ln in lines if _CODE_LINE_HINT_RE.match(ln))
    if code_hits >= 2:
        return True
    if len(lines) >= 4 or len(text.strip()) >= 180:
        return True
    return False


def _split_leading_context_and_stem(
    pre_lines: list[str],
    *,
    has_following_questions: bool,
) -> tuple[str, str]:
    """Split a pre-option region into (optional_context_text, question_stem_text)."""
    raw = "\n".join(pre_lines).strip()
    if not raw:
        return "", ""

    # Case 1: Fenced code block followed by a clear question stem after the closing fence.
    fence_indices = [i for i, ln in enumerate(pre_lines) if _CODE_FENCE_RE.match(ln)]
    if len(fence_indices) >= 2 and len(fence_indices) % 2 == 0:
        last_close = fence_indices[-1]
        before = "\n".join(pre_lines[: last_close + 1]).strip()
        after = "\n".join(pre_lines[last_close + 1 :]).strip()
        if before and after:
            if has_following_questions or _QUESTION_LABEL_RE.match(after):
                return before, after

    # Case 2: Multiple paragraphs separated by blank lines, where the final paragraph is
    # a numbered/short question stem and everything before it looks like shared material.
    para_breaks = [i for i, ln in enumerate(pre_lines) if not ln.strip()]
    for brk in reversed(para_breaks):
        before = "\n".join(pre_lines[:brk]).strip()
        after = "\n".join(pre_lines[brk + 1 :]).strip()
        if not before or not after:
            continue
        after_lines = [ln for ln in after.splitlines() if ln.strip()]
        after_is_stem = (
            bool(_QUESTION_LABEL_RE.match(after))
            or (len(after_lines) <= 4 and bool(_QUESTION_CUE_RE.search(after)))
        )
        if after_is_stem and _looks_like_context_material(before):
            return before, after

    # Case 3: No blank lines, but a numbered question line appears after a substantial code/material block.
    for idx in range(len(pre_lines) - 1, 0, -1):
        line = pre_lines[idx]
        if not _QUESTION_LABEL_RE.match(line):
            continue
        before = "\n".join(pre_lines[:idx]).strip()
        after = "\n".join(pre_lines[idx:]).strip()
        if before and after and _looks_like_context_material(before):
            return before, after

    return "", raw


def split_page_text(
    raw_text: str,
    *,
    image_id: str,
    backend: str = "",
    parser: str = "rules",
    replacements: Sequence[tuple[str, str]] | None = None,
    extra_warnings: Sequence[str] | None = None,
) -> PageDraft:
    """Split OCR text of one page into ordered ContextBlock and QuestionItem drafts."""
    cleaned = apply_ocr_replacements(raw_text or "", replacements)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n").strip()
    page_warnings = [str(w) for w in (extra_warnings or []) if str(w).strip()]

    if not cleaned:
        page_warnings.append("本页未识别到文字内容。")
        return PageDraft(
            image_id=image_id,
            raw_text="",
            blocks=[],
            backend=backend,
            parser=parser,
            warnings=page_warnings,
        )

    lines = cleaned.splitlines()
    groups = _find_option_groups(lines)
    blocks: list[DraftBlock] = []

    if not groups:
        # Whole page has no complete A..H option sequence: either shared material/code or a cross-page fragment.
        if _looks_like_context_material(cleaned):
            s_range, s_cnt = extract_context_scope(cleaned)
            blocks.append(
                DraftBlock(
                    kind="context",
                    text=cleaned,
                    scope_range=s_range,
                    scope_count=s_cnt,
                    breaks_context=has_section_break(cleaned),
                )
            )
        else:
            breaks = has_section_break(cleaned)
            blocks.append(
                DraftBlock(
                    kind="question",
                    text=cleaned,
                    label=extract_question_label(cleaned),
                    warnings=["未检测到完整选项，可能为跨页片段（可向上合并或转为共享材料）"],
                    uses_context="none" if breaks else "auto",
                    breaks_context=breaks,
                )
            )
        return PageDraft(
            image_id=image_id,
            raw_text=cleaned,
            blocks=blocks,
            backend=backend,
            parser=parser,
            warnings=page_warnings,
        )

    cursor = 0
    for g_idx, grp in enumerate(groups):
        pre_lines = lines[cursor : grp.start_line]
        opt_lines = lines[grp.start_line : grp.end_line]
        has_more = g_idx + 1 < len(groups)

        ctx_text, stem_text = _split_leading_context_and_stem(
            pre_lines,
            has_following_questions=has_more,
        )
        if ctx_text:
            s_range, s_cnt = extract_context_scope(ctx_text)
            blocks.append(
                DraftBlock(
                    kind="context",
                    text=ctx_text,
                    scope_range=s_range,
                    scope_count=s_cnt,
                    breaks_context=has_section_break(ctx_text),
                )
            )

        opt_text = "\n".join(opt_lines).strip()
        q_text = f"{stem_text}\n{opt_text}".strip() if stem_text else opt_text
        q_warnings = validate_question_block(q_text)
        if not stem_text:
            q_warnings.insert(0, "题干缺失（可能承接上一页末尾，可一键向上合并）")
        stem_breaks = (not ctx_text) and has_section_break(stem_text)
        blocks.append(
            DraftBlock(
                kind="question",
                text=q_text,
                label=extract_question_label(q_text),
                warnings=q_warnings,
                uses_context="none" if stem_breaks else "auto",
                breaks_context=stem_breaks,
            )
        )
        cursor = grp.end_line

    # Handle trailing lines after the last option group on the page.
    trailing = "\n".join(lines[cursor:]).strip()
    if trailing:
        if _looks_like_context_material(trailing) and not _QUESTION_CUE_RE.search(trailing.splitlines()[-1]):
            s_range, s_cnt = extract_context_scope(trailing)
            blocks.append(
                DraftBlock(
                    kind="context",
                    text=trailing,
                    scope_range=s_range,
                    scope_count=s_cnt,
                    breaks_context=has_section_break(trailing),
                )
            )
        else:
            breaks = has_section_break(trailing)
            blocks.append(
                DraftBlock(
                    kind="question",
                    text=trailing,
                    label=extract_question_label(trailing),
                    warnings=["页尾片段未含完整选项，可能与下一页合并"],
                    uses_context="none" if breaks else "auto",
                    breaks_context=breaks,
                )
            )

    return PageDraft(
        image_id=image_id,
        raw_text=cleaned,
        blocks=blocks,
        backend=backend,
        parser=parser,
        warnings=page_warnings,
    )

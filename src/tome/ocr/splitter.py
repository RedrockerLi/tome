"""Domain-agnostic rule-based splitter turning page OCR text into Context/Question drafts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from tome.question import parse_question

from .base import DraftBlock, PageDraft

_OPT_LINE_RE = re.compile(
    r"^[ \t]*(?:\(([A-Ha-h])\)|\[([A-Ha-h])\]|([A-Ha-h])[.、:：．)\]])[ \t]*(?=\S)"
)
_INLINE_OPT_RE = re.compile(
    r"(?:^|(?<=[\s?:;。！？]))(?:\(([A-Ha-h])\)|\[([A-Ha-h])\]|([A-Ha-h])[.、:：．)\]])[ \t]*(?=\S)"
)
_QUESTION_LABEL_RE = re.compile(
    r"^\s*(?:第\s*(\d+(?:\.\d+)?)\s*题|([A-Za-z]?\d+(?:\.\d+)?)\s*[.、．:：)）]|[（(\[【]\s*(\d+(?:\.\d+)?)\s*[）)\]】])"
)
_CODE_FENCE_RE = re.compile(r"^\s*```")
_CODE_LINE_HINT_RE = re.compile(
    r"^\s*(?:#include\b|#define\b|#pragma\b|"
    r"import\s+[A-Za-z_][A-Za-z0-9_]*|from\s+[A-Za-z_][A-Za-z0-9_.]*\s+import\b|"
    r"def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(|class\s+[A-Za-z_][A-Za-z0-9_]*\b|"
    r"struct\s+[A-Za-z_][A-Za-z0-9_]*\s*[\{;]|"
    r"(?:void|int|float|double|char|bool|size_t|uint\d+_t|int\d+_t)\s+[A-Za-z_*][A-Za-z0-9_*]*|"
    r"__global__\b|__device__\b|__shared__\b|@[A-Za-z_][A-Za-z0-9_]*|"
    r"for\s*\(|while\s*\(|if\s*\(|"
    r"else(?:\s+if\s*\(|\s*\{|\s*:|\s*$)|"
    r"return(?:\s*;|\s+[A-Za-z0-9_(*&!~'\"\[\]-][^\u4e00-\u9fff，。！？；：\n]*$)|"
    r"[{}];?\s*$)"
)
_MATH_MATRIX_DELIM_RE = re.compile(r"[\uf8eb-\uf8fe\u239b-\u23ad]")
_MATH_MATRIX_WARNING = (
    "检测到多行数学矩阵或复杂公式排版，纯文本提取可能存在行列错位，"
    "建议在右侧「原图对照」核对并框选附图或执行局部 VLM 精识"
)
_CONTEXT_LEADIN_RE = re.compile(
    r"^\s*(?:请?阅读(?:以下|下面|下列|如下)|根据(?:以下|下面|下列|如下)|"
    r"(?:以下|下面|下列|如下)(?:代码|材料|资料|片段|核函数|程序|图表)|"
    r"本题组|注\s*[:：]|Read\s+the\s+following\b|Refer\s+to\s+the\s+following\b)",
    re.IGNORECASE,
)
_QUESTION_CUE_RE = re.compile(
    r"[？?]|下列|以下|哪一?项|哪[些个种]|是多少|应为|正确的是|错误的是|准确的是|分别为|依次为|"
    r"[（(]\s*[)）]\s*[。.]?\s*$|which\b|what\b|how\s+many\b",
    re.IGNORECASE,
)

# Running headers / footers commonly printed on exam pages.
_PAGE_FOOTER_RE = re.compile(
    r"^\s*(?:"
    r"第\s*\d+\s*页(?:\s*/\s*共\s*\d+\s*页)?|"
    r"Page\s+\d+(?:\s*(?:of|/)\s*\d+)?|"
    r"[-—–]\s*\d+\s*[-—–]|"
    r"\d+\s*/\s*\d+"
    r")\s*$",
    re.IGNORECASE,
)
_RUNNING_HEADER_RE = re.compile(
    r"^\s*(?:"
    r"《[^》]{2,60}》[^\n]*(?:试卷|试题|考试|测验|选择题|满分|共\s*\d+\s*题)[^\n]*|"
    r"[^\n]{0,40}(?:模拟试卷|考试试卷|期末试卷|期中试卷|测试卷)[^\n]*(?:共\s*\d+\s*题|满分\s*\d+|选择题)[^\n]*"
    r")\s*$"
)

# Boxed or titled shared material headers (domain-agnostic).
_MATERIAL_HEADING_RE = re.compile(
    r"^\s*(?:"
    r"【[^】]{1,40}(?:材料|代码|资料|背景|图示|图表|案例|阅读|文本|附录|程序|函数|片段|场景)[^】]*】|"
    r"\[(?:参考材料|参考代码|背景材料|阅读材料|公共材料|材料|代码|Material|Passage|Code|Listing|Figure|Context)\b[^\]]*\]|"
    r"(?:参考材料|参考代码|背景材料|阅读材料|公共材料|案例材料)\s*[一二三四五六七八九十0-9A-Za-z]*\s*(?:[:：]|\s|$)|"
    r"(?:Material|Passage|Code\s+Listing|Shared\s+Context)\s+[A-Z0-9IVX]+(?:[:：\s]|$)"
    r")",
    re.IGNORECASE,
)

# Global exam cover / instructions headings (apply across the whole paper without hijacking local material binding).
_GLOBAL_INSTR_RE = re.compile(
    r"^\s*(?:考生须知|答题须知|考试须知|注意事项|作答说明|Exam\s+Instructions?|General\s+Instructions?)\s*[:：]?",
    re.IGNORECASE | re.MULTILINE,
)

# Cue that a block references an embedded figure/diagram that text-only OCR cannot fully capture.
_FIGURE_CUE_RE = re.compile(
    r"如下[^\n。]{0,12}图|如图(?:所示)?|下图|上图|见图|图示|控制流图|流程图|电路图|示意图|时序图|波形图|结构图|架构图|"
    r"图中所有|图\s*\d+|\b(?:figure|fig\.|diagram|chart|graph|circuit)\b",
    re.IGNORECASE,
)

_RANGE_PATTERNS = (
    re.compile(r"(?:第\s*)?(\d{1,3})\s*[-~～–—至到]\s*(\d{1,3})\s*题"),
    re.compile(r"回答\s*第?\s*(\d{1,3})\s*[-~～–—至到]\s*(\d{1,3})(?:\s*小题|\s*题|\b)"),
    re.compile(
        r"\b(?:questions?|items?|problems?)\s+(\d{1,3})\s*(?:[-~–—]|to|through)\s*(\d{1,3})\b",
        re.IGNORECASE,
    ),
    re.compile(r"^\s*#{1,4}\s*(\d{1,3})\s*[-~～–—]\s*(\d{1,3})(?:\s|$)", re.MULTILINE),
    re.compile(r"[（(\[【]\s*(?:第|题)?\s*(\d{1,3})\s*[-~～–—至到]\s*(\d{1,3})\s*题?[）)\]】]"),
)
_ENUM_LIST_RANGE_RE = re.compile(
    r"第\s*(\d{1,3}(?:\s*[、,，]\s*\d{1,3}){1,20})\s*(?:小题|题)"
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

    if scope_range is None:
        m_enum = _ENUM_LIST_RANGE_RE.search(raw)
        if m_enum:
            nums = [int(x) for x in re.findall(r"\d+", m_enum.group(1))]
            if (
                len(nums) >= 2
                and nums[0] >= 1
                and nums == list(range(nums[0], nums[0] + len(nums)))
                and (nums[-1] - nums[0]) <= 50
            ):
                scope_range = (nums[0], nums[-1])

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


def looks_like_global_instructions(text: str) -> bool:
    """Return True when a context block looks like cover/exam-wide instructions (e.g. 考生须知)."""
    head = "\n".join((text or "").splitlines()[:6])
    return bool(_GLOBAL_INSTR_RE.search(head))


def has_figure_cue(text: str) -> bool:
    """Return True when text explicitly references a diagram/figure that may need image cropping."""
    return bool(_FIGURE_CUE_RE.search(text or ""))


def has_math_matrix_cue(text: str) -> bool:
    """Return True when text contains tall multi-row matrix bracket glyphs (e.g. LaTeX PUA delimiters)."""
    return bool(_MATH_MATRIX_DELIM_RE.search(text or ""))


def extract_material_title(text: str) -> str:
    """Extract a concise display title from the first line of a context material block."""
    for ln in (text or "").splitlines():
        s = ln.strip()
        if not s:
            continue
        if _MATERIAL_HEADING_RE.match(s):
            return s[:64]
        if _GLOBAL_INSTR_RE.match(s):
            return s.rstrip(":：")[:40] or "考生须知"
        break
    return ""


def strip_page_chrome(lines: list[str]) -> list[str]:
    """Remove standard page-number footers and single-line running exam headers at page edges."""
    if not lines:
        return []
    out = list(lines)
    # Strip trailing blank lines and page footers (e.g. "第 2 页 / 共 16 页").
    while out:
        last = out[-1].strip()
        if not last or _PAGE_FOOTER_RE.match(last):
            out.pop()
        else:
            break

    # Strip leading blank lines and page footers or single-line running headers.
    while out:
        first = out[0].strip()
        if not first or _PAGE_FOOTER_RE.match(first):
            out.pop(0)
            continue
        if _RUNNING_HEADER_RE.match(first):
            # Only strip running header if there is actual content following it.
            if len(out) > 1:
                out.pop(0)
                continue
        break

    # Also drop standalone page-footer lines embedded near the bottom (within last 3 lines).
    cleaned: list[str] = []
    n = len(out)
    for idx, ln in enumerate(out):
        if idx >= max(0, n - 3) and _PAGE_FOOTER_RE.match(ln.strip()):
            continue
        cleaned.append(ln)
    return cleaned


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
    if has_math_matrix_cue(text):
        warnings.append(_MATH_MATRIX_WARNING)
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
        inline = [
            (im.group(1) or im.group(2) or im.group(3)).upper()
            for im in _INLINE_OPT_RE.finditer(line)
        ]
        if len(inline) >= 2 and inline[0] == first:
            return inline
        return [first]
    return []


def _next_expected_option_follows(
    lines: list[str],
    start_idx: int,
    expected_letter: str,
    *,
    max_lookahead: int = 3,
) -> bool:
    """Return True if the exact next option letter appears within a few lines before any block boundary."""
    if not expected_letter:
        return False
    seen_nonempty = 0
    for j in range(start_idx, min(len(lines), start_idx + max_lookahead + 3)):
        s = lines[j].strip()
        if not s:
            continue
        if (
            _MATERIAL_HEADING_RE.match(s)
            or _GLOBAL_INSTR_RE.match(s)
            or _QUESTION_LABEL_RE.match(s)
        ):
            return False
        letters = _line_option_letters(lines[j])
        if letters:
            return letters[0] == expected_letter
        seen_nonempty += 1
        if seen_nonempty >= max_lookahead:
            return False
    return False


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
                next_expected = (
                    "ABCDEFGH"[len(cur_letters)] if len(cur_letters) < 8 else ""
                )
                if not stripped:
                    if len(cur_letters) >= 2 and not _next_expected_option_follows(
                        lines, idx + 1, next_expected
                    ):
                        _flush(idx)
                elif _MATERIAL_HEADING_RE.match(stripped) and len(cur_letters) >= 2:
                    _flush(idx)
                elif _GLOBAL_INSTR_RE.match(stripped) and len(cur_letters) >= 2:
                    _flush(idx)
                elif _QUESTION_LABEL_RE.match(stripped) and len(cur_letters) >= 2:
                    _flush(idx)
                elif _CODE_LINE_HINT_RE.match(line) and len(cur_letters) >= 2:
                    if _next_expected_option_follows(lines, idx + 1, next_expected):
                        cur_last_opt_line = idx
                    else:
                        _flush(idx)
                else:
                    cur_last_opt_line = idx
            continue

        if letters[0] == "A":
            if cur_start is not None:
                _flush(idx)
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
    if _MATERIAL_HEADING_RE.match(lines[0]) or _GLOBAL_INSTR_RE.search("\n".join(lines[:3])):
        return True
    if "```" in text:
        return True
    code_hits = sum(1 for ln in lines if _CODE_LINE_HINT_RE.match(ln))
    if code_hits >= 2:
        return True
    if len(lines) >= 4 or len(text.strip()) >= 180:
        return True
    return False


def _looks_like_partial_question(text: str) -> bool:
    """Detect a cross-page trailing question fragment (e.g. stem + only option A)."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return False
    if _MATERIAL_HEADING_RE.match(lines[0]) or _GLOBAL_INSTR_RE.match(lines[0]):
        return False
    if _QUESTION_LABEL_RE.match(lines[0]):
        if _QUESTION_CUE_RE.search(text):
            return True
        if any(_line_option_letters(ln) == ["A"] for ln in lines[1:]):
            return True
    return False


def _extract_leading_continuation_options(pre_lines: list[str]) -> tuple[str, list[str]]:
    """If `pre_lines` starts with cross-page continuation options (B./C./D. without A.), split them off."""
    first_idx = next((i for i, ln in enumerate(pre_lines) if ln.strip()), None)
    if first_idx is None:
        return "", pre_lines

    first_letters = _line_option_letters(pre_lines[first_idx])
    if not first_letters or first_letters[0] == "A":
        return "", pre_lines

    expected_idx = "ABCDEFGH".find(first_letters[0])
    if expected_idx < 1:
        return "", pre_lines

    cur_letters = list(first_letters)
    end_idx = first_idx + 1
    for idx in range(first_idx + 1, len(pre_lines)):
        line = pre_lines[idx]
        stripped = line.strip()
        if not stripped:
            end_idx = idx
            break
        if _MATERIAL_HEADING_RE.match(stripped) or _QUESTION_LABEL_RE.match(stripped) or _GLOBAL_INSTR_RE.match(stripped):
            end_idx = idx
            break
        letters = _line_option_letters(line)
        if letters:
            next_pos = expected_idx + len(cur_letters)
            want = "ABCDEFGH"[next_pos : next_pos + len(letters)]
            if want and "".join(letters) == want:
                cur_letters.extend(letters)
                end_idx = idx + 1
                continue
            end_idx = idx
            break
        # Multi-line continuation of current option text
        end_idx = idx + 1

    frag = "\n".join(pre_lines[first_idx:end_idx]).strip()
    rest = pre_lines[end_idx:]
    return frag, rest


def _starts_with_question_label(text: str) -> bool:
    for ln in (text or "").splitlines():
        s = ln.strip()
        if s:
            return bool(_QUESTION_LABEL_RE.match(s))
    return False


def _is_numbered_question_stem_prefix(before: str, after: str) -> bool:
    """Return True when `before` starts a numbered question and `after` is its unnumbered continuation."""
    if not _starts_with_question_label(before):
        return False
    if _starts_with_question_label(after):
        return False
    if _MATERIAL_HEADING_RE.search(before) or _GLOBAL_INSTR_RE.search(before):
        return False
    s_range, s_cnt = extract_context_scope(before)
    if s_range is not None or s_cnt is not None:
        return False
    return True


def _split_leading_context_and_stem_indexed(
    pre_lines: list[str],
    *,
    has_following_questions: bool,
) -> tuple[int, str, str]:
    """Split a pre-option region into `(split_line_idx, optional_context_text, question_stem_text)`."""
    raw = "\n".join(pre_lines).strip()
    if not raw:
        return 0, "", ""

    # Case 0: Explicit shared material heading present inside pre_lines.
    mat_idx = next(
        (i for i, ln in enumerate(pre_lines) if _MATERIAL_HEADING_RE.match(ln.strip())),
        None,
    )
    if mat_idx is not None:
        # Find the last numbered question stem after the material heading.
        for idx in range(len(pre_lines) - 1, mat_idx, -1):
            if _QUESTION_LABEL_RE.match(pre_lines[idx]):
                before = "\n".join(pre_lines[:idx]).strip()
                after = "\n".join(pre_lines[idx:]).strip()
                if before and after:
                    return idx, before, after
        # Or blank-line split after material heading where tail looks like a question stem.
        for idx in range(len(pre_lines) - 1, mat_idx, -1):
            if not pre_lines[idx].strip():
                before = "\n".join(pre_lines[:idx]).strip()
                after = "\n".join(pre_lines[idx + 1 :]).strip()
                if before and after and _QUESTION_CUE_RE.search(after):
                    return idx + 1, before, after

    # Case 1: Fenced code block followed by a clear question stem after the closing fence.
    fence_indices = [i for i, ln in enumerate(pre_lines) if _CODE_FENCE_RE.match(ln)]
    if len(fence_indices) >= 2 and len(fence_indices) % 2 == 0:
        last_close = fence_indices[-1]
        before = "\n".join(pre_lines[: last_close + 1]).strip()
        after = "\n".join(pre_lines[last_close + 1 :]).strip()
        if before and after and not _is_numbered_question_stem_prefix(before, after):
            if has_following_questions or _QUESTION_LABEL_RE.match(after):
                return last_close + 1, before, after

    # Case 2: Multiple paragraphs separated by blank lines, where the final paragraph is
    # a numbered/short question stem and everything before it looks like shared material.
    para_breaks = [i for i, ln in enumerate(pre_lines) if not ln.strip()]
    for brk in reversed(para_breaks):
        before = "\n".join(pre_lines[:brk]).strip()
        after = "\n".join(pre_lines[brk + 1 :]).strip()
        if not before or not after:
            continue
        if _is_numbered_question_stem_prefix(before, after):
            continue
        after_lines = [ln for ln in after.splitlines() if ln.strip()]
        after_is_stem = (
            bool(_QUESTION_LABEL_RE.match(after))
            or (len(after_lines) <= 4 and bool(_QUESTION_CUE_RE.search(after)))
        )
        if after_is_stem and _looks_like_context_material(before):
            return brk + 1, before, after

    # Case 3: No blank lines, but a numbered question line appears after a substantial code/material block.
    for idx in range(len(pre_lines) - 1, 0, -1):
        line = pre_lines[idx]
        if not _QUESTION_LABEL_RE.match(line):
            continue
        before = "\n".join(pre_lines[:idx]).strip()
        after = "\n".join(pre_lines[idx:]).strip()
        if before and after and _looks_like_context_material(before):
            return idx, before, after

    return 0, "", raw


def _split_leading_context_and_stem(
    pre_lines: list[str],
    *,
    has_following_questions: bool,
) -> tuple[str, str]:
    """Split a pre-option region into (optional_context_text, question_stem_text)."""
    _, ctx_text, stem_text = _split_leading_context_and_stem_indexed(
        pre_lines,
        has_following_questions=has_following_questions,
    )
    return ctx_text, stem_text


def _make_context_block(
    text: str,
    *,
    source_image_ids: Sequence[str] | None = None,
) -> DraftBlock:
    s_range, s_cnt = extract_context_scope(text)
    is_glob = looks_like_global_instructions(text)
    title = extract_material_title(text)
    has_matrix = (not is_glob) and has_math_matrix_cue(text)
    fig = (not is_glob) and (has_figure_cue(text) or has_matrix)
    warnings: list[str] = []
    if (not is_glob) and has_figure_cue(text):
        warnings.append("本材料提及图示/图表，建议在右侧「原图对照」框选图形并附加为附图")
    if has_matrix:
        warnings.append(_MATH_MATRIX_WARNING)
    return DraftBlock(
        kind="context",
        text=text,
        label=title,
        warnings=warnings,
        scope_range=s_range,
        scope_count=s_cnt,
        breaks_context=has_section_break(text),
        is_global=is_glob,
        has_figure=fig,
        source_image_ids=list(source_image_ids or []),
    )


def _is_new_top_level_block_start(line: str) -> bool:
    """Return True when a page's leading line explicitly begins a new question/material/section."""
    s = (line or "").strip()
    if not s or _line_option_letters(line):
        return False
    return bool(
        _QUESTION_LABEL_RE.match(s)
        or _MATERIAL_HEADING_RE.match(s)
        or _GLOBAL_INSTR_RE.match(s)
        or _SECTION_BREAK_RE.match(s)
        or _CONTEXT_LEADIN_RE.match(s)
    )


def _sources_for_span(line_sources: Sequence[str], start: int, end: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for sid in line_sources[max(0, start) : max(0, end)]:
        if sid and sid not in seen:
            out.append(sid)
            seen.add(sid)
    return out


def _split_sourced_lines(
    lines: list[str],
    line_sources: list[str],
) -> list[DraftBlock]:
    """Split a continuous sequence of chrome-stripped lines (with per-line page ids) into DraftBlocks."""
    cleaned = "\n".join(lines).strip()
    if not cleaned:
        return []

    groups = _find_option_groups(lines)
    blocks: list[DraftBlock] = []

    if not groups:
        cont_frag, rest_lines = _extract_leading_continuation_options(lines)
        if cont_frag:
            consumed = len(lines) - len(rest_lines)
            cont_sources = _sources_for_span(line_sources, 0, consumed)
            blocks.append(
                DraftBlock(
                    kind="question",
                    text=cont_frag,
                    label="",
                    warnings=["页首续接选项，建议点击「↑ 向上合并」并入上一页末题"],
                    uses_context="auto",
                    source_image_ids=cont_sources,
                )
            )
            rest_text = "\n".join(rest_lines).strip()
            if rest_text:
                rest_sources = _sources_for_span(line_sources, consumed, len(lines))
                rest_matrix = has_math_matrix_cue(rest_text)
                if _looks_like_partial_question(rest_text):
                    warns = ["页尾题目不完整（可能跨页截断），请与下一页页首合并"]
                    if rest_matrix:
                        warns.append(_MATH_MATRIX_WARNING)
                    blocks.append(
                        DraftBlock(
                            kind="question",
                            text=rest_text,
                            label=extract_question_label(rest_text),
                            warnings=warns,
                            uses_context="none" if has_section_break(rest_text) else "auto",
                            breaks_context=has_section_break(rest_text),
                            has_figure=has_figure_cue(rest_text) or rest_matrix,
                            source_image_ids=rest_sources,
                        )
                    )
                elif _looks_like_context_material(rest_text):
                    blocks.append(_make_context_block(rest_text, source_image_ids=rest_sources))
                else:
                    warns = ["未检测到完整选项，可能为跨页片段（可向上合并或转为共享材料）"]
                    if rest_matrix:
                        warns.append(_MATH_MATRIX_WARNING)
                    blocks.append(
                        DraftBlock(
                            kind="question",
                            text=rest_text,
                            label=extract_question_label(rest_text),
                            warnings=warns,
                            uses_context="none" if has_section_break(rest_text) else "auto",
                            breaks_context=has_section_break(rest_text),
                            has_figure=has_figure_cue(rest_text) or rest_matrix,
                            source_image_ids=rest_sources,
                        )
                    )
            return blocks

        all_sources = _sources_for_span(line_sources, 0, len(lines))
        all_matrix = has_math_matrix_cue(cleaned)
        if _looks_like_partial_question(cleaned):
            breaks = has_section_break(cleaned)
            warns = ["题目选项不完整（可能跨页截断），请与下一页页首合并"]
            if all_matrix:
                warns.append(_MATH_MATRIX_WARNING)
            blocks.append(
                DraftBlock(
                    kind="question",
                    text=cleaned,
                    label=extract_question_label(cleaned),
                    warnings=warns,
                    uses_context="none" if breaks else "auto",
                    breaks_context=breaks,
                    has_figure=has_figure_cue(cleaned) or all_matrix,
                    source_image_ids=all_sources,
                )
            )
        elif _looks_like_context_material(cleaned):
            blocks.append(_make_context_block(cleaned, source_image_ids=all_sources))
        else:
            breaks = has_section_break(cleaned)
            warns = ["未检测到完整选项，可能为跨页片段（可向上合并或转为共享材料）"]
            if all_matrix:
                warns.append(_MATH_MATRIX_WARNING)
            blocks.append(
                DraftBlock(
                    kind="question",
                    text=cleaned,
                    label=extract_question_label(cleaned),
                    warnings=warns,
                    uses_context="none" if breaks else "auto",
                    breaks_context=breaks,
                    has_figure=has_figure_cue(cleaned) or all_matrix,
                    source_image_ids=all_sources,
                )
            )
        return blocks

    cursor = 0
    for g_idx, grp in enumerate(groups):
        pre_start = cursor
        pre_lines = lines[cursor : grp.start_line]
        opt_lines = lines[grp.start_line : grp.end_line]
        has_more = g_idx + 1 < len(groups)

        # On the very first block of the stream, peel off cross-page continuation options (B/C/D).
        if g_idx == 0:
            cont_frag, rest_pre = _extract_leading_continuation_options(pre_lines)
            if cont_frag:
                consumed = len(pre_lines) - len(rest_pre)
                cont_sources = _sources_for_span(line_sources, pre_start, pre_start + consumed)
                blocks.append(
                    DraftBlock(
                        kind="question",
                        text=cont_frag,
                        label="",
                        warnings=["页首续接选项，建议点击「↑ 向上合并」并入上一页末题"],
                        uses_context="auto",
                        source_image_ids=cont_sources,
                    )
                )
                pre_start += consumed
                pre_lines = rest_pre

        split_rel, ctx_text, stem_text = _split_leading_context_and_stem_indexed(
            pre_lines,
            has_following_questions=has_more,
        )
        if ctx_text:
            ctx_sources = _sources_for_span(line_sources, pre_start, pre_start + split_rel)
            blocks.append(_make_context_block(ctx_text, source_image_ids=ctx_sources))

        q_span_start = pre_start + split_rel if stem_text else grp.start_line
        q_sources = _sources_for_span(line_sources, q_span_start, grp.end_line)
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
                has_figure=has_figure_cue(stem_text) or has_math_matrix_cue(q_text),
                source_image_ids=q_sources,
            )
        )
        cursor = grp.end_line

    # Handle trailing lines after the last option group in the stream.
    trailing = "\n".join(lines[cursor:]).strip()
    if trailing:
        trail_sources = _sources_for_span(line_sources, cursor, len(lines))
        trail_matrix = has_math_matrix_cue(trailing)
        if _looks_like_partial_question(trailing):
            breaks = has_section_break(trailing)
            warns = ["页尾题目不完整（可能跨页截断），请与下一页页首合并"]
            if trail_matrix:
                warns.append(_MATH_MATRIX_WARNING)
            blocks.append(
                DraftBlock(
                    kind="question",
                    text=trailing,
                    label=extract_question_label(trailing),
                    warnings=warns,
                    uses_context="none" if breaks else "auto",
                    breaks_context=breaks,
                    has_figure=has_figure_cue(trailing) or trail_matrix,
                    source_image_ids=trail_sources,
                )
            )
        elif _looks_like_context_material(trailing) and not _QUESTION_CUE_RE.search(trailing.splitlines()[-1]):
            blocks.append(_make_context_block(trailing, source_image_ids=trail_sources))
        else:
            breaks = has_section_break(trailing)
            warns = ["页尾片段未含完整选项，可能与下一页合并"]
            if trail_matrix:
                warns.append(_MATH_MATRIX_WARNING)
            blocks.append(
                DraftBlock(
                    kind="question",
                    text=trailing,
                    label=extract_question_label(trailing),
                    warnings=warns,
                    uses_context="none" if breaks else "auto",
                    breaks_context=breaks,
                    has_figure=has_figure_cue(trailing) or trail_matrix,
                    source_image_ids=trail_sources,
                )
            )

    return blocks


def split_pages_text(
    pages: Sequence[tuple[str, str]],
    *,
    replacements: Sequence[tuple[str, str]] | None = None,
) -> list[DraftBlock]:
    """Strip per-page chrome, join pages into a continuous line stream, and split into DraftBlocks.

    Each produced `DraftBlock` carries the exact ordered `source_image_ids` spanned by its lines.
    """
    lines: list[str] = []
    line_sources: list[str] = []
    for image_id, raw_text in pages:
        cleaned = apply_ocr_replacements(raw_text or "", replacements)
        cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not cleaned:
            continue
        page_lines = strip_page_chrome(cleaned.splitlines())
        if not page_lines:
            continue
        if lines and lines[-1].strip() and _is_new_top_level_block_start(page_lines[0]):
            lines.append("")
            line_sources.append("")
        for ln in page_lines:
            lines.append(ln)
            line_sources.append(image_id)

    if not lines:
        return []
    return _split_sourced_lines(lines, line_sources)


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

    lines = strip_page_chrome(cleaned.splitlines())
    cleaned = "\n".join(lines).strip()
    if not cleaned:
        page_warnings.append("本页仅含页眉页脚，未识别到正文。")
        return PageDraft(
            image_id=image_id,
            raw_text="",
            blocks=[],
            backend=backend,
            parser=parser,
            warnings=page_warnings,
        )

    blocks = _split_sourced_lines(lines, [image_id] * len(lines))
    return PageDraft(
        image_id=image_id,
        raw_text=cleaned,
        blocks=blocks,
        backend=backend,
        parser=parser,
        warnings=page_warnings,
    )

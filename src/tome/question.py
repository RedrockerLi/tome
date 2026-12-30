"""Domain-agnostic question parsing and choice answer normalization."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

from tome.models import ParsedOption, ParsedQuestion

_LEADING_CHOICE_TAG = re.compile(
    r"^\s*[（(\[【]\s*(?:单选题?|多选题?|不定项(?:选择题?)?|单项选择|多项选择)\s*[）)\]】]\s*"
)
_NEGATIVE_RE = re.compile(
    r"不正确|错误的|选错项|不准确|不适用|不对的是|不可能|不一致的是|有误的是|以外|"
    r"哪一项为假|不包含|错误项|哪.{0,6}错误|不成立|不属于|不符合|不恰当|有误|"
    r"不合适|不包括|不合理|有问题|哪.{0,4}不能|"
    r"\b(?:false|incorrect|except|wrong|invalid|not\s+(?:(?:a|an)\s+)?(?:true|correct|valid|appropriate))\b",
    re.IGNORECASE,
)

_OPT_TOKEN = r"(?:\(([A-Ha-h])\)|\[([A-Ha-h])\]|([A-Ha-h])[.、:：．)\]])[ \t]*"
_OPT_ROWS = re.compile(r"^[ \t]*" + _OPT_TOKEN, re.MULTILINE)
_OPT_INLINE = re.compile(r"(?:^|(?<=[\s?:;。！？]))" + _OPT_TOKEN, re.MULTILINE)
_CODE_LINE = re.compile(
    r"(?:if|while|switch|for)\s*\(|else\b|[{}]|(?:goto|return)\b|"
    r"[A-Za-z_]\w*(?:\[[^]\n]+\])?\s*(?:[+*/-]?=[^=]|\+\+|--)[^\n]*;",
    re.IGNORECASE,
)

_FINAL_MARK_RE = re.compile(
    r"^\s*[*#\s]*(?:最终答案|最终选择|答案|正确选项)\s*(?:为|是)?\s*[:：*]*\s*(.*)$"
)
_LETTERS_RE = re.compile(r"([A-H](?:[ ,、和与及]*[A-H])*)(?![a-zA-Z])")
_JUDGMENT_RE = re.compile(
    r"(?:(?:^|[。；;，,！!：:\n])[ \t]*(?:(?:#{1,4}|[-•+]|\d+[.)、])[ \t]+)?(?:选项[ \t]*)?|选项[ \t]*)"
    r"(?:\(|\[|（)?([A-H](?:[、,和与及][A-H])*)"
    r"(?:项|选项)?[ \t]*[\])）]?[ \t]*[:：、.]?[ \t]*"
    r"(?:均|都|皆)?(?:为|是)?(?:(不正确|正确|错误)(?=[。；;，,：:、！!（(.\s]|$)|"
    r"(错|对)(?=[。；;，,：:、！!（(.\n]|$))"
)
_OPTION_LINE_VERDICT_RE = re.compile(
    r"^[ \t]*(?:(?:#{1,4}|[-•+]|\d+[.)、])[ \t]+)?(?:选项[ \t]*)?"
    r"(?:\(|\[|（)?([A-H])(?:\)|\]|）)?(?:[ \t]*(?:项|选项))?"
    r"(?:[ \t]*[.、．:：)\]]|[ \t]*[(（])[ \t]*"
    r"(?!(?:均|都|皆)?(?:为|是)?(?:不正确|正确|错误|错|对)(?=[。；;，,：:、！!（(.\s]|$))"
    r"[^\n。]{1,160}?"
    r"(?:[：:,，—–\-][ \t]*|[)）][ \t]*[：:,，—–\-]?[ \t]*)"
    r"(?:均|都|皆)?(?:为|是)?(不正确|正确|错误)"
    r"(?=[。；;，,：:、！!（(.\s]|$)"
    r"(?![ \t]*[,，；;]?[ \t]*(?:但|但是|然而|不过|却|只是))"
)
_OPTION_LINE_END_VERDICT_RE = re.compile(
    r"^[ \t]*(?:(?:#{1,4}|[-•+]|\d+[.)、])[ \t]+)?(?:选项[ \t]*)?"
    r"(?:\(|\[|（)?([A-H])(?:\)|\]|）)?(?:[ \t]*(?:项|选项))?"
    r"(?:[ \t]*[.、．:：)\]]|[ \t]*[(（])[ \t]*"
    r".*?"
    r"(?:[：:,，—–\-→][ \t]*|[)）][ \t]*[：:,，—–\-→]?[ \t]*|[ \t]+)"
    r"(?:均|都|皆)?(?:为|是)?(不正确|正确|错误)"
    r"[ \t]*[。！!.]?[ \t]*$"
)
_OPTION_LINE_END_SYMBOL_RE = re.compile(
    r"^[ \t]*(?:(?:#{1,4}|[-•+]|\d+[.)、])[ \t]+)?(?:选项[ \t]*)?"
    r"(?:\(|\[|（)?([A-H])(?:\)|\]|）)?(?:[ \t]*(?:项|选项))?"
    r"(?:[ \t]*[.、．:：)\]]|[ \t]*[(（])[ \t]*"
    r".*?"
    r"[ \t]*(✓|✔|√|✗|✘|×)[ \t]*$"
)
_TRAILING_FENCED_JSON_RE = re.compile(
    r"(?:\n|^)[ \t]*```(?:json)?[ \t]*\n?(\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})[ \t]*\n?[ \t]*```[ \t]*\Z",
    re.DOTALL | re.IGNORECASE,
)
_TRAILING_RAW_JSON_RE = re.compile(
    r"(?:\n|^)[ \t]*(\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})[ \t]*\Z",
    re.DOTALL,
)
_JSON_CHOICE_KEYS = frozenset({"answer", "judgments", "verdicts", "options", "pick", "selected"})


def strip_choice_tag(text: str) -> str:
    return _LEADING_CHOICE_TAG.sub("", (text or "").strip()).strip()


def canonical_letters(raw: str) -> str:
    """Return unique sorted uppercase letters in A-H."""
    if not isinstance(raw, str):
        return ""
    norm = unicodedata.normalize("NFKC", raw).upper()
    return "".join(sorted(set(re.findall(r"[A-H]", norm))))


def parse_question(raw_text: str) -> ParsedQuestion:
    """Parse raw exam prompt into structured stem + options (all choice questions indeterminate)."""
    text = unicodedata.normalize("NFKC", raw_text or "").strip()
    if not text:
        return ParsedQuestion(raw_text="", stem="")

    for pat in (_OPT_ROWS, _OPT_INLINE):
        found = list(pat.finditer(text))[-8:]
        if len(found) < 2:
            continue

        def _letter(m: re.Match[str]) -> str:
            return (m.group(1) or m.group(2) or m.group(3)).upper()

        start_idx = next(
            (j for j in range(len(found) - 1, -1, -1) if _letter(found[j]) == "A"),
            None,
        )
        if start_idx is None:
            continue
        matches = found[start_idx:]
        seq = "".join(_letter(m) for m in matches)
        if len(matches) < 2 or seq != "ABCDEFGH"[: len(matches)]:
            continue

        stem = strip_choice_tag(text[: matches[0].start()])
        if not stem:
            continue

        options: list[ParsedOption] = []
        valid = True
        for i, m in enumerate(matches):
            end_pos = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            opt_text = text[m.end() : end_pos].strip()
            if not opt_text or (m.group(0).rstrip().endswith(":") and _CODE_LINE.match(opt_text)):
                valid = False
                break
            options.append(ParsedOption(letter=_letter(m), text=opt_text))

        if valid and len(options) == len(matches):
            return ParsedQuestion(
                raw_text=text,
                stem=stem,
                options=options,
                is_choice=True,
                select_false=bool(_NEGATIVE_RE.search(stem)),
            )

    return ParsedQuestion(
        raw_text=text,
        stem=strip_choice_tag(text),
        options=[],
        is_choice=False,
        select_false=False,
    )


def _clean_line(line: str) -> str:
    return unicodedata.normalize("NFKC", line).replace("*", "").strip()


def _option_only_line(line: str) -> str:
    cleaned = _clean_line(line).rstrip("。.").strip()
    m = _LETTERS_RE.fullmatch(cleaned)
    return canonical_letters(m.group(1)) if m else ""


def _split_final_answer(raw: str) -> tuple[str, str]:
    text = (raw or "").strip()
    if not text:
        return "", ""
    if text.count("最终答案") == 1:
        text = re.sub(
            r"(?<=[。！？])\s*(?=最终答案[ \t:：]*[A-H](?:[ ,、，和与]*[A-H])*[。.]?\s*\Z)",
            "\n",
            text,
        )
    rows = text.splitlines()
    for i in range(len(rows) - 1, -1, -1):
        line = _clean_line(rows[i])
        m = _FINAL_MARK_RE.fullmatch(line)
        if not m:
            continue
        value = m.group(1).strip().strip("。.")
        lm = _LETTERS_RE.match(value)
        chars = canonical_letters(lm.group(1)) if lm else ""
        tail = value[lm.end() :].strip() if lm else ""
        if tail and not re.fullmatch(r"[(（]?[^A-Za-z\n]{0,24}[)）]?", tail):
            chars = ""

        after = [r for r in rows[i + 1 :] if r.strip()]
        if after:
            cont = _option_only_line(after[0])
            if cont and (not value or chars == cont):
                chars = cont
                after = after[1:]
        if any(r.strip() for r in after):
            chars = ""

        before = rows[:i]
        while before and not before[-1].strip():
            before.pop()
        if chars and before:
            prev_only = _option_only_line(before[-1])
            if prev_only == chars:
                before.pop()
            elif prev_only:
                chars = ""
        return "\n".join(before + after).strip(), chars

    if rows:
        last_only = _option_only_line(rows[-1])
        if last_only:
            return "\n".join(rows[:-1]).strip(), last_only
    return text, ""


def _extract_trailing_json(raw: str) -> tuple[str, dict[str, Any] | None]:
    """Extract a trailing mini-JSON block (`{"judgments": ..., "answer": ...}`) if present."""
    text = (raw or "").strip()
    if not text:
        return "", None
    for pat in (_TRAILING_FENCED_JSON_RE, _TRAILING_RAW_JSON_RE):
        m = pat.search(text)
        if not m:
            continue
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and (_JSON_CHOICE_KEYS & set(obj.keys())):
            body = text[: m.start()].strip()
            return body, obj
    return text, None


def _coerce_bool_verdict(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = unicodedata.normalize("NFKC", val).strip().lower()
        if low in ("true", "t", "yes", "y", "1", "正确", "对", "成立"):
            return True
        if low in ("false", "f", "no", "n", "0", "错误", "不正确", "错", "不成立"):
            return False
    return None


def _parse_json_choice_payload(
    obj: dict[str, Any],
    labels: str,
) -> tuple[str, bool, dict[str, bool]]:
    """Parse answer letters and per-option boolean judgments from trailing JSON object.

    Returns (raw_canonical_letters, answer_valid, judgments_map).
    """
    allowed = set(labels)
    raw_ans: Any = None
    for key in ("answer", "pick", "selected"):
        if key in obj and obj[key] is not None:
            raw_ans = obj[key]
            break

    ans_letters = ""
    ans_valid = False
    if isinstance(raw_ans, list):
        joined = "".join(str(x) for x in raw_ans)
        norm_ans = unicodedata.normalize("NFKC", joined).upper()
        found_alpha = re.findall(r"[A-Z]", norm_ans)
        if found_alpha and all(ch in allowed for ch in found_alpha):
            ans_letters = "".join(ch for ch in labels if ch in set(found_alpha))
            ans_valid = bool(ans_letters)
    elif isinstance(raw_ans, str) and raw_ans.strip():
        norm_ans = unicodedata.normalize("NFKC", raw_ans).upper()
        found_alpha = re.findall(r"[A-Z]", norm_ans)
        if found_alpha and all(ch in allowed for ch in found_alpha):
            ans_letters = "".join(ch for ch in labels if ch in set(found_alpha))
            ans_valid = bool(ans_letters)

    judgments: dict[str, bool] = {}
    raw_j = obj.get("judgments")
    if not isinstance(raw_j, dict):
        raw_j = obj.get("verdicts")
    if not isinstance(raw_j, dict):
        raw_j = obj.get("options")
    if isinstance(raw_j, dict):
        for k, v in raw_j.items():
            key_norm = unicodedata.normalize("NFKC", str(k)).strip().upper()
            m_k = re.search(r"[A-H]", key_norm)
            if not m_k:
                continue
            letter = m_k.group(0)
            if letter not in allowed:
                continue
            coerced = _coerce_bool_verdict(v)
            if coerced is not None:
                judgments[letter] = coerced

    return ans_letters, ans_valid, judgments


def _extract_votes(text: str, labels: str) -> dict[str, bool | None]:
    voted: dict[str, set[bool]] = {}
    norm = unicodedata.normalize("NFKC", text)
    norm = re.sub(
        r"(?<=[A-H])\s*([、,，与和])\s*(?=[A-H])",
        r"\1",
        norm.replace("，", ",").replace("*", "").replace("`", ""),
    )
    allowed = set(labels)
    for line in norm.splitlines():
        scan_start = 0
        lm_end = _OPTION_LINE_END_VERDICT_RE.match(line)
        lm_sym = _OPTION_LINE_END_SYMBOL_RE.match(line)
        lm = _OPTION_LINE_VERDICT_RE.match(line)
        if lm_end:
            letter = lm_end.group(1)
            if letter in allowed:
                voted.setdefault(letter, set()).add(lm_end.group(2) == "正确")
            continue
        if lm_sym:
            letter = lm_sym.group(1)
            if letter in allowed:
                voted.setdefault(letter, set()).add(lm_sym.group(2) in ("✓", "✔", "√"))
            continue
        if lm:
            letter = lm.group(1)
            if letter in allowed:
                voted.setdefault(letter, set()).add(lm.group(2) == "正确")
            scan_start = lm.end()
        segment = line[scan_start:]
        if not segment:
            continue
        for m in _JUDGMENT_RE.finditer(segment):
            verdict = m.group(2) or m.group(3)
            truth = verdict in ("正确", "对")
            for letter in re.findall(r"[A-H]", m.group(1)):
                if letter in allowed:
                    voted.setdefault(letter, set()).add(truth)
    return {k: next(iter(vals)) if len(vals) == 1 else None for k, vals in voted.items()}


def normalize_choice_answer(
    raw_text: str,
    labels: str,
    select_false: bool = False,
) -> tuple[str, str, str]:
    """Normalize a choice response.

    Prefers a trailing structured JSON block (`{"judgments": {...}, "answer": "..."}`),
    falling back gracefully to legacy `最终答案 <字母>` parsing.
    Returns (formatted_answer, canonical_pick_letters, warning_or_error).
    """
    json_body, json_obj = _extract_trailing_json(raw_text)
    if json_obj is not None:
        # Remove any redundant legacy `最终答案 ...` line directly above the JSON block.
        clean_body, _ = _split_final_answer(json_body)
        ans_letters, ans_valid, judgments = _parse_json_choice_payload(json_obj, labels)
        wanted = "".join(ch for ch in labels if judgments.get(ch) == (not select_false))
        complete = len(judgments) == len(labels) and len(labels) > 0

        if ans_valid:
            warning = ""
            if judgments and any(
                (ch in ans_letters) != (val != select_false)
                for ch, val in judgments.items()
            ):
                hint = wanted if complete else "不完整"
                prose_votes = _extract_votes(clean_body, labels)
                prose_complete = (
                    len(prose_votes) == len(labels)
                    and len(labels) > 0
                    and None not in prose_votes.values()
                )
                prose_wanted = "".join(
                    ch for ch in labels if prose_votes.get(ch) == (not select_false)
                )
                if prose_complete and prose_wanted == ans_letters:
                    warning = (
                        f"JSON 中 answer({ans_letters}) 与逐项 judgments({hint}) 不一致"
                        "（正文逐项分析与 answer 一致），建议复核"
                    )
                else:
                    warning = f"JSON 中 answer({ans_letters}) 与逐项 judgments({hint}) 不一致，请人工复核"
            formatted = "\n".join(x for x in (clean_body, f"最终答案 {ans_letters}") if x)
            return formatted, ans_letters, warning

        if complete and wanted:
            note = "（JSON 缺少有效 answer，已按完整逐项 judgments 整理）"
            formatted = "\n".join(x for x in (clean_body, note, f"最终答案 {wanted}") if x)
            return formatted, wanted, ""

        return clean_body, "", "JSON 答案缺少有效选项"

    body, letters = _split_final_answer(raw_text)
    body = re.sub(
        r"(?:(?<=^)|(?<=[。；;，,！!：:\n]))([ \t]*(?:[-•+][ \t]+)?(?:选项[ \t]*)?[A-H])[,，][ \t]*(?=正确|错误|不正确)",
        r"\1 ",
        body,
    )
    body = re.sub(r"(?<=正确),(?=[A-H] )|(?<=错误),(?=[A-H] )", "，", body)

    votes = _extract_votes(body, labels)
    if None in votes.values():
        return body, "", "同一选项出现相反判断"

    wanted = "".join(ch for ch in labels if votes.get(ch) == (not select_false))
    complete = len(votes) == len(labels) and len(labels) > 0
    note = ""
    if complete and wanted and wanted != letters:
        note = "（末行与逐项判断不一致，已按完整逐项判断整理）"
        letters = wanted

    if not letters or any(ch not in labels for ch in letters):
        return body, "", "未得到明确的有效选项"

    canonical = "".join(ch for ch in labels if ch in letters)
    if any((ch in canonical) != (val != select_false) for ch, val in votes.items()):
        return body, "", "选项与解释中的判断冲突"

    formatted = "\n".join(x for x in (body, note, f"最终答案 {canonical}") if x)
    return formatted, canonical, ""

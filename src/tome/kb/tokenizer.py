"""Generic bilingual (CJK 2-gram + ASCII identifier/number) tokenizer for SQLite FTS5."""

from __future__ import annotations

import re
import unicodedata

_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[a-z_][a-z0-9_]*|\d+(?:\.\d+)?")

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "have", "how", "if", "in", "is", "it", "may", "not",
        "of", "on", "or", "should", "that", "the", "this", "to", "what", "when",
        "which", "will", "with",
        "下列", "以下", "关于", "哪个", "哪项", "哪些", "哪一", "正确", "错误",
        "说法", "描述", "一个", "是否", "什么", "可以", "多少", "其中", "每个",
        "用于", "题目", "选择", "答案", "解析", "所有", "进行", "下面", "情况",
    }
)


def fold_text(text: str) -> str:
    """Case-insensitive, NFKC-normalized compact text for substring matching."""
    s = unicodedata.normalize("NFKC", text or "").lower()
    s = s.replace("×", "x").replace("−", "-")
    return re.sub(r"\s+", "", s)


def tokenize(text: str) -> list[str]:
    """Tokenize mixed CJK/English/code/numeric text into normalized search tokens."""
    if not text:
        return []
    norm = unicodedata.normalize("NFKC", text).lower()
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(norm):
        if "\u4e00" <= raw[0] <= "\u9fff":
            if len(raw) == 1:
                tokens.append(raw)
            else:
                tokens.extend(raw[i : i + 2] for i in range(len(raw) - 1))
        else:
            tok = raw.strip("_")
            if tok:
                tokens.append(tok)
    return [t for t in tokens if t not in _STOPWORDS]


def tokenize_to_fts(text: str) -> str:
    """Return space-separated tokens ready to index inside SQLite FTS5."""
    return " ".join(tokenize(text))


def expand_with_synonyms(text: str, synonym_groups: list[list[str]]) -> list[str]:
    """Return extra tokens from profile-defined synonym groups matching the query text."""
    if not text or not synonym_groups:
        return []
    folded = fold_text(text)
    extra: list[str] = []
    seen: set[str] = set()
    for group in synonym_groups:
        if any(
            (len(term) >= 2 and fold_text(term) in folded) or (fold_text(term) == folded)
            for term in group
        ):
            for term in group:
                for tok in tokenize(term):
                    if tok not in seen:
                        seen.add(tok)
                        extra.append(tok)
    return extra


def build_fts5_query(tokens: list[str], max_terms: int = 32) -> str:
    """Build a safe SQLite FTS5 OR query string from tokenized terms."""
    if not tokens:
        return ""
    seen: set[str] = set()
    multi: list[str] = []
    single: list[str] = []
    for tok in tokens:
        clean = tok.replace('"', "").strip()
        if not clean or clean in seen:
            continue
        seen.add(clean)
        if len(clean) >= 2:
            multi.append(clean)
        else:
            single.append(clean)
    chosen = (multi + single)[:max_terms]
    if not chosen:
        return ""
    return " OR ".join(f'"{t}"' for t in chosen)

"""Clean generic JSONL schema for exam benchmarks."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

from tome.models import BenchmarkItem
from tome.question import canonical_letters, strip_choice_tag

LETTERS = "ABCDEFGH"
_OPT_PREFIX = re.compile(
    r"^\s*(?:[●•○]\s*)?(?:\([A-Ha-h]\)|\[[A-Ha-h]\]|[A-Ha-h][.、:：．)\]])\s*"
)


def validate_item(row: dict) -> list[str]:
    if not isinstance(row, dict):
        return ["item must be a JSON object"]

    errors: list[str] = []
    for req in ("id", "question", "answer"):
        if req not in row or not isinstance(row[req], str) or not row[req].strip():
            errors.append(f"'{req}' must be a non-empty string")

    kind = str(row.get("kind") or ("choice" if row.get("options") else "open")).strip().lower()
    options = row.get("options")
    if kind == "choice":
        if not isinstance(options, list) or not (2 <= len(options) <= 8):
            errors.append("'options' must be a list of 2 to 8 non-empty strings for choice items")
        elif not all(isinstance(o, str) and o.strip() for o in options):
            errors.append("all options must be non-empty strings")
        elif isinstance(row.get("answer"), str):
            canon = canonical_letters(row["answer"])
            if not canon:
                errors.append(f"choice answer must contain option letters A-H, got {row['answer']!r}")
            elif isinstance(options, list) and not set(canon) <= set(LETTERS[: len(options)]):
                errors.append(
                    f"answer {canon!r} exceeds available options {LETTERS[: len(options)]}"
                )

    if "points" in row:
        pts = row["points"]
        if isinstance(pts, bool) or not isinstance(pts, (int, float)) or pts <= 0:
            errors.append(f"'points' must be a positive number, got {pts!r}")

    if "tags" in row and not isinstance(row["tags"], list):
        errors.append("'tags' must be a list")

    if "meta" in row and not isinstance(row["meta"], dict):
        errors.append("'meta' must be an object")

    return errors


def load_benchmark(
    path: Path,
    *,
    suites: Iterable[str] | None = None,
    tags: Iterable[str] | None = None,
    limit: int | None = None,
) -> list[BenchmarkItem]:
    """Load and validate a generic JSONL benchmark dataset."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Benchmark dataset not found: {p}")

    suite_filter = {s.strip() for s in suites if s.strip()} if suites else None
    tag_filter = {t.strip() for t in tags if t.strip()} if tags else None

    if limit is not None and limit < 0:
        raise ValueError(f"limit must be >= 0, got {limit}")

    items: list[BenchmarkItem] = []
    seen_ids: set[str] = set()
    for line_no, raw_line in enumerate(p.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{p}:{line_no}: invalid JSON: {exc}") from exc

        errs = validate_item(row)
        if errs:
            rid = row.get("id", "<missing>") if isinstance(row, dict) else "<non-object>"
            raise ValueError(f"{p}:{line_no} ({rid}): {'; '.join(errs)}")

        rid = str(row["id"]).strip()
        if rid in seen_ids:
            raise ValueError(f"{p}:{line_no}: duplicate id {rid!r}")
        seen_ids.add(rid)

        raw_opts = row.get("options") or []
        opts = [str(o).strip() for o in raw_opts]
        kind = str(row.get("kind") or ("choice" if opts else "open")).strip().lower()
        answer = canonical_letters(row["answer"]) if kind == "choice" else str(row["answer"]).strip()
        suite = str(row.get("suite") or "default").strip()
        item_tags = [str(t).strip() for t in (row.get("tags") or []) if str(t).strip()]

        if suite_filter and suite not in suite_filter:
            continue
        if tag_filter and not (set(item_tags) & tag_filter):
            continue

        items.append(
            BenchmarkItem(
                id=rid,
                question=str(row["question"]).strip(),
                answer=answer,
                options=opts,
                suite=suite,
                kind=kind,
                points=float(row.get("points", 1.0)),
                tags=item_tags,
                meta=dict(row.get("meta") or {}),
            )
        )

    if limit is not None:
        items = items[:limit]
    return items


def format_item_prompt(item: BenchmarkItem) -> str:
    """Return a single formatted question string with options labeled uniformly A..H."""
    stem = strip_choice_tag(item.question)
    if item.options:
        lines = [
            f"{LETTERS[idx]}. {_OPT_PREFIX.sub('', opt, count=1).strip()}"
            for idx, opt in enumerate(item.options)
        ]
        return stem + "\n" + "\n".join(lines)
    return stem

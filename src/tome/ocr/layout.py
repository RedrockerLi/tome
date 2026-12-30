"""Shared visual-line clustering and inline math-matrix anti-leak layout helpers."""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass
from typing import Sequence

from .splitter import _QUESTION_LABEL_RE, _line_option_letters, has_math_matrix_cue

_CJK_PROSE_RE = re.compile(r"[\u4e00-\u9fff]{2,}")


@dataclass
class VisualLine:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    had_leading_space: bool = False
    had_trailing_space: bool = False

    @property
    def y_mid(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def height(self) -> float:
        return max(1.0, self.y1 - self.y0)


def reorder_inline_matrix_rows(
    rows: list[list[VisualLine]],
    *,
    min_x: float,
    char_w: float,
    med_h: float,
) -> list[list[VisualLine]]:
    """Keep upper rows of tall inline math matrices anchored below their numbered question line."""
    ordered_rows = [sorted(r, key=lambda it: it.x0) for r in rows]
    idx = 1
    while idx < len(ordered_rows):
        anchor = ordered_rows[idx]
        first_item = anchor[0]
        if (
            first_item.x0 <= min_x + char_w * 3.0
            and _QUESTION_LABEL_RE.match(first_item.text)
        ):
            anchor_top = min(it.y0 for it in anchor)
            anchor_text = " ".join(it.text for it in anchor)
            first_j = idx
            for j in range(idx - 1, max(-1, idx - 5), -1):
                cand = ordered_rows[j]
                cand_bottom = max(it.y1 for it in cand)
                if (anchor_top - cand_bottom) > med_h * 2.5:
                    break
                if cand[0].x0 < first_item.x1 - 2.0:
                    break
                cand_text = " ".join(it.text for it in cand)
                if _CJK_PROSE_RE.search(cand_text) or _line_option_letters(cand_text):
                    break
                first_j = j

            if first_j < idx:
                lifted = ordered_rows[first_j:idx]
                combined_text = anchor_text + " " + " ".join(
                    it.text for r in lifted for it in r
                )
                if (
                    "=" in anchor_text
                    or has_math_matrix_cue(combined_text)
                    or ("(" in combined_text and ")" in combined_text)
                    or ("[" in combined_text and "]" in combined_text)
                ):
                    ordered_rows[first_j : idx + 1] = [anchor, *lifted]
        idx += 1
    return ordered_rows


def reconstruct_visual_rows(
    items: Sequence[VisualLine],
    *,
    min_line_tol: float,
    line_tol_ratio: float,
    min_char_w: float,
    allow_tight_join: bool,
) -> str:
    """Cluster positioned text items into visual rows preserving indentation and paragraph spacing."""
    if not items:
        return ""

    ordered = sorted(items, key=lambda it: (it.y_mid, it.x0))
    med_h = statistics.median(it.height for it in ordered)
    line_tol = max(min_line_tol, med_h * line_tol_ratio)
    min_x = min(it.x0 for it in ordered)
    char_w = max(min_char_w, med_h * 0.55)

    rows: list[list[VisualLine]] = []
    for it in ordered:
        if not rows:
            rows.append([it])
            continue
        prev_y = statistics.mean(x.y_mid for x in rows[-1])
        if abs(it.y_mid - prev_y) <= line_tol:
            rows[-1].append(it)
        else:
            rows.append([it])

    rows = reorder_inline_matrix_rows(rows, min_x=min_x, char_w=char_w, med_h=med_h)

    out_lines: list[str] = []
    prev_bottom: float | None = None
    for row in rows:
        row_top = min(it.y0 for it in row)
        row_bottom = max(it.y1 for it in row)
        if prev_bottom is not None and (row_top - prev_bottom) > med_h * 1.1:
            out_lines.append("")
        prev_bottom = row_bottom

        indent_pt = max(0.0, row[0].x0 - min_x)
        indent_spaces = min(16, int(round(indent_pt / char_w)))
        prefix = " " * indent_spaces if indent_spaces >= 3 else ""

        parts: list[str] = [row[0].text]
        for prev_it, cur_it in zip(row, row[1:]):
            gap = cur_it.x0 - prev_it.x1
            if gap > char_w * 2.2:
                sep = "  "
            elif (
                not allow_tight_join
                or gap > 0.5
                or prev_it.had_trailing_space
                or cur_it.had_leading_space
            ):
                sep = " "
            else:
                sep = ""
            parts.append(sep + cur_it.text)
        out_lines.append(prefix + "".join(parts))

    return "\n".join(out_lines).strip()

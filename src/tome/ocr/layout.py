"""Shared visual-line clustering and inline math-matrix anti-leak layout helpers."""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass
from typing import Any, Sequence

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


def filter_margin_bleed_items(
    items: Sequence[VisualLine],
    page_size: tuple[float, float] | None,
) -> tuple[list[VisualLine], list[VisualLine]]:
    """Filter isolated adjacent-page bleed fragments along image edges and corners."""
    if not page_size or len(items) < 4:
        return list(items), []
    W, H = float(page_size[0]), float(page_size[1])
    if W <= 0.0 or H <= 0.0:
        return list(items), []

    med_h = statistics.median(it.height for it in items)
    char_w = max(4.0, med_h * 0.55)
    body_xs = sorted(it.x0 for it in items if it.x0 > 0.04 * W)
    body_left = (
        body_xs[max(0, int(len(body_xs) * 0.15))]
        if body_xs
        else min(it.x0 for it in items)
    )

    kept: list[VisualLine] = []
    dropped: list[VisualLine] = []
    for it in items:
        txt = (it.text or "").strip()
        is_short = len(txt) <= 6 and not _line_option_letters(txt)
        is_left_bleed = (
            is_short
            and it.x0 <= 0.025 * W
            and it.x1 <= 0.07 * W
            and (body_left - it.x1) >= max(2.0 * char_w, 0.025 * W)
        )
        is_right_bleed = (
            is_short
            and it.x1 >= 0.975 * W
            and it.x0 >= 0.92 * W
            and (
                it.y0 <= 0.15 * H
                or it.y1 >= 0.85 * H
                or it.height > max(1.0, it.x1 - it.x0) * 1.15
            )
        )
        is_corner_bleed = (
            is_short
            and (it.y0 <= 0.025 * H or it.y1 >= 0.975 * H)
            and (it.x1 <= 0.08 * W or it.x0 >= 0.92 * W)
        )
        if is_left_bleed or is_right_bleed or is_corner_bleed:
            dropped.append(it)
        else:
            kept.append(it)

    if len(kept) < 2:
        return list(items), []
    return kept, dropped


def reconstruct_visual_rows(
    items: Sequence[VisualLine],
    *,
    min_line_tol: float,
    line_tol_ratio: float,
    min_char_w: float,
    allow_tight_join: bool,
    page_size: tuple[float, float] | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> str:
    """Cluster positioned text items into visual rows preserving indentation and paragraph spacing."""
    if not items:
        return ""

    kept_items, dropped_items = filter_margin_bleed_items(items, page_size)
    if diagnostics is not None and dropped_items:
        diagnostics["dropped_margin_boxes"] = [it.text for it in dropped_items]

    ordered = sorted(kept_items, key=lambda it: (it.y_mid, it.x0))
    med_h = statistics.median(it.height for it in ordered)
    line_tol = max(min_line_tol, med_h * line_tol_ratio)
    char_w = max(min_char_w, med_h * 0.55)

    # Guard global min_x against a single short left-edge outlier box.
    by_x = sorted(ordered, key=lambda it: it.x0)
    if (
        len(by_x) >= 4
        and (by_x[1].x0 - by_x[0].x0) > char_w * 4.0
        and len(by_x[0].text.strip()) <= 4
    ):
        min_x = by_x[1].x0
    else:
        min_x = by_x[0].x0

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

        first_text = row[0].text
        if _line_option_letters(first_text) or _QUESTION_LABEL_RE.match(first_text):
            prefix = ""
        else:
            indent_pt = max(0.0, row[0].x0 - min_x)
            indent_spaces = min(16, int(round(indent_pt / char_w)))
            prefix = " " * indent_spaces if indent_spaces >= 3 else ""

        parts: list[str] = [first_text]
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

"""Tests for generic question parsing and choice answer normalization."""

from __future__ import annotations

from tome.agent.prompts import build_user_prompt
from tome.question import normalize_choice_answer, parse_question


def test_parse_choice_and_strip_tag() -> None:
    pq = parse_question("（单选题）关于虚拟内存，下列哪项正确？\nA. 按需分页\nB. 无需页表\nC. 无限物理内存\nD. 禁止缺页")
    assert pq.is_choice is True
    assert pq.select_false is False
    assert pq.labels == "ABCD"
    assert not pq.stem.startswith("（单选题）")


def test_parse_negative_choice_and_open_question() -> None:
    neg = parse_question("Which of the following is incorrect?\n(A) Alpha\n(B) Beta\n(C) Gamma")
    assert neg.is_choice is True
    assert neg.select_false is True
    assert neg.labels == "ABC"

    open_q = parse_question("请推导快速排序的平均时间复杂度。")
    assert open_q.is_choice is False
    assert open_q.options == []


def test_normalize_choice_answer() -> None:
    text = "A 正确，依据一。B 错误，依据二。C 正确，依据三。D 错误，依据四。\n最终答案 AC"
    formatted, pick, warn = normalize_choice_answer(text, "ABCD", select_false=False)
    assert warn == ""
    assert pick == "AC"
    assert formatted.endswith("最终答案 AC")

    # Complete per-option verdicts override inconsistent trailing line.
    bad_tail = "A 正确，对。B 错误，错。C 正确，对。D 错误，错。\n最终答案 A"
    formatted2, pick2, warn2 = normalize_choice_answer(bad_tail, "ABCD", select_false=False)
    assert warn2 == ""
    assert pick2 == "AC"
    assert "最终答案 AC" in formatted2

    # Negative selection picks false options.
    neg_text = "A 正确，符合。B 错误，违背。C 正确，符合。D 错误，违背。\n最终答案 BD"
    _, pick3, warn3 = normalize_choice_answer(neg_text, "ABCD", select_false=True)
    assert warn3 == ""
    assert pick3 == "BD"

    # Contradictory verdict reports an error instead of returning a bogus pick.
    conflict = "A 正确。A 错误。\n最终答案 A"
    _, pick4, warn4 = normalize_choice_answer(conflict, "ABCD", select_false=False)
    assert pick4 == ""
    assert warn4 != ""


def test_single_block_prompt_keeps_context_and_stem_together() -> None:
    raw = "背景材料：设数组长度为 N=1024。\n\n请问下列哪项说法正确？\nA. 选项一\nB. 选项二"
    pq = parse_question(raw)
    assert pq.is_choice is True
    assert "背景材料:设数组长度为 N=1024。" in pq.stem
    prompt = build_user_prompt(pq, "")
    assert "【公共材料】" not in prompt
    assert prompt.startswith("【题目（不定项）】\n背景材料:设数组长度为 N=1024。")
    assert "A. 选项一" in prompt
    assert "B. 选项二" in prompt

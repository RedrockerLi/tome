"""Tests for generic question parsing and choice answer normalization."""

from __future__ import annotations

from tome.agent.prompts import build_user_prompt
from tome.question import normalize_choice_answer, parse_question


def test_parse_choice_and_strip_tag() -> None:
    pq = parse_question("（单选题）关于虚拟内存，下列哪项正确？\nA. 按需分页\nB. 无需页表\nC. 无限物理内存\nD. 禁止缺页")
    assert pq.is_choice is True
    assert pq.labels == "ABCD"
    assert not pq.stem.startswith("（单选题）")


def test_parse_negative_choice_and_open_question() -> None:
    neg = parse_question("Which of the following is incorrect?\n(A) Alpha\n(B) Beta\n(C) Gamma")
    assert neg.is_choice is True
    assert neg.labels == "ABC"

    open_q = parse_question("请推导快速排序的平均时间复杂度。")
    assert open_q.is_choice is False
    assert open_q.options == []


def test_normalize_choice_answer() -> None:
    text = "A 正确，依据一。B 错误，依据二。C 正确，依据三。D 错误，依据四。\n最终答案 AC"
    formatted, pick, warn = normalize_choice_answer(text, "ABCD")
    assert warn == ""
    assert pick == "AC"
    assert formatted.endswith("最终答案 AC")

    # Complete per-option verdicts conflicting with trailing line report an error instead of silently overwriting.
    bad_tail = "A 正确，对。B 错误，错。C 正确，对。D 错误，错。\n最终答案 A"
    _, pick2, warn2 = normalize_choice_answer(bad_tail, "ABCD")
    assert pick2 == ""
    assert "冲突" in warn2

    # Negative selection picks false options when prose verdicts match trailing answer consistently.
    neg_text = "A 正确，符合。B 错误，违背。C 正确，符合。D 错误，违背。\n最终答案 BD"
    _, pick3, warn3 = normalize_choice_answer(neg_text, "ABCD")
    assert warn3 == ""
    assert pick3 == "BD"

    # Contradictory verdict reports an error instead of returning a bogus pick.
    conflict = "A 正确。A 错误。\n最终答案 A"
    _, pick4, warn4 = normalize_choice_answer(conflict, "ABCD")
    assert pick4 == ""
    assert warn4 != ""


def test_normalize_choice_ignores_byte_units_and_option_text_letters() -> None:
    # Byte unit "B" after digits must not be misread as option B verdicts.
    bytes_text = (
        "逐项核对：\n"
        "- A. 256 B：错误。256 B 仅为 4 个粒度的跨度。\n"
        "- B. 128 B：错误。128 B 是 2 个粒度。\n"
        "- C. 512 B：错误。512 B 不是 6×64。\n"
        "- D. 384 B：正确。384 B 恰好等于 P×G。\n"
        "最终答案 D"
    )
    _, pick, warn = normalize_choice_answer(bytes_text, "ABCD")
    assert warn == ""
    assert pick == "D"

    # Inline byte unit verdicts in prose ("144000000 B 正确，96000000 B 错误") must not trigger false conflict.
    inline_bytes = (
        "- A. 144000000 B；12000000 FLOP：错误。虽然 144000000 B 正确，但 FLOP 错。\n"
        "- B. 96000000 B；24000000 FLOP：错误。96000000 B 错误。\n"
        "- C. 144000000 B；24 GB/s：错误。\n"
        "- D. 144000000 B；240 GB/s：正确。\n"
        "最终答案 D"
    )
    _, pick2, warn2 = normalize_choice_answer(inline_bytes, "ABCD")
    assert warn2 == ""
    assert pick2 == "D"

    # Option text that is itself a letter ("D. B：错误") must bind to D, not B.
    cfg_nodes = (
        "- A. A：错误。A 不在另一条路径上。\n"
        "- B. J：正确。J 是 S 的直接后支配节点。\n"
        "- C. E：错误。E 在 J 之后。\n"
        "- D. B：错误。B 不在 S→A→J→E 路径上。\n"
        "最终答案 B"
    )
    _, pick3, warn3 = normalize_choice_answer(cfg_nodes, "ABCD")
    assert warn3 == ""
    assert pick3 == "B"

    # "either (A) or (B)" / "neither (A) nor (B)" option text must bind to C/D, not B.
    either_or_single = (
        "- A. if, switch, do, for, while：错误，未涵盖边界条件。\n"
        "- B. Conditional boundary guards：错误，未涵盖其他控制流指令。\n"
        "- C. either (A) or (B)：正确，最具包容性。\n"
        "- D. neither (A) nor (B)：错误。\n"
        "最终答案 C"
    )
    _, pick4, warn4 = normalize_choice_answer(either_or_single, "ABCD")
    assert warn4 == ""
    assert pick4 == "C"

    # Prepositional "对" before English/Chinese object must not count as truth verdict.
    prep = "B 对 warp 0 的访存没有影响。\nA 错误。B 正确。C 错误。D 错误。\n最终答案 B"
    _, pick5, warn5 = normalize_choice_answer(prep, "ABCD")
    assert warn5 == ""
    assert pick5 == "B"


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



def test_normalize_choice_trailing_json_markdown_and_cross_check() -> None:
    # 1. Markdown analysis containing tricky contrastive prose + trailing fenced JSON block.
    q38_with_json = (
        "## 逐项判断\n"
        "- **A. 模式(1) 间隔 8 字节、2 次事务；模式(2) 间隔 128 字节、32 次事务** —— 正确。\n"
        "- **B. ...** —— 错误。\n"
        "- **C. ...** —— 错误。\n"
        "- **D. 模式(1) 间隔 16 字节、4 次事务；模式(2) 间隔 128 字节、32 次事务** —— 模式(2) 正确，但模式(1) 间隔与事务数均错，**错误**。\n\n"
        "```json\n"
        '{"judgments": {"A": true, "B": false, "C": false, "D": false}, "answer": "A"}\n'
        "```"
    )
    formatted, pick, warn = normalize_choice_answer(q38_with_json, "ABCD")
    assert pick == "A"
    assert warn == ""
    assert "```json" not in formatted
    assert formatted.endswith("最终答案 A")

    # 2. Multi-choice + reverse question uses unified JSON semantics (true = should be selected).
    neg_json = (
        "分析完成，B 与 D 表述错误，应入选。\n"
        '{"judgments": {"A": false, "B": true, "C": false, "D": true}, "answer": ["D", "B"]}'
    )
    formatted2, pick2, warn2 = normalize_choice_answer(neg_json, "ABCD")
    assert pick2 == "BD"
    assert warn2 == ""
    assert formatted2.endswith("最终答案 BD")

    # 3. Disagreement between JSON answer and judgments keeps answer and surfaces warning (no silent overwrite).
    mismatch = (
        "分析完毕。\n"
        "```json\n"
        '{"judgments": {"A": true, "B": false, "C": true, "D": false}, "answer": "A"}\n'
        "```"
    )
    formatted3, pick3, warn3 = normalize_choice_answer(mismatch, "ABCD")
    assert pick3 == "A"
    assert "不一致" in warn3
    assert formatted3.endswith("最终答案 A")

    # 4. Missing answer in JSON falls back to complete judgments.
    no_ans = '推导略。\n```json\n{"judgments": {"A": true, "B": false, "C": true, "D": false}}\n```'
    formatted4, pick4, warn4 = normalize_choice_answer(no_ans, "ABCD")
    assert pick4 == "AC"
    assert warn4 == ""
    assert formatted4.endswith("最终答案 AC")


def test_normalize_choice_legacy_fallback_handles_contrastive_clause_in_q38() -> None:
    q38_legacy = (
        "- **A. 模式(1)：间隔 8 字节、2 次事务；模式(2)：间隔 128 字节、32 次事务** —— 与上述推导完全一致，**正确**。\n"
        "- **B. 模式(1) 间隔 8 字节但只有 1 次事务；模式(2) 16 次事务** —— 跨度超 128B，**错误**。\n"
        "- **C. 模式(1) 间隔 4 字节、2 次事务；模式(2) 间隔 32 字节、8 次事务** —— 间隔应为 8B 与 128B，**错误**。\n"
        "- **D. 模式(1) 间隔 16 字节、4 次事务；模式(2) 间隔 128 字节、32 次事务** —— 模式(2) 正确，但模式(1) 间隔与事务数均错（16 字节对应 `A[t*4]`），**错误**。\n"
        "最终答案 A"
    )
    formatted, pick, warn = normalize_choice_answer(q38_legacy, "ABCD")
    assert pick == "A"
    assert warn == ""
    assert formatted.endswith("最终答案 A")


def test_choice_prompt_contract_and_prose_crosscheck() -> None:
    from tome.agent.prompts import build_system_prompt, build_wrapup_prompt
    from tome.config import KBProfile
    from tome.exam.risk import assess_question_risk
    from tome.models import SolveResult
    from pathlib import Path

    profile = KBProfile(
        name="demo",
        domain="Demo",
        kb_dir=Path("."),
        profile_path=Path("profile.yaml"),
    )
    pos_q = parse_question("1. B6 的直接支配节点是？\nA. B1\nB. B2\nC. B4\nD. B5")
    neg_q = parse_question("1. 下列哪项不正确？\nA. 甲\nB. 乙\nC. 丙\nD. 丁")
    sys_pos = build_system_prompt(profile, pos_q)
    sys_neg = build_system_prompt(profile, neg_q)
    assert sys_pos == sys_neg
    assert "`true` 表示应入选" in sys_pos
    assert "无论正反向" not in sys_pos
    assert "必须与 `judgments` 中所有值为 `true`" in sys_pos
    assert "【可用工具】" not in sys_pos

    wrap_pos = build_wrapup_prompt(pos_q, reason="time_budget", has_draft=True)
    wrap_neg = build_wrapup_prompt(neg_q, reason="time_budget", has_draft=True)
    assert wrap_pos == wrap_neg
    assert "`true` 表示应入选" in wrap_pos
    wrap_rounds = build_wrapup_prompt(pos_q, reason="max_tool_rounds", has_draft=False)
    assert "已达到工具调用轮次上限" in wrap_rounds
    assert "`true` 表示应入选" in wrap_rounds
    wrap_open_rounds = build_wrapup_prompt(parse_question("推导公式。"), reason="max_tool_rounds")
    assert "已达到工具调用轮次上限" in wrap_open_rounds
    assert "```json" not in wrap_open_rounds

    # Custom choice/open prompts append as supplementary section without overriding core contract.
    profile_custom = KBProfile(
        name="demo",
        domain="Demo",
        kb_dir=Path("."),
        profile_path=Path("profile.yaml"),
        agent={
            "choice_system_prompt": "注意检查边界条件。",
            "open_system_prompt": "写出单位。",
        },
    )
    sys_choice_custom = build_system_prompt(profile_custom, pos_q)
    assert "【学科补充要求】\n注意检查边界条件。" in sys_choice_custom
    assert "不得替代当前题面条件" in sys_choice_custom
    assert "```json" in sys_choice_custom

    open_q = parse_question("请计算速度。")
    sys_open_custom = build_system_prompt(profile_custom, open_q)
    assert "【学科补充要求】\n写出单位。" in sys_open_custom
    assert "不得替代当前题面条件" in sys_open_custom
    assert "【作答规范】" in sys_open_custom

    # Q46-style response with ✓/✗ symbols matching JSON answer="C" despite broad judgments.
    q46_resp = (
        "## 逐项分析\n"
        "- **A. B1**：不是最近的直接支配节点。✗\n"
        "- **B. B2**：B4 更近，不是直接支配节点。✗\n"
        "- **C. B4**：最近的严格支配者。✓\n"
        "- **D. B5**：不支配 B6。✗\n\n"
        "```json\n"
        '{"judgments": {"A": true, "B": true, "C": true, "D": false}, "answer": "C"}\n'
        "```"
    )
    formatted, pick, warn = normalize_choice_answer(q46_resp, "ABCD")
    assert pick == "C"
    assert "正文逐项分析与 answer 一致" in warn
    assert formatted.endswith("最终答案 C")

    sr = SolveResult(
        status="done",
        answer=formatted,
        pick=pick,
        warning=warn,
        answer_extraction_method="json",
        raw_trailing_json={"judgments": {"A": True, "B": True, "C": True, "D": False}, "answer": "C"},
    )
    assert sr.diagnostics_dict()["raw_trailing_json"]["answer"] == "C"
    assessment = assess_question_risk(sr)
    assert assessment.risk_level == "medium"
    assert any(f.code == "answer_warning" and f.severity == "medium" for f in assessment.flags)

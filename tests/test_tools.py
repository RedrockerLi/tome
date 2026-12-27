"""Tests for ToolRegistry, dynamic search_knowledge schema, and safe AST calculator."""

from __future__ import annotations

import json

import pytest

from tome.tools.calculator import create_calculator_tool, safe_calculate
from tome.tools.registry import ToolRegistry, ToolSpec


def test_safe_calculate_valid() -> None:
    assert safe_calculate("ceil(1000 / 256) * 256")["result"] == 1024
    assert safe_calculate("gcd(32, 33)")["result"] == 1
    assert safe_calculate("2^10")["result"] == 1024
    assert safe_calculate("log2(64)")["result"] == 6
    assert safe_calculate("comb(5, 2)")["result"] == 10
    assert safe_calculate("17 // 5 + 17 % 5")["result"] == 5


@pytest.mark.parametrize(
    "bad_expr",
    [
        "__import__('os').system('echo hi')",
        "open('/etc/passwd')",
        "2 ** 5000",
        "x + 1",
        "(1).bit_length()",
        "lambda x: x",
    ],
)
def test_safe_calculate_blocks_unsafe(bad_expr: str) -> None:
    with pytest.raises(Exception):
        safe_calculate(bad_expr)


def test_tool_registry_execution_and_errors() -> None:
    reg = ToolRegistry()
    reg.register(create_calculator_tool())
    reg.register(
        ToolSpec(
            name="echo",
            description="echo tool",
            parameters={"type": "object", "properties": {"msg": {"type": "string"}}},
            handler=lambda msg: {"echo": msg},
        )
    )
    schemas = reg.openai_tools()
    assert len(schemas) == 2

    out, ok = reg.execute("calculate", '{"expression": "floor(7 / 2)"}')
    assert ok is True
    assert json.loads(out)["result"] == 3

    out2, ok2 = reg.execute("calculate", '{"expression": "1 / 0"}')
    assert ok2 is False
    assert "error" in json.loads(out2)

    out3, ok3 = reg.execute("missing_tool", "{}")
    assert ok3 is False
    assert "Unknown tool" in json.loads(out3)["error"]

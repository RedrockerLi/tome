"""Safe AST-whitelisted mathematical expression calculator tool."""

from __future__ import annotations

import ast
import math
import operator
from typing import Any, Callable

from tome.tools.registry import ToolSpec

_MAX_EXPR_LEN = 500
_MAX_EXPONENT = 1000
_MAX_ABS_INT_POW = 10_000_000

_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "ceil": math.ceil,
    "floor": math.floor,
    "round": round,
    "abs": abs,
    "sqrt": math.sqrt,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "gcd": math.gcd,
    "lcm": math.lcm,
    "min": min,
    "max": max,
    "pow": pow,
    "comb": math.comb,
    "perm": math.perm,
}

_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _safe_pow(base: Any, exp: Any) -> Any:
    if isinstance(exp, (int, float)) and abs(exp) > _MAX_EXPONENT:
        raise ValueError(f"Exponent {exp} exceeds safe limit ({_MAX_EXPONENT}).")
    if isinstance(base, (int, float)) and abs(base) > _MAX_ABS_INT_POW and isinstance(exp, (int, float)) and exp > 2:
        raise ValueError("Base too large for exponentiation.")
    return base**exp


def _eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported constant: {node.value!r}")
        return node.value
    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        raise ValueError(f"Unsupported identifier: {node.id!r}")
    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_fn(_eval_node(node.operand))
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow):
            return _safe_pow(left, right)
        op_fn = _BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        return op_fn(left, right)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
            raise ValueError("Only whitelisted math functions are allowed.")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported.")
        args = [_eval_node(a) for a in node.args]
        if node.func.id == "pow" and len(args) == 2:
            return _safe_pow(args[0], args[1])
        return _SAFE_FUNCS[node.func.id](*args)
    raise ValueError(f"Unsupported syntax node: {type(node).__name__}")


def safe_calculate(expression: str) -> dict[str, Any]:
    """Safely evaluate a pure mathematical expression using an AST whitelist."""
    expr = str(expression or "").strip()
    if not expr:
        raise ValueError("expression must not be empty")
    if len(expr) > _MAX_EXPR_LEN:
        raise ValueError(f"expression exceeds max length ({_MAX_EXPR_LEN})")
    expr = expr.replace("×", "*").replace("÷", "/").replace("−", "-").replace("^", "**")
    tree = ast.parse(expr, mode="eval")
    result = _eval_node(tree)
    if isinstance(result, float):
        if math.isnan(result) or math.isinf(result):
            raise ValueError(f"Result is non-finite: {result}")
        if result.is_integer() and abs(result) < 1e15:
            display = int(result)
        else:
            display = result
    else:
        display = result
    return {"expression": expression, "result": display}


def create_calculator_tool() -> ToolSpec:
    """Create the optional calculate ToolSpec."""
    return ToolSpec(
        name="calculate",
        description=(
            "Safely evaluate pure mathematical expressions (arithmetic, //, %, **, "
            "ceil, floor, round, abs, sqrt, log, log2, log10, gcd, lcm, min, max, "
            "pow, comb, perm, pi, e). Use to verify numerical steps accurately."
        ),
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Mathematical expression to evaluate, e.g. 'ceil(1000 / 256) * 256'.",
                }
            },
            "required": ["expression"],
        },
        handler=safe_calculate,
    )

"""Safe AST-whitelisted mathematical expression calculator tool and auto-gating."""

from __future__ import annotations

import ast
import math
import operator
import re
import struct
from typing import Any, Callable

from tome.models import ParsedQuestion
from tome.tools.registry import ToolSpec

_MAX_EXPR_LEN = 500
_MAX_TOTAL_STEPS_CHARS = 4000
_DEFAULT_MAX_STEPS = 24
_MAX_EXPONENT = 1000
_MAX_ABS_INT_POW = 10_000_000
_MAX_BIT_INT = 1 << 64
_MAX_SHIFT = 64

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


def _require_num(x: Any) -> int | float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f"Expected numeric value, got {type(x).__name__}")
    return x


def _require_int(x: Any) -> int:
    if isinstance(x, bool) or not isinstance(x, int):
        raise ValueError(f"Expected integer value, got {type(x).__name__}")
    return x


def _f32(x: Any) -> float:
    val = float(_require_num(x))
    if math.isnan(val) or math.isinf(val):
        raise ValueError(f"Non-finite value: {val}")
    try:
        packed = struct.pack("!f", val)
    except OverflowError as exc:
        raise ValueError(f"Value overflows binary32: {val}") from exc
    out = struct.unpack("!f", packed)[0]
    if math.isnan(out) or math.isinf(out):
        raise ValueError(f"Non-finite binary32 value: {out}")
    return out


def _fadd_rn(a: Any, b: Any) -> float:
    return _f32(_f32(a) + _f32(b))


def _fsub_rn(a: Any, b: Any) -> float:
    return _f32(_f32(a) - _f32(b))


def _fmul_rn(a: Any, b: Any) -> float:
    return _f32(_f32(a) * _f32(b))


def _fdiv_rn(a: Any, b: Any) -> float:
    return _f32(_f32(a) / _f32(b))


def _fma_rn(a: Any, b: Any, c: Any) -> float:
    fa, fb, fc = _f32(a), _f32(b), _f32(c)
    if hasattr(math, "fma"):
        return _f32(math.fma(fa, fb, fc))
    return _f32(fa * fb + fc)


def _ulp32(x: Any) -> float:
    val = abs(_f32(x))
    bits = struct.unpack("!I", struct.pack("!f", val))[0]
    nxt = struct.unpack("!f", struct.pack("!I", bits + 1))[0]
    if math.isnan(nxt) or math.isinf(nxt):
        raise ValueError(f"ULP overflows binary32 at {val}")
    return nxt - val


def _bit_and(a: Any, b: Any) -> int:
    ia, ib = _require_int(a), _require_int(b)
    if abs(ia) > _MAX_BIT_INT or abs(ib) > _MAX_BIT_INT:
        raise ValueError("Bitwise operand out of safe range.")
    return ia & ib


def _bit_or(a: Any, b: Any) -> int:
    ia, ib = _require_int(a), _require_int(b)
    if abs(ia) > _MAX_BIT_INT or abs(ib) > _MAX_BIT_INT:
        raise ValueError("Bitwise operand out of safe range.")
    return ia | ib


def _bit_xor(a: Any, b: Any) -> int:
    ia, ib = _require_int(a), _require_int(b)
    if abs(ia) > _MAX_BIT_INT or abs(ib) > _MAX_BIT_INT:
        raise ValueError("Bitwise operand out of safe range.")
    return ia ^ ib


def _shl(a: Any, n: Any) -> int:
    ia, in_ = _require_int(a), _require_int(n)
    if abs(ia) > _MAX_BIT_INT or not (0 <= in_ <= _MAX_SHIFT):
        raise ValueError("Shift operand out of safe range.")
    return ia << in_


def _shr(a: Any, n: Any) -> int:
    ia, in_ = _require_int(a), _require_int(n)
    if abs(ia) > _MAX_BIT_INT or not (0 <= in_ <= _MAX_SHIFT):
        raise ValueError("Shift operand out of safe range.")
    return ia >> in_


def _popc(x: Any) -> int:
    ix = _require_int(x)
    if not (0 <= ix <= _MAX_BIT_INT):
        raise ValueError("popc requires a non-negative integer <= 2^64.")
    return ix.bit_count()


def _ffs(x: Any) -> int:
    ix = _require_int(x)
    if not (0 <= ix <= _MAX_BIT_INT):
        raise ValueError("ffs requires a non-negative integer <= 2^64.")
    return 0 if ix == 0 else (ix & -ix).bit_length()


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
    "f32": _f32,
    "fadd_rn": _fadd_rn,
    "fsub_rn": _fsub_rn,
    "fmul_rn": _fmul_rn,
    "fdiv_rn": _fdiv_rn,
    "fma_rn": _fma_rn,
    "ulp32": _ulp32,
    "bit_and": _bit_and,
    "bit_or": _bit_or,
    "bit_xor": _bit_xor,
    "shl": _shl,
    "shr": _shr,
    "popc": _popc,
    "ffs": _ffs,
}

_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

_RESERVED_NAMES = frozenset(_SAFE_FUNCS.keys()) | frozenset(_SAFE_CONSTS.keys())


def _safe_pow(base: Any, exp: Any) -> Any:
    if isinstance(exp, (int, float)) and abs(exp) > _MAX_EXPONENT:
        raise ValueError(f"Exponent {exp} exceeds safe limit ({_MAX_EXPONENT}).")
    if isinstance(base, (int, float)) and abs(base) > _MAX_ABS_INT_POW and isinstance(exp, (int, float)) and exp > 2:
        raise ValueError("Base too large for exponentiation.")
    return base**exp


def _eval_node(node: ast.AST, env: dict[str, int | float] | None = None) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, env)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported constant: {node.value!r}")
        return node.value
    if isinstance(node, ast.Name):
        if env and node.id in env:
            return env[node.id]
        if node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        raise ValueError(f"Unsupported identifier: {node.id!r}")
    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_fn(_eval_node(node.operand, env))
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, env)
        right = _eval_node(node.right, env)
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
        args = [_eval_node(a, env) for a in node.args]
        if node.func.id == "pow" and len(args) == 2:
            return _safe_pow(args[0], args[1])
        return _SAFE_FUNCS[node.func.id](*args)
    raise ValueError(f"Unsupported syntax node: {type(node).__name__}")


def _format_num(result: Any) -> int | float:
    if isinstance(result, bool) or not isinstance(result, (int, float)):
        raise ValueError(f"Non-numeric result: {result!r}")
    if isinstance(result, float):
        if math.isnan(result) or math.isinf(result):
            raise ValueError(f"Result is non-finite: {result}")
        if result.is_integer() and abs(result) < 1e15:
            return int(result)
        return result
    return result


def _normalize_expr(raw: str) -> str:
    expr = str(raw or "").strip()
    if not expr:
        raise ValueError("expression must not be empty")
    if len(expr) > _MAX_EXPR_LEN:
        raise ValueError(f"expression exceeds max length ({_MAX_EXPR_LEN})")
    return expr.replace("×", "*").replace("÷", "/").replace("−", "-").replace("^", "**")


def _eval_step(raw_step: str, env: dict[str, int | float]) -> tuple[str | None, int | float]:
    expr = _normalize_expr(raw_step)
    mod = ast.parse(expr, mode="exec")
    if len(mod.body) != 1:
        raise ValueError("Each step must contain exactly one expression or assignment.")
    stmt = mod.body[0]
    if isinstance(stmt, ast.Expr):
        val = _format_num(_eval_node(stmt.value, env))
        return None, val
    if isinstance(stmt, ast.Assign):
        if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
            raise ValueError("Only single variable assignments (name = expr) are supported.")
        var_name = stmt.targets[0].id
        if var_name.startswith("_") or var_name in _RESERVED_NAMES:
            raise ValueError(f"Invalid variable name: {var_name!r}")
        val = _format_num(_eval_node(stmt.value, env))
        env[var_name] = val
        return var_name, val
    raise ValueError(f"Unsupported statement type: {type(stmt).__name__}")


def safe_calculate(
    expression: str = "",
    steps: list[str] | None = None,
    *,
    max_steps: int = _DEFAULT_MAX_STEPS,
) -> dict[str, Any]:
    """Safely evaluate a single expression or a batched sequence of expressions/assignments."""
    if steps is not None:
        if not isinstance(steps, list) or not steps:
            raise ValueError("steps must be a non-empty list of expressions")
        limit = max(1, int(max_steps))
        if len(steps) > limit:
            raise ValueError(f"steps count ({len(steps)}) exceeds max_steps ({limit})")
        if sum(len(str(s or "")) for s in steps) > _MAX_TOTAL_STEPS_CHARS:
            raise ValueError(f"total steps length exceeds {_MAX_TOTAL_STEPS_CHARS} characters")
        env: dict[str, int | float] = {}
        step_results: list[dict[str, Any]] = []
        last_val: int | float = 0
        for raw_step in steps:
            var_name, val = _eval_step(str(raw_step), env)
            entry: dict[str, Any] = {"step": str(raw_step).strip(), "result": val}
            if var_name is not None:
                entry["var"] = var_name
            step_results.append(entry)
            last_val = val
        return {
            "steps": step_results,
            "result": last_val,
            "vars": env,
        }

    expr = _normalize_expr(expression)
    tree = ast.parse(expr, mode="eval")
    display = _format_num(_eval_node(tree))
    return {"expression": expression, "result": display}


# --- Domain-agnostic auto-gating heuristic ---

_RE_GATE_CODE = re.compile(
    r"```|\bfor\s*\(|\bwhile\s*\(|\b(?:__global__|__fadd|__fmul|__fsub|__fdiv|__ballot|__popc|__ffs)\b|\+=|>>=|<<="
)
_RE_GATE_STRICT_FP_HEX = re.compile(
    r"\b0x[0-9a-fA-F]+\b|"
    r"\b\d+(?:\.\d+)?[eE][+-]?\d+\b|"
    r"\b\d+\.\d+[fF]\b|"
    r"\d+\s*(?:\^\s*\d+|[²³⁴⁵⁶⁷⁸⁹⁰¹]+)"
)
_RE_GATE_DECIMAL = re.compile(r"\b\d+\.\d+\b")
_RE_GATE_VERSION_DECIMAL = re.compile(
    r"(?:fig\.?|table|section|sec\.?|chapter|ch\.?|cuda|opencl|openmp|opengl|sm_|v|第)\s*\d+\.\d+",
    re.IGNORECASE,
)
_RE_GATE_INT = re.compile(r"\b\d+\b")
_RE_GATE_UNIT_OR_MATH = re.compile(
    r"(?:\b(?:KiB|MiB|GiB|TiB|KB|MB|GB|TB|ms|us|ns|MHz|GHz|FLOP|FLOPS|GFLOP|TFLOP|ULP|ceil|floor|mod|gcd|lcm|log2)\b|"
    r"(?<=\d)\s*(?:B|%|bit|bits|byte|bytes)\b|"
    r"[×÷*/%=]|"
    r"计算|带宽|吞吐|利用率|占用率|舍入|精度|误差|周期|拍数|字节|行距|偏移|线性号|多少|总计|求和|归约|平方|占比|比例|加速比|"
    r"\b(?:throughput|bandwidth|utilization|occupancy|latency|bytes|cycles|round(?:ing)?|precision)\b)",
    re.IGNORECASE,
)


def should_enable_calculator(
    parsed_q: ParsedQuestion,
    *,
    extra_keywords: list[str] | None = None,
) -> tuple[bool, list[str]]:
    """Domain-agnostic rule-based gate deciding whether to expose `calculate` for a question."""
    parts = [parsed_q.stem or parsed_q.raw_text]
    if parsed_q.options:
        parts.extend(opt.text for opt in parsed_q.options)
    full = "\n".join(p for p in parts if p)
    if not full:
        return False, []

    reasons: list[str] = []
    if _RE_GATE_CODE.search(full):
        reasons.append("code")
    if _RE_GATE_STRICT_FP_HEX.search(full):
        reasons.append("fp_sci_hex")

    has_unit_math = bool(_RE_GATE_UNIT_OR_MATH.search(full))
    if not reasons and has_unit_math:
        cleaned = _RE_GATE_VERSION_DECIMAL.sub(" ", full)
        if _RE_GATE_DECIMAL.search(cleaned):
            reasons.append("decimal_math")

    nums = [int(x) for x in _RE_GATE_INT.findall(full)]
    if has_unit_math and len(nums) >= 4:
        reasons.append("multi_num_math")
    elif has_unit_math and len(nums) >= 2 and any(n >= 1000 for n in nums):
        reasons.append("large_num_math")

    if extra_keywords:
        low = full.lower()
        for kw in extra_keywords:
            k = str(kw or "").strip().lower()
            if k and k in low:
                reasons.append(f"keyword:{k}")
                break

    return bool(reasons), reasons


def create_calculator_tool(
    *,
    max_calls: int = 2,
    max_steps: int = _DEFAULT_MAX_STEPS,
) -> ToolSpec:
    """Create the optional calculate ToolSpec with batched steps and per-question call quota."""
    quota = int(max_calls)
    step_limit = max(1, int(max_steps))
    calls_used = 0

    def _handler(
        expression: str = "",
        steps: list[str] | None = None,
    ) -> dict[str, Any]:
        nonlocal calls_used
        if quota > 0 and calls_used >= quota:
            raise RuntimeError(
                f"Calculator call quota ({quota}) reached for this question. "
                "Do not call calculate again; finalize your answer with existing results."
            )
        calls_used += 1
        return safe_calculate(expression=expression, steps=steps, max_steps=step_limit)

    return ToolSpec(
        name="calculate",
        description=(
            "Safely evaluate batched multi-step math expressions (`steps`) or a single `expression`. "
            "Supports arithmetic (+, -, *, /, //, %, **), variable bindings (`a = ...`), "
            "ceil, floor, round, abs, sqrt, log, log2, log10, gcd, lcm, min, max, pow, comb, perm, pi, e, "
            "IEEE binary32 rounding (f32, fadd_rn, fsub_rn, fmul_rn, fdiv_rn, fma_rn, ulp32), "
            "and bitwise helpers (bit_and, bit_or, bit_xor, shl, shr, popc, ffs). "
            "Prefer calling once with all steps packed into `steps` for exact binary32 rounding, "
            "bitmask counting, large-number/unit conversions, or 3+ step chains; "
            "skip calling for trivial mental arithmetic (2-digit ops or simple powers of 2)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Recommended: ordered list of expressions or assignments evaluated sequentially, "
                        "e.g. ['bytes = 12000000 * 12', 'bw = bytes / 0.6e-3 / 1e9']. "
                        f"Max {step_limit} steps per call."
                    ),
                },
                "expression": {
                    "type": "string",
                    "description": "Single mathematical expression (use `steps` whenever computing >1 value).",
                },
            },
        },
        handler=_handler,
    )

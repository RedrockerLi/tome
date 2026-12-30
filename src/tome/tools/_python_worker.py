"""Isolated subprocess worker for controlled, zero-import Python computation.

This module intentionally has zero dependencies on ``tome`` so it can be executed
directly with ``python -E -P _python_worker.py``.
"""

from __future__ import annotations

import ast
import bisect
import cmath
import collections
import decimal
import fractions
import functools
import heapq
import io
import itertools
import json
import math
import operator
import os
import re
import site
import statistics
import struct
import sys
import traceback
from typing import Any

try:
    import resource
except ImportError:  # pragma: no cover - non-POSIX fallback
    resource = None  # type: ignore[assignment]

_MAX_BIT_INT = 1 << 64
_MAX_SHIFT = 64
_MAX_INT_JSON_DIGITS = 200
_MAX_COLLECTION_ITEMS = 64
_MAX_DICT_ITEMS = 32
_LAST_EXPR_SENTINEL = "_tome_last_expr_"

_ALLOWED_LIB_NAMES = frozenset({"numpy", "sympy", "mpmath", "networkx", "scipy"})
_SCIPY_SUBMODULES = ("linalg", "optimize", "stats", "integrate", "signal", "special", "sparse")

_BLOCKED_BUILTIN_NAMES = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "breakpoint",
        "input",
        "memoryview",
        "help",
        "exit",
        "quit",
    }
)

_BLOCKED_IO_ATTRS = frozenset(
    {
        "save",
        "savez",
        "savez_compressed",
        "savetxt",
        "load",
        "loadtxt",
        "genfromtxt",
        "fromfile",
        "tofile",
        "memmap",
        "ctypeslib",
        "to_csv",
        "read_csv",
    }
)

_BLOCKED_AUDIT_EVENTS = frozenset(
    {
        "subprocess.Popen",
        "os.system",
        "os.posix_spawn",
        "os.fork",
        "os.forkpty",
        "os.exec",
        "os.kill",
        "os.killpg",
        "socket.connect",
        "socket.bind",
        "socket.sendto",
        "socket.getaddrinfo",
        "urllib.Request",
        "http.client.connect",
        "os.remove",
        "os.unlink",
        "os.rmdir",
        "os.mkdir",
        "os.rename",
        "os.replace",
        "os.chmod",
        "os.chown",
        "os.symlink",
        "os.link",
        "os.truncate",
        "shutil.rmtree",
        "shutil.move",
        "shutil.copyfile",
        "tempfile.mkstemp",
        "tempfile.mkdtemp",
    }
)

_WRITE_OPEN_FLAGS = (
    getattr(os, "O_WRONLY", 0)
    | getattr(os, "O_RDWR", 0)
    | getattr(os, "O_CREAT", 0)
    | getattr(os, "O_TRUNC", 0)
)


# --- Pre-injected numeric / IEEE binary32 / bitwise helpers ---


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


def _safe_type(*args: Any) -> type[Any]:
    if len(args) != 1:
        raise TypeError("Dynamic type creation is disabled in python_calc.")
    return type(args[0])


def _apply_resource_limits(memory_limit_mb: int, cpu_limit_sec: float) -> None:
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(4300)
    if resource is None:
        return

    def _set_clamped(limit_kind: int, desired: int) -> None:
        try:
            soft, hard = resource.getrlimit(limit_kind)
            if hard != resource.RLIM_INFINITY and desired > hard:
                desired = hard
            target_hard = hard if hard != resource.RLIM_INFINITY else desired
            resource.setrlimit(limit_kind, (desired, target_hard))
        except (OSError, ValueError):
            pass

    if memory_limit_mb > 0 and hasattr(resource, "RLIMIT_AS"):
        _set_clamped(resource.RLIMIT_AS, int(memory_limit_mb) * 1024 * 1024)
    if cpu_limit_sec > 0 and hasattr(resource, "RLIMIT_CPU"):
        _set_clamped(resource.RLIMIT_CPU, max(1, math.ceil(float(cpu_limit_sec))))
    if hasattr(resource, "RLIMIT_FSIZE"):
        _set_clamped(resource.RLIMIT_FSIZE, 0)


def _compute_allowed_read_roots() -> tuple[str, ...]:
    candidates: set[str] = set()
    for p in (sys.prefix, sys.base_prefix):
        if p:
            candidates.add(os.path.realpath(p))
    try:
        for p in site.getsitepackages():
            if p:
                candidates.add(os.path.realpath(p))
    except Exception:
        pass
    try:
        if getattr(site, "ENABLE_USER_SITE", True):
            user_site = site.getusersitepackages()
            if isinstance(user_site, str) and user_site:
                candidates.add(os.path.realpath(user_site))
    except Exception:
        pass
    return tuple(sorted(candidates))


def _install_audit_hook(allowed_roots: tuple[str, ...]) -> None:
    def _audit_hook(event: str, args: tuple[Any, ...]) -> None:
        if event in _BLOCKED_AUDIT_EVENTS:
            raise PermissionError(f"Blocked operation in python_calc: {event}")
        if event == "open":
            path = args[0] if len(args) > 0 else None
            mode = args[1] if len(args) > 1 else ""
            flags = args[2] if len(args) > 2 else 0
            mode_s = str(mode or "")
            if any(c in mode_s for c in "wax+") or (
                isinstance(flags, int) and (flags & _WRITE_OPEN_FLAGS)
            ):
                raise PermissionError(f"File write is blocked in python_calc: {path!r}")
            if isinstance(path, int):
                raise PermissionError("Opening raw file descriptors is blocked in python_calc.")
            if isinstance(path, (str, bytes)):
                resolved = os.path.realpath(os.fsdecode(path))
                if not any(resolved == root or resolved.startswith(root + os.sep) for root in allowed_roots):
                    raise PermissionError(f"File read outside Python runtime is blocked: {path!r}")

    sys.addaudithook(_audit_hook)


def _build_safe_builtins() -> dict[str, Any]:
    return {
        "abs": abs,
        "all": all,
        "any": any,
        "bin": bin,
        "bool": bool,
        "bytearray": bytearray,
        "bytes": bytes,
        "callable": callable,
        "chr": chr,
        "complex": complex,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "format": format,
        "frozenset": frozenset,
        "hash": hash,
        "hex": hex,
        "int": int,
        "isinstance": isinstance,
        "issubclass": issubclass,
        "iter": iter,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "next": next,
        "oct": oct,
        "ord": ord,
        "pow": pow,
        "print": print,
        "range": range,
        "repr": repr,
        "reversed": reversed,
        "round": round,
        "set": set,
        "slice": slice,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "type": _safe_type,
        "zip": zip,
        "ArithmeticError": ArithmeticError,
        "AssertionError": AssertionError,
        "AttributeError": AttributeError,
        "Exception": Exception,
        "IndexError": IndexError,
        "KeyError": KeyError,
        "LookupError": LookupError,
        "OverflowError": OverflowError,
        "RuntimeError": RuntimeError,
        "StopIteration": StopIteration,
        "TypeError": TypeError,
        "ValueError": ValueError,
        "ZeroDivisionError": ZeroDivisionError,
    }


def _build_preinjected_globals(libraries: list[str]) -> dict[str, Any]:
    env: dict[str, Any] = {
        "__builtins__": _build_safe_builtins(),
        "__name__": "__python_calc__",
        # Always pre-injected stdlib modules.
        "math": math,
        "cmath": cmath,
        "fractions": fractions,
        "decimal": decimal,
        "statistics": statistics,
        "itertools": itertools,
        "functools": functools,
        "collections": collections,
        "heapq": heapq,
        "bisect": bisect,
        "operator": operator,
        "struct": struct,
        "re": re,
        "json": json,
        # Direct math / exact-number / collection aliases.
        "pi": math.pi,
        "e": math.e,
        "inf": math.inf,
        "nan": math.nan,
        "ceil": math.ceil,
        "floor": math.floor,
        "sqrt": math.sqrt,
        "log": math.log,
        "log2": math.log2,
        "log10": math.log10,
        "exp": math.exp,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "gcd": math.gcd,
        "lcm": math.lcm,
        "comb": math.comb,
        "perm": math.perm,
        "isqrt": math.isqrt,
        "prod": math.prod,
        "Fraction": fractions.Fraction,
        "Decimal": decimal.Decimal,
        "Counter": collections.Counter,
        "defaultdict": collections.defaultdict,
        "deque": collections.deque,
        "lru_cache": functools.lru_cache,
        "accumulate": itertools.accumulate,
        "permutations": itertools.permutations,
        "combinations": itertools.combinations,
        "product": itertools.product,
        # IEEE binary32 & bitwise helpers.
        "f32": _f32,
        "fadd_rn": _fadd_rn,
        "fsub_rn": _fsub_rn,
        "fmul_rn": _fmul_rn,
        "fdiv_rn": _fdiv_rn,
        "fma_rn": _fma_rn,
        "ulp32": _ulp32,
        "popc": _popc,
        "ffs": _ffs,
        "bit_and": _bit_and,
        "bit_or": _bit_or,
        "bit_xor": _bit_xor,
        "shl": _shl,
        "shr": _shr,
    }

    for lib in libraries:
        if lib not in _ALLOWED_LIB_NAMES:
            continue
        if lib == "numpy":
            import numpy as _np

            env["np"] = _np
            env["numpy"] = _np
        elif lib == "sympy":
            import sympy as _sp

            env["sp"] = _sp
            env["sympy"] = _sp
        elif lib == "mpmath":
            import mpmath as _mp

            env["mp"] = _mp
            env["mpmath"] = _mp
        elif lib == "networkx":
            import networkx as _nx

            env["nx"] = _nx
            env["networkx"] = _nx
        elif lib == "scipy":
            import scipy as _scipy

            for sub in _SCIPY_SUBMODULES:
                try:
                    mod = __import__(f"scipy.{sub}", fromlist=[sub])
                    setattr(_scipy, sub, mod)
                except ImportError:
                    continue
            env["scipy"] = _scipy

    return env


def _validate_ast_defensive(tree: ast.Module) -> None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError(
                "Import statements are disabled in python_calc. Remove all import lines and use pre-injected globals directly."
            )
        if isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("__") and attr.endswith("__"):
                raise ValueError(f"Access to dunder attribute '{attr}' is blocked in python_calc.")
            if attr in _BLOCKED_IO_ATTRS or attr.startswith(("read_", "write_")):
                raise ValueError(f"Access to I/O/FFI attribute '{attr}' is blocked in python_calc.")
        if isinstance(node, ast.Name) and node.id in _BLOCKED_BUILTIN_NAMES:
            raise ValueError(f"Use of '{node.id}' is blocked in python_calc.")


def _rewrite_trailing_expr(tree: ast.Module) -> ast.Module:
    if not tree.body:
        return tree
    last = tree.body[-1]
    if not isinstance(last, ast.Expr):
        return tree
    val = last.value
    if (
        isinstance(val, ast.Call)
        and isinstance(val.func, ast.Name)
        and val.func.id == "print"
    ):
        return tree
    tree.body[-1] = ast.Assign(
        targets=[ast.Name(id=_LAST_EXPR_SENTINEL, ctx=ast.Store())],
        value=val,
    )
    ast.fix_missing_locations(tree)
    return tree


def _truncate_text(text: str, max_chars: int) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    if max_chars <= 3:
        return text[:max_chars], True
    return text[: max_chars - 3] + "...", True


def _serialize_value(val: Any, max_chars: int = 1000, _depth: int = 0) -> Any:
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, int):
        if abs(val) >= 10**_MAX_INT_JSON_DIGITS:
            s, _ = _truncate_text(str(val), max_chars)
            return s
        return val
    if isinstance(val, float):
        if math.isnan(val):
            return "NaN"
        if math.isinf(val):
            return "+Infinity" if val > 0 else "-Infinity"
        return val
    if isinstance(val, str):
        s, _ = _truncate_text(val, max_chars)
        return s

    tmod = type(val).__module__
    if tmod.startswith("numpy"):
        ndim = getattr(val, "ndim", None)
        if ndim == 0 and hasattr(val, "item"):
            try:
                return _serialize_value(val.item(), max_chars=max_chars, _depth=_depth + 1)
            except Exception:
                pass
        if hasattr(val, "tolist") and hasattr(val, "size"):
            try:
                if int(val.size) <= _MAX_COLLECTION_ITEMS and _depth < 4:
                    return _serialize_value(val.tolist(), max_chars=max_chars, _depth=_depth + 1)
            except Exception:
                pass
            s, _ = _truncate_text(repr(val), max_chars)
            return s

    if _depth >= 5:
        s, _ = _truncate_text(repr(val), max_chars)
        return s

    if isinstance(val, (list, tuple)):
        if len(val) <= _MAX_COLLECTION_ITEMS:
            budget = max(64, max_chars // max(1, min(len(val), 8)))
            return [_serialize_value(item, max_chars=budget, _depth=_depth + 1) for item in val]
        s, _ = _truncate_text(repr(val), max_chars)
        return s

    if isinstance(val, (set, frozenset)):
        if len(val) <= _MAX_COLLECTION_ITEMS:
            try:
                items = sorted(val)
            except TypeError:
                items = list(val)
            budget = max(64, max_chars // max(1, min(len(items), 8)))
            return [_serialize_value(item, max_chars=budget, _depth=_depth + 1) for item in items]
        s, _ = _truncate_text(repr(val), max_chars)
        return s

    if isinstance(val, dict):
        if len(val) <= _MAX_DICT_ITEMS:
            budget = max(64, max_chars // max(1, min(len(val), 8)))
            return {
                str(k): _serialize_value(v, max_chars=budget, _depth=_depth + 1)
                for k, v in val.items()
            }
        s, _ = _truncate_text(repr(val), max_chars)
        return s

    s, _ = _truncate_text(str(val), max_chars)
    return s


def _format_exec_error(exc: BaseException) -> str:
    lineno: int | None = None
    tb = exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == "<python_calc>":
            lineno = tb.tb_lineno
        tb = tb.tb_next
    msg = str(exc).strip()
    if lineno is not None:
        return f"{type(exc).__name__} (line {lineno}): {msg}" if msg else f"{type(exc).__name__} (line {lineno})"
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


def _collect_user_vars(
    env: dict[str, Any],
    preinjected_keys: set[str],
    max_output_chars: int,
) -> dict[str, Any]:
    candidates: list[tuple[str, Any]] = []
    for k, v in env.items():
        if k in preinjected_keys or k.startswith("_") or k == _LAST_EXPR_SENTINEL:
            continue
        if callable(v) or isinstance(v, type):
            continue
        if type(v).__name__ == "module":
            continue
        candidates.append((k, v))
    tail = candidates[-12:]
    out: dict[str, Any] = {}
    per_budget = max(64, max_output_chars // max(1, len(tail)))
    for k, v in tail:
        out[k] = _serialize_value(v, max_chars=per_budget)
    return out


def _write_response(writer: Any, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    writer.write(text)
    writer.flush()


def main() -> int:
    raw_req = sys.stdin.read()
    try:
        req = json.loads(raw_req)
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": f"Invalid worker request: {exc}", "error_type": "ValueError"}))
        sys.stdout.flush()
        return 0

    result_fd = req.get("result_fd")
    if isinstance(result_fd, int) and result_fd >= 0:
        writer = os.fdopen(result_fd, "w", encoding="utf-8")
    else:
        writer = sys.stdout

    try:
        code = str(req.get("code") or "")
        libraries = [str(x) for x in (req.get("libraries") or []) if isinstance(x, str)]
        max_output_chars = max(100, int(req.get("max_output_chars", 2000)))
        memory_limit_mb = int(req.get("memory_limit_mb", 1024))
        cpu_limit_sec = float(req.get("cpu_limit_sec", 5.0))

        allowed_roots = _compute_allowed_read_roots()
        _apply_resource_limits(memory_limit_mb, cpu_limit_sec)
        _install_audit_hook(allowed_roots)

        tree = ast.parse(code, filename="<python_calc>", mode="exec")
        _validate_ast_defensive(tree)
        tree = _rewrite_trailing_expr(tree)
        compiled = compile(tree, filename="<python_calc>", mode="exec")

        sandbox_globals = _build_preinjected_globals(libraries)
        preinjected_keys = set(sandbox_globals.keys())

        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        orig_stdout, orig_stderr = sys.stdout, sys.stderr
        try:
            sys.stdout = stdout_buf
            sys.stderr = stderr_buf
            exec(compiled, sandbox_globals)
        except Exception as exc:
            err_payload: dict[str, Any] = {
                "ok": False,
                "error": _format_exec_error(exc),
                "error_type": type(exc).__name__,
            }
            partial_out = stdout_buf.getvalue()
            if partial_out:
                clipped, was_trunc = _truncate_text(partial_out, max_output_chars)
                err_payload["stdout"] = clipped
                if was_trunc:
                    err_payload["truncated"] = True
            _write_response(writer, err_payload)
            return 0
        finally:
            sys.stdout = orig_stdout
            sys.stderr = orig_stderr

        raw_out = stdout_buf.getvalue()
        raw_err = stderr_buf.getvalue()
        truncated = False

        response: dict[str, Any] = {"ok": True}
        if raw_out:
            clipped_out, was_trunc = _truncate_text(raw_out, max_output_chars)
            response["stdout"] = clipped_out
            truncated = truncated or was_trunc
        if raw_err:
            clipped_err, was_trunc = _truncate_text(raw_err, max(100, max_output_chars // 2))
            response["stderr"] = clipped_err
            truncated = truncated or was_trunc

        last_val = sandbox_globals.get(_LAST_EXPR_SENTINEL, None)
        if last_val is None and "result" in sandbox_globals and "result" not in preinjected_keys:
            last_val = sandbox_globals["result"]

        if last_val is not None:
            serialized = _serialize_value(last_val, max_chars=max_output_chars)
            if isinstance(serialized, str) and len(serialized) >= max_output_chars and serialized.endswith("..."):
                truncated = True
            response["result"] = serialized

        if "stdout" not in response and "result" not in response:
            user_vars = _collect_user_vars(sandbox_globals, preinjected_keys, max_output_chars)
            if user_vars:
                response["vars"] = user_vars
            else:
                response["note"] = "No output produced; use print(...) or end with an expression."

        if truncated:
            response["truncated"] = True

        _write_response(writer, response)
        return 0
    except Exception as exc:
        _write_response(
            writer,
            {
                "ok": False,
                "error": _format_exec_error(exc),
                "error_type": type(exc).__name__,
            },
        )
        return 0
    finally:
        if writer is not sys.stdout:
            try:
                writer.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())

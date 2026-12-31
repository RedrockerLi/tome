"""Isolated subprocess worker for controlled Python computation.

This module intentionally has zero dependencies on ``tome`` so it can be executed
directly with ``python -E _python_worker.py`` across Python 3.8+ environments.
"""

from __future__ import annotations

import os
import sys

# Strip script directory and CWD entries so `-E` alone provides `-P`-like isolation on Python 3.8+.
_WORKER_DIR = os.path.realpath(os.path.dirname(os.path.abspath(__file__)))
sys.path[:] = [
    p
    for p in sys.path
    if p not in ("", ".") and os.path.realpath(p) != _WORKER_DIR
]

import ast
import bisect
import cmath
import collections
import decimal
import fractions
import functools
import heapq
import importlib
import importlib.util
import inspect
import io
import itertools
import json
import keyword
import math
import operator
import platform
import re
import site
import statistics
import struct
import types
from typing import Any

try:
    import importlib.metadata as _importlib_metadata
except ImportError:  # pragma: no cover - Python < 3.8 fallback
    _importlib_metadata = None  # type: ignore[assignment]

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
_IMPORT_MOD_HELPER = "_tome_import_mod_"
_IMPORT_FROM_HELPER = "_tome_import_from_"

_ALLOWED_LIB_NAMES = frozenset({"numpy", "sympy", "mpmath", "networkx", "scipy"})
_SCIPY_SUBMODULES = ("linalg", "optimize", "stats", "integrate", "signal", "special", "sparse")

_STDLIB_PREINJECTED_MODULES = (
    "math",
    "cmath",
    "fractions",
    "decimal",
    "statistics",
    "itertools",
    "functools",
    "collections",
    "heapq",
    "bisect",
    "operator",
    "struct",
    "re",
    "json",
)

_BLOCKED_MODULE_ROOTS = frozenset(
    {
        "os",
        "posix",
        "nt",
        "sys",
        "subprocess",
        "shutil",
        "pathlib",
        "glob",
        "tempfile",
        "io",
        "fileinput",
        "linecache",
        "fnmatch",
        "stat",
        "mmap",
        "socket",
        "ssl",
        "http",
        "urllib",
        "ftplib",
        "smtplib",
        "poplib",
        "imaplib",
        "telnetlib",
        "xmlrpc",
        "socketserver",
        "asyncio",
        "selectors",
        "select",
        "webbrowser",
        "ctypes",
        "cffi",
        "importlib",
        "pkgutil",
        "runpy",
        "code",
        "codeop",
        "compileall",
        "py_compile",
        "zipimport",
        "builtins",
        "__builtin__",
        "gc",
        "inspect",
        "traceback",
        "faulthandler",
        "signal",
        "resource",
        "fcntl",
        "termios",
        "pty",
        "tty",
        "pwd",
        "grp",
        "spwd",
        "crypt",
        "syslog",
        "curses",
        "readline",
        "rlcompleter",
        "multiprocessing",
        "threading",
        "_thread",
        "concurrent",
        "sched",
        "pickle",
        "_pickle",
        "shelve",
        "marshal",
        "dbm",
        "sqlite3",
        "venv",
        "ensurepip",
        "pip",
        "distutils",
        "setuptools",
        "site",
        "sysconfig",
        "logging",
        "getpass",
        "platform",
        "uuid",
        "pdb",
        "bdb",
        "trace",
        "profile",
        "cProfile",
        "timeit",
        "dis",
        "ast",
        "tokenize",
        "token",
        "symtable",
        "requests",
        "httpx",
        "aiohttp",
        "urllib3",
        "paramiko",
        "fabric",
        "psutil",
    }
)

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


# --- Validation helpers ---


def _validate_module_path_safe(mod_path: str) -> str:
    cleaned = str(mod_path or "").strip()
    if not cleaned:
        raise ValueError("Module path must not be empty.")
    parts = cleaned.split(".")
    for seg in parts:
        if not seg or not seg.isidentifier():
            raise ValueError(f"Invalid module path: '{cleaned}'.")
        if seg.startswith("_"):
            raise ValueError(f"Private module segment '{seg}' is blocked in python_calc: '{cleaned}'.")
        if keyword.iskeyword(seg):
            raise ValueError(f"Keyword segment '{seg}' is not a valid module path: '{cleaned}'.")
    root = parts[0]
    if root in _BLOCKED_MODULE_ROOTS:
        raise ValueError(f"Module '{cleaned}' (root '{root}') is blocked by python_calc security policy.")
    return cleaned


def _validate_symbol_name_safe(name: str) -> str:
    cleaned = str(name or "").strip()
    if not cleaned or not cleaned.isidentifier():
        raise ValueError(f"Invalid symbol name: '{cleaned}'.")
    if cleaned.startswith("_"):
        raise ValueError(f"Access to private/dunder symbol '{cleaned}' is blocked in python_calc.")
    if keyword.iskeyword(cleaned):
        raise ValueError(f"Keyword '{cleaned}' is not a valid symbol name.")
    if cleaned in _BLOCKED_BUILTIN_NAMES:
        raise ValueError(f"Symbol '{cleaned}' is blocked in python_calc.")
    if cleaned in _BLOCKED_IO_ATTRS or cleaned.startswith(("read_", "write_")):
        raise ValueError(f"Access to I/O/FFI symbol '{cleaned}' is blocked in python_calc.")
    return cleaned


def _parse_symbol_target(target: str) -> tuple[str, str]:
    raw = str(target or "").strip()
    if ":" in raw:
        mod_part, sym_part = raw.split(":", 1)
    elif "." in raw:
        mod_part, sym_part = raw.rsplit(".", 1)
    else:
        raise ValueError(
            f"Invalid symbol target '{raw}'. Use 'module.symbol' or 'module:symbol'."
        )
    return _validate_module_path_safe(mod_part), _validate_symbol_name_safe(sym_part)


def _validate_alias_safe(alias: str) -> str:
    cleaned = str(alias or "").strip()
    if not cleaned or not cleaned.isidentifier() or keyword.iskeyword(cleaned):
        raise ValueError(f"Invalid alias '{cleaned}'. Must be a valid Python identifier.")
    if cleaned.startswith("_"):
        raise ValueError(f"Alias '{cleaned}' must not start with '_'.")
    if cleaned in _BLOCKED_BUILTIN_NAMES:
        raise ValueError(f"Alias '{cleaned}' is reserved/blocked in python_calc.")
    return cleaned


def _is_blocked_module_obj(mod: types.ModuleType) -> bool:
    name = getattr(mod, "__name__", "") or ""
    if not name:
        return True
    root = name.split(".", 1)[0]
    return root in _BLOCKED_MODULE_ROOTS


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
    return ix.bit_count() if hasattr(ix, "bit_count") else bin(ix).count("1")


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


def _build_preinjected_globals(
    libraries: list[str],
    custom_injections: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, types.ModuleType], dict[tuple[str, str], Any]]:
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

    for opt_name in ("lcm", "comb", "perm", "isqrt", "prod"):
        if hasattr(math, opt_name):
            env[opt_name] = getattr(math, opt_name)

    module_registry: dict[str, types.ModuleType] = {}
    symbol_registry: dict[tuple[str, str], Any] = {}

    for std_name in _STDLIB_PREINJECTED_MODULES:
        module_registry[std_name] = env[std_name]

    for lib in libraries:
        if lib not in _ALLOWED_LIB_NAMES:
            continue
        try:
            if lib == "numpy":
                import numpy as _np

                env["np"] = _np
                env["numpy"] = _np
                module_registry["numpy"] = _np
            elif lib == "sympy":
                import sympy as _sp

                env["sp"] = _sp
                env["sympy"] = _sp
                module_registry["sympy"] = _sp
            elif lib == "mpmath":
                import mpmath as _mp

                env["mp"] = _mp
                env["mpmath"] = _mp
                module_registry["mpmath"] = _mp
            elif lib == "networkx":
                import networkx as _nx

                env["nx"] = _nx
                env["networkx"] = _nx
                module_registry["networkx"] = _nx
            elif lib == "scipy":
                import scipy as _scipy

                for sub in _SCIPY_SUBMODULES:
                    try:
                        mod = importlib.import_module(f"scipy.{sub}")
                        setattr(_scipy, sub, mod)
                        module_registry[f"scipy.{sub}"] = mod
                    except ImportError:
                        continue
                env["scipy"] = _scipy
                module_registry["scipy"] = _scipy
        except ImportError:
            continue

    for item in (custom_injections or []):
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "").strip().lower()
        target = str(item.get("target") or "").strip()
        raw_alias = str(item.get("alias") or "").strip()
        if not target:
            continue
        if kind == "module":
            mod_path = _validate_module_path_safe(target)
            alias = _validate_alias_safe(raw_alias or mod_path.rsplit(".", 1)[-1])
            try:
                mod = importlib.import_module(mod_path)
            except ImportError as exc:
                raise ValueError(f"Custom injected module '{mod_path}' could not be imported: {exc}") from exc
            if _is_blocked_module_obj(mod):
                raise ValueError(f"Custom injected module '{mod_path}' resolves to a blocked module.")
            env[alias] = mod
            module_registry[mod_path] = mod
            if alias not in module_registry and alias.isidentifier():
                module_registry[alias] = mod
        elif kind == "symbol":
            mod_path, attr_name = _parse_symbol_target(target)
            alias = _validate_alias_safe(raw_alias or attr_name)
            try:
                mod = importlib.import_module(mod_path)
            except ImportError as exc:
                raise ValueError(
                    f"Custom injected symbol '{target}': module '{mod_path}' could not be imported: {exc}"
                ) from exc
            if not hasattr(mod, attr_name):
                raise ValueError(
                    f"Custom injected symbol '{target}': module '{mod_path}' has no attribute '{attr_name}'."
                )
            obj = getattr(mod, attr_name)
            if isinstance(obj, types.ModuleType) and _is_blocked_module_obj(obj):
                raise ValueError(
                    f"Custom injected symbol '{target}' resolves to blocked module '{getattr(obj, '__name__', '')}'."
                )
            env[alias] = obj
            symbol_registry[(mod_path, attr_name)] = obj
        else:
            raise ValueError(f"Unsupported custom injection kind '{kind}'. Expected 'module' or 'symbol'.")

    def _tome_import_mod(name: str) -> Any:
        if name not in module_registry:
            raise ValueError(
                f"Import of '{name}' is disabled in python_calc. Only pre-injected modules are allowed."
            )
        return module_registry[name]

    def _tome_import_from(module_name: str, attr_name: str) -> Any:
        _validate_symbol_name_safe(attr_name)
        key = (module_name, attr_name)
        if key in symbol_registry:
            obj = symbol_registry[key]
        elif module_name in module_registry:
            mod = module_registry[module_name]
            if not hasattr(mod, attr_name):
                raise AttributeError(f"module '{module_name}' has no attribute '{attr_name}'")
            obj = getattr(mod, attr_name)
        else:
            raise ValueError(
                f"Import 'from {module_name} import {attr_name}' is disabled in python_calc. "
                "Only pre-injected modules and symbols are allowed."
            )
        if isinstance(obj, types.ModuleType):
            full_name = getattr(obj, "__name__", "") or ""
            if _is_blocked_module_obj(obj) or (
                full_name not in module_registry and obj not in module_registry.values()
            ):
                raise ValueError(
                    f"Import 'from {module_name} import {attr_name}' resolves to non-whitelisted module '{full_name}'."
                )
        return obj

    env[_IMPORT_MOD_HELPER] = _tome_import_mod
    env[_IMPORT_FROM_HELPER] = _tome_import_from
    return env, module_registry, symbol_registry


def _make_helper_call(helper_name: str, args: list[str], src_node: ast.AST) -> ast.Call:
    call = ast.Call(
        func=ast.Name(id=helper_name, ctx=ast.Load()),
        args=[ast.Constant(value=a) for a in args],
        keywords=[],
    )
    return ast.copy_location(call, src_node)


def _rewrite_import_node(
    node: ast.Import | ast.ImportFrom,
    allowed_modules: set[str],
    allowed_symbols: set[tuple[str, str]],
) -> ast.Assign:
    targets: list[ast.Name] = []
    values: list[ast.expr] = []

    if isinstance(node, ast.Import):
        for alias in node.names:
            mod_name = alias.name
            _validate_module_path_safe(mod_name)
            if mod_name not in allowed_modules:
                raise ValueError(
                    f"Import of '{mod_name}' is disabled in python_calc. Use pre-injected globals directly."
                )
            if alias.asname:
                _validate_alias_safe(alias.asname)
                bind_name = alias.asname
                lookup_name = mod_name
            elif "." in mod_name:
                root_name = mod_name.split(".", 1)[0]
                if root_name not in allowed_modules:
                    raise ValueError(
                        f"Dotted import 'import {mod_name}' requires an alias ('as ...') or enabled root '{root_name}'."
                    )
                bind_name = root_name
                lookup_name = root_name
            else:
                bind_name = mod_name
                lookup_name = mod_name
            targets.append(ast.copy_location(ast.Name(id=bind_name, ctx=ast.Store()), node))
            values.append(_make_helper_call(_IMPORT_MOD_HELPER, [lookup_name], node))
    else:
        if node.level and node.level > 0:
            raise ValueError("Relative imports are disabled in python_calc.")
        mod_name = node.module or ""
        if not mod_name:
            raise ValueError("Invalid import-from statement in python_calc.")
        _validate_module_path_safe(mod_name)
        for alias in node.names:
            sym_name = alias.name
            if sym_name == "*":
                raise ValueError("Wildcard 'from ... import *' is disabled in python_calc.")
            _validate_symbol_name_safe(sym_name)
            if sym_name in _BLOCKED_MODULE_ROOTS and (mod_name, sym_name) not in allowed_symbols:
                raise ValueError(
                    f"Import 'from {mod_name} import {sym_name}' is blocked in python_calc (name matches blocked module)."
                )
            if mod_name not in allowed_modules and (mod_name, sym_name) not in allowed_symbols:
                raise ValueError(
                    f"Import 'from {mod_name} import {sym_name}' is disabled in python_calc. "
                    "Use pre-injected globals directly."
                )
            bind_name = _validate_alias_safe(alias.asname or sym_name)
            targets.append(ast.copy_location(ast.Name(id=bind_name, ctx=ast.Store()), node))
            values.append(_make_helper_call(_IMPORT_FROM_HELPER, [mod_name, sym_name], node))

    if len(targets) == 1:
        assign = ast.Assign(targets=[targets[0]], value=values[0])
    else:
        target_tuple = ast.copy_location(ast.Tuple(elts=targets, ctx=ast.Store()), node)
        value_tuple = ast.copy_location(ast.Tuple(elts=values, ctx=ast.Load()), node)
        assign = ast.Assign(targets=[target_tuple], value=value_tuple)
    return ast.copy_location(assign, node)


class _WhitelistImportRewriter(ast.NodeTransformer):
    def __init__(self, allowed_modules: set[str], allowed_symbols: set[tuple[str, str]]) -> None:
        self._allowed_modules = allowed_modules
        self._allowed_symbols = allowed_symbols

    def visit_Import(self, node: ast.Import) -> ast.AST:
        return _rewrite_import_node(node, self._allowed_modules, self._allowed_symbols)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.AST:
        return _rewrite_import_node(node, self._allowed_modules, self._allowed_symbols)


def _validate_ast_defensive(
    tree: ast.Module,
    allowed_modules: set[str],
    allowed_symbols: set[tuple[str, str]],
) -> None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            # Reuse the same validation rules used by rewriting.
            _rewrite_import_node(node, allowed_modules, allowed_symbols)
            continue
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


def _get_pkg_version(name: str) -> str:
    if _importlib_metadata is None:
        return "installed"
    root = name.split(".", 1)[0]
    try:
        return _importlib_metadata.version(root)
    except Exception:
        return "installed"


def _safe_signature(obj: Any) -> str:
    try:
        sig = str(inspect.signature(obj))
    except Exception:
        return ""
    if len(sig) > 120:
        return sig[:117] + "..."
    return sig


def _first_doc_line(obj: Any) -> str:
    doc = inspect.getdoc(obj) or ""
    if not doc:
        return ""
    line = doc.splitlines()[0].strip()
    if len(line) > 140:
        return line[:137] + "..."
    return line


def _handle_probe(req: dict[str, Any]) -> dict[str, Any]:
    catalog_specs = req.get("catalog_specs") or []
    custom_injections = req.get("custom_injections") or []
    memory_limit_mb = int(req.get("memory_limit_mb", 1024))
    cpu_limit_sec = float(req.get("cpu_limit_sec", 10.0))

    _apply_resource_limits(memory_limit_mb, cpu_limit_sec)

    library_catalog: list[dict[str, Any]] = []
    for spec in catalog_specs:
        if not isinstance(spec, dict):
            continue
        name = str(spec.get("name") or "").strip()
        if not name:
            continue
        installed = False
        version = ""
        try:
            if importlib.util.find_spec(name) is not None:
                installed = True
                version = _get_pkg_version(name)
        except Exception:
            installed = False
            version = ""
        entry = dict(spec)
        entry["installed"] = installed
        entry["version"] = version
        library_catalog.append(entry)

    custom_results: list[dict[str, Any]] = []
    for idx, item in enumerate(custom_injections):
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "module").strip().lower()
        target = str(item.get("target") or "").strip()
        alias = str(item.get("alias") or "").strip()
        rec: dict[str, Any] = {
            "index": idx,
            "kind": kind,
            "target": target,
            "alias": alias,
            "status": "pending",
            "version": "",
            "symbol_kind": "",
            "signature": "",
            "detail": "",
        }
        if not target:
            rec["status"] = "invalid"
            rec["detail"] = "目标名称不能为空"
            custom_results.append(rec)
            continue

        try:
            if kind == "module":
                mod_path = _validate_module_path_safe(target)
                eff_alias = _validate_alias_safe(alias or mod_path.rsplit(".", 1)[-1])
                rec["alias"] = eff_alias
            elif kind == "symbol":
                mod_path, sym_name = _parse_symbol_target(target)
                eff_alias = _validate_alias_safe(alias or sym_name)
                rec["alias"] = eff_alias
            else:
                rec["status"] = "invalid"
                rec["detail"] = f"不支持的注入类型: {kind}"
                custom_results.append(rec)
                continue
        except ValueError as exc:
            msg = str(exc)
            rec["status"] = "blocked" if "blocked" in msg.lower() else "invalid"
            rec["detail"] = msg
            custom_results.append(rec)
            continue

        try:
            mod = importlib.import_module(mod_path)
        except ModuleNotFoundError as exc:
            rec["status"] = "missing_module"
            rec["detail"] = f"当前环境未安装模块 '{mod_path}' ({exc})"
            custom_results.append(rec)
            continue
        except Exception as exc:
            rec["status"] = "error"
            rec["detail"] = f"导入模块 '{mod_path}' 失败: {type(exc).__name__}: {exc}"
            custom_results.append(rec)
            continue

        if _is_blocked_module_obj(mod):
            rec["status"] = "blocked"
            rec["detail"] = f"模块 '{mod_path}' 指向受禁止的系统模块 '{getattr(mod, '__name__', '')}'"
            custom_results.append(rec)
            continue

        rec["version"] = _get_pkg_version(mod_path)

        if kind == "module":
            rec["status"] = "ok"
            rec["symbol_kind"] = "module"
            rec["detail"] = f"模块可用 (v{rec['version']})"
        else:
            if not hasattr(mod, sym_name):
                rec["status"] = "missing_symbol"
                rec["detail"] = f"模块 '{mod_path}' (v{rec['version']}) 中不存在符号 '{sym_name}'"
            else:
                obj = getattr(mod, sym_name)
                if isinstance(obj, types.ModuleType) and _is_blocked_module_obj(obj):
                    rec["status"] = "blocked"
                    rec["detail"] = f"符号 '{target}' 指向受禁止的系统模块"
                else:
                    rec["status"] = "ok"
                    rec["symbol_kind"] = type(obj).__name__
                    rec["signature"] = _safe_signature(obj) if callable(obj) else ""
                    sig_part = f"{eff_alias}{rec['signature']}" if rec["signature"] else eff_alias
                    rec["detail"] = f"可用 ({rec['symbol_kind']}): {sig_part}"
        custom_results.append(rec)

    return {
        "ok": True,
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "library_catalog": library_catalog,
        "custom_results": custom_results,
    }


def _handle_inspect_module(req: dict[str, Any]) -> dict[str, Any]:
    raw_mod = str(req.get("module") or "").strip()
    query = str(req.get("query") or "").strip().lower()
    limit = max(1, min(200, int(req.get("limit", 80))))
    memory_limit_mb = int(req.get("memory_limit_mb", 1024))
    cpu_limit_sec = float(req.get("cpu_limit_sec", 10.0))

    _apply_resource_limits(memory_limit_mb, cpu_limit_sec)
    mod_path = _validate_module_path_safe(raw_mod)

    try:
        mod = importlib.import_module(mod_path)
    except ModuleNotFoundError as exc:
        return {"ok": False, "error": f"当前环境未安装模块 '{mod_path}' ({exc})", "error_type": "ModuleNotFoundError"}
    except Exception as exc:
        return {"ok": False, "error": f"导入模块 '{mod_path}' 失败: {type(exc).__name__}: {exc}", "error_type": type(exc).__name__}

    if _is_blocked_module_obj(mod):
        return {"ok": False, "error": f"模块 '{mod_path}' 被安全策略禁止浏览。", "error_type": "PermissionError"}

    symbols: list[dict[str, str]] = []
    for name in dir(mod):
        if name.startswith("_"):
            continue
        if name in _BLOCKED_BUILTIN_NAMES or name in _BLOCKED_IO_ATTRS or name.startswith(("read_", "write_")):
            continue
        if query and query not in name.lower():
            continue
        try:
            obj = getattr(mod, name)
        except Exception:
            continue
        if isinstance(obj, types.ModuleType) and _is_blocked_module_obj(obj):
            continue
        if isinstance(obj, types.ModuleType):
            sym_kind = "module"
            sig = ""
        elif isinstance(obj, type):
            sym_kind = "class"
            sig = _safe_signature(obj)
        elif callable(obj):
            sym_kind = "function"
            sig = _safe_signature(obj)
        else:
            sym_kind = "value"
            sig = ""
        symbols.append(
            {
                "name": name,
                "kind": sym_kind,
                "signature": sig,
                "doc": _first_doc_line(obj) if sym_kind in ("function", "class") else "",
            }
        )

    kind_order = {"function": 0, "class": 1, "value": 2, "module": 3}
    symbols.sort(key=lambda item: (kind_order.get(item["kind"], 9), item["name"].lower()))
    total = len(symbols)
    return {
        "ok": True,
        "module": mod_path,
        "version": _get_pkg_version(mod_path),
        "total": total,
        "truncated": total > limit,
        "symbols": symbols[:limit],
    }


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
        mode = str(req.get("mode") or "exec").strip().lower()
        if mode == "probe":
            _write_response(writer, _handle_probe(req))
            return 0
        if mode == "inspect_module":
            _write_response(writer, _handle_inspect_module(req))
            return 0

        code = str(req.get("code") or "")
        libraries = [str(x) for x in (req.get("libraries") or []) if isinstance(x, str)]
        custom_injections = [x for x in (req.get("custom_injections") or []) if isinstance(x, dict)]
        max_output_chars = max(100, int(req.get("max_output_chars", 2000)))
        memory_limit_mb = int(req.get("memory_limit_mb", 1024))
        cpu_limit_sec = float(req.get("cpu_limit_sec", 5.0))

        # Execution order: 1) resource limits, 2) load whitelisted pre-injected globals,
        # 3) lock down audit hook, 4) validate & rewrite AST, 5) execute user code.
        allowed_roots = _compute_allowed_read_roots()
        _apply_resource_limits(memory_limit_mb, cpu_limit_sec)
        sandbox_globals, module_registry, symbol_registry = _build_preinjected_globals(
            libraries, custom_injections
        )
        _install_audit_hook(allowed_roots)

        allowed_modules = set(module_registry.keys())
        allowed_symbols = set(symbol_registry.keys())
        preinjected_keys = set(sandbox_globals.keys())

        tree = ast.parse(code, filename="<python_calc>", mode="exec")
        _validate_ast_defensive(tree, allowed_modules, allowed_symbols)
        tree = _WhitelistImportRewriter(allowed_modules, allowed_symbols).visit(tree)
        ast.fix_missing_locations(tree)
        tree = _rewrite_trailing_expr(tree)
        compiled = compile(tree, filename="<python_calc>", mode="exec")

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

"""Controlled Python computation tool with pre-injected libraries, custom injection, and whitelist imports."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import functools
import importlib.metadata
import importlib.util
import json
import keyword
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from typing import Any, Sequence

from tome.models import ParsedQuestion
from tome.tools.registry import ToolSpec

_WORKER_PATH = Path(__file__).with_name("_python_worker.py").resolve()
_DEFAULT_MAX_CODE_CHARS = 4000
_DEFAULT_TIMEOUT_SEC = 5.0
_DEFAULT_MEMORY_LIMIT_MB = 1024
_DEFAULT_MAX_OUTPUT_CHARS = 2000


@dataclass(frozen=True)
class LibrarySpec:
    name: str
    aliases: tuple[str, ...]
    description: str
    api_hint: str = ""
    submodules: tuple[str, ...] = ()


SUPPORTED_LIBRARIES: tuple[LibrarySpec, ...] = (
    LibrarySpec(
        name="numpy",
        aliases=("np", "numpy"),
        description="矩阵/线性代数、float16/float32 位宽模拟、广播、FFT、访存索引模拟",
        api_hint="np.array, np.linalg.det/inv/eig/solve, np.float16/np.float32, np.fft.fft",
    ),
    LibrarySpec(
        name="sympy",
        aliases=("sp", "sympy"),
        description="符号代数、解方程/方程组、求导/积分/极限、逻辑真值表、数论",
        api_hint="sp.symbols, sp.solve, sp.simplify, sp.diff, sp.integrate, sp.limit, sp.Matrix",
    ),
    LibrarySpec(
        name="mpmath",
        aliases=("mp", "mpmath"),
        description="任意精度浮点、特殊函数、高精度数值求根与积分",
        api_hint="mp.mp.dps, mp.mpf, mp.findroot, mp.quad, mp.log, mp.exp",
    ),
    LibrarySpec(
        name="networkx",
        aliases=("nx", "networkx"),
        description="最短路、最小生成树、拓扑排序、最大流、控制流支配/后支配分析",
        api_hint=(
            "nx.DiGraph, nx.shortest_path, nx.minimum_spanning_tree, nx.topological_sort, "
            "nx.maximum_flow, nx.immediate_dominators(G, start), nx.dominance_frontiers(G, start)（无 dominance_tree）"
        ),
    ),
    LibrarySpec(
        name="scipy",
        aliases=("scipy",),
        description="线性规划/数值优化、概率分布与统计检验、信号处理、稀疏矩阵",
        api_hint="scipy.linalg, scipy.optimize.linprog/minimize, scipy.stats, scipy.integrate.quad, scipy.signal, scipy.sparse",
        submodules=("linalg", "optimize", "stats", "integrate", "signal", "special", "sparse"),
    ),
)

_LIBRARY_BY_NAME: dict[str, LibrarySpec] = {lib.name: lib for lib in SUPPORTED_LIBRARIES}
DEFAULT_PYTHON_CALC_LIBRARIES: tuple[str, ...] = ("numpy", "sympy", "mpmath", "networkx")

_STDLIB_PREINJECTED_MODULES: tuple[str, ...] = (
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

_STDLIB_MODULES_DESC = ", ".join(_STDLIB_PREINJECTED_MODULES)
_DIRECT_ALIASES_DESC = (
    "pi, e, inf, nan, ceil, floor, sqrt, log, log2, log10, exp, sin, cos, tan, "
    "gcd, lcm, comb, perm, isqrt, prod, Fraction, Decimal, Counter, defaultdict, "
    "deque, lru_cache, accumulate, permutations, combinations, product"
)
_HELPERS_DESC = (
    "f32, fadd_rn, fsub_rn, fmul_rn, fdiv_rn, fma_rn, ulp32, "
    "popc, ffs, bit_and, bit_or, bit_xor, shl, shr"
)

BLOCKED_MODULE_ROOTS = frozenset(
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


# --- Validation & normalization helpers ---


def _validate_module_path_safe(mod_path: str) -> str:
    cleaned = str(mod_path or "").strip()
    if not cleaned:
        raise ValueError("模块路径不能为空。")
    parts = cleaned.split(".")
    for seg in parts:
        if not seg or not seg.isidentifier():
            raise ValueError(f"非法模块路径: '{cleaned}'。")
        if seg.startswith("_"):
            raise ValueError(f"安全限制：不允许注入包含私有分段 '{seg}' 的模块 '{cleaned}'。")
        if keyword.iskeyword(seg):
            raise ValueError(f"模块路径不能包含 Python 关键字 '{seg}': '{cleaned}'。")
    root = parts[0]
    if root in BLOCKED_MODULE_ROOTS:
        raise ValueError(f"安全拦截：模块 '{cleaned}'（根模块 '{root}'）在黑名单中，禁止注入。")
    return cleaned


def _validate_symbol_name_safe(name: str) -> str:
    cleaned = str(name or "").strip()
    if not cleaned or not cleaned.isidentifier():
        raise ValueError(f"非法符号名: '{cleaned}'。")
    if cleaned.startswith("_"):
        raise ValueError(f"安全拦截：不允许注入私有/dunder 符号 '{cleaned}'。")
    if keyword.iskeyword(cleaned):
        raise ValueError(f"符号名不能是 Python 关键字: '{cleaned}'。")
    if cleaned in _BLOCKED_BUILTIN_NAMES:
        raise ValueError(f"安全拦截：符号 '{cleaned}' 在禁用内置名单中。")
    if cleaned in _BLOCKED_IO_ATTRS or cleaned.startswith(("read_", "write_")):
        raise ValueError(f"安全拦截：不允许注入 I/O/FFI 符号 '{cleaned}'。")
    return cleaned


def _parse_symbol_target(target: str) -> tuple[str, str]:
    raw = str(target or "").strip()
    if ":" in raw:
        mod_part, sym_part = raw.split(":", 1)
    elif "." in raw:
        mod_part, sym_part = raw.rsplit(".", 1)
    else:
        raise ValueError(f"函数/符号目标格式非法: '{raw}'。请使用 '模块.符号' 或 '模块:符号'。")
    return _validate_module_path_safe(mod_part), _validate_symbol_name_safe(sym_part)


def _validate_alias_safe(alias: str) -> str:
    cleaned = str(alias or "").strip()
    if not cleaned or not cleaned.isidentifier() or keyword.iskeyword(cleaned):
        raise ValueError(f"非法别名 '{cleaned}'，必须为合法的非关键字 Python 标识符。")
    if cleaned.startswith("_"):
        raise ValueError(f"别名 '{cleaned}' 不能以下划线开头。")
    if cleaned in _BLOCKED_BUILTIN_NAMES:
        raise ValueError(f"别名 '{cleaned}' 与禁用内置名冲突，请更换别名。")
    return cleaned


def parse_custom_injection(raw: Any) -> dict[str, str]:
    """Validate and normalize a single custom injection entry."""
    if not isinstance(raw, dict):
        raise ValueError("custom_injections 的每一项必须为对象。")
    kind = str(raw.get("kind") or "module").strip().lower()
    if kind not in ("module", "symbol"):
        raise ValueError(f"不支持的注入类型 '{kind}'，仅支持 'module' 或 'symbol'。")
    target = str(raw.get("target") or "").strip()
    if not target:
        raise ValueError("自定义注入项的 target 不能为空。")
    raw_alias = str(raw.get("alias") or "").strip()
    hint = str(raw.get("hint") or "").strip()[:200]

    if kind == "module":
        mod_path = _validate_module_path_safe(target)
        alias = _validate_alias_safe(raw_alias or mod_path.rsplit(".", 1)[-1])
        norm_target = mod_path
    else:
        mod_path, sym_name = _parse_symbol_target(target)
        alias = _validate_alias_safe(raw_alias or sym_name)
        norm_target = f"{mod_path}.{sym_name}"

    return {
        "kind": kind,
        "target": norm_target,
        "alias": alias,
        "hint": hint,
    }


def normalize_custom_injections(raw_list: Sequence[Any] | None) -> list[dict[str, str]]:
    """Normalize a list of custom injections and reject duplicate aliases."""
    if not raw_list:
        return []
    if not isinstance(raw_list, (list, tuple)):
        raise ValueError("python_calc.custom_injections 必须为数组。")
    out: list[dict[str, str]] = []
    seen_aliases: set[str] = set()
    for item in raw_list:
        if isinstance(item, dict) and not str(item.get("target") or "").strip():
            continue
        parsed = parse_custom_injection(item)
        if parsed["alias"] in seen_aliases:
            raise ValueError(f"自定义注入存在重复别名 '{parsed['alias']}'。")
        seen_aliases.add(parsed["alias"])
        out.append(parsed)
    return out


def validate_python_executable(path: str | None) -> str:
    """Validate an optional custom Python interpreter path; empty string means current runtime."""
    raw = str(path or "").strip()
    if not raw:
        return ""
    expanded = os.path.expanduser(raw)
    resolved = Path(expanded).resolve()
    if not resolved.is_file():
        raise ValueError(f"指定的 Python 解释器不存在或不是文件: '{raw}'。")
    if not os.access(resolved, os.X_OK):
        raise ValueError(f"指定的 Python 解释器不可执行: '{raw}'。")
    return str(resolved)


def _catalog_specs_payload() -> list[dict[str, Any]]:
    return [
        {
            "name": lib.name,
            "aliases": list(lib.aliases),
            "description": lib.description,
            "api_hint": lib.api_hint,
            "submodules": list(lib.submodules),
        }
        for lib in SUPPORTED_LIBRARIES
    ]


@functools.lru_cache(maxsize=1)
def get_library_catalog() -> tuple[dict[str, Any], ...]:
    """Probe supported optional compute libraries in the current runtime without importing them."""
    catalog: list[dict[str, Any]] = []
    for lib in SUPPORTED_LIBRARIES:
        installed = False
        version = ""
        try:
            spec = importlib.util.find_spec(lib.name)
            if spec is not None:
                installed = True
                try:
                    version = importlib.metadata.version(lib.name)
                except importlib.metadata.PackageNotFoundError:
                    version = "installed"
        except Exception:
            installed = False
            version = ""
        catalog.append(
            {
                "name": lib.name,
                "aliases": list(lib.aliases),
                "description": lib.description,
                "api_hint": lib.api_hint,
                "submodules": list(lib.submodules),
                "installed": installed,
                "version": version,
            }
        )
    return tuple(catalog)


def detect_available_libraries() -> tuple[str, ...]:
    """Return canonical names of supported compute libraries installed in this runtime."""
    return tuple(entry["name"] for entry in get_library_catalog() if entry["installed"])


def resolve_enabled_libraries(
    configured: Sequence[str] | None,
    *,
    check_installed: bool = True,
) -> list[str]:
    """Resolve user-configured library names into canonical names.

    Set ``check_installed=False`` when executing inside an external Python interpreter.
    """
    requested = (
        set(DEFAULT_PYTHON_CALC_LIBRARIES)
        if configured is None
        else {str(x).strip() for x in configured if str(x).strip()}
    )
    if not check_installed:
        return [lib.name for lib in SUPPORTED_LIBRARIES if lib.name in requested]
    available = set(detect_available_libraries())
    return [lib.name for lib in SUPPORTED_LIBRARIES if lib.name in requested and lib.name in available]


def _allowed_imports_for(
    enabled_libraries: Sequence[str],
    custom_injections: Sequence[dict[str, Any]] | None = None,
) -> tuple[set[str], set[tuple[str, str]]]:
    allowed_modules = set(_STDLIB_PREINJECTED_MODULES)
    for name in enabled_libraries:
        spec = _LIBRARY_BY_NAME.get(name)
        if spec is None:
            continue
        allowed_modules.add(spec.name)
        for sub in spec.submodules:
            allowed_modules.add(f"{spec.name}.{sub}")
    allowed_symbols: set[tuple[str, str]] = set()
    for item in (custom_injections or []):
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "").strip().lower()
        target = str(item.get("target") or "").strip()
        if not target:
            continue
        if kind == "module":
            allowed_modules.add(target)
        elif kind == "symbol":
            try:
                mod_path, sym_name = _parse_symbol_target(target)
                allowed_symbols.add((mod_path, sym_name))
            except ValueError:
                continue
    return allowed_modules, allowed_symbols


def _format_library_entries(enabled_libraries: Sequence[str]) -> str:
    entries: list[str] = []
    for name in enabled_libraries:
        spec = _LIBRARY_BY_NAME.get(name)
        if spec is None:
            continue
        alias_str = "/".join(spec.aliases)
        if spec.submodules:
            subs = ", ".join(f"{spec.name}.{s}" for s in spec.submodules)
            entries.append(f"{alias_str} (with {subs})")
        else:
            entries.append(f"{alias_str}")
    return "; ".join(entries) if entries else "none enabled"


def _format_custom_entries(custom_injections: Sequence[dict[str, Any]] | None) -> str:
    parts: list[str] = []
    for item in (custom_injections or []):
        if not isinstance(item, dict) or not str(item.get("target") or "").strip():
            continue
        alias = str(item.get("alias") or "").strip() or str(item["target"]).rsplit(".", 1)[-1]
        target = str(item["target"]).strip()
        hint = str(item.get("hint") or "").strip()
        label = f"{alias} ({target})" if alias != target else target
        if hint:
            label = f"{label}: {hint}"
        parts.append(label)
    return "; ".join(parts)


def format_preinjected_summary(
    enabled_libraries: Sequence[str],
    custom_injections: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Return a concise summary of all globals pre-injected into python_calc."""
    lib_str = _format_library_entries(enabled_libraries)
    base = (
        f"stdlib modules [{_STDLIB_MODULES_DESC}]; "
        f"direct aliases [{_DIRECT_ALIASES_DESC}]; "
        f"IEEE binary32 & bitwise helpers [{_HELPERS_DESC}]; "
        f"third-party libraries [{lib_str}]"
    )
    custom_str = _format_custom_entries(custom_injections)
    if custom_str:
        return f"{base}; custom injections [{custom_str}]"
    return base


def _syntax_error_hint(code: str, exc: SyntaxError) -> ValueError:
    loc = f"line {exc.lineno}" if exc.lineno is not None else "unknown line"
    if "?" in code and ":" in code:
        return ValueError(
            f"SyntaxError ({loc}): {exc.msg}. Use standard Python ternary `a if cond else b` instead of C-style `cond ? a : b`."
        )
    return ValueError(f"SyntaxError ({loc}): {exc.msg}. Provide valid standard Python 3 code.")


def validate_python_code(
    code: str,
    *,
    enabled_libraries: Sequence[str] = (),
    custom_injections: Sequence[dict[str, Any]] | None = None,
    max_code_chars: int = _DEFAULT_MAX_CODE_CHARS,
) -> None:
    """Statically verify that user code only uses allowed pre-injected imports and safe AST constructs."""
    src = str(code or "")
    if not src.strip():
        raise ValueError("code must not be empty.")
    limit = max(100, int(max_code_chars))
    if len(src) > limit:
        raise ValueError(f"code exceeds max length ({limit} characters).")
    try:
        tree = ast.parse(src, filename="<python_calc>", mode="exec")
    except SyntaxError as exc:
        raise _syntax_error_hint(src, exc) from exc

    allowed_modules, allowed_symbols = _allowed_imports_for(enabled_libraries, custom_injections)
    summary = format_preinjected_summary(enabled_libraries, custom_injections)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod_name = alias.name
                try:
                    _validate_module_path_safe(mod_name)
                except ValueError as exc:
                    raise ValueError(
                        f"Import '{mod_name}' is disabled in python_calc: {exc} "
                        f"Pre-injected globals available directly: {summary}."
                    ) from exc
                if mod_name not in allowed_modules:
                    raise ValueError(
                        f"Import statements are disabled for unenabled/external module '{mod_name}' in python_calc. "
                        f"Remove it and use the pre-injected globals directly: {summary}."
                    )
                if alias.asname:
                    _validate_alias_safe(alias.asname)
                elif "." in mod_name and mod_name.split(".", 1)[0] not in allowed_modules:
                    raise ValueError(
                        f"Dotted import 'import {mod_name}' requires an alias ('as ...') or enabled root module."
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                raise ValueError("Relative imports are disabled in python_calc.")
            mod_name = node.module or ""
            if not mod_name:
                raise ValueError("Invalid import-from statement in python_calc.")
            try:
                _validate_module_path_safe(mod_name)
            except ValueError as exc:
                raise ValueError(
                    f"Import from '{mod_name}' is disabled in python_calc: {exc} "
                    f"Pre-injected globals available directly: {summary}."
                ) from exc
            for alias in node.names:
                sym_name = alias.name
                if sym_name == "*":
                    raise ValueError("Wildcard 'from ... import *' is disabled in python_calc.")
                _validate_symbol_name_safe(sym_name)
                if sym_name in BLOCKED_MODULE_ROOTS and (mod_name, sym_name) not in allowed_symbols:
                    raise ValueError(
                        f"Import 'from {mod_name} import {sym_name}' is blocked in python_calc (name matches blocked module)."
                    )
                if mod_name not in allowed_modules and (mod_name, sym_name) not in allowed_symbols:
                    raise ValueError(
                        f"Import statements are disabled for unenabled/external 'from {mod_name} import {sym_name}' in python_calc. "
                        f"Remove it and use the pre-injected globals directly: {summary}."
                    )
                _validate_alias_safe(alias.asname or sym_name)
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("__") and attr.endswith("__"):
                raise ValueError(f"Access to dunder attribute '{attr}' is blocked in python_calc.")
            if attr in _BLOCKED_IO_ATTRS or attr.startswith(("read_", "write_")):
                raise ValueError(f"Access to I/O/FFI attribute '{attr}' is blocked in python_calc.")
        elif isinstance(node, ast.Name) and node.id in _BLOCKED_BUILTIN_NAMES:
            raise ValueError(f"Use of '{node.id}' is blocked in python_calc.")


def _worker_env() -> dict[str, str]:
    return {
        "PATH": "",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "MPLBACKEND": "Agg",
        "PYTHONUTF8": "1",
    }


def _kill_process_group(proc: subprocess.Popen[bytes]) -> None:
    try:
        if hasattr(os, "killpg") and hasattr(signal, "SIGKILL"):
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=2.0)
    except Exception:
        pass


def _invoke_worker(
    req: dict[str, Any],
    *,
    python_executable: str = "",
    timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
    memory_limit_mb: int = _DEFAULT_MEMORY_LIMIT_MB,
) -> dict[str, Any]:
    exe = validate_python_executable(python_executable) or sys.executable
    t_limit = max(0.5, float(timeout_sec))
    mem_mb = max(256, int(memory_limit_mb))

    r_fd, w_fd = os.pipe()
    proc: subprocess.Popen[bytes] | None = None
    try:
        payload_req = dict(req)
        payload_req["memory_limit_mb"] = mem_mb
        payload_req["cpu_limit_sec"] = t_limit
        payload_req["result_fd"] = w_fd
        req_bytes = json.dumps(payload_req, ensure_ascii=False).encode("utf-8")

        with tempfile.TemporaryDirectory(prefix="tome_pycalc_") as tmp_dir:
            proc = subprocess.Popen(
                [exe, "-E", str(_WORKER_PATH)],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                cwd=tmp_dir,
                env=_worker_env(),
                start_new_session=True,
                pass_fds=(w_fd,),
            )
            os.close(w_fd)
            w_fd = -1

            try:
                _, stderr_bytes = proc.communicate(input=req_bytes, timeout=t_limit)
            except subprocess.TimeoutExpired as exc:
                _kill_process_group(proc)
                raise TimeoutError(f"Python calculation timed out after {t_limit:g}s.") from exc

        chunks: list[bytes] = []
        while True:
            chunk = os.read(r_fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        raw_result = b"".join(chunks).decode("utf-8", errors="replace").strip()

        if not raw_result:
            err_tail = (stderr_bytes or b"").decode("utf-8", errors="replace").strip()
            rc = proc.returncode if proc is not None else -1
            if rc in (-signal.SIGXCPU, -signal.SIGKILL, -signal.SIGABRT, 137, 152):
                raise RuntimeError(
                    f"Python worker terminated by resource limit (exit {rc}; timeout={t_limit:g}s, memory={mem_mb}MB)."
                )
            detail = f": {err_tail[:300]}" if err_tail else ""
            raise RuntimeError(f"Python worker exited without result (exit {rc}){detail}")

        try:
            payload = json.loads(raw_result)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid JSON from python_calc worker: {exc}") from exc

        if not isinstance(payload, dict):
            raise RuntimeError("Unexpected response payload from python_calc worker.")
        return payload
    finally:
        if w_fd >= 0:
            try:
                os.close(w_fd)
            except OSError:
                pass
        if r_fd >= 0:
            try:
                os.close(r_fd)
            except OSError:
                pass


def run_python_calc(
    code: str,
    *,
    libraries: Sequence[str] | None = None,
    custom_injections: Sequence[dict[str, Any]] | None = None,
    python_executable: str = "",
    timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
    memory_limit_mb: int = _DEFAULT_MEMORY_LIMIT_MB,
    max_output_chars: int = _DEFAULT_MAX_OUTPUT_CHARS,
    max_code_chars: int = _DEFAULT_MAX_CODE_CHARS,
) -> dict[str, Any]:
    """Execute controlled Python code inside an isolated subprocess."""
    norm_exe = validate_python_executable(python_executable)
    active_libs = resolve_enabled_libraries(libraries, check_installed=not bool(norm_exe))
    norm_injections = normalize_custom_injections(custom_injections)
    validate_python_code(
        code,
        enabled_libraries=active_libs,
        custom_injections=norm_injections,
        max_code_chars=max_code_chars,
    )

    out_chars = max(100, int(max_output_chars))
    payload = _invoke_worker(
        {
            "mode": "exec",
            "code": str(code),
            "libraries": active_libs,
            "custom_injections": norm_injections,
            "max_output_chars": out_chars,
        },
        python_executable=norm_exe,
        timeout_sec=timeout_sec,
        memory_limit_mb=memory_limit_mb,
    )

    if not payload.get("ok"):
        err_msg = str(payload.get("error") or "Execution failed.")
        partial_out = payload.get("stdout")
        if partial_out:
            err_msg = f"{err_msg} | stdout={partial_out}"
        raise ValueError(err_msg)

    return {k: v for k, v in payload.items() if k != "ok"}


# --- Environment discovery, probe & module symbol browsing ---


def discover_python_environments() -> list[dict[str, Any]]:
    """Discover usable Python interpreters on this machine (deduplicated by realpath)."""
    candidates: list[tuple[str, str]] = []
    current_real = os.path.realpath(sys.executable)
    candidates.append((sys.executable, "当前 tome 运行环境"))

    conda_prefix = os.environ.get("CONDA_PREFIX", "").strip()
    if conda_prefix:
        p = Path(conda_prefix) / "bin" / "python"
        candidates.append((str(p), f"conda: {Path(conda_prefix).name}"))

    home = Path.home()
    for base_name in ("miniconda3", "anaconda3", "miniforge3", "mambaforge"):
        base_dir = home / base_name
        if not base_dir.is_dir():
            continue
        base_py = base_dir / "bin" / "python"
        if base_py.is_file():
            candidates.append((str(base_py), f"{base_name} (base)"))
        envs_dir = base_dir / "envs"
        if envs_dir.is_dir():
            for env_dir in sorted(envs_dir.iterdir()):
                env_py = env_dir / "bin" / "python"
                if env_dir.is_dir() and env_py.is_file():
                    candidates.append((str(env_py), f"{base_name}: {env_dir.name}"))

    cwd = Path.cwd()
    for venv_name in (".venv", "venv"):
        vpy = cwd / venv_name / "bin" / "python"
        if vpy.is_file():
            candidates.append((str(vpy), f"本地虚拟环境 ({venv_name})"))

    sys_py = shutil.which("python3")
    if sys_py:
        candidates.append((sys_py, "系统 python3"))

    seen: set[str] = set()
    envs: list[dict[str, Any]] = []
    for raw_path, label in candidates:
        p = Path(raw_path)
        if not p.is_file() or not os.access(p, os.X_OK):
            continue
        real = os.path.realpath(str(p))
        if real in seen:
            continue
        seen.add(real)
        is_current = real == current_real
        envs.append(
            {
                "executable": real,
                "label": label,
                "is_current": is_current,
            }
        )
    return envs


def probe_python_environment(
    *,
    python_executable: str = "",
    libraries: Sequence[str] | None = None,
    custom_injections: Sequence[Any] | None = None,
    timeout_sec: float = 10.0,
    memory_limit_mb: int = _DEFAULT_MEMORY_LIMIT_MB,
) -> dict[str, Any]:
    """Probe built-in compute libraries and verify custom injections inside the selected Python runtime."""
    norm_exe = validate_python_executable(python_executable)
    raw_custom = [dict(x) for x in (custom_injections or []) if isinstance(x, dict)]
    payload = _invoke_worker(
        {
            "mode": "probe",
            "catalog_specs": _catalog_specs_payload(),
            "libraries": [str(x) for x in (libraries or []) if isinstance(x, str)],
            "custom_injections": raw_custom,
        },
        python_executable=norm_exe,
        timeout_sec=timeout_sec,
        memory_limit_mb=memory_limit_mb,
    )
    if not payload.get("ok"):
        raise ValueError(str(payload.get("error") or "环境探测失败。"))
    return {k: v for k, v in payload.items() if k != "ok"}


def list_module_symbols(
    module_name: str,
    *,
    python_executable: str = "",
    query: str = "",
    limit: int = 80,
    timeout_sec: float = 10.0,
    memory_limit_mb: int = _DEFAULT_MEMORY_LIMIT_MB,
) -> dict[str, Any]:
    """List safe public symbols exported by a module inside the selected Python runtime."""
    norm_exe = validate_python_executable(python_executable)
    mod_path = _validate_module_path_safe(module_name)
    payload = _invoke_worker(
        {
            "mode": "inspect_module",
            "module": mod_path,
            "query": str(query or "").strip(),
            "limit": max(1, min(200, int(limit))),
        },
        python_executable=norm_exe,
        timeout_sec=timeout_sec,
        memory_limit_mb=memory_limit_mb,
    )
    if not payload.get("ok"):
        raise ValueError(str(payload.get("error") or f"无法浏览模块 '{mod_path}'。"))
    return {k: v for k, v in payload.items() if k != "ok"}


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
    r"矩阵|行列式|特征值|方程|求导|积分|概率|方差|期望|最短路|拓扑排序|最大流|"
    r"\b(?:throughput|bandwidth|utilization|occupancy|latency|bytes|cycles|round(?:ing)?|precision)\b)",
    re.IGNORECASE,
)


def should_enable_python_calc(
    parsed_q: ParsedQuestion,
    *,
    extra_keywords: list[str] | None = None,
) -> tuple[bool, list[str]]:
    """Domain-agnostic rule-based gate deciding whether to expose `python_calc` for a question."""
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


def _build_tool_description(
    active_libs: Sequence[str],
    *,
    custom_injections: Sequence[dict[str, Any]] | None = None,
    timeout_sec: float,
    max_output_chars: int,
) -> str:
    lib_lines: list[str] = []
    for name in active_libs:
        spec = _LIBRARY_BY_NAME.get(name)
        if spec is None:
            continue
        alias_str = "/".join(spec.aliases)
        hint = f"; key APIs: {spec.api_hint}" if spec.api_hint else ""
        if spec.submodules:
            subs = ", ".join(f"{spec.name}.{s}" for s in spec.submodules)
            lib_lines.append(f"{alias_str} (pre-loaded: {subs}; {spec.description}{hint})")
        else:
            lib_lines.append(f"{alias_str} ({spec.description}{hint})")

    if lib_lines:
        third_party_section = "Enabled pre-injected third-party libraries: " + "; ".join(lib_lines) + "."
    else:
        third_party_section = "Enabled pre-injected third-party libraries: none enabled (stdlib and helpers only)."

    custom_str = _format_custom_entries(custom_injections)
    custom_section = (
        f"\n- Custom pre-injected modules/functions: {custom_str}." if custom_str else ""
    )
    example = "G = nx.DiGraph(); ..." if "networkx" in active_libs else "x = sqrt(2); print(x)"

    return (
        "Execute standard Python 3 code in an isolated, controlled computation sandbox "
        f"(timeout {timeout_sec:g}s, stdout limit {max_output_chars} chars). "
        "Standard Python 3 semantics apply: `**` is power and `^` is bitwise XOR. "
        "All allowed modules and functions are already pre-injected into globals — call them directly "
        f"(e.g. `{example}`). Only imports referencing these whitelisted pre-injected modules/symbols are permitted; "
        "all other/system imports are blocked:\n"
        f"- Pre-injected stdlib modules: {_STDLIB_MODULES_DESC}.\n"
        f"- Pre-injected direct aliases: {_DIRECT_ALIASES_DESC}.\n"
        f"- Pre-injected IEEE binary32 & bitwise helpers: {_HELPERS_DESC}.\n"
        f"- {third_party_section}{custom_section}\n"
        "File I/O, network, subprocesses, reflection dunders (`__*__`), and builtins like `open`/`exec`/`eval`/`getattr` are blocked. "
        "Use `print(...)`, end with an expression, or assign `result = ...` to return output. "
        "Pack all sub-checks into one concise script; skip calling for trivial mental arithmetic. "
        "Failed validation/runtime calls do not consume the successful call quota."
    )


def _build_code_param_description(
    active_libs: Sequence[str],
    custom_injections: Sequence[dict[str, Any]] | None = None,
) -> str:
    examples = ["math", "Fraction", "fadd_rn", "popc"]
    for name in active_libs:
        spec = _LIBRARY_BY_NAME.get(name)
        if spec and spec.aliases:
            examples.append(spec.aliases[0])
    for item in (custom_injections or [])[:4]:
        if isinstance(item, dict) and str(item.get("alias") or "").strip():
            examples.append(str(item["alias"]).strip())
    example_str = ", ".join(examples)
    return (
        "Standard Python 3 code to run. Call pre-injected globals directly "
        f"(e.g. {example_str}); imports of non-whitelisted/system modules are blocked. "
        "Use `**` for power and `^` for bitwise XOR. "
        "Print key values with `print(...)` or end with a final expression."
    )


def create_python_calc_tool(
    *,
    max_calls: int = 2,
    timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
    memory_limit_mb: int = _DEFAULT_MEMORY_LIMIT_MB,
    max_output_chars: int = _DEFAULT_MAX_OUTPUT_CHARS,
    libraries: Sequence[str] | None = None,
    custom_injections: Sequence[dict[str, Any]] | None = None,
    python_executable: str = "",
) -> ToolSpec:
    """Create the `python_calc` ToolSpec with dynamic pre-injected library/symbol docs and separated quotas."""
    norm_exe = str(python_executable or "").strip()
    active_libs = resolve_enabled_libraries(libraries, check_installed=not bool(norm_exe))
    norm_injections = normalize_custom_injections(custom_injections)
    quota = int(max_calls)
    max_failed = max(4, quota * 2) if quota > 0 else 0
    t_limit = max(0.5, float(timeout_sec))
    mem_mb = max(256, int(memory_limit_mb))
    out_chars = max(100, int(max_output_chars))
    successful_calls = 0
    failed_calls = 0

    def _handler(code: str) -> dict[str, Any]:
        nonlocal successful_calls, failed_calls
        if quota > 0 and successful_calls >= quota:
            raise RuntimeError(
                f"python_calc call quota ({quota}) reached for this question. "
                "Do not call python_calc again; finalize your answer with existing results."
            )
        if max_failed > 0 and failed_calls >= max_failed:
            raise RuntimeError(
                f"python_calc failure limit ({max_failed}) reached for this question. "
                "Do not call python_calc again; finalize your answer with existing results."
            )
        try:
            res = run_python_calc(
                code,
                libraries=active_libs,
                custom_injections=norm_injections,
                python_executable=norm_exe,
                timeout_sec=t_limit,
                memory_limit_mb=mem_mb,
                max_output_chars=out_chars,
            )
        except Exception:
            failed_calls += 1
            raise
        successful_calls += 1
        return res

    return ToolSpec(
        name="python_calc",
        description=_build_tool_description(
            active_libs,
            custom_injections=norm_injections,
            timeout_sec=t_limit,
            max_output_chars=out_chars,
        ),
        parameters={
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": _build_code_param_description(active_libs, norm_injections),
                },
            },
            "required": ["code"],
        },
        handler=_handler,
    )

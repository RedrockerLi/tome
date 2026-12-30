"""Controlled, zero-import Python computation tool with pre-injected libraries."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import functools
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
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
    submodules: tuple[str, ...] = ()


SUPPORTED_LIBRARIES: tuple[LibrarySpec, ...] = (
    LibrarySpec(
        name="numpy",
        aliases=("np", "numpy"),
        description="矩阵/线性代数、float16/float32 位宽模拟、广播、FFT、访存索引模拟",
    ),
    LibrarySpec(
        name="sympy",
        aliases=("sp", "sympy"),
        description="符号代数、解方程/方程组、求导/积分/极限、逻辑真值表、数论",
    ),
    LibrarySpec(
        name="mpmath",
        aliases=("mp", "mpmath"),
        description="任意精度浮点、特殊函数、高精度数值求根与积分",
    ),
    LibrarySpec(
        name="networkx",
        aliases=("nx", "networkx"),
        description="最短路、最小生成树、拓扑排序、最大流、控制流支配/后支配树",
    ),
    LibrarySpec(
        name="scipy",
        aliases=("scipy",),
        description="线性规划/数值优化、概率分布与统计检验、信号处理、稀疏矩阵",
        submodules=("linalg", "optimize", "stats", "integrate", "signal", "special", "sparse"),
    ),
)

_LIBRARY_BY_NAME: dict[str, LibrarySpec] = {lib.name: lib for lib in SUPPORTED_LIBRARIES}
DEFAULT_PYTHON_CALC_LIBRARIES: tuple[str, ...] = ("numpy", "sympy", "mpmath", "networkx")

_STDLIB_MODULES_DESC = (
    "math, cmath, fractions, decimal, statistics, itertools, functools, "
    "collections, heapq, bisect, operator, struct, re, json"
)
_DIRECT_ALIASES_DESC = (
    "pi, e, inf, nan, ceil, floor, sqrt, log, log2, log10, exp, sin, cos, tan, "
    "gcd, lcm, comb, perm, isqrt, prod, Fraction, Decimal, Counter, defaultdict, "
    "deque, lru_cache, accumulate, permutations, combinations, product"
)
_HELPERS_DESC = (
    "f32, fadd_rn, fsub_rn, fmul_rn, fdiv_rn, fma_rn, ulp32, "
    "popc, ffs, bit_and, bit_or, bit_xor, shl, shr"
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


@functools.lru_cache(maxsize=1)
def get_library_catalog() -> tuple[dict[str, Any], ...]:
    """Probe supported optional compute libraries without importing them in the parent."""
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
                "submodules": list(lib.submodules),
                "installed": installed,
                "version": version,
            }
        )
    return tuple(catalog)


def detect_available_libraries() -> tuple[str, ...]:
    """Return canonical names of supported compute libraries installed in this runtime."""
    return tuple(entry["name"] for entry in get_library_catalog() if entry["installed"])


def resolve_enabled_libraries(configured: Sequence[str] | None) -> list[str]:
    """Resolve user-configured library names into canonical, currently installed names."""
    available = set(detect_available_libraries())
    requested = (
        set(DEFAULT_PYTHON_CALC_LIBRARIES)
        if configured is None
        else {str(x).strip() for x in configured if str(x).strip()}
    )
    return [lib.name for lib in SUPPORTED_LIBRARIES if lib.name in requested and lib.name in available]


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


def format_preinjected_summary(enabled_libraries: Sequence[str]) -> str:
    """Return a concise summary of all globals pre-injected into python_calc."""
    lib_str = _format_library_entries(enabled_libraries)
    return (
        f"stdlib modules [{_STDLIB_MODULES_DESC}]; "
        f"direct aliases [{_DIRECT_ALIASES_DESC}]; "
        f"IEEE binary32 & bitwise helpers [{_HELPERS_DESC}]; "
        f"third-party libraries [{lib_str}]"
    )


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
    max_code_chars: int = _DEFAULT_MAX_CODE_CHARS,
) -> None:
    """Statically verify that user code is valid, import-free, and free of blocked escapes."""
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

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            summary = format_preinjected_summary(enabled_libraries)
            raise ValueError(
                "Import statements are disabled in python_calc. "
                f"Remove all import lines and use the pre-injected globals directly: {summary}."
            )
        if isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("__") and attr.endswith("__"):
                raise ValueError(f"Access to dunder attribute '{attr}' is blocked in python_calc.")
            if attr in _BLOCKED_IO_ATTRS or attr.startswith(("read_", "write_")):
                raise ValueError(f"Access to I/O/FFI attribute '{attr}' is blocked in python_calc.")
        if isinstance(node, ast.Name) and node.id in _BLOCKED_BUILTIN_NAMES:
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


def run_python_calc(
    code: str,
    *,
    libraries: Sequence[str] | None = None,
    timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
    memory_limit_mb: int = _DEFAULT_MEMORY_LIMIT_MB,
    max_output_chars: int = _DEFAULT_MAX_OUTPUT_CHARS,
    max_code_chars: int = _DEFAULT_MAX_CODE_CHARS,
) -> dict[str, Any]:
    """Execute controlled, zero-import Python code inside an isolated subprocess."""
    active_libs = resolve_enabled_libraries(libraries)
    validate_python_code(
        code,
        enabled_libraries=active_libs,
        max_code_chars=max_code_chars,
    )

    t_limit = max(0.5, float(timeout_sec))
    mem_mb = max(256, int(memory_limit_mb))
    out_chars = max(100, int(max_output_chars))

    r_fd, w_fd = os.pipe()
    proc: subprocess.Popen[bytes] | None = None
    try:
        req = {
            "code": str(code),
            "libraries": active_libs,
            "max_output_chars": out_chars,
            "memory_limit_mb": mem_mb,
            "cpu_limit_sec": t_limit,
            "result_fd": w_fd,
        }
        req_bytes = json.dumps(req, ensure_ascii=False).encode("utf-8")

        with tempfile.TemporaryDirectory(prefix="tome_pycalc_") as tmp_dir:
            proc = subprocess.Popen(
                [sys.executable, "-E", "-P", str(_WORKER_PATH)],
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

        if not payload.get("ok"):
            err_msg = str(payload.get("error") or "Execution failed.")
            partial_out = payload.get("stdout")
            if partial_out:
                err_msg = f"{err_msg} | stdout={partial_out}"
            raise ValueError(err_msg)

        cleaned = {k: v for k, v in payload.items() if k != "ok"}
        return cleaned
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


def _build_tool_description(active_libs: Sequence[str], *, timeout_sec: float, max_output_chars: int) -> str:
    lib_lines: list[str] = []
    for name in active_libs:
        spec = _LIBRARY_BY_NAME.get(name)
        if spec is None:
            continue
        alias_str = "/".join(spec.aliases)
        if spec.submodules:
            subs = ", ".join(f"{spec.name}.{s}" for s in spec.submodules)
            lib_lines.append(f"{alias_str} (pre-loaded: {subs}; {spec.description})")
        else:
            lib_lines.append(f"{alias_str} ({spec.description})")

    if lib_lines:
        third_party_section = "Enabled pre-injected third-party libraries: " + "; ".join(lib_lines) + "."
    else:
        third_party_section = "Enabled pre-injected third-party libraries: none enabled (stdlib and helpers only)."

    return (
        "Execute standard Python 3 code in an isolated, controlled computation sandbox "
        f"(timeout {timeout_sec:g}s, stdout limit {max_output_chars} chars). "
        "Standard Python 3 semantics apply: `**` is power and `^` is bitwise XOR. "
        "IMPORTANT: `import` statements (`import ...` / `from ... import ...`) are DISABLED — "
        "NEVER write import lines. All allowed modules and functions are already pre-injected into globals:\n"
        f"- Pre-injected stdlib modules: {_STDLIB_MODULES_DESC}.\n"
        f"- Pre-injected direct aliases: {_DIRECT_ALIASES_DESC}.\n"
        f"- Pre-injected IEEE binary32 & bitwise helpers: {_HELPERS_DESC}.\n"
        f"- {third_party_section}\n"
        "File I/O, network, subprocesses, reflection dunders (`__*__`), and builtins like `open`/`exec`/`eval`/`getattr` are blocked. "
        "Use `print(...)`, end with an expression, or assign `result = ...` to return output. "
        "Pack all sub-checks into one concise script; skip calling for trivial mental arithmetic. "
        "Failed validation/runtime calls do not consume the successful call quota."
    )


def _build_code_param_description(active_libs: Sequence[str]) -> str:
    examples = ["math", "Fraction", "fadd_rn", "popc"]
    for name in active_libs:
        spec = _LIBRARY_BY_NAME.get(name)
        if spec and spec.aliases:
            examples.append(spec.aliases[0])
    example_str = ", ".join(examples)
    return (
        "Standard Python 3 code to run. NO import statements allowed — call pre-injected globals directly "
        f"(e.g. {example_str}). Use `**` for power and `^` for bitwise XOR. "
        "Print key values with `print(...)` or end with a final expression."
    )


def create_python_calc_tool(
    *,
    max_calls: int = 2,
    timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
    memory_limit_mb: int = _DEFAULT_MEMORY_LIMIT_MB,
    max_output_chars: int = _DEFAULT_MAX_OUTPUT_CHARS,
    libraries: Sequence[str] | None = None,
) -> ToolSpec:
    """Create the `python_calc` ToolSpec with dynamic pre-injected library docs and separated quotas."""
    active_libs = resolve_enabled_libraries(libraries)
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
        description=_build_tool_description(active_libs, timeout_sec=t_limit, max_output_chars=out_chars),
        parameters={
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": _build_code_param_description(active_libs),
                },
            },
            "required": ["code"],
        },
        handler=_handler,
    )

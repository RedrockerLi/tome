"""Pre-exam offline readiness diagnostics (`tome doctor` and `GET /api/doctor`)."""

from __future__ import annotations

import importlib.util
import re
import shlex
import shutil
import socket
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Collection, Literal, TextIO
from urllib.parse import urlsplit

import httpx
import yaml

from tome.config import (
    DEFAULT_CONFIG_PATH,
    MODEL_ROLES,
    GlobalConfig,
    load_global_config,
    load_kb_profile,
    resolve_embedding_profile,
    resolve_exam_config,
    resolve_llm_profile,
    resolve_service_specs,
)
from tome.kb.store import DB_FILENAME, MANIFEST_FILENAME, VECTORS_FILENAME
from tome.services.manager import ServiceSpec

CheckStatus = Literal["ok", "warn", "error"]

OFFLINE_SAFE_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})
_MODEL_FILE_FLAGS = frozenset({"-m", "--model", "--mmproj", "--lora", "--draft-model", "--model-draft"})
_MODEL_FILE_SUFFIXES = (".gguf", ".bin")
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_SHELL_SEPARATORS = frozenset({"&&", "||", ";"})
_ENV_VALUE_FLAGS = frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string"})
_COMMAND_WRAPPERS: dict[str, frozenset[str]] = {
    "nohup": frozenset(),
    "setsid": frozenset(),
    "nice": frozenset({"-n", "--adjustment"}),
    "stdbuf": frozenset({"-i", "--input", "-o", "--output", "-e", "--error"}),
    "ionice": frozenset({"-c", "--class", "-n", "--classdata"}),
    "sudo": frozenset({"-u", "--user", "-g", "--group", "-C", "-h", "-p"}),
    "systemd-run": frozenset(
        {
            "-p",
            "--property",
            "-u",
            "--unit",
            "-E",
            "--setenv",
            "-H",
            "--host",
            "-M",
            "--machine",
            "--slice",
            "--description",
            "--working-directory",
            "--uid",
            "--gid",
            "--timer-property",
        }
    ),
}


@dataclass
class DoctorCheck:
    """Single readiness check item."""

    id: str
    name: str
    status: CheckStatus
    message: str
    hint: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "status": self.status,
            "message": self.message,
            "hint": self.hint,
            "details": self.details,
        }


@dataclass
class DoctorReport:
    """Structured pre-exam readiness report."""

    ok: bool
    summary: dict[str, int]
    checks: list[DoctorCheck]
    kb_name: str | None = None
    elapsed_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "summary": dict(self.summary),
            "checks": [c.to_dict() for c in self.checks],
            "kb_name": self.kb_name,
            "elapsed_ms": self.elapsed_ms,
        }


def is_offline_safe_host(host: str | None) -> bool:
    """Return True if hostname is strictly a local loopback/bind address."""
    cleaned = str(host or "").strip().lower()
    return cleaned in OFFLINE_SAFE_HOSTS


def _extract_host_port(url: str) -> tuple[str, int | None]:
    raw = str(url or "").strip()
    if not raw:
        return "", None
    try:
        parsed = urlsplit(raw)
        host = (parsed.hostname or "").strip().lower()
        port = parsed.port
    except ValueError:
        return "", None
    if port is None and host:
        if parsed.scheme == "http":
            port = 80
        elif parsed.scheme == "https":
            port = 443
    return host, port


def _tokenize_command(command: str | list[str]) -> list[str]:
    if isinstance(command, list):
        return [str(tok) for tok in command if str(tok)]
    text = str(command or "").strip()
    if not text:
        return []
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


def _unwrap_command_tokens(tokens: list[str]) -> tuple[list[str], list[str]]:
    """Unwrap shell chains, env prefixes, and command wrappers (e.g. systemd-run, nohup, nice, stdbuf).

    Returns `(wrapper_executables, target_command_tokens)` where `target_command_tokens[0]`
    is the wrapped target executable (e.g. `llama-server`) and `target_command_tokens[1:]`
    are exclusively the target command's arguments.
    """
    if not tokens:
        return [], []
    segments: list[list[str]] = []
    cur_seg: list[str] = []
    for tok in tokens:
        if tok in _SHELL_SEPARATORS:
            if cur_seg:
                segments.append(cur_seg)
                cur_seg = []
        else:
            cur_seg.append(tok)
    if cur_seg:
        segments.append(cur_seg)

    # Prefer the last non-`cd` segment (e.g. `cd /opt && llama-server -m ...`).
    cur = list(segments[-1])
    for seg in reversed(segments):
        if seg and seg[0] != "cd":
            cur = list(seg)
            break

    wrappers: list[str] = []
    while cur:
        # Strip leading inline environment assignments (KEY=VALUE)
        while cur and _ENV_ASSIGN_RE.match(cur[0]):
            cur.pop(0)
        if not cur:
            break

        cmd = cur[0]
        cmd_name = Path(cmd).name

        if cmd_name == "env":
            i = 1
            while i < len(cur):
                tok = cur[i]
                if tok == "--":
                    i += 1
                    break
                if tok in _ENV_VALUE_FLAGS:
                    i += 2
                    continue
                if tok.startswith("-") or _ENV_ASSIGN_RE.match(tok):
                    i += 1
                    continue
                break
            cur = cur[i:]
            continue

        if cmd_name in _COMMAND_WRAPPERS:
            wrappers.append(cmd)
            value_flags = _COMMAND_WRAPPERS[cmd_name]
            i = 1
            found_target = False
            while i < len(cur):
                tok = cur[i]
                if tok == "--":
                    cur = cur[i + 1 :]
                    found_target = True
                    break
                if tok in value_flags:
                    i += 2
                    continue
                if tok.startswith("-"):
                    i += 1
                    continue
                cur = cur[i:]
                found_target = True
                break
            if not found_target:
                cur = []
            continue

        break

    return wrappers, cur


def _select_main_command_tokens(tokens: list[str]) -> list[str]:
    """Return the unwrapped target executable & args for a service start command."""
    _, target_tokens = _unwrap_command_tokens(tokens)
    return target_tokens


def _resolve_executable(executable: str, cwd: Path) -> str | None:
    exe = str(executable or "").strip()
    if not exe:
        return None
    has_sep = ("/" in exe) or ("\\" in exe) or exe.startswith(".") or exe.startswith("~")
    if has_sep:
        cand = Path(exe).expanduser()
        if not cand.is_absolute():
            cand = (cwd / cand).resolve()
        return str(cand) if cand.is_file() else None
    found = shutil.which(exe)
    if found:
        return found
    local_cand = (cwd / exe).resolve()
    if local_cand.is_file():
        return str(local_cand)
    return None


def _resolve_file_arg(raw_path: str, cwd: Path) -> Path:
    p = Path(raw_path).expanduser()
    if p.is_absolute():
        return p
    return (cwd / p).resolve()


def _extract_model_files(args: list[str], cwd: Path) -> list[dict[str, Any]]:
    """Extract referenced model/mmproj/.gguf/.bin file paths from service command args."""
    found: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def _add(flag: str, raw_val: str) -> None:
        cleaned = str(raw_val or "").strip()
        if not cleaned:
            return
        resolved = _resolve_file_arg(cleaned, cwd)
        key = (flag, str(resolved))
        if key in seen:
            return
        seen.add(key)
        found.append(
            {
                "flag": flag,
                "raw_path": cleaned,
                "resolved_path": str(resolved),
                "exists": resolved.is_file(),
            }
        )

    i = 0
    while i < len(args):
        tok = args[i]
        if tok in _MODEL_FILE_FLAGS:
            if i + 1 < len(args):
                _add(tok, args[i + 1])
                i += 2
                continue
        elif tok.startswith("-") and "=" in tok:
            flag, val = tok.split("=", 1)
            if flag in _MODEL_FILE_FLAGS or val.lower().endswith(_MODEL_FILE_SUFFIXES):
                _add(flag, val)
        elif not tok.startswith("-") and tok.lower().endswith(_MODEL_FILE_SUFFIXES):
            _add("arg", tok)
        i += 1
    return found


def _extract_cli_host_port(args: list[str]) -> tuple[str, int | None]:
    host = ""
    port: int | None = None
    i = 0
    while i < len(args):
        tok = args[i]
        if tok in ("--port", "-p") and i + 1 < len(args):
            try:
                port = int(args[i + 1])
            except ValueError:
                pass
            i += 2
            continue
        if tok == "--host" and i + 1 < len(args):
            host = args[i + 1].strip().lower()
            i += 2
            continue
        if tok.startswith("--port="):
            try:
                port = int(tok.split("=", 1)[1])
            except ValueError:
                pass
        elif tok.startswith("--host="):
            host = tok.split("=", 1)[1].strip().lower()
        i += 1
    return host, port


def _default_port_probe(host: str, port: int, timeout: float = 0.25) -> bool:
    """Return True if a local TCP listener is accepting connections on host:port."""
    norm = (host or "127.0.0.1").strip().lower()
    if norm in ("", "0.0.0.0"):
        targets = ["127.0.0.1"]
    elif norm == "localhost":
        targets = ["127.0.0.1", "::1"]
    else:
        targets = [norm]

    for target in targets:
        try:
            with socket.create_connection((target, int(port)), timeout=timeout):
                return True
        except OSError:
            continue
    return False


def _default_local_health_probe(url: str, timeout: float = 0.35) -> bool:
    """Probe a loopback health URL only; never makes external network calls."""
    host, _ = _extract_host_port(url)
    if not is_offline_safe_host(host):
        return False
    try:
        with httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False) as client:
            resp = client.get(url)
            return 200 <= resp.status_code < 300
    except (httpx.HTTPError, OSError):
        return False


def _active_service_bindings(
    gcfg: GlobalConfig,
    *,
    embedding_profile: str | None = None,
) -> dict[str, list[str]]:
    """Map service name -> active model role names that reference it."""
    bindings: dict[str, list[str]] = {}
    for role in MODEL_ROLES:
        try:
            if role == "embedding":
                prof = resolve_embedding_profile(gcfg, embedding_profile)
            else:
                if role == "vision" and not gcfg.role_profile_name("vision"):
                    # Only treat vision as bound when explicitly configured or fallback exists.
                    prof = resolve_llm_profile(gcfg, role="vision")
                else:
                    prof = resolve_llm_profile(gcfg, role=role)
        except ValueError:
            continue
        svc = str(prof.service or "").strip()
        if svc:
            bindings.setdefault(svc, []).append(role)
    return bindings


def _check_global_config(
    *,
    root: Path | None = None,
    config_file: Path | None = None,
) -> tuple[DoctorCheck, GlobalConfig | None]:
    try:
        gcfg = load_global_config(root=root, config_file=config_file)
    except FileNotFoundError as exc:
        return (
            DoctorCheck(
                id="global_config",
                name="Global config (config.yaml)",
                status="error",
                message=str(exc).splitlines()[0],
                hint=f"Copy config.example.yaml to {DEFAULT_CONFIG_PATH} or run `tome init`.",
                details={"config_file": str(config_file) if config_file else ""},
            ),
            None,
        )
    except Exception as exc:
        return (
            DoctorCheck(
                id="global_config",
                name="Global config (config.yaml)",
                status="error",
                message=f"Failed to load config.yaml: {exc}",
                hint="Fix YAML syntax or schema errors in config.yaml.",
                details={"config_file": str(config_file) if config_file else ""},
            ),
            None,
        )

    return (
        DoctorCheck(
            id="global_config",
            name="Global config (config.yaml)",
            status="ok",
            message=(
                f"Loaded {gcfg.config_path.name} "
                f"({len(gcfg.model_profiles)} model profiles, {len(gcfg.services)} services)."
            ),
            details={
                "config_path": str(gcfg.config_path),
                "root": str(gcfg.root),
                "kb_root": str(gcfg.kb_root),
                "roles": {r: gcfg.role_profile_name(r) for r in MODEL_ROLES},
                "profile_count": len(gcfg.model_profiles),
                "service_count": len(gcfg.services),
            },
        ),
        gcfg,
    )


def _check_local_services(
    gcfg: GlobalConfig,
    *,
    embedding_profile: str | None = None,
) -> tuple[DoctorCheck, DoctorCheck, dict[str, ServiceSpec], dict[str, list[str]]]:
    specs = resolve_service_specs(gcfg)
    active_bindings = _active_service_bindings(gcfg, embedding_profile=embedding_profile)

    binary_entries: list[dict[str, Any]] = []
    model_entries: list[dict[str, Any]] = []

    missing_active_defs: list[str] = []
    missing_active_bins: list[str] = []
    missing_inactive_bins: list[str] = []
    missing_active_models: list[str] = []
    missing_inactive_models: list[str] = []

    for svc_name, roles in active_bindings.items():
        if svc_name not in specs:
            missing_active_defs.append(f"{svc_name} (used by {', '.join(roles)})")
            binary_entries.append(
                {
                    "service": svc_name,
                    "active_roles": roles,
                    "defined": False,
                    "executable": "",
                    "resolved_path": None,
                    "status": "error",
                }
            )

    for svc_name, spec in specs.items():
        roles = active_bindings.get(svc_name, [])
        is_active = bool(roles)
        cwd = Path(spec.cwd) if spec.cwd else gcfg.root
        raw_tokens = _tokenize_command(spec.start_command)
        wrappers, tokens = _unwrap_command_tokens(raw_tokens)

        if not wrappers and not tokens:
            binary_entries.append(
                {
                    "service": svc_name,
                    "active_roles": roles,
                    "defined": True,
                    "external_only": True,
                    "wrappers": [],
                    "executable": "",
                    "resolved_path": None,
                    "status": "ok",
                }
            )
            continue

        wrapper_checks: list[dict[str, Any]] = []
        missing_exes: list[str] = []
        for w_exe in wrappers:
            w_resolved = _resolve_executable(w_exe, cwd)
            wrapper_checks.append(
                {
                    "executable": w_exe,
                    "resolved_path": w_resolved,
                    "exists": bool(w_resolved),
                }
            )
            if not w_resolved:
                missing_exes.append(w_exe)

        exe = tokens[0] if tokens else ""
        args = tokens[1:] if len(tokens) > 1 else []
        resolved_exe = _resolve_executable(exe, cwd) if exe else None
        if not resolved_exe:
            missing_exes.append(exe or "<missing wrapped command>")

        if not missing_exes:
            bin_status: CheckStatus = "ok"
        else:
            bin_status = "error" if is_active else "warn"
            desc = f"{svc_name} ({', '.join(missing_exes)})"
            if is_active:
                missing_active_bins.append(desc)
            else:
                missing_inactive_bins.append(desc)

        binary_entries.append(
            {
                "service": svc_name,
                "active_roles": roles,
                "defined": True,
                "external_only": False,
                "wrappers": wrapper_checks,
                "executable": exe,
                "resolved_path": resolved_exe,
                "status": bin_status,
            }
        )

        file_refs = _extract_model_files(args, cwd)
        for ref in file_refs:
            if ref["exists"]:
                m_status: CheckStatus = "ok"
            else:
                m_status = "error" if is_active else "warn"
                desc = f"{svc_name} ({ref['flag']} {ref['raw_path']})"
                if is_active:
                    missing_active_models.append(desc)
                else:
                    missing_inactive_models.append(desc)
            model_entries.append(
                {
                    "service": svc_name,
                    "active_roles": roles,
                    **ref,
                    "status": m_status,
                }
            )

    # Summarize service_binaries check
    if missing_active_defs or missing_active_bins:
        parts: list[str] = []
        if missing_active_defs:
            parts.append(f"undefined service(s): {', '.join(missing_active_defs)}")
        if missing_active_bins:
            parts.append(f"missing binary for {', '.join(missing_active_bins)}")
        bin_check = DoctorCheck(
            id="service_binaries",
            name="Local service binaries",
            status="error",
            message="; ".join(parts) + ".",
            hint="Install required binaries (e.g. llama-server in PATH) or update services.*.start_command in config.yaml.",
            details={"services": binary_entries},
        )
    elif missing_inactive_bins:
        bin_check = DoctorCheck(
            id="service_binaries",
            name="Local service binaries",
            status="warn",
            message=f"Unused service binary missing: {', '.join(missing_inactive_bins)}.",
            hint="Install the binary or clean up unused entries under services in config.yaml.",
            details={"services": binary_entries},
        )
    elif not specs:
        bin_check = DoctorCheck(
            id="service_binaries",
            name="Local service binaries",
            status="ok",
            message="No local services configured.",
            details={"services": binary_entries},
        )
    else:
        found_exes = sorted({e["executable"] for e in binary_entries if e.get("resolved_path")})
        exe_label = f" ({', '.join(found_exes)})" if found_exes else ""
        bin_check = DoctorCheck(
            id="service_binaries",
            name="Local service binaries",
            status="ok",
            message=f"All {len(specs)} configured service command(s) resolved{exe_label}.",
            details={"services": binary_entries},
        )

    # Summarize service_models check
    if missing_active_models:
        model_check = DoctorCheck(
            id="service_models",
            name="Local service model files",
            status="error",
            message=f"{len(missing_active_models)} missing model file(s): {', '.join(missing_active_models)}.",
            hint="Verify -m / --model / --mmproj paths in config.yaml or run `tome init` for the embedding model.",
            details={"files": model_entries},
        )
    elif missing_inactive_models:
        model_check = DoctorCheck(
            id="service_models",
            name="Local service model files",
            status="warn",
            message=f"{len(missing_inactive_models)} missing file(s) in unused service(s): {', '.join(missing_inactive_models)}.",
            hint="Update or remove unused service definitions in config.yaml.",
            details={"files": model_entries},
        )
    elif not model_entries:
        model_check = DoctorCheck(
            id="service_models",
            name="Local service model files",
            status="ok",
            message="No local model file arguments referenced in service commands.",
            details={"files": model_entries},
        )
    else:
        model_check = DoctorCheck(
            id="service_models",
            name="Local service model files",
            status="ok",
            message=f"All {len(model_entries)} referenced local model file(s) exist on disk.",
            details={"files": model_entries},
        )

    return bin_check, model_check, specs, active_bindings


def _check_ports(
    gcfg: GlobalConfig | None,
    specs: dict[str, ServiceSpec],
    active_bindings: dict[str, list[str]],
    *,
    web_port: int | None = None,
    exclude_ports: Collection[int] = (),
    port_probe_fn: Callable[[str, int], bool] | None = None,
    health_probe_fn: Callable[[str], bool] | None = None,
) -> DoctorCheck:
    probe_port = port_probe_fn or _default_port_probe
    probe_health = health_probe_fn or _default_local_health_probe
    excluded = {int(p) for p in exclude_ports}

    # Map service -> fallback (host, port) from bound model profiles
    profile_endpoints: dict[str, tuple[str, int]] = {}
    if gcfg is not None:
        for role in MODEL_ROLES:
            try:
                prof = (
                    resolve_embedding_profile(gcfg)
                    if role == "embedding"
                    else resolve_llm_profile(gcfg, role=role)
                )
            except ValueError:
                continue
            if prof.service and prof.service not in profile_endpoints:
                p_host, p_port = _extract_host_port(prof.base_url)
                if p_host and p_port is not None:
                    profile_endpoints[prof.service] = (p_host, p_port)

    # Collect configured local service ports
    service_ports: dict[int, dict[str, Any]] = {}
    for svc_name, spec in specs.items():
        host, port = _extract_host_port(spec.health_url)
        tokens = _select_main_command_tokens(_tokenize_command(spec.start_command))
        cli_host, cli_port = _extract_cli_host_port(tokens[1:]) if len(tokens) > 1 else ("", None)
        prof_host, prof_port = profile_endpoints.get(svc_name, ("", None))
        eff_host = host or cli_host or prof_host or "127.0.0.1"
        eff_port = port if port is not None else (cli_port if cli_port is not None else prof_port)
        if eff_port is None or not is_offline_safe_host(eff_host):
            continue
        bucket = service_ports.setdefault(
            eff_port,
            {
                "port": eff_port,
                "host": eff_host,
                "services": [],
                "active_services": [],
                "health_urls": [],
            },
        )
        bucket["services"].append(svc_name)
        if svc_name in active_bindings:
            bucket["active_services"].append(svc_name)
        if spec.health_url and spec.health_url not in bucket["health_urls"]:
            bucket["health_urls"].append(spec.health_url)

    exam_cfg = resolve_exam_config(gcfg) if gcfg is not None else None
    eff_web_port = int(web_port if web_port is not None else (exam_cfg.port if exam_cfg else 8765))
    eff_web_host = exam_cfg.host if exam_cfg else "127.0.0.1"

    port_results: list[dict[str, Any]] = []
    errors: list[str] = []
    warns: list[str] = []
    running_notes: list[str] = []

    for port in sorted(service_ports):
        info = service_ports[port]
        is_active = bool(info["active_services"])
        svc_label = "/".join(info["services"])

        if port == eff_web_port:
            msg = f"port {port} is shared by web workbench and service(s) {svc_label}"
            errors.append(msg)
            port_results.append(
                {
                    "port": port,
                    "host": info["host"],
                    "kind": "service+web",
                    "services": info["services"],
                    "state": "port_collision",
                    "status": "error",
                    "note": msg,
                }
            )
            continue

        if port in excluded:
            port_results.append(
                {
                    "port": port,
                    "host": info["host"],
                    "kind": "service",
                    "services": info["services"],
                    "state": "excluded",
                    "status": "ok",
                    "note": f"port {port} excluded from check",
                }
            )
            continue

        occupied = bool(probe_port(info["host"], port))
        if not occupied:
            port_results.append(
                {
                    "port": port,
                    "host": info["host"],
                    "kind": "service",
                    "services": info["services"],
                    "state": "free",
                    "status": "ok",
                    "note": f"port {port} free ({svc_label})",
                }
            )
            continue

        healthy_url = ""
        for url in info["health_urls"]:
            if probe_health(url):
                healthy_url = url
                break

        if healthy_url:
            note = f"{port} listening ({svc_label} healthy)"
            running_notes.append(note)
            port_results.append(
                {
                    "port": port,
                    "host": info["host"],
                    "kind": "service",
                    "services": info["services"],
                    "state": "service_running",
                    "status": "ok",
                    "health_url": healthy_url,
                    "note": note,
                }
            )
        else:
            note = f"port {port} ({svc_label}) is occupied by an unexpected or unhealthy process"
            st: CheckStatus = "error" if is_active else "warn"
            if st == "error":
                errors.append(note)
            else:
                warns.append(note)
            port_results.append(
                {
                    "port": port,
                    "host": info["host"],
                    "kind": "service",
                    "services": info["services"],
                    "state": "occupied_conflict",
                    "status": st,
                    "note": note,
                }
            )

    # Check Web workbench port if it did not collide with a service port above
    if eff_web_port not in service_ports:
        if eff_web_port in excluded:
            port_results.append(
                {
                    "port": eff_web_port,
                    "host": eff_web_host,
                    "kind": "web",
                    "services": ["tome-web"],
                    "state": "excluded",
                    "status": "ok",
                    "note": f"web port {eff_web_port} skipped (current server)",
                }
            )
        else:
            web_occupied = bool(probe_port(eff_web_host, eff_web_port))
            if web_occupied:
                note = f"web workbench port {eff_web_port} is already occupied"
                errors.append(note)
                port_results.append(
                    {
                        "port": eff_web_port,
                        "host": eff_web_host,
                        "kind": "web",
                        "services": ["tome-web"],
                        "state": "occupied_conflict",
                        "status": "error",
                        "note": note,
                    }
                )
            else:
                port_results.append(
                    {
                        "port": eff_web_port,
                        "host": eff_web_host,
                        "kind": "web",
                        "services": ["tome-web"],
                        "state": "free",
                        "status": "ok",
                        "note": f"web port {eff_web_port} free",
                    }
                )

    if errors:
        return DoctorCheck(
            id="ports",
            name="Port availability",
            status="error",
            message="; ".join(errors) + ".",
            hint="Stop conflicting processes or change ports in config.yaml / --port.",
            details={"ports": port_results},
        )
    if warns:
        return DoctorCheck(
            id="ports",
            name="Port availability",
            status="warn",
            message="; ".join(warns) + ".",
            hint="Free the occupied port or update the unused service configuration.",
            details={"ports": port_results},
        )

    checked_nums = ", ".join(str(p["port"]) for p in port_results)
    extra = f" ({'; '.join(running_notes)})" if running_notes else ""
    return DoctorCheck(
        id="ports",
        name="Port availability",
        status="ok",
        message=f"Ports {checked_nums} ready{extra}.",
        details={"ports": port_results},
    )


def _check_kb_alignment(
    gcfg: GlobalConfig,
    kb_name: str,
    *,
    embedding_profile: str | None = None,
) -> DoctorCheck:
    try:
        profile = load_kb_profile(kb_name, global_cfg=gcfg)
    except Exception as exc:
        return DoctorCheck(
            id="kb_alignment",
            name="KB & embedding alignment",
            status="error",
            message=f"KB '{kb_name}' profile invalid or missing: {exc}",
            hint=f"Initialize the KB with `tome kb-init {kb_name}` or check --kb.",
            details={"kb_name": kb_name},
        )

    manifest_path = profile.index_dir / MANIFEST_FILENAME
    db_path = profile.index_dir / DB_FILENAME
    vec_path = profile.index_dir / VECTORS_FILENAME

    if not manifest_path.is_file():
        return DoctorCheck(
            id="kb_alignment",
            name="KB & embedding alignment",
            status="error",
            message=f"KB '{profile.name}' index manifest not found: {manifest_path}",
            hint=f"Build the KB index first: `tome build --kb {profile.name}`.",
            details={
                "kb_name": profile.name,
                "profile_path": str(profile.profile_path),
                "manifest_path": str(manifest_path),
            },
        )

    try:
        import json

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("manifest.json must contain a JSON object")
    except Exception as exc:
        return DoctorCheck(
            id="kb_alignment",
            name="KB & embedding alignment",
            status="error",
            message=f"KB '{profile.name}' manifest.json is unreadable: {exc}",
            hint=f"Rebuild the index: `tome build --kb {profile.name} --full`.",
            details={
                "kb_name": profile.name,
                "manifest_path": str(manifest_path),
            },
        )

    missing_index_files = [
        name for name, p in ((DB_FILENAME, db_path), (VECTORS_FILENAME, vec_path)) if not p.is_file()
    ]
    if missing_index_files:
        return DoctorCheck(
            id="kb_alignment",
            name="KB & embedding alignment",
            status="error",
            message=(
                f"KB '{profile.name}' index is incomplete (missing {', '.join(missing_index_files)})."
            ),
            hint=f"Rebuild the index: `tome build --kb {profile.name} --full`.",
            details={
                "kb_name": profile.name,
                "manifest_path": str(manifest_path),
                "missing_files": missing_index_files,
            },
        )

    try:
        emb_prof = resolve_embedding_profile(gcfg, embedding_profile)
    except Exception as exc:
        return DoctorCheck(
            id="kb_alignment",
            name="KB & embedding alignment",
            status="error",
            message=f"Active embedding profile could not be resolved: {exc}",
            hint="Configure `models.embedding` in config.yaml.",
            details={"kb_name": profile.name},
        )

    manifest_model = str(manifest.get("embedding_model") or "").strip()
    active_model = str(emb_prof.model or "").strip()
    details = {
        "kb_name": profile.name,
        "profile_path": str(profile.profile_path),
        "manifest_path": str(manifest_path),
        "manifest_embedding_model": manifest_model,
        "active_embedding_profile": emb_prof.name,
        "active_embedding_model": active_model,
        "chunk_count": manifest.get("chunk_count"),
        "dim": manifest.get("dim"),
        "built_at": manifest.get("built_at"),
    }

    if not manifest_model or not active_model or manifest_model != active_model:
        return DoctorCheck(
            id="kb_alignment",
            name="KB & embedding alignment",
            status="error",
            message=(
                f"KB '{profile.name}' embedding mismatch: manifest has '{manifest_model or '(empty)'}', "
                f"active profile '{emb_prof.name}' uses '{active_model or '(empty)'}'."
            ),
            hint=(
                f"Rebuild the KB index (`tome build --kb {profile.name} --full`) "
                f"or switch `models.embedding` to match '{manifest_model}'."
            ),
            details=details,
        )

    chunk_count = manifest.get("chunk_count")
    chunk_part = f", {chunk_count} chunks" if chunk_count is not None else ""
    return DoctorCheck(
        id="kb_alignment",
        name="KB & embedding alignment",
        status="ok",
        message=f"KB '{profile.name}' aligned (embedding_model='{manifest_model}'{chunk_part}).",
        details=details,
    )


def _find_rapidocr_package_dir() -> tuple[str, Path | None]:
    """Locate installed rapidocr / rapidocr_onnxruntime package directory without importing/downloading."""
    for mod in ("rapidocr", "rapidocr_onnxruntime"):
        spec = importlib.util.find_spec(mod)
        if spec is None:
            continue
        if spec.origin:
            return mod, Path(spec.origin).resolve().parent
        if spec.submodule_search_locations:
            return mod, Path(next(iter(spec.submodule_search_locations))).resolve()
        return mod, None
    return "", None


def _resolve_rapidocr_model_dir(pkg_dir: Path) -> Path:
    cfg_path = pkg_dir / "config.yaml"
    if cfg_path.is_file():
        try:
            raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                global_sec = raw.get("Global")
                if isinstance(global_sec, dict) and global_sec.get("model_root_dir"):
                    return Path(str(global_sec["model_root_dir"])).expanduser().resolve()
        except Exception:
            pass
    return pkg_dir / "models"


def _check_rapidocr(gcfg: GlobalConfig | None) -> DoctorCheck:
    ocr_cfg = gcfg.ocr if (gcfg is not None and isinstance(gcfg.ocr, dict)) else {}
    default_backend = str(ocr_cfg.get("default_backend") or "cpu").strip().lower()
    fail_status: CheckStatus = "error" if default_backend == "cpu" else "warn"

    mod_name, pkg_dir = _find_rapidocr_package_dir()
    if not mod_name:
        return DoctorCheck(
            id="rapidocr",
            name="RapidOCR local weights",
            status=fail_status,
            message="RapidOCR is not installed (neither `rapidocr` nor `rapidocr_onnxruntime` found).",
            hint="Run `tome init --skip-model` or `pip install rapidocr onnxruntime` while online.",
            details={"default_backend": default_backend, "installed": False},
        )

    has_ort = importlib.util.find_spec("onnxruntime") is not None
    if not has_ort:
        return DoctorCheck(
            id="rapidocr",
            name="RapidOCR local weights",
            status=fail_status,
            message=f"{mod_name} is installed, but `onnxruntime` is not installed.",
            hint="Install ONNX Runtime: `pip install onnxruntime`.",
            details={
                "default_backend": default_backend,
                "module": mod_name,
                "installed": True,
                "onnxruntime": False,
            },
        )

    if pkg_dir is None or not pkg_dir.is_dir():
        return DoctorCheck(
            id="rapidocr",
            name="RapidOCR local weights",
            status=fail_status,
            message=f"{mod_name} package directory could not be resolved.",
            hint="Reinstall RapidOCR: `tome init --skip-model --force`.",
            details={"default_backend": default_backend, "module": mod_name},
        )

    model_dir = _resolve_rapidocr_model_dir(pkg_dir)
    onnx_files = (
        sorted(p for p in model_dir.rglob("*.onnx") if p.is_file() and p.stat().st_size > 0)
        if model_dir.is_dir()
        else []
    )
    det_files = [p.name for p in onnx_files if "det" in p.name.lower()]
    rec_files = [p.name for p in onnx_files if "rec" in p.name.lower()]
    cls_files = [p.name for p in onnx_files if "cls" in p.name.lower()]

    details = {
        "default_backend": default_backend,
        "module": mod_name,
        "onnxruntime": True,
        "model_dir": str(model_dir),
        "models": [p.name for p in onnx_files],
        "det_models": det_files,
        "rec_models": rec_files,
        "cls_models": cls_files,
    }

    if not onnx_files:
        return DoctorCheck(
            id="rapidocr",
            name="RapidOCR local weights",
            status=fail_status,
            message=f"{mod_name} installed, but no local .onnx model weights found in {model_dir}.",
            hint="Run `tome init --skip-model` while online to cache RapidOCR weights locally.",
            details=details,
        )

    missing_roles = [tag for tag, files in (("det", det_files), ("rec", rec_files)) if not files]
    if missing_roles:
        return DoctorCheck(
            id="rapidocr",
            name="RapidOCR local weights",
            status=fail_status,
            message=(
                f"{mod_name} is missing required local ONNX model(s): {', '.join(missing_roles)} "
                f"(in {model_dir})."
            ),
            hint="Run `tome init --skip-model` while online to pre-download det/rec weights.",
            details=details,
        )

    tags = ["det", "rec"] + (["cls"] if cls_files else [])
    return DoctorCheck(
        id="rapidocr",
        name="RapidOCR local weights",
        status="ok",
        message=f"{mod_name} ready with {len(onnx_files)} local ONNX model(s) ({', '.join(tags)}).",
        details=details,
    )


def _check_offline_urls(
    gcfg: GlobalConfig,
    *,
    embedding_profile: str | None = None,
) -> DoctorCheck:
    ocr_cfg = gcfg.ocr if isinstance(gcfg.ocr, dict) else {}
    default_ocr_backend = str(ocr_cfg.get("default_backend") or "cpu").strip().lower()

    role_entries: list[dict[str, Any]] = []
    non_loopback: list[str] = []
    invalid_roles: list[str] = []

    for role in MODEL_ROLES:
        explicit_name = gcfg.role_profile_name(role)
        try:
            if role == "embedding":
                prof = resolve_embedding_profile(gcfg, embedding_profile)
            else:
                prof = resolve_llm_profile(gcfg, role=role)
        except ValueError as exc:
            if role == "vision" and not explicit_name and default_ocr_backend == "cpu":
                continue
            invalid_roles.append(f"{role} ({exc})")
            role_entries.append(
                {
                    "role": role,
                    "profile": explicit_name,
                    "base_url": "",
                    "host": "",
                    "offline_safe": False,
                    "error": str(exc),
                }
            )
            continue

        host, _ = _extract_host_port(prof.base_url)
        safe = is_offline_safe_host(host)
        entry = {
            "role": role,
            "profile": prof.name,
            "base_url": prof.base_url,
            "host": host,
            "offline_safe": safe,
        }
        if role == "vision" and not explicit_name:
            entry["inherited_from"] = "solver_text"
        role_entries.append(entry)

        if not host:
            invalid_roles.append(f"{role} ({prof.name}: invalid base_url '{prof.base_url}')")
        elif not safe:
            non_loopback.append(f"{role} ({prof.name} -> {host})")

    if invalid_roles:
        return DoctorCheck(
            id="offline_urls",
            name="Offline URL safety",
            status="error",
            message=f"Invalid or unresolved model role(s): {'; '.join(invalid_roles)}.",
            hint="Check `models` and `models.profiles` in config.yaml.",
            details={"roles": role_entries},
        )

    if non_loopback:
        return DoctorCheck(
            id="offline_urls",
            name="Offline URL safety",
            status="warn",
            message=f"Active role(s) point to non-loopback host(s): {', '.join(non_loopback)}.",
            hint="Switch active roles to loopback local profiles (`tome config use-model <role> <local-profile>`) for offline exams.",
            details={"roles": role_entries},
        )

    checked = ", ".join(f"{e['role']}={e['host']}" for e in role_entries)
    return DoctorCheck(
        id="offline_urls",
        name="Offline URL safety",
        status="ok",
        message=f"All active model roles target loopback hosts ({checked}).",
        details={"roles": role_entries},
    )


def run_doctor(
    *,
    root: Path | None = None,
    config_file: Path | None = None,
    kb_name: str | None = None,
    web_port: int | None = None,
    exclude_ports: Collection[int] = (),
    embedding_profile: str | None = None,
    port_probe_fn: Callable[[str, int], bool] | None = None,
    health_probe_fn: Callable[[str], bool] | None = None,
) -> DoctorReport:
    """Run all offline pre-exam readiness checks and return a structured report."""
    t0 = time.monotonic()
    checks: list[DoctorCheck] = []

    cfg_check, gcfg = _check_global_config(root=root, config_file=config_file)
    checks.append(cfg_check)

    specs: dict[str, ServiceSpec] = {}
    active_bindings: dict[str, list[str]] = {}
    if gcfg is not None:
        bin_check, model_check, specs, active_bindings = _check_local_services(
            gcfg,
            embedding_profile=embedding_profile,
        )
        checks.append(bin_check)
        checks.append(model_check)

    checks.append(
        _check_ports(
            gcfg,
            specs,
            active_bindings,
            web_port=web_port,
            exclude_ports=exclude_ports,
            port_probe_fn=port_probe_fn,
            health_probe_fn=health_probe_fn,
        )
    )

    clean_kb = str(kb_name or "").strip() or None
    if clean_kb is not None and gcfg is not None:
        checks.append(
            _check_kb_alignment(gcfg, clean_kb, embedding_profile=embedding_profile)
        )

    checks.append(_check_rapidocr(gcfg))

    if gcfg is not None:
        checks.append(_check_offline_urls(gcfg, embedding_profile=embedding_profile))

    summary = {
        "pass": sum(1 for c in checks if c.status == "ok"),
        "warn": sum(1 for c in checks if c.status == "warn"),
        "error": sum(1 for c in checks if c.status == "error"),
    }
    elapsed_ms = int(round((time.monotonic() - t0) * 1000))
    return DoctorReport(
        ok=summary["error"] == 0,
        summary=summary,
        checks=checks,
        kb_name=clean_kb,
        elapsed_ms=elapsed_ms,
    )


def print_doctor_report(report: DoctorReport, *, stream: TextIO | None = None) -> None:
    """Render a scannable terminal table/checklist using Rich when installed, else plain text."""
    out = stream or sys.stdout
    try:
        from rich.console import Console
        from rich.markup import escape as rich_escape
        from rich.table import Table
    except ImportError:
        _print_plain_report(report, out)
        return

    console = Console(file=out)
    table = Table(title="Tome Pre-Exam Doctor", show_header=True, header_style="bold")
    table.add_column("Status", width=8, no_wrap=True)
    table.add_column("Check", style="bold", no_wrap=True)
    table.add_column("Details", overflow="fold")

    badges = {
        "ok": "[green]PASS[/green]",
        "warn": "[yellow]WARN[/yellow]",
        "error": "[red]ERROR[/red]",
    }
    for chk in report.checks:
        detail_text = rich_escape(chk.message)
        if chk.hint:
            detail_text += f"\n[dim]Hint: {rich_escape(chk.hint)}[/dim]"
        table.add_row(badges.get(chk.status, rich_escape(chk.status)), rich_escape(chk.name), detail_text)

    console.print(table)
    s = report.summary
    verdict = "[green]READY[/green]" if report.ok else "[red]NOT READY[/red]"
    console.print(
        f"Summary: {s['pass']} pass, {s['warn']} warn, {s['error']} error "
        f"({report.elapsed_ms} ms) — {verdict}"
    )


def _print_plain_report(report: DoctorReport, out: TextIO) -> None:
    icons = {"ok": "[PASS]", "warn": "[WARN]", "error": "[ERROR]"}
    print("Tome Pre-Exam Doctor", file=out)
    print("-" * 72, file=out)
    for chk in report.checks:
        icon = icons.get(chk.status, f"[{chk.status.upper()}]")
        print(f"{icon:<7} {chk.name:<28} {chk.message}", file=out)
        if chk.hint:
            print(f"        Hint: {chk.hint}", file=out)
    print("-" * 72, file=out)
    s = report.summary
    verdict = "READY" if report.ok else "NOT READY"
    print(
        f"Summary: {s['pass']} pass, {s['warn']} warn, {s['error']} error "
        f"({report.elapsed_ms} ms) -- {verdict}",
        file=out,
    )

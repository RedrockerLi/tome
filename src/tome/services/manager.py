"""Local model service lifecycle management (start, healthcheck, exclusive GPU switch, cleanup)."""

from __future__ import annotations

import atexit
import os
import shlex
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

import httpx

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_SHELL_META_CHARS = ("&&", "||", ";", "|", ">", "<", "$", "`", "\n")


class ServiceError(RuntimeError):
    """Raised when a managed backend service fails to start, stop, or become healthy."""


@dataclass
class ServiceSpec:
    name: str
    start_command: str | list[str] = ""
    stop_command: str | list[str] = ""
    health_url: str = ""
    startup_timeout_sec: float = 180.0
    shutdown_timeout_sec: float = 20.0
    exclusive_gpu: bool = True
    cwd: str = ""
    env: dict[str, str] = field(default_factory=dict)


@dataclass
class ServiceStatus:
    name: str
    state: str  # stopped | starting | running | external | stopping | error
    healthy: bool = False
    managed: bool = False
    pid: int | None = None
    health_url: str = ""
    exclusive_gpu: bool = True
    log_path: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "state": self.state,
            "healthy": self.healthy,
            "managed": self.managed,
            "pid": self.pid,
            "health_url": self.health_url,
            "exclusive_gpu": self.exclusive_gpu,
            "log_path": self.log_path,
            "error": self.error,
        }


def _is_loopback(url: str) -> bool:
    host = (urlsplit(url).hostname or "").strip().lower()
    return host in _LOOPBACK_HOSTS or host.endswith(".localhost")


def _needs_shell(cmd: str) -> bool:
    return any(tok in cmd for tok in _SHELL_META_CHARS)


def _prepare_command(command: str | list[str]) -> tuple[str | list[str], bool]:
    if isinstance(command, list):
        parts = [str(x) for x in command if str(x)]
        if not parts:
            raise ServiceError("Service command list is empty.")
        return parts, False
    text = str(command or "").strip()
    if not text:
        raise ServiceError("Service command is empty.")
    if _needs_shell(text):
        return text, True
    return shlex.split(text), False


def _tail_file(path: Path | None, max_lines: int = 20) -> str:
    if path is None or not path.is_file():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-max_lines:]).strip()


@dataclass
class _ManagedProcess:
    spec: ServiceSpec
    proc: subprocess.Popen[bytes]
    log_file: Any
    log_path: Path | None


class ServiceManager:
    """Manages local model service processes with healthchecks and exclusive-GPU switching."""

    def __init__(
        self,
        specs: dict[str, ServiceSpec] | None = None,
        *,
        logs_dir: Path | None = None,
        health_probe_fn: Callable[[str, float], bool] | None = None,
        poll_interval_sec: float = 0.5,
        on_status: Callable[[ServiceStatus], None] | None = None,
    ) -> None:
        self._specs: dict[str, ServiceSpec] = dict(specs or {})
        self._logs_dir = Path(logs_dir) if logs_dir is not None else None
        self._health_probe = health_probe_fn or self._default_health_probe
        self._poll_interval = max(0.05, float(poll_interval_sec))
        self._on_status = on_status

        self._op_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._managed: dict[str, _ManagedProcess] = {}
        self._states: dict[str, ServiceStatus] = {
            name: ServiceStatus(
                name=name,
                state="stopped",
                healthy=False,
                managed=False,
                health_url=spec.health_url,
                exclusive_gpu=spec.exclusive_gpu,
            )
            for name, spec in self._specs.items()
        }
        atexit.register(self.stop_all_managed)

    @property
    def specs(self) -> dict[str, ServiceSpec]:
        with self._state_lock:
            return dict(self._specs)

    def has_service(self, name: str) -> bool:
        with self._state_lock:
            return bool(name and name in self._specs)

    def update_specs(self, new_specs: dict[str, ServiceSpec]) -> dict[str, list[str]]:
        """Update service definitions live; rejects deleting an actively managed running service."""
        with self._op_lock:
            with self._state_lock:
                removed = [name for name in self._specs if name not in new_specs]
                for name in removed:
                    mp = self._managed.get(name)
                    if mp is not None and mp.proc.poll() is None:
                        raise ServiceError(f"服务 '{name}' 正在运行中，请先停止后再删除。")

                changed_active: list[str] = []
                for name, spec in new_specs.items():
                    old_spec = self._specs.get(name)
                    st = self._states.get(name)
                    if old_spec is not None and old_spec != spec:
                        if st is not None and st.state in ("running", "external", "starting"):
                            changed_active.append(name)

                self._specs = dict(new_specs)
                for name in removed:
                    self._states.pop(name, None)
                for name, spec in self._specs.items():
                    if name not in self._states:
                        self._states[name] = ServiceStatus(
                            name=name,
                            state="stopped",
                            healthy=False,
                            managed=False,
                            health_url=spec.health_url,
                            exclusive_gpu=spec.exclusive_gpu,
                        )
                    else:
                        self._states[name].health_url = spec.health_url
                        self._states[name].exclusive_gpu = spec.exclusive_gpu
                updated_statuses = [ServiceStatus(**st.__dict__) for st in self._states.values()]

            for st in updated_statuses:
                self._emit(st)
            return {
                "changed_active": changed_active,
                "removed": removed,
            }

    def restart_service(self, name: str) -> ServiceStatus:
        """Stop a managed service (if running) and switch/start it using the latest spec."""
        self._require_spec(name)
        with self._op_lock:
            with self._state_lock:
                is_managed = name in self._managed
            if is_managed:
                self.stop_service(name)
            return self.switch_to(name)

    @staticmethod
    def _default_health_probe(url: str, timeout_sec: float) -> bool:
        if not url:
            return True
        try:
            with httpx.Client(
                timeout=timeout_sec,
                trust_env=not _is_loopback(url),
                follow_redirects=True,
            ) as client:
                resp = client.get(url)
                return 200 <= resp.status_code < 300
        except httpx.HTTPError:
            return False

    def _emit(self, status: ServiceStatus) -> None:
        if self._on_status is not None:
            try:
                self._on_status(status)
            except Exception:
                pass

    def _require_spec(self, name: str) -> ServiceSpec:
        spec = self._specs.get(name)
        if spec is None:
            avail = ", ".join(sorted(self._specs)) or "(none)"
            raise ServiceError(f"Unknown service '{name}'. Available: {avail}")
        return spec

    def is_healthy(self, name: str, *, timeout_sec: float = 2.0) -> bool:
        spec = self._require_spec(name)
        if not spec.health_url:
            with self._state_lock:
                mp = self._managed.get(name)
                return mp is not None and mp.proc.poll() is None
        return bool(self._health_probe(spec.health_url, timeout_sec))

    def status(self, name: str, *, probe: bool = False) -> ServiceStatus:
        spec = self._require_spec(name)
        with self._state_lock:
            mp = self._managed.get(name)
            st = self._states.get(name) or ServiceStatus(
                name=name,
                state="stopped",
                health_url=spec.health_url,
                exclusive_gpu=spec.exclusive_gpu,
            )
            if mp is not None and mp.proc.poll() is not None and st.state not in ("starting", "stopping"):
                # Managed process died unexpectedly outside an active transition.
                self._cleanup_handle_locked(name)
                st = ServiceStatus(
                    name=name,
                    state="stopped",
                    healthy=False,
                    managed=False,
                    health_url=spec.health_url,
                    exclusive_gpu=spec.exclusive_gpu,
                    log_path=str(mp.log_path or ""),
                )
                self._states[name] = st
                return ServiceStatus(**st.__dict__)
            if not probe:
                return ServiceStatus(**st.__dict__)
            is_managed = mp is not None
            cur_state = st.state

        healthy = self.is_healthy(name)
        with self._state_lock:
            st = self._states.get(name) or ServiceStatus(
                name=name,
                state=cur_state,
                health_url=spec.health_url,
                exclusive_gpu=spec.exclusive_gpu,
            )
            if is_managed:
                st.healthy = healthy
                if st.state not in ("stopping",):
                    st.state = "running" if healthy else "starting"
            elif healthy:
                st.healthy = True
                st.managed = False
                st.state = "external"
            else:
                st.healthy = False
                st.managed = False
                if st.state not in ("starting", "stopping", "error"):
                    st.state = "stopped"
            self._states[name] = st
            return ServiceStatus(**st.__dict__)

    def all_statuses(self, *, probe: bool = False) -> dict[str, dict[str, Any]]:
        return {
            name: self.status(name, probe=probe).to_dict()
            for name in self._specs
        }

    def ensure_started(self, name: str) -> ServiceStatus:
        """Ensure service is healthy; reuse external healthy instance or launch configured command."""
        spec = self._require_spec(name)
        with self._op_lock:
            with self._state_lock:
                mp = self._managed.get(name)
            if mp is not None and mp.proc.poll() is None:
                if not spec.health_url or self._health_probe(spec.health_url, 2.0):
                    st = ServiceStatus(
                        name=name,
                        state="running",
                        healthy=True,
                        managed=True,
                        pid=mp.proc.pid,
                        health_url=spec.health_url,
                        exclusive_gpu=spec.exclusive_gpu,
                        log_path=str(mp.log_path or ""),
                    )
                    with self._state_lock:
                        self._states[name] = st
                    self._emit(st)
                    return st
            elif mp is not None:
                with self._state_lock:
                    self._cleanup_handle_locked(name)

            # Reuse already-running external service if healthy.
            if spec.health_url and self._health_probe(spec.health_url, 2.0):
                st = ServiceStatus(
                    name=name,
                    state="external",
                    healthy=True,
                    managed=False,
                    pid=None,
                    health_url=spec.health_url,
                    exclusive_gpu=spec.exclusive_gpu,
                )
                with self._state_lock:
                    self._states[name] = st
                self._emit(st)
                return st

            has_start = bool(
                spec.start_command
                if isinstance(spec.start_command, list)
                else str(spec.start_command or "").strip()
            )
            if not has_start:
                err = (
                    f"Service '{name}' is not reachable at {spec.health_url or '(no health_url)'} "
                    "and has no start_command configured."
                )
                st = ServiceStatus(
                    name=name,
                    state="error",
                    healthy=False,
                    managed=False,
                    health_url=spec.health_url,
                    exclusive_gpu=spec.exclusive_gpu,
                    error=err,
                )
                with self._state_lock:
                    self._states[name] = st
                self._emit(st)
                raise ServiceError(err)

            cmd, use_shell = _prepare_command(spec.start_command)
            log_path: Path | None = None
            log_file: Any = subprocess.DEVNULL
            if self._logs_dir is not None:
                self._logs_dir.mkdir(parents=True, exist_ok=True)
                log_path = self._logs_dir / f"service_{name}.log"
                log_file = open(log_path, "ab")

            env = os.environ.copy()
            if spec.env:
                env.update(spec.env)

            cwd = spec.cwd or None
            try:
                proc = subprocess.Popen(
                    cmd,
                    shell=use_shell,
                    stdout=log_file,
                    stderr=subprocess.STDOUT if log_file is not subprocess.DEVNULL else subprocess.DEVNULL,
                    cwd=cwd,
                    env=env,
                    start_new_session=True,
                )
            except OSError as exc:
                if log_file is not subprocess.DEVNULL:
                    log_file.close()
                err = f"Failed to spawn service '{name}': {exc}"
                st = ServiceStatus(
                    name=name,
                    state="error",
                    healthy=False,
                    managed=False,
                    health_url=spec.health_url,
                    exclusive_gpu=spec.exclusive_gpu,
                    log_path=str(log_path or ""),
                    error=err,
                )
                with self._state_lock:
                    self._states[name] = st
                self._emit(st)
                raise ServiceError(err) from exc

            starting = ServiceStatus(
                name=name,
                state="starting",
                healthy=False,
                managed=True,
                pid=proc.pid,
                health_url=spec.health_url,
                exclusive_gpu=spec.exclusive_gpu,
                log_path=str(log_path or ""),
            )
            with self._state_lock:
                self._managed[name] = _ManagedProcess(
                    spec=spec,
                    proc=proc,
                    log_file=log_file,
                    log_path=log_path,
                )
                self._states[name] = starting
            self._emit(starting)

            deadline = time.monotonic() + spec.startup_timeout_sec
            while time.monotonic() < deadline:
                rc = proc.poll()
                if rc is not None:
                    with self._state_lock:
                        self._cleanup_handle_locked(name)
                    tail = _tail_file(log_path)
                    detail = f"\n{tail}" if tail else ""
                    err = f"Service '{name}' exited early with code {rc}.{detail}"
                    st = ServiceStatus(
                        name=name,
                        state="error",
                        healthy=False,
                        managed=False,
                        health_url=spec.health_url,
                        exclusive_gpu=spec.exclusive_gpu,
                        log_path=str(log_path or ""),
                        error=err,
                    )
                    with self._state_lock:
                        self._states[name] = st
                    self._emit(st)
                    raise ServiceError(err)

                if not spec.health_url or self._health_probe(spec.health_url, 2.0):
                    st = ServiceStatus(
                        name=name,
                        state="running",
                        healthy=True,
                        managed=True,
                        pid=proc.pid,
                        health_url=spec.health_url,
                        exclusive_gpu=spec.exclusive_gpu,
                        log_path=str(log_path or ""),
                    )
                    with self._state_lock:
                        self._states[name] = st
                    self._emit(st)
                    return st

                time.sleep(self._poll_interval)

            # Startup timed out; terminate managed process cleanly.
            self.stop_service(name)
            tail = _tail_file(log_path)
            detail = f"\n{tail}" if tail else ""
            err = (
                f"Service '{name}' did not become healthy at {spec.health_url} "
                f"within {spec.startup_timeout_sec:.0f}s.{detail}"
            )
            st = ServiceStatus(
                name=name,
                state="error",
                healthy=False,
                managed=False,
                health_url=spec.health_url,
                exclusive_gpu=spec.exclusive_gpu,
                log_path=str(log_path or ""),
                error=err,
            )
            with self._state_lock:
                self._states[name] = st
            self._emit(st)
            raise ServiceError(err)

    def switch_to(self, target_name: str) -> ServiceStatus:
        """Stop conflicting managed exclusive-GPU services, then ensure target service is started."""
        target = self._require_spec(target_name)
        with self._op_lock:
            if target.exclusive_gpu:
                with self._state_lock:
                    to_stop = [
                        name
                        for name, mp in list(self._managed.items())
                        if name != target_name and mp.spec.exclusive_gpu
                    ]
                for name in to_stop:
                    self.stop_service(name)
            return self.ensure_started(target_name)

    def stop_service(self, name: str) -> ServiceStatus:
        """Stop a managed service (never kills externally started processes without stop_command)."""
        spec = self._require_spec(name)
        with self._op_lock:
            with self._state_lock:
                mp = self._managed.get(name)
            if mp is None:
                st = ServiceStatus(
                    name=name,
                    state="stopped",
                    healthy=False,
                    managed=False,
                    health_url=spec.health_url,
                    exclusive_gpu=spec.exclusive_gpu,
                )
                with self._state_lock:
                    self._states[name] = st
                self._emit(st)
                return st

            stopping = ServiceStatus(
                name=name,
                state="stopping",
                healthy=False,
                managed=True,
                pid=mp.proc.pid,
                health_url=spec.health_url,
                exclusive_gpu=spec.exclusive_gpu,
                log_path=str(mp.log_path or ""),
            )
            with self._state_lock:
                self._states[name] = stopping
            self._emit(stopping)

            has_stop = bool(
                spec.stop_command
                if isinstance(spec.stop_command, list)
                else str(spec.stop_command or "").strip()
            )
            if has_stop:
                try:
                    cmd, use_shell = _prepare_command(spec.stop_command)
                    subprocess.run(
                        cmd,
                        shell=use_shell,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=max(5.0, spec.shutdown_timeout_sec),
                        check=False,
                    )
                except Exception:
                    pass

            proc = mp.proc
            if proc.poll() is None:
                self._terminate_process_group(proc, signal.SIGTERM)
                try:
                    proc.wait(timeout=spec.shutdown_timeout_sec)
                except subprocess.TimeoutExpired:
                    self._terminate_process_group(proc, signal.SIGKILL)
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        pass

            with self._state_lock:
                self._cleanup_handle_locked(name)

            # Wait briefly for health endpoint/port to actually close so GPU VRAM & port are released.
            if spec.health_url:
                port_deadline = time.monotonic() + min(5.0, spec.shutdown_timeout_sec)
                while time.monotonic() < port_deadline:
                    if not self._health_probe(spec.health_url, 1.0):
                        break
                    time.sleep(min(0.25, self._poll_interval))

            st = ServiceStatus(
                name=name,
                state="stopped",
                healthy=False,
                managed=False,
                pid=None,
                health_url=spec.health_url,
                exclusive_gpu=spec.exclusive_gpu,
                log_path=str(mp.log_path or ""),
            )
            with self._state_lock:
                self._states[name] = st
            self._emit(st)
            return st

    def stop_all_managed(self) -> None:
        with self._op_lock:
            with self._state_lock:
                names = list(self._managed.keys())
            for name in names:
                try:
                    self.stop_service(name)
                except Exception:
                    pass

    @staticmethod
    def _terminate_process_group(proc: subprocess.Popen[bytes], sig: int) -> None:
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, sig)
        except ProcessLookupError:
            pass
        except OSError:
            try:
                proc.send_signal(sig)
            except OSError:
                pass

    def _cleanup_handle_locked(self, name: str) -> None:
        mp = self._managed.pop(name, None)
        if mp is not None and mp.log_file not in (None, subprocess.DEVNULL):
            try:
                mp.log_file.close()
            except OSError:
                pass

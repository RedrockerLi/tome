"""Clean command shutdown, SSE draining, and bounded resource cleanup tests."""

from __future__ import annotations

import http.client
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import tome.cli as cli
import tome.exam.scheduler as scheduler_mod
from tests.helpers import (
    FakeServiceManager,
    StubOcr,
    StubSolver,
    make_kb_profile,
    make_png_bytes,
    wait_until,
)
from tome.config import ExamConfig
from tome.exam import ExamSession, ExamStore
from tome.ocr import OcrError
from tome.web import create_exam_app


class _CountingServiceManager(FakeServiceManager):
    def __init__(self) -> None:
        super().__init__()
        self.stop_all_calls = 0

    def stop_all_managed(self) -> None:
        self.stop_all_calls += 1
        super().stop_all_managed()


class _ClosingBackend:
    name = "cpu"
    service_name = ""
    exclusive_gpu = False

    def __init__(self) -> None:
        self.close_calls = 0

    def recognize(self, _path: Path, *, image_id: str):
        raise AssertionError("recognize should not be called")

    def close(self) -> None:
        self.close_calls += 1


def _make_session(
    tmp_path: Path,
    *,
    manager: _CountingServiceManager | None = None,
    ocr_factory=None,
) -> ExamSession:
    return ExamSession(
        kb_profile=make_kb_profile(tmp_path),
        store=ExamStore(tmp_path / "run"),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=ocr_factory or (lambda _kind: StubOcr()),
        solver_factory=lambda: (StubSolver(), lambda: None),
        service_manager=manager or _CountingServiceManager(),
    )


def test_cli_translates_keyboard_interrupt_only(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        cli,
        "_cmd_doctor",
        lambda _args: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    assert cli.main(["doctor"]) == 130
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "tome: interrupted\n"

    monkeypatch.setattr(cli, "_cmd_doctor", lambda _args: 7)
    assert cli.main(["doctor"]) == 7

    def fail(_args):
        raise RuntimeError("real failure")

    monkeypatch.setattr(cli, "_cmd_doctor", fail)
    with pytest.raises(RuntimeError, match="real failure"):
        cli.main(["doctor"])

    with pytest.raises(SystemExit) as exc_info:
        cli.main([])
    assert exc_info.value.code == 2


def test_sse_ends_normally_and_lifespan_closes_once(tmp_path: Path, monkeypatch) -> None:
    session = _make_session(tmp_path)
    app = create_exam_app(session, close_on_shutdown=True)
    close_calls = 0
    original_close = session.close

    def counted_close() -> None:
        nonlocal close_calls
        close_calls += 1
        original_close()

    monkeypatch.setattr(session, "close", counted_close)
    with TestClient(app) as client:
        with client.stream("GET", "/api/events") as response:
            assert response.status_code == 200
            lines = response.iter_lines()
            first = next(lines)
            assert first.startswith("data:")
            assert next(lines) == ""
            assert len(session._subscribers) == 1
            app.state.shutdown_event.set()
            assert list(lines) == []
        assert session._subscribers == []
    assert close_calls == 1


def test_session_close_is_idempotent_across_threads(tmp_path: Path) -> None:
    manager = _CountingServiceManager()
    session = _make_session(tmp_path, manager=manager)
    backend = _ClosingBackend()
    session._ocr_backend = backend
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _index: session.close(), range(4)))
    session.close()
    assert manager.stop_all_calls == 1
    assert backend.close_calls == 1


def test_close_waits_for_worker_before_closing_resources(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(scheduler_mod, "_WORKER_INITIAL_SHUTDOWN_SEC", 0.1)
    monkeypatch.setattr(scheduler_mod, "_WORKER_FINAL_SHUTDOWN_SEC", 0.2)
    manager = _CountingServiceManager()
    session = _make_session(tmp_path, manager=manager)
    backend = _ClosingBackend()
    session._ocr_backend = backend
    started = threading.Event()
    release = threading.Event()

    def block_transition() -> None:
        started.set()
        release.wait(5)

    monkeypatch.setattr(session._scheduler, "run_transition_to_solver", block_transition)
    session.trigger_switch_to_solver()
    assert started.wait(1)

    releaser = threading.Timer(0.15, release.set)
    releaser.start()
    try:
        session.close()
    finally:
        releaser.cancel()
        release.set()
    assert backend.close_calls == 1
    assert manager.stop_all_calls == 1
    assert session._transition_thread is not None
    assert not session._transition_thread.is_alive()


def test_close_does_not_close_resources_used_by_live_worker(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(scheduler_mod, "_WORKER_INITIAL_SHUTDOWN_SEC", 0.1)
    monkeypatch.setattr(scheduler_mod, "_WORKER_FINAL_SHUTDOWN_SEC", 0.1)
    manager = _CountingServiceManager()
    session = _make_session(tmp_path, manager=manager)
    backend = _ClosingBackend()
    session._ocr_backend = backend
    started = threading.Event()
    release = threading.Event()

    def block_transition() -> None:
        started.set()
        release.wait(5)

    monkeypatch.setattr(session._scheduler, "run_transition_to_solver", block_transition)
    session.trigger_switch_to_solver()
    assert started.wait(1)
    try:
        started_at = time.monotonic()
        session.close()
        assert time.monotonic() - started_at < 1.0
        assert backend.close_calls == 0
        assert manager.stop_all_calls == 1
        assert "shutdown timed out" in capsys.readouterr().err
    finally:
        release.set()
        if session._transition_thread is not None:
            session._transition_thread.join(1)


def test_stop_induced_ocr_failure_is_not_recorded_as_item_error(tmp_path: Path) -> None:
    started = threading.Event()
    allow_failure = threading.Event()

    class BlockingOcr(_ClosingBackend):
        def recognize(self, _path: Path, *, image_id: str):
            started.set()
            allow_failure.wait(5)
            raise OcrError("service stopped during shutdown")

    backend = BlockingOcr()
    session = _make_session(tmp_path, ocr_factory=lambda _kind: backend)
    try:
        session.add_images([("p1.png", make_png_bytes())])
        session.start_ocr_batch()
        assert started.wait(2)
        closer = threading.Thread(target=session.close, name="test-session-close")
        closer.start()
        wait_until(session._stop_event.is_set)
        allow_failure.set()
        closer.join(3)
        assert not closer.is_alive()
        snap = session.snapshot()
        assert snap["images"][0]["status"] == "ocr_running"
        assert snap["images"][0]["error"] == ""
        assert backend.close_calls == 1
    finally:
        allow_failure.set()
        session.close()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_ready(proc: subprocess.Popen, port: int, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            output = proc.communicate(timeout=2)[0]
            raise AssertionError(f"exam process exited early ({proc.returncode}): {output}")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=0.3)
        try:
            conn.request("GET", "/api/state")
            response = conn.getresponse()
            if response.status == 200:
                response.read()
                return
        except OSError:
            pass
        finally:
            conn.close()
        time.sleep(0.05)
    raise AssertionError("exam server did not become ready")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


_FIXTURE_SCRIPT = r"""
import sys
from pathlib import Path

from tome.config import ExamConfig
from tome.exam import ExamSession, ExamStore
from tome.services import ServiceManager, ServiceSpec
from tests.helpers import StubOcr, StubSolver, make_kb_profile

root = Path(sys.argv[1])
pidfile = Path(sys.argv[2])
port = int(sys.argv[3])
kb = make_kb_profile(root)
store = ExamStore(root / "run")
spec = ServiceSpec(
    name="sleeper",
    start_command=[sys.executable, "-c", "import time; time.sleep(60)"],
    shutdown_timeout_sec=2,
    exclusive_gpu=False,
)
service_manager = ServiceManager({"sleeper": spec}, logs_dir=store.logs_dir)
service_manager.ensure_started("sleeper")
pidfile.write_text(str(service_manager.status("sleeper").pid), encoding="utf-8")

ExamSession.from_config = classmethod(
    lambda cls, **kwargs: ExamSession(
        kb_profile=kb,
        store=store,
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _kind: StubOcr(),
        solver_factory=lambda: (StubSolver(), lambda: None),
        service_manager=service_manager,
    )
)

import tome.cli as cli

cli.load_global_config = lambda: object()
cli.load_kb_profile = lambda name, global_cfg=None: kb
cli.resolve_exam_config = lambda cfg: ExamConfig(auto_switch_after_ocr=False)
raise SystemExit(cli.main(["exam", "--kb", "demo", "--port", str(port), "--no-browser"]))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal semantics")
@pytest.mark.parametrize("shutdown_signal", [signal.SIGINT, signal.SIGTERM])
def test_exam_signal_shutdown_with_open_sse(tmp_path: Path, shutdown_signal: int) -> None:
    port = _free_port()
    script = tmp_path / "run_exam.py"
    script.write_text(_FIXTURE_SCRIPT, encoding="utf-8")
    pidfile = tmp_path / "sleeper.pid"
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(repo_root), env.get("PYTHONPATH", "")) if part
    )
    proc = subprocess.Popen(
        [sys.executable, str(script), str(tmp_path), str(pidfile), str(port)],
        cwd=repo_root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    sse_conn: http.client.HTTPConnection | None = None
    sleeper_pid: int | None = None
    try:
        _wait_ready(proc, port)
        sleeper_pid = int(pidfile.read_text(encoding="utf-8"))
        sse_conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        sse_conn.request("GET", "/api/events")
        sse_response = sse_conn.getresponse()
        assert sse_response.status == 200
        saw_snapshot = False
        while True:
            line = sse_response.readline()
            assert line
            if line.startswith(b"data:"):
                saw_snapshot = True
            if line == b"\n":
                break
        assert saw_snapshot

        proc.send_signal(shutdown_signal)
        returncode = proc.wait(timeout=12)
        remainder = sse_response.read()
        assert remainder == b""

        output = proc.communicate(timeout=2)[0]
        assert "Traceback" not in output
        assert "KeyboardInterrupt" not in output
        assert "CancelledError" not in output
        assert "ERROR:" not in output
        if shutdown_signal == signal.SIGINT:
            assert returncode == 130
            assert output.count("tome: interrupted") == 1
        else:
            assert returncode == -signal.SIGTERM
        wait_until(lambda: not _pid_alive(sleeper_pid), timeout=3)
        with pytest.raises(OSError):
            with socket.create_connection(("127.0.0.1", port), timeout=0.3):
                pass
    finally:
        if sse_conn is not None:
            sse_conn.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)
        if sleeper_pid is not None and _pid_alive(sleeper_pid):
            try:
                os.killpg(sleeper_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

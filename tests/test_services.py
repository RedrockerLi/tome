"""Unit tests for model service lifecycle manager (`tome.services`)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from tome.services import ServiceError, ServiceManager, ServiceSpec


def test_reuse_external_healthy_service_without_spawning_or_killing(tmp_path: Path) -> None:
    spec = ServiceSpec(
        name="solver_llm",
        start_command=[sys.executable, "-c", "import time; time.sleep(60)"],
        health_url="http://127.0.0.1:3033/health",
        exclusive_gpu=True,
    )
    mgr = ServiceManager(
        {"solver_llm": spec},
        logs_dir=tmp_path / "logs",
        health_probe_fn=lambda _url, _t: True,
        poll_interval_sec=0.05,
    )
    try:
        st = mgr.ensure_started("solver_llm")
        assert st.state == "external"
        assert st.healthy is True
        assert st.managed is False
        assert st.pid is None
        # Stopping must not fail and must leave external untouched.
        stopped = mgr.stop_service("solver_llm")
        assert stopped.managed is False
    finally:
        mgr.stop_all_managed()


def test_managed_spawn_exclusive_switch_and_cleanup(tmp_path: Path) -> None:
    flag_a = tmp_path / "a.ready"
    flag_b = tmp_path / "b.ready"
    script_a = tmp_path / "svc_a.py"
    script_b = tmp_path / "svc_b.py"
    script_a.write_text(
        f"import pathlib, signal, sys, time\n"
        f"p = pathlib.Path({str(flag_a)!r})\n"
        f"p.write_text('ok')\n"
        f"def _stop(*_): p.unlink(missing_ok=True); sys.exit(0)\n"
        f"signal.signal(signal.SIGTERM, _stop)\n"
        f"while True: time.sleep(0.05)\n",
        encoding="utf-8",
    )
    script_b.write_text(
        f"import pathlib, signal, sys, time\n"
        f"p = pathlib.Path({str(flag_b)!r})\n"
        f"p.write_text('ok')\n"
        f"def _stop(*_): p.unlink(missing_ok=True); sys.exit(0)\n"
        f"signal.signal(signal.SIGTERM, _stop)\n"
        f"while True: time.sleep(0.05)\n",
        encoding="utf-8",
    )

    events: list[tuple[str, str]] = []

    def _probe(url: str, _timeout: float) -> bool:
        if url == "http://127.0.0.1:13033/a":
            return flag_a.is_file()
        if url == "http://127.0.0.1:13033/b":
            return flag_b.is_file()
        return False

    mgr = ServiceManager(
        {
            "ocr_vlm": ServiceSpec(
                name="ocr_vlm",
                start_command=[sys.executable, str(script_a)],
                health_url="http://127.0.0.1:13033/a",
                startup_timeout_sec=10,
                shutdown_timeout_sec=5,
                exclusive_gpu=True,
            ),
            "solver_llm": ServiceSpec(
                name="solver_llm",
                start_command=[sys.executable, str(script_b)],
                health_url="http://127.0.0.1:13033/b",
                startup_timeout_sec=10,
                shutdown_timeout_sec=5,
                exclusive_gpu=True,
            ),
        },
        logs_dir=tmp_path / "logs",
        health_probe_fn=_probe,
        poll_interval_sec=0.05,
        on_status=lambda st: events.append((st.name, st.state)),
    )
    try:
        st_a = mgr.switch_to("ocr_vlm")
        assert st_a.state == "running"
        assert st_a.managed is True
        assert flag_a.is_file()

        st_b = mgr.switch_to("solver_llm")
        assert st_b.state == "running"
        assert st_b.managed is True
        assert flag_b.is_file()
        # Conflicting exclusive_gpu service ocr_vlm must have been stopped first.
        assert not flag_a.is_file()
        assert mgr.status("ocr_vlm").state == "stopped"

        stop_idx = events.index(("ocr_vlm", "stopped"))
        start_b_idx = events.index(("solver_llm", "starting"))
        assert stop_idx < start_b_idx
    finally:
        mgr.stop_all_managed()
    time.sleep(0.05)
    assert not flag_b.is_file()


def test_early_process_exit_reports_log_tail(tmp_path: Path) -> None:
    bad_script = tmp_path / "crash.py"
    bad_script.write_text(
        "import sys\nprint('fatal: OOM on GPU', flush=True)\nsys.exit(2)\n",
        encoding="utf-8",
    )
    mgr = ServiceManager(
        {
            "solver_llm": ServiceSpec(
                name="solver_llm",
                start_command=[sys.executable, str(bad_script)],
                health_url="http://127.0.0.1:19999/health",
                startup_timeout_sec=5,
            )
        },
        logs_dir=tmp_path / "logs",
        health_probe_fn=lambda _u, _t: False,
        poll_interval_sec=0.05,
    )
    with pytest.raises(ServiceError) as exc_info:
        mgr.ensure_started("solver_llm")
    assert "exited early with code 2" in str(exc_info.value)
    assert "fatal: OOM on GPU" in str(exc_info.value)


def test_missing_start_command_raises_when_unhealthy(tmp_path: Path) -> None:
    mgr = ServiceManager(
        {
            "ocr_vlm": ServiceSpec(
                name="ocr_vlm",
                start_command="",
                health_url="http://127.0.0.1:3033/health",
            )
        },
        health_probe_fn=lambda _u, _t: False,
    )
    with pytest.raises(ServiceError, match="no start_command"):
        mgr.ensure_started("ocr_vlm")



def test_status_snapshot_does_not_block_during_service_startup(tmp_path: Path) -> None:
    import threading

    flag = tmp_path / "slow.ready"
    script = tmp_path / "slow_svc.py"
    script.write_text(
        f"import pathlib, signal, sys, time\n"
        f"p = pathlib.Path({str(flag)!r})\n"
        f"def _stop(*_): p.unlink(missing_ok=True); sys.exit(0)\n"
        f"signal.signal(signal.SIGTERM, _stop)\n"
        f"time.sleep(0.25)\n"
        f"p.write_text('ok')\n"
        f"while True: time.sleep(0.05)\n",
        encoding="utf-8",
    )
    mgr = ServiceManager(
        {
            "solver_vlm": ServiceSpec(
                name="solver_vlm",
                start_command=[sys.executable, str(script)],
                health_url="http://127.0.0.1:19998/health",
                startup_timeout_sec=10,
            )
        },
        logs_dir=tmp_path / "logs",
        health_probe_fn=lambda _u, _t: flag.is_file(),
        poll_interval_sec=0.05,
    )
    observed: list[str] = []
    latencies: list[float] = []

    def _start() -> None:
        mgr.ensure_started("solver_vlm")

    t = threading.Thread(target=_start)
    try:
        t.start()
        time.sleep(0.1)
        t0 = time.monotonic()
        st = mgr.status("solver_vlm", probe=False)
        latencies.append(time.monotonic() - t0)
        observed.append(st.state)
        t.join(timeout=10.0)
        assert latencies[0] < 0.15
        assert observed[0] in ("starting", "running")
        assert mgr.status("solver_vlm", probe=False).state == "running"
    finally:
        mgr.stop_all_managed()

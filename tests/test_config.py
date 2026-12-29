"""Tests for config loading, KB init, and CLI-backed YAML mutation."""

from __future__ import annotations

from pathlib import Path

import pytest

from tome.cli import main as cli_main
from tome.config import (
    get_yaml_value,
    init_kb,
    load_global_config,
    load_kb_profile,
    parse_typed_value,
    resolve_llm_profile,
    set_yaml_value,
)


def test_parse_typed_value() -> None:
    assert parse_typed_value("true") is True
    assert parse_typed_value("off") is False
    assert parse_typed_value("null") is None
    assert parse_typed_value("42") == 42
    assert parse_typed_value("3.5") == 3.5
    assert parse_typed_value('["a", "b"]') == ["a", "b"]
    assert parse_typed_value("hello") == "hello"


def test_init_and_load_kb_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "default_llm: demo\n"
        "llm_profiles:\n"
        "  demo:\n"
        "    base_url: https://example.com/v1\n"
        "    model: demo-model\n"
        "    api_key_env: DEMO_KEY\n"
        "runtime:\n"
        "  kb_root: kb\n"
        "  runs_dir: runs\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DEMO_KEY", "sk-secret-value")
    gcfg = load_global_config(root=tmp_path)
    llm = resolve_llm_profile(gcfg)
    assert llm.model == "demo-model"
    assert llm.api_key == "sk-secret-value"
    assert llm.max_retries == 5
    assert llm.retry_backoff_sec == 2.0
    assert llm.retry_max_backoff_sec == 60.0

    set_yaml_value(gcfg.config_path, "llm_profiles.demo.max_retries", 7)
    set_yaml_value(gcfg.config_path, "llm_profiles.demo.retry_backoff_sec", 3.5)
    set_yaml_value(gcfg.config_path, "llm_profiles.demo.retry_max_backoff_sec", 90.0)
    reloaded_llm = resolve_llm_profile(load_global_config(root=tmp_path))
    assert reloaded_llm.max_retries == 7
    assert reloaded_llm.retry_backoff_sec == 3.5
    assert reloaded_llm.retry_max_backoff_sec == 90.0

    profile = init_kb("os_exam", domain="Operating Systems", global_cfg=gcfg)
    assert (profile.kb_dir / "sources").is_dir()
    assert (profile.kb_dir / "index").is_dir()
    assert (profile.kb_dir / "benchmarks").is_dir()
    assert gcfg.tool_enabled("search_knowledge") is True
    assert gcfg.tool_enabled("calculator") is False
    assert profile.agent["time_budget_sec"] == 200.0
    assert profile.agent["wrapup_reserve_sec"] == 40.0
    assert "tools" not in profile.raw

    set_yaml_value(gcfg.config_path, "tools.calculator.enabled", True)
    reloaded = load_global_config(root=tmp_path)
    assert reloaded.tool_enabled("calculator") is True
    assert get_yaml_value(gcfg.config_path, "tools.calculator.enabled") is True


def test_cli_config_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "config.yaml").write_text(
        "default_llm: a\n"
        "llm_profiles:\n"
        "  a:\n"
        "    base_url: https://a.example/v1\n"
        "    model: model-a\n"
        "  b:\n"
        "    base_url: https://b.example/v1\n"
        "    model: model-b\n"
        "runtime:\n"
        "  kb_root: kb\n"
        "  runs_dir: runs\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    assert cli_main(["kb-init", "bio_exam", "--domain", "Cell Biology"]) == 0
    assert cli_main(["config", "toggle-tool", "calculator", "on"]) == 0
    assert cli_main(["config", "show", "--key", "tools.calculator.enabled"]) == 0
    out = capsys.readouterr().out
    assert "True" in out or "true" in out
    assert cli_main(["config", "toggle-tool", "calculator", "auto"]) == 0
    reloaded_auto = load_global_config(root=tmp_path)
    assert reloaded_auto.tool_mode("calculator") == "auto"
    assert reloaded_auto.tool_enabled("calculator") is True
    assert reloaded_auto.tools["calculator"]["max_calls"] == 2
    assert cli_main(["config", "use-llm", "b"]) == 0
    assert load_global_config(root=tmp_path).default_llm == "b"

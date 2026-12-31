"""Tests for config loading, KB init, and CLI-backed YAML mutation."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers import write_minimal_config
from tome.cli import main as cli_main
from tome.config import (
    get_yaml_value,
    init_kb,
    load_global_config,
    load_kb_profile,
    normalize_tool_enabled,
    parse_typed_value,
    resolve_embedding_profile,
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
    write_minimal_config(
        tmp_path,
        profiles={
            "demo": {
                "kind": "chat",
                "base_url": "https://example.com/v1",
                "model": "demo-model",
                "api_key_env": "DEMO_KEY",
                "service": "solver_llm",
            },
            "emb": {
                "kind": "embedding",
                "base_url": "http://127.0.0.1:3034/v1",
                "model": "qwen3-embedding-0.6b",
                "service": "embedding_local",
            },
        },
    )
    monkeypatch.setenv("DEMO_KEY", "sk-secret-value")
    gcfg = load_global_config(root=tmp_path)
    llm = resolve_llm_profile(gcfg)
    assert llm.model == "demo-model"
    assert llm.api_key == "sk-secret-value"
    assert llm.service == "solver_llm"
    assert llm.max_retries == 5
    assert llm.retry_backoff_sec == 2.0
    assert llm.retry_max_backoff_sec == 60.0
    # Empty vision falls back to solver_text
    assert resolve_llm_profile(gcfg, role="vision").name == "demo"
    emb = resolve_embedding_profile(gcfg)
    assert emb.model == "qwen3-embedding-0.6b"
    assert emb.service == "embedding_local"

    set_yaml_value(gcfg.config_path, "models.profiles.demo.max_retries", 7)
    set_yaml_value(gcfg.config_path, "models.profiles.demo.retry_backoff_sec", 3.5)
    set_yaml_value(gcfg.config_path, "models.profiles.demo.retry_max_backoff_sec", 90.0)
    reloaded_llm = resolve_llm_profile(load_global_config(root=tmp_path))
    assert reloaded_llm.max_retries == 7
    assert reloaded_llm.retry_backoff_sec == 3.5
    assert reloaded_llm.retry_max_backoff_sec == 90.0

    profile = init_kb("os_exam", domain="Operating Systems", global_cfg=gcfg)
    assert (profile.kb_dir / "sources").is_dir()
    assert (profile.kb_dir / "index").is_dir()
    assert (profile.kb_dir / "benchmarks").is_dir()
    assert profile.tool_enabled("search_knowledge") is True
    assert profile.tools["search_knowledge"]["max_output_chars"] == 4000
    assert "tool_char_budget" not in profile.retrieval
    assert profile.tool_enabled("python_calc") is False
    assert profile.agent["time_budget_sec"] == 200.0
    assert profile.agent["wrapup_reserve_sec"] == 40.0
    assert "tools" in profile.raw

    set_yaml_value(profile.profile_path, "tools.python_calc.enabled", True)
    reloaded = load_kb_profile("os_exam", root=tmp_path)
    assert reloaded.tool_enabled("python_calc") is True
    assert get_yaml_value(profile.profile_path, "tools.python_calc.enabled") is True


def test_cli_config_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    write_minimal_config(
        tmp_path,
        solver_text="a",
        vision="a",
        embedding="e1",
        profiles={
            "a": {"kind": "chat", "base_url": "https://a.example/v1", "model": "model-a"},
            "b": {"kind": "chat", "base_url": "https://b.example/v1", "model": "model-b"},
            "e1": {"kind": "embedding", "base_url": "http://127.0.0.1:3034/v1", "model": "emb-1"},
        },
    )
    monkeypatch.chdir(tmp_path)
    assert cli_main(["kb-init", "bio_exam", "--domain", "Cell Biology"]) == 0
    assert cli_main(["config", "toggle-tool", "--kb", "bio_exam", "python_calc", "on"]) == 0
    assert cli_main(["config", "show", "--kb", "bio_exam", "--key", "tools.python_calc.enabled"]) == 0
    out = capsys.readouterr().out
    assert "True" in out or "true" in out
    reloaded_on = load_kb_profile("bio_exam", root=tmp_path)
    assert reloaded_on.tool_enabled("python_calc") is True
    assert reloaded_on.tools["python_calc"]["max_calls"] == 2
    assert cli_main(["config", "toggle-tool", "--kb", "bio_exam", "python_calc", "off"]) == 0
    reloaded_off = load_kb_profile("bio_exam", root=tmp_path)
    assert reloaded_off.tool_enabled("python_calc") is False
    # Legacy string 'auto' still normalizes to True for existing profile.yaml files.
    assert normalize_tool_enabled("auto") is True
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["config", "toggle-tool", "--kb", "bio_exam", "python_calc", "auto"])
    assert exc_info.value.code != 0
    assert cli_main(["config", "use-llm", "b"]) == 0
    assert load_global_config(root=tmp_path).role_profile_name("solver_text") == "b"
    assert cli_main(["config", "use-model", "vision", "b"]) == 0
    assert load_global_config(root=tmp_path).role_profile_name("vision") == "b"


def test_missing_config_raises_and_example_config_is_valid(tmp_path: Path) -> None:
    (tmp_path / "config.example.yaml").write_text("models:\n  profiles: {}\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match=r"cp config\.example\.yaml config\.yaml"):
        load_global_config(root=tmp_path)

    repo_root = Path(__file__).resolve().parents[1]
    example_path = repo_root / "config.example.yaml"
    assert example_path.is_file()
    gcfg = load_global_config(root=repo_root, config_file=example_path)
    assert resolve_llm_profile(gcfg, role="solver_text").name == "local-text"
    assert resolve_llm_profile(gcfg, role="vision").name == "local-vision"
    assert resolve_embedding_profile(gcfg).name == "qwen3-embedding"
    assert {"solver_llm", "solver_vlm", "embedding_local"} <= set(gcfg.services)


def test_load_kb_profile_migrates_legacy_tool_char_budget(tmp_path: Path) -> None:
    write_minimal_config(tmp_path)
    gcfg = load_global_config(root=tmp_path)
    profile = init_kb("legacy_kb", domain="Legacy", global_cfg=gcfg)

    # Simulate a legacy profile.yaml without tools.search_knowledge.max_output_chars.
    import yaml

    raw = yaml.safe_load(profile.profile_path.read_text(encoding="utf-8"))
    raw["tools"]["search_knowledge"].pop("max_output_chars", None)
    raw["retrieval"]["tool_char_budget"] = 2500
    profile.profile_path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")

    migrated = load_kb_profile("legacy_kb", root=tmp_path, global_cfg=gcfg)
    assert migrated.tools["search_knowledge"]["max_output_chars"] == 2500
    assert "tool_char_budget" not in migrated.tools["search_knowledge"]
    assert "tool_char_budget" not in migrated.retrieval

    # Explicit tools.search_knowledge.max_output_chars takes precedence over legacy key.
    set_yaml_value(profile.profile_path, "tools.search_knowledge.max_output_chars", 3200)
    explicit = load_kb_profile("legacy_kb", root=tmp_path, global_cfg=gcfg)
    assert explicit.tools["search_knowledge"]["max_output_chars"] == 3200
    assert "tool_char_budget" not in explicit.retrieval

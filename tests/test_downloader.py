"""Tests for resumable, SHA256-verified embedding model downloader and `tome init`."""

from __future__ import annotations

import hashlib
from pathlib import Path

import httpx
import pytest

from tome.cli import main as cli_main
from tome.config import load_global_config
from tome.embeddings.downloader import download_embedding_model


def _write_cfg(root: Path, payload: bytes, *, sha256: str | None = None, mirrors: list[str] | None = None) -> None:
    digest = sha256 if sha256 is not None else hashlib.sha256(payload).hexdigest()
    m_list = mirrors or ["https://m1.example", "https://m2.example"]
    mirrors_yaml = "\n".join(f"      - {m}" for m in m_list)
    (root / "config.yaml").write_text(
        "models:\n"
        "  solver_text: demo\n"
        "  vision: ''\n"
        "  embedding: emb\n"
        "  profiles:\n"
        "    demo:\n"
        "      kind: chat\n"
        "      base_url: https://api.example/v1\n"
        "      model: demo\n"
        "    emb:\n"
        "      kind: embedding\n"
        "      base_url: http://127.0.0.1:3034/v1\n"
        "      model: test-emb\n"
        "downloads:\n"
        "  embedding:\n"
        "    model_path: models/embeddings/test.gguf\n"
        "    repo: org/test-repo\n"
        "    filename: test.gguf\n"
        "    revision: main\n"
        f"    size_bytes: {len(payload)}\n"
        f'    sha256: "{digest}"\n'
        "    mirrors:\n"
        f"{mirrors_yaml}\n"
        "runtime:\n"
        "  kb_root: kb\n"
        "  runs_dir: runs\n",
        encoding="utf-8",
    )


def test_download_fresh_and_skip_existing(tmp_path: Path) -> None:
    payload = b"hello-gguf-model-bytes" * 4
    _write_cfg(tmp_path, payload)
    gcfg = load_global_config(root=tmp_path)
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(str(req.url))
        return httpx.Response(200, content=payload, headers={"content-length": str(len(payload))})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    dest = download_embedding_model(gcfg, http_client=client, progress_cb=lambda _: None)
    assert dest.is_file()
    assert dest.read_bytes() == payload
    assert len(calls) == 1

    # Second call sees valid existing file and makes zero HTTP calls.
    dest2 = download_embedding_model(gcfg, http_client=client, progress_cb=lambda _: None)
    assert dest2 == dest
    assert len(calls) == 1


def test_download_resume_range_206(tmp_path: Path) -> None:
    payload = b"0123456789ABCDEF" * 8
    _write_cfg(tmp_path, payload)
    gcfg = load_global_config(root=tmp_path)
    part = tmp_path / "models" / "embeddings" / "test.gguf.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(payload[:32])

    seen_range: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_range.append(req.headers.get("Range", ""))
        return httpx.Response(206, content=payload[32:])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    dest = download_embedding_model(gcfg, http_client=client, progress_cb=lambda _: None)
    assert seen_range == ["bytes=32-"]
    assert dest.read_bytes() == payload
    assert not part.exists()


def test_download_mirror_fallback(tmp_path: Path) -> None:
    payload = b"fallback-payload" * 3
    _write_cfg(tmp_path, payload)
    gcfg = load_global_config(root=tmp_path)
    tried: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        tried.append(req.url.host)
        if req.url.host == "m1.example":
            return httpx.Response(503, text="down")
        return httpx.Response(200, content=payload)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    dest = download_embedding_model(gcfg, http_client=client, progress_cb=lambda _: None)
    assert tried == ["m1.example", "m2.example"]
    assert dest.read_bytes() == payload


def test_download_sha256_mismatch_removes_part(tmp_path: Path) -> None:
    payload = b"corrupt-data"
    _write_cfg(tmp_path, payload, sha256="0" * 64, mirrors=["https://m1.example"])
    gcfg = load_global_config(root=tmp_path)
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, content=payload)))
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        download_embedding_model(gcfg, http_client=client, progress_cb=lambda _: None)
    part = tmp_path / "models" / "embeddings" / "test.gguf.part"
    dest = tmp_path / "models" / "embeddings" / "test.gguf"
    assert not part.exists()
    assert not dest.exists()


def test_cli_init_creates_env_without_overwriting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_cfg(tmp_path, b"abc")
    (tmp_path / ".env.example").write_text("OPENAI_API_KEY=\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert cli_main(["init", "--skip-model"]) == 0
    env_file = tmp_path / ".env"
    assert env_file.is_file()
    assert (tmp_path / "models" / "embeddings").is_dir()
    assert (tmp_path / "kb").is_dir()
    assert (tmp_path / "runs").is_dir()

    env_file.write_text("OPENAI_API_KEY=keep-me\n", encoding="utf-8")
    assert cli_main(["init", "--skip-model"]) == 0
    assert env_file.read_text(encoding="utf-8") == "OPENAI_API_KEY=keep-me\n"

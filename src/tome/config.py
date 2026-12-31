"""Configuration loading, KB initialization, and atomic YAML read/write helpers."""

from __future__ import annotations

import copy
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from tome.services.manager import ServiceSpec

DEFAULT_CONFIG_PATH = "config.yaml"
DEFAULT_CONFIG_EXAMPLE_PATH = "config.example.yaml"
DEFAULT_KB_ROOT = "kb"
DEFAULT_RUNS_DIR = "runs"

_KB_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

MODEL_ROLES = ("solver_text", "vision", "embedding")

DEFAULT_RETRIEVAL: dict[str, Any] = {
    "prefetch_enabled": True,
    "per_option_prefetch": True,
    "prefetch_top_k": 8,
    "prefetch_char_budget": 6000,
    "per_snippet_chars": 1000,
    "rrf_k": 40,
    "dense_weight": 1.15,
    "lexical_weight": 1.0,
}

DEFAULT_TOOLS: dict[str, Any] = {
    "search_knowledge": {
        "enabled": True,
        "default_top_k": 5,
        "max_top_k": 12,
        "max_output_chars": 4000,
    },
    "python_calc": {
        "enabled": False,
        "max_calls": 2,
        "timeout_sec": 5.0,
        "memory_limit_mb": 1024,
        "max_output_chars": 2000,
        "python_executable": "",
        "libraries": ["numpy", "sympy", "mpmath", "networkx"],
        "custom_injections": [],
    },
}


def normalize_tool_enabled(raw: Any) -> bool:
    """Normalize a tool's `enabled` setting into a boolean."""
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        return raw.strip().lower() in ("true", "on", "yes", "always", "auto")
    return bool(raw)


DEFAULT_AGENT: dict[str, Any] = {
    "max_tool_rounds": 4,
    "time_budget_sec": 200.0,
    "wrapup_reserve_sec": 40.0,
    "choice_system_prompt": "",
    "open_system_prompt": "",
}

DEFAULT_OCR: dict[str, Any] = {
    "default_backend": "cpu",
    "max_image_side": 2048,
    "cpu": {
        "engine": "rapidocr",
        "package": "rapidocr",
    },
}

DEFAULT_EXAM: dict[str, Any] = {
    "host": "127.0.0.1",
    "port": 8765,
    "auto_switch_after_ocr": True,
    "concurrency": 1,
}

DEFAULT_MODELS: dict[str, Any] = {
    "solver_text": "",
    "vision": "",
    "embedding": "",
    "profiles": {},
}

DEFAULT_DOWNLOADS: dict[str, Any] = {
    "embedding": {
        "model_path": "models/embeddings/Qwen3-Embedding-0.6B-Q8_0.gguf",
        "repo": "Qwen/Qwen3-Embedding-0.6B-GGUF",
        "filename": "Qwen3-Embedding-0.6B-Q8_0.gguf",
        "revision": "main",
        "size_bytes": 639150592,
        "sha256": "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439",
        "mirrors": [
            "https://hf-mirror.com",
            "https://huggingface.co",
        ],
    }
}


@dataclass
class LLMProfileConfig:
    name: str
    base_url: str
    model: str
    api_key_env: str = "OPENAI_API_KEY"
    api_key: str = field(default="", repr=False)
    service: str = ""
    timeout_sec: float = 120.0
    temperature: float = 0.0
    max_tokens: int = 4096
    max_retries: int = 5
    retry_backoff_sec: float = 2.0
    retry_max_backoff_sec: float = 60.0
    extra_body: dict[str, Any] = field(default_factory=dict)


@dataclass
class EmbeddingProfileConfig:
    name: str
    base_url: str
    model: str
    api_key_env: str = ""
    api_key: str = field(default="", repr=False)
    service: str = ""
    batch_size: int = 8
    max_batch_chars: int = 4500
    timeout_sec: float = 180.0
    max_retries: int = 3


@dataclass
class OcrConfig:
    backend: str
    max_image_side: int
    vision: LLMProfileConfig | None = None
    cpu_engine: str = "rapidocr"


@dataclass
class ExamConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    auto_switch_after_ocr: bool = True
    concurrency: int = 1


@dataclass
class GlobalConfig:
    root: Path
    config_path: Path
    models: dict[str, Any]
    kb_root: Path
    runs_dir: Path
    services: dict[str, dict[str, Any]] = field(default_factory=dict)
    ocr: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(DEFAULT_OCR))
    exam: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(DEFAULT_EXAM))
    downloads: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(DEFAULT_DOWNLOADS))
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def model_profiles(self) -> dict[str, dict[str, Any]]:
        profs = self.models.get("profiles")
        return profs if isinstance(profs, dict) else {}

    def role_profile_name(self, role: str) -> str:
        return str(self.models.get(role) or "").strip()


@dataclass
class CollectionConfig:
    name: str
    chunker: str | None = None
    chunk_size: int = 900
    overlap: int = 120
    heading_level: int = 2
    max_section_chars: int = 3000
    neighbor_window: int = 0
    weight: float = 1.0
    description: str = ""


@dataclass
class KBProfile:
    name: str
    domain: str
    kb_dir: Path
    profile_path: Path
    query_instruction: str = ""
    collections: dict[str, CollectionConfig] = field(default_factory=dict)
    tools: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(DEFAULT_TOOLS))
    retrieval: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(DEFAULT_RETRIEVAL))
    agent: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(DEFAULT_AGENT))
    synonyms: list[list[str]] = field(default_factory=list)
    ocr_replacements: list[tuple[str, str]] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def sources_dir(self) -> Path:
        return self.kb_dir / "sources"

    @property
    def index_dir(self) -> Path:
        return self.kb_dir / "index"

    @property
    def benchmarks_dir(self) -> Path:
        return self.kb_dir / "benchmarks"

    def collection_config(self, name: str) -> CollectionConfig:
        if name in self.collections:
            return self.collections[name]
        return CollectionConfig(name=name)

    def tool_enabled(self, tool_name: str) -> bool:
        cfg = self.tools.get(tool_name)
        if not isinstance(cfg, dict):
            return False
        return normalize_tool_enabled(cfg.get("enabled", False))


def find_project_root(start: Path | None = None) -> Path:
    base = (start or Path.cwd()).resolve()
    for candidate in (base, *base.parents):
        if (
            (candidate / "pyproject.toml").is_file()
            or (candidate / DEFAULT_CONFIG_PATH).is_file()
            or (candidate / DEFAULT_CONFIG_EXAMPLE_PATH).is_file()
        ):
            return candidate
    return base


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def _write_yaml_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def parse_typed_value(raw: str) -> Any:
    """Parse CLI string into bool, null, int, float, JSON container, or string."""
    s = raw.strip()
    low = s.lower()
    if low in ("true", "on", "yes"):
        return True
    if low in ("false", "off", "no"):
        return False
    if low in ("null", "none"):
        return None
    if re.fullmatch(r"[+-]?\d+", s):
        return int(s)
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?", s):
        return float(s)
    if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            pass
    return raw


def get_yaml_value(path: Path, dotted_key: str | None = None) -> Any:
    data = _read_yaml(path)
    if not dotted_key:
        return data
    cur: Any = data
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(f"Key '{dotted_key}' not found in {path}")
        cur = cur[part]
    return cur


def set_yaml_value(path: Path, dotted_key: str, value: Any) -> dict[str, Any]:
    parts = [p.strip() for p in dotted_key.split(".") if p.strip()]
    if not parts:
        raise ValueError("Configuration key must not be empty.")
    data = _read_yaml(path)
    cur = data
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value
    _write_yaml_atomic(path, data)
    return data


def update_yaml_sections(
    path: Path,
    updates: dict[str, Any],
    *,
    replace_keys: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """Atomically merge top-level sections into a YAML file, preserving untouched keys.

    Keys listed in `replace_keys` replace the entire mapping/value instead of deep-merging,
    allowing callers to add or remove map entries (e.g. `models`, `services`).
    """
    data = _read_yaml(path)
    replace_set = set(replace_keys or ())
    for key, val in updates.items():
        if key in replace_set or not (isinstance(val, dict) and isinstance(data.get(key), dict)):
            data[key] = copy.deepcopy(val)
        else:
            data[key] = _deep_merge(data[key], val)
    _write_yaml_atomic(path, data)
    return data


def _resolve_api_key(api_key_env: str) -> str:
    key_env = str(api_key_env or "").strip()
    if not key_env:
        return ""
    api_key = os.environ.get(key_env, "").strip()
    if not api_key and key_env != "OPENAI_API_KEY":
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    return api_key


def check_api_key_configured(api_key_env: str) -> bool:
    """Return whether the configured API key environment variable is non-empty."""
    return bool(_resolve_api_key(api_key_env))


def _resolve_path(root: Path, raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (root / p).resolve()


def load_global_config(root: Path | None = None, config_file: Path | None = None) -> GlobalConfig:
    project_root = find_project_root(root)
    env_file = project_root / ".env"
    if env_file.is_file():
        load_dotenv(env_file, override=False)

    cfg_path = (config_file or (project_root / DEFAULT_CONFIG_PATH)).resolve()
    if not cfg_path.is_file():
        example_path = project_root / DEFAULT_CONFIG_EXAMPLE_PATH
        if config_file is None and example_path.is_file():
            raise FileNotFoundError(
                f"Config file not found: {cfg_path}\n"
                f"Create it from the example template first:\n"
                f"  cp {DEFAULT_CONFIG_EXAMPLE_PATH} {DEFAULT_CONFIG_PATH}\n"
                f"Or run `tome init` to initialize the workspace."
            )
        raise FileNotFoundError(
            f"Config file not found: {cfg_path}. "
            f"Copy {DEFAULT_CONFIG_EXAMPLE_PATH} to {DEFAULT_CONFIG_PATH} or pass a valid config file."
        )
    raw = _read_yaml(cfg_path)

    runtime = raw.get("runtime") if isinstance(raw.get("runtime"), dict) else {}
    kb_root = _resolve_path(project_root, runtime.get("kb_root", DEFAULT_KB_ROOT))
    runs_dir = _resolve_path(project_root, runtime.get("runs_dir", DEFAULT_RUNS_DIR))

    raw_models = raw.get("models") if isinstance(raw.get("models"), dict) else {}
    raw_profiles = raw_models.get("profiles") if isinstance(raw_models.get("profiles"), dict) else {}
    models = {
        "solver_text": str(raw_models.get("solver_text") or "").strip(),
        "vision": str(raw_models.get("vision") or "").strip(),
        "embedding": str(raw_models.get("embedding") or "").strip(),
        "profiles": copy.deepcopy(raw_profiles),
    }

    services = copy.deepcopy(raw.get("services") if isinstance(raw.get("services"), dict) else {})
    ocr = _deep_merge(DEFAULT_OCR, raw.get("ocr") or {})
    exam = _deep_merge(DEFAULT_EXAM, raw.get("exam") or {})
    downloads = _deep_merge(DEFAULT_DOWNLOADS, raw.get("downloads") or {})

    return GlobalConfig(
        root=project_root,
        config_path=cfg_path,
        models=models,
        kb_root=kb_root,
        runs_dir=runs_dir,
        services=services,
        ocr=ocr,
        exam=exam,
        downloads=downloads,
        raw=raw,
    )


def resolve_service_specs(global_cfg: GlobalConfig) -> dict[str, ServiceSpec]:
    specs: dict[str, ServiceSpec] = {}
    for raw_name, raw_entry in (global_cfg.services or {}).items():
        if not isinstance(raw_entry, dict):
            continue
        name = str(raw_name).strip()
        if not name:
            continue
        start_cmd = raw_entry.get("start_command", "")
        if isinstance(start_cmd, list):
            start_cmd = [str(x) for x in start_cmd]
        else:
            start_cmd = str(start_cmd or "").strip()
        stop_cmd = raw_entry.get("stop_command", "")
        if isinstance(stop_cmd, list):
            stop_cmd = [str(x) for x in stop_cmd]
        else:
            stop_cmd = str(stop_cmd or "").strip()
        env_raw = raw_entry.get("env")
        env = (
            {str(k): str(v) for k, v in env_raw.items()}
            if isinstance(env_raw, dict)
            else {}
        )
        cwd_raw = str(raw_entry.get("cwd") or "").strip()
        cwd = str(_resolve_path(global_cfg.root, cwd_raw)) if cwd_raw else str(global_cfg.root)
        specs[name] = ServiceSpec(
            name=name,
            start_command=start_cmd,
            stop_command=stop_cmd,
            health_url=str(raw_entry.get("health_url") or "").strip(),
            startup_timeout_sec=max(1.0, float(raw_entry.get("startup_timeout_sec", 180.0))),
            shutdown_timeout_sec=max(1.0, float(raw_entry.get("shutdown_timeout_sec", 20.0))),
            exclusive_gpu=bool(raw_entry.get("exclusive_gpu", True)),
            cwd=cwd,
            env=env,
        )
    return specs


def resolve_llm_profile(
    global_cfg: GlobalConfig,
    profile_name: str | None = None,
    *,
    role: str = "solver_text",
) -> LLMProfileConfig:
    """Resolve a chat/vision model profile by explicit name or role (`solver_text` | `vision`)."""
    profiles = global_cfg.model_profiles
    name = str(profile_name or "").strip()
    if not name:
        name = global_cfg.role_profile_name(role)
        if not name and role == "vision":
            name = global_cfg.role_profile_name("solver_text")
        if not name:
            for cand_name, cand_entry in profiles.items():
                if isinstance(cand_entry, dict) and str(cand_entry.get("kind") or "chat").lower() == "chat":
                    name = cand_name
                    break

    entry = profiles.get(name)
    if not isinstance(entry, dict):
        available = ", ".join(
            sorted(
                k
                for k, v in profiles.items()
                if isinstance(v, dict) and str(v.get("kind") or "chat").lower() == "chat"
            )
        ) or "(none)"
        raise ValueError(f"Chat model profile '{name}' not found. Available: {available}")

    kind = str(entry.get("kind") or "chat").strip().lower()
    if kind != "chat":
        raise ValueError(f"Model profile '{name}' has kind='{kind}', expected 'chat'.")

    api_key_env = str(entry.get("api_key_env") or "").strip()
    extra = entry.get("extra_body")
    return LLMProfileConfig(
        name=name,
        base_url=str(entry.get("base_url") or "https://api.openai.com/v1").rstrip("/"),
        model=str(entry.get("model") or "").strip(),
        api_key_env=api_key_env,
        api_key=_resolve_api_key(api_key_env),
        service=str(entry.get("service") or "").strip(),
        timeout_sec=max(5.0, float(entry.get("timeout_sec", 120.0))),
        temperature=float(entry.get("temperature", 0.0)),
        max_tokens=max(64, int(entry.get("max_tokens", 4096))),
        max_retries=max(0, int(entry.get("max_retries", 5))),
        retry_backoff_sec=max(0.0, float(entry.get("retry_backoff_sec", 2.0))),
        retry_max_backoff_sec=max(0.0, float(entry.get("retry_max_backoff_sec", 60.0))),
        extra_body=copy.deepcopy(extra) if isinstance(extra, dict) else {},
    )


def resolve_embedding_profile(
    global_cfg: GlobalConfig,
    profile_name: str | None = None,
) -> EmbeddingProfileConfig:
    """Resolve an embedding model profile by explicit name or `models.embedding`."""
    profiles = global_cfg.model_profiles
    name = str(profile_name or "").strip() or global_cfg.role_profile_name("embedding")
    if not name:
        for cand_name, cand_entry in profiles.items():
            if isinstance(cand_entry, dict) and str(cand_entry.get("kind") or "").lower() == "embedding":
                name = cand_name
                break

    entry = profiles.get(name)
    if not isinstance(entry, dict):
        available = ", ".join(
            sorted(
                k
                for k, v in profiles.items()
                if isinstance(v, dict) and str(v.get("kind") or "").lower() == "embedding"
            )
        ) or "(none)"
        raise ValueError(f"Embedding model profile '{name}' not found. Available: {available}")

    kind = str(entry.get("kind") or "embedding").strip().lower()
    if kind != "embedding":
        raise ValueError(f"Model profile '{name}' has kind='{kind}', expected 'embedding'.")

    api_key_env = str(entry.get("api_key_env") or "").strip()
    return EmbeddingProfileConfig(
        name=name,
        base_url=str(entry.get("base_url") or "http://127.0.0.1:3034/v1").rstrip("/"),
        model=str(entry.get("model") or "").strip(),
        api_key_env=api_key_env,
        api_key=_resolve_api_key(api_key_env),
        service=str(entry.get("service") or "").strip(),
        batch_size=max(1, int(entry.get("batch_size", 8))),
        max_batch_chars=max(256, int(entry.get("max_batch_chars", 4500))),
        timeout_sec=max(5.0, float(entry.get("timeout_sec", 180.0))),
        max_retries=max(0, int(entry.get("max_retries", 3))),
    )


def resolve_ocr_config(
    global_cfg: GlobalConfig,
    *,
    backend_override: str | None = None,
    vision_profile_override: str | None = None,
) -> OcrConfig:
    raw_ocr = global_cfg.ocr if isinstance(global_cfg.ocr, dict) else {}
    backend = str(backend_override or raw_ocr.get("default_backend") or "cpu").strip().lower()
    if backend not in ("vlm", "cpu"):
        raise ValueError(f"Unsupported OCR backend: {backend!r}. Expected 'vlm' or 'cpu'.")
    max_side = max(512, int(raw_ocr.get("max_image_side", 2048)))

    vision_prof: LLMProfileConfig | None = None
    if backend == "vlm" or vision_profile_override or global_cfg.role_profile_name("vision") or global_cfg.role_profile_name("solver_text"):
        try:
            vision_prof = resolve_llm_profile(global_cfg, vision_profile_override, role="vision")
        except ValueError:
            if backend == "vlm":
                raise
            vision_prof = None

    raw_cpu = raw_ocr.get("cpu") if isinstance(raw_ocr.get("cpu"), dict) else {}
    cpu_engine = str(raw_cpu.get("engine") or "rapidocr").strip().lower()
    return OcrConfig(
        backend=backend,
        max_image_side=max_side,
        vision=vision_prof,
        cpu_engine=cpu_engine,
    )


def resolve_exam_config(global_cfg: GlobalConfig) -> ExamConfig:
    raw_exam = global_cfg.exam if isinstance(global_cfg.exam, dict) else {}
    return ExamConfig(
        host=str(raw_exam.get("host") or "127.0.0.1").strip() or "127.0.0.1",
        port=int(raw_exam.get("port", 8765)),
        auto_switch_after_ocr=bool(raw_exam.get("auto_switch_after_ocr", True)),
        concurrency=max(1, int(raw_exam.get("concurrency", 1))),
    )


def _validate_kb_name(kb_name: str) -> str:
    name = kb_name.strip()
    if not _KB_NAME_RE.fullmatch(name):
        raise ValueError(f"Invalid knowledge base name: {kb_name!r}")
    return name


def load_kb_profile(kb_name: str, root: Path | None = None, global_cfg: GlobalConfig | None = None) -> KBProfile:
    name = _validate_kb_name(kb_name)
    gcfg = global_cfg or load_global_config(root)
    kb_dir = gcfg.kb_root / name
    profile_path = kb_dir / "profile.yaml"
    if not profile_path.is_file():
        raise FileNotFoundError(f"KB profile not found: {profile_path}")

    raw = _read_yaml(profile_path)
    collections: dict[str, CollectionConfig] = {}
    raw_cols = raw.get("collections")
    if isinstance(raw_cols, dict):
        for col_name, col_val in raw_cols.items():
            cfg = col_val if isinstance(col_val, dict) else {}
            collections[str(col_name)] = CollectionConfig(
                name=str(col_name),
                chunker=str(cfg["chunker"]) if cfg.get("chunker") else None,
                chunk_size=int(cfg.get("chunk_size", 900)),
                overlap=int(cfg.get("overlap", 120)),
                heading_level=int(cfg.get("heading_level", 2)),
                max_section_chars=int(cfg.get("max_section_chars", 3000)),
                neighbor_window=int(cfg.get("neighbor_window", 0)),
                weight=float(cfg.get("weight", 1.0)),
                description=str(cfg.get("description", "")),
            )

    raw_tools = raw.get("tools") if isinstance(raw.get("tools"), dict) else {}
    raw_retrieval = raw.get("retrieval") if isinstance(raw.get("retrieval"), dict) else {}
    tools = _deep_merge(DEFAULT_TOOLS, raw_tools)
    retrieval = _deep_merge(DEFAULT_RETRIEVAL, raw_retrieval)

    raw_sk = raw_tools.get("search_knowledge") if isinstance(raw_tools.get("search_knowledge"), dict) else {}
    if "max_output_chars" not in raw_sk or raw_sk.get("max_output_chars") is None:
        legacy_budget = (
            raw_sk.get("tool_char_budget")
            if raw_sk.get("tool_char_budget") is not None
            else raw_retrieval.get("tool_char_budget")
        )
        if legacy_budget is not None:
            tools["search_knowledge"]["max_output_chars"] = int(legacy_budget)
    if isinstance(tools.get("search_knowledge"), dict):
        tools["search_knowledge"].pop("tool_char_budget", None)
    retrieval.pop("tool_char_budget", None)

    agent = _deep_merge(DEFAULT_AGENT, raw.get("agent") or {})

    synonyms: list[list[str]] = []
    if isinstance(raw.get("synonyms"), list):
        for grp in raw["synonyms"]:
            if isinstance(grp, list):
                cleaned = [str(x).strip() for x in grp if str(x).strip()]
                if len(cleaned) >= 2:
                    synonyms.append(cleaned)
            elif isinstance(grp, str):
                cleaned = [x.strip() for x in grp.split() if x.strip()]
                if len(cleaned) >= 2:
                    synonyms.append(cleaned)

    ocr_replacements: list[tuple[str, str]] = []
    if isinstance(raw.get("ocr_replacements"), list):
        for entry in raw["ocr_replacements"]:
            if isinstance(entry, dict):
                src = str(entry.get("from", ""))
                dst = str(entry.get("to", ""))
                if src:
                    ocr_replacements.append((src, dst))
            elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                src = str(entry[0])
                dst = str(entry[1])
                if src:
                    ocr_replacements.append((src, dst))

    return KBProfile(
        name=str(raw.get("name") or name),
        domain=str(raw.get("domain") or name),
        kb_dir=kb_dir,
        profile_path=profile_path,
        query_instruction=str(raw.get("query_instruction") or ""),
        collections=collections,
        tools=tools,
        retrieval=retrieval,
        agent=agent,
        synonyms=synonyms,
        ocr_replacements=ocr_replacements,
        raw=raw,
    )


def init_kb(kb_name: str, domain: str, root: Path | None = None, global_cfg: GlobalConfig | None = None) -> KBProfile:
    name = _validate_kb_name(kb_name)
    gcfg = global_cfg or load_global_config(root)
    kb_dir = gcfg.kb_root / name
    profile_path = kb_dir / "profile.yaml"
    if profile_path.exists():
        raise FileExistsError(f"KB profile already exists: {profile_path}")

    (kb_dir / "sources").mkdir(parents=True, exist_ok=True)
    (kb_dir / "index").mkdir(parents=True, exist_ok=True)
    (kb_dir / "benchmarks").mkdir(parents=True, exist_ok=True)

    template: dict[str, Any] = {
        "name": name,
        "domain": domain.strip() or name,
        "query_instruction": (
            "Instruct: Given an exam question, retrieve the most relevant study materials, "
            "notes, reference excerpts, and formula/method cards.\nQuery: "
        ),
        "collections": {},
        "tools": copy.deepcopy(DEFAULT_TOOLS),
        "retrieval": copy.deepcopy(DEFAULT_RETRIEVAL),
        "agent": copy.deepcopy(DEFAULT_AGENT),
        "synonyms": [],
    }
    _write_yaml_atomic(profile_path, template)
    return load_kb_profile(name, global_cfg=gcfg)

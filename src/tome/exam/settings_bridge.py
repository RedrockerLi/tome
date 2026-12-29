"""Web settings read/write, validation, YAML persistence, and hot-reload bridge for ExamSession."""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tome.config import (
    DEFAULT_AGENT,
    DEFAULT_MODELS,
    DEFAULT_OCR,
    DEFAULT_RETRIEVAL,
    DEFAULT_TOOLS,
    GlobalConfig,
    check_api_key_configured,
    load_global_config,
    normalize_tool_mode,
    resolve_llm_profile,
    resolve_service_specs,
    update_yaml_sections,
)

if TYPE_CHECKING:
    from .session import ExamSession


class SettingsBridge:
    """Bridges Web settings API with config.yaml, per-KB profile.yaml, and live ExamSession state."""

    def __init__(self, session: ExamSession) -> None:
        self._session = session

    # ------------------------------------------------------------------
    # Read settings (secret-safe)
    # ------------------------------------------------------------------

    def get_settings(self) -> dict[str, Any]:
        """Return structured global + KB settings for the Web settings modal (without leaking secrets)."""
        s = self._session
        with s._lock:
            gcfg = s.global_cfg
            kb = s.kb_profile

            out = {
                "config_path": str(gcfg.config_path) if gcfg is not None else "",
                "kb_profile_path": str(kb.profile_path),
                "can_persist_global": gcfg is not None,
                "can_persist_kb": bool(kb.profile_path),
                "kb_name": kb.name,
                "kb_domain": kb.domain,
                "stream_solve": bool(s._stream_solve),
                "solver_reload_pending": bool(s._solver_reload_pending),
                "models": self._serialize_models_locked(gcfg),
                "services": self._serialize_services_locked(gcfg),
                "ocr": self._serialize_ocr_locked(gcfg),
                "exam": {
                    "host": s.exam_cfg.host,
                    "port": int(s.exam_cfg.port),
                    "auto_switch_after_ocr": bool(s.exam_cfg.auto_switch_after_ocr),
                    "concurrency": int(s.exam_cfg.concurrency),
                },
                "tools": self._serialize_tools(kb),
                "agent": self._serialize_agent(kb),
                "retrieval": self._serialize_retrieval(kb),
            }
        out["service_statuses"] = s.service_manager.all_statuses(probe=False)
        return out

    def _serialize_models_locked(self, gcfg: GlobalConfig | None) -> dict[str, Any]:
        s = self._session
        raw_models = (gcfg.models if gcfg is not None else copy.deepcopy(DEFAULT_MODELS)) or {}
        raw_profiles = raw_models.get("profiles") if isinstance(raw_models.get("profiles"), dict) else {}
        profiles_out: dict[str, dict[str, Any]] = {}
        for pname, pentry in raw_profiles.items():
            if not isinstance(pentry, dict):
                continue
            kind = str(pentry.get("kind") or "chat").strip().lower()
            if kind not in ("chat", "embedding"):
                kind = "chat"
            key_env = str(pentry.get("api_key_env") or "").strip()
            base_entry: dict[str, Any] = {
                "kind": kind,
                "base_url": str(pentry.get("base_url") or ""),
                "model": str(pentry.get("model") or ""),
                "api_key_env": key_env,
                "api_key_configured": check_api_key_configured(key_env) if key_env else True,
                "service": str(pentry.get("service") or "").strip(),
                "timeout_sec": float(pentry.get("timeout_sec", 180.0 if kind == "embedding" else 120.0)),
                "max_retries": int(pentry.get("max_retries", 3 if kind == "embedding" else 5)),
            }
            if kind == "chat":
                base_entry["temperature"] = float(pentry.get("temperature", 0.0))
                base_entry["max_tokens"] = int(pentry.get("max_tokens", 32768))
                base_entry["extra_body"] = (
                    copy.deepcopy(pentry.get("extra_body"))
                    if isinstance(pentry.get("extra_body"), dict)
                    else {}
                )
            else:
                base_entry["batch_size"] = int(pentry.get("batch_size", 8))
                base_entry["max_batch_chars"] = int(pentry.get("max_batch_chars", 4500))
            profiles_out[str(pname)] = base_entry

        return {
            "solver_text": s.llm_profile_name or str(raw_models.get("solver_text") or "").strip(),
            "vision": str(raw_models.get("vision") or "").strip(),
            "embedding": s._embedding_profile_override or str(raw_models.get("embedding") or "").strip(),
            "profiles": profiles_out,
        }

    def _serialize_services_locked(self, gcfg: GlobalConfig | None) -> dict[str, dict[str, Any]]:
        s = self._session
        services_out: dict[str, dict[str, Any]] = {}
        if gcfg is not None and gcfg.services:
            for sname, sentry in gcfg.services.items():
                if not isinstance(sentry, dict):
                    continue
                start_cmd = sentry.get("start_command", "")
                if isinstance(start_cmd, list):
                    start_cmd = " ".join(str(x) for x in start_cmd)
                stop_cmd = sentry.get("stop_command", "")
                if isinstance(stop_cmd, list):
                    stop_cmd = " ".join(str(x) for x in stop_cmd)
                services_out[str(sname)] = {
                    "start_command": str(start_cmd or ""),
                    "stop_command": str(stop_cmd or ""),
                    "health_url": str(sentry.get("health_url") or ""),
                    "startup_timeout_sec": float(sentry.get("startup_timeout_sec", 180.0)),
                    "shutdown_timeout_sec": float(sentry.get("shutdown_timeout_sec", 20.0)),
                    "exclusive_gpu": bool(sentry.get("exclusive_gpu", True)),
                    "cwd": str(sentry.get("cwd") or ""),
                }
        else:
            for sname, spec in s.service_manager.specs.items():
                start_cmd = (
                    " ".join(spec.start_command)
                    if isinstance(spec.start_command, list)
                    else str(spec.start_command or "")
                )
                stop_cmd = (
                    " ".join(spec.stop_command)
                    if isinstance(spec.stop_command, list)
                    else str(spec.stop_command or "")
                )
                services_out[sname] = {
                    "start_command": start_cmd,
                    "stop_command": stop_cmd,
                    "health_url": spec.health_url,
                    "startup_timeout_sec": float(spec.startup_timeout_sec),
                    "shutdown_timeout_sec": float(spec.shutdown_timeout_sec),
                    "exclusive_gpu": bool(spec.exclusive_gpu),
                    "cwd": spec.cwd,
                }
        return services_out

    def _serialize_ocr_locked(self, gcfg: GlobalConfig | None) -> dict[str, Any]:
        s = self._session
        raw_ocr = copy.deepcopy(gcfg.ocr if gcfg is not None else DEFAULT_OCR)
        return {
            "default_backend": str(raw_ocr.get("default_backend") or s._ocr_backend_name),
            "max_image_side": int(raw_ocr.get("max_image_side", 2048)),
            "cpu": {
                "engine": str((raw_ocr.get("cpu") or {}).get("engine") or "rapidocr"),
                "package": str((raw_ocr.get("cpu") or {}).get("package") or "rapidocr"),
            },
        }

    @staticmethod
    def _serialize_tools(kb: Any) -> dict[str, Any]:
        raw_tools = copy.deepcopy(kb.tools if isinstance(kb.tools, dict) else DEFAULT_TOOLS)
        sk_cfg = raw_tools.get("search_knowledge") if isinstance(raw_tools.get("search_knowledge"), dict) else {}
        calc_cfg = raw_tools.get("calculator") if isinstance(raw_tools.get("calculator"), dict) else {}
        calc_mode = normalize_tool_mode(calc_cfg.get("enabled", False))
        return {
            "search_knowledge": {
                "enabled": normalize_tool_mode(sk_cfg.get("enabled", True)) != "off",
                "default_top_k": int(sk_cfg.get("default_top_k", 5)),
                "max_top_k": int(sk_cfg.get("max_top_k", 12)),
            },
            "calculator": {
                "enabled": calc_mode,
                "max_calls": int(calc_cfg.get("max_calls", 2)),
                "max_steps": int(calc_cfg.get("max_steps", 24)),
                "gate_extra_keywords": [
                    str(x) for x in (calc_cfg.get("gate_extra_keywords") or []) if str(x).strip()
                ],
            },
        }

    @staticmethod
    def _serialize_agent(kb: Any) -> dict[str, Any]:
        return {
            "max_tool_rounds": int(kb.agent.get("max_tool_rounds", DEFAULT_AGENT["max_tool_rounds"])),
            "time_budget_sec": float(kb.agent.get("time_budget_sec", DEFAULT_AGENT["time_budget_sec"])),
            "wrapup_reserve_sec": float(kb.agent.get("wrapup_reserve_sec", DEFAULT_AGENT["wrapup_reserve_sec"])),
            "choice_system_prompt": str(kb.agent.get("choice_system_prompt") or ""),
            "open_system_prompt": str(kb.agent.get("open_system_prompt") or ""),
        }

    @staticmethod
    def _serialize_retrieval(kb: Any) -> dict[str, Any]:
        ret = kb.retrieval
        return {
            "prefetch_enabled": bool(ret.get("prefetch_enabled", DEFAULT_RETRIEVAL["prefetch_enabled"])),
            "per_option_prefetch": bool(ret.get("per_option_prefetch", DEFAULT_RETRIEVAL["per_option_prefetch"])),
            "prefetch_top_k": int(ret.get("prefetch_top_k", DEFAULT_RETRIEVAL["prefetch_top_k"])),
            "prefetch_char_budget": int(ret.get("prefetch_char_budget", DEFAULT_RETRIEVAL["prefetch_char_budget"])),
            "tool_char_budget": int(ret.get("tool_char_budget", DEFAULT_RETRIEVAL["tool_char_budget"])),
            "per_snippet_chars": int(ret.get("per_snippet_chars", DEFAULT_RETRIEVAL["per_snippet_chars"])),
            "rrf_k": int(ret.get("rrf_k", DEFAULT_RETRIEVAL["rrf_k"])),
            "dense_weight": float(ret.get("dense_weight", DEFAULT_RETRIEVAL["dense_weight"])),
            "lexical_weight": float(ret.get("lexical_weight", DEFAULT_RETRIEVAL["lexical_weight"])),
        }

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_services(
        raw_svcs: Any,
        prev_svcs: dict[str, Any],
    ) -> dict[str, dict[str, Any]]:
        if not isinstance(raw_svcs, dict):
            raise ValueError("services 必须为对象。")
        cleaned_services: dict[str, dict[str, Any]] = {}
        for raw_name, raw_entry in raw_svcs.items():
            sname = str(raw_name or "").strip()
            if not sname or any(ch.isspace() for ch in sname):
                raise ValueError(f"服务名称不合法: {raw_name!r}（不可为空或包含空白字符）")
            if not isinstance(raw_entry, dict):
                raise ValueError(f"服务 '{sname}' 配置必须为对象。")
            startup_t = float(raw_entry.get("startup_timeout_sec", 180.0))
            shutdown_t = float(raw_entry.get("shutdown_timeout_sec", 20.0))
            if startup_t < 1 or shutdown_t < 1:
                raise ValueError(f"服务 '{sname}' 的超时时间必须 >= 1 秒。")
            prev_entry = prev_svcs.get(sname) if isinstance(prev_svcs.get(sname), dict) else {}
            merged_svc = copy.deepcopy(prev_entry)
            merged_svc.update(
                {
                    "start_command": str(raw_entry.get("start_command") or "").strip(),
                    "stop_command": str(raw_entry.get("stop_command") or "").strip(),
                    "health_url": str(raw_entry.get("health_url") or "").strip(),
                    "startup_timeout_sec": startup_t,
                    "shutdown_timeout_sec": shutdown_t,
                    "exclusive_gpu": bool(raw_entry.get("exclusive_gpu", True)),
                }
            )
            cwd_val = str(raw_entry.get("cwd") or "").strip()
            if cwd_val:
                merged_svc["cwd"] = cwd_val
            else:
                merged_svc.pop("cwd", None)
            cleaned_services[sname] = merged_svc
        return cleaned_services

    @staticmethod
    def _validate_models(
        raw_models: Any,
        existing_models: dict[str, Any],
        effective_service_names: set[str],
    ) -> dict[str, Any]:
        if not isinstance(raw_models, dict):
            raise ValueError("models 配置必须为对象。")

        existing_profiles = (
            existing_models.get("profiles") if isinstance(existing_models.get("profiles"), dict) else {}
        )
        next_profiles = copy.deepcopy(existing_profiles)
        if "profiles" in raw_models:
            raw_profs = raw_models["profiles"]
            if not isinstance(raw_profs, dict) or not raw_profs:
                raise ValueError("至少需要保留一个模型 Profile。")
            cleaned_profs: dict[str, dict[str, Any]] = {}
            for raw_name, raw_entry in raw_profs.items():
                name = str(raw_name or "").strip()
                if not name or any(ch.isspace() for ch in name):
                    raise ValueError(f"模型 Profile 名称不合法: {raw_name!r}（不可为空或包含空白字符）")
                if not isinstance(raw_entry, dict):
                    raise ValueError(f"模型 Profile '{name}' 必须为对象。")
                kind = str(raw_entry.get("kind") or "chat").strip().lower()
                if kind not in ("chat", "embedding"):
                    raise ValueError(f"模型 Profile '{name}' 的类型必须为 'chat' 或 'embedding'。")
                base_url = str(raw_entry.get("base_url") or "").strip()
                model = str(raw_entry.get("model") or "").strip()
                if not base_url:
                    raise ValueError(f"模型 Profile '{name}' 的 base_url 不能为空。")
                if not model:
                    raise ValueError(f"模型 Profile '{name}' 的 model 不能为空。")
                svc_ref = str(raw_entry.get("service") or "").strip()
                if svc_ref and effective_service_names and svc_ref not in effective_service_names:
                    raise ValueError(f"模型 Profile '{name}' 绑定的本地服务 '{svc_ref}' 不存在。")
                timeout_sec = float(raw_entry.get("timeout_sec", 180.0 if kind == "embedding" else 120.0))
                if timeout_sec <= 0:
                    raise ValueError(f"模型 Profile '{name}' 的 timeout_sec 必须大于 0。")
                max_retries = max(0, int(raw_entry.get("max_retries", 3 if kind == "embedding" else 5)))
                api_key_env = str(raw_entry.get("api_key_env") or "").strip()

                entry_out: dict[str, Any] = {
                    "kind": kind,
                    "base_url": base_url,
                    "model": model,
                    "api_key_env": api_key_env,
                    "service": svc_ref,
                    "timeout_sec": timeout_sec,
                    "max_retries": max_retries,
                }
                if kind == "chat":
                    temperature = float(raw_entry.get("temperature", 0.0))
                    if temperature < 0 or temperature > 2.0:
                        raise ValueError(f"模型 Profile '{name}' 的 temperature 必须在 0 到 2 之间。")
                    max_tokens = int(raw_entry.get("max_tokens", 32768))
                    if max_tokens < 64:
                        raise ValueError(f"模型 Profile '{name}' 的 max_tokens 不能小于 64。")
                    extra_body = raw_entry.get("extra_body", {})
                    if extra_body is None:
                        extra_body = {}
                    if not isinstance(extra_body, dict):
                        raise ValueError(f"模型 Profile '{name}' 的 extra_body 必须为 JSON 对象。")
                    entry_out["temperature"] = temperature
                    entry_out["max_tokens"] = max_tokens
                    entry_out["extra_body"] = copy.deepcopy(extra_body)
                else:
                    batch_size = int(raw_entry.get("batch_size", 8))
                    if batch_size < 1:
                        raise ValueError(f"Embedding Profile '{name}' 的 batch_size 不能小于 1。")
                    max_batch_chars = int(raw_entry.get("max_batch_chars", 4500))
                    if max_batch_chars < 256:
                        raise ValueError(f"Embedding Profile '{name}' 的 max_batch_chars 不能小于 256。")
                    entry_out["batch_size"] = batch_size
                    entry_out["max_batch_chars"] = max_batch_chars
                cleaned_profs[name] = entry_out
            next_profiles = cleaned_profs

        solver_text_name = (
            str(raw_models["solver_text"]).strip()
            if "solver_text" in raw_models
            else str(existing_models.get("solver_text") or "").strip()
        )
        vision_name = (
            str(raw_models["vision"]).strip()
            if "vision" in raw_models
            else str(existing_models.get("vision") or "").strip()
        )
        embedding_name = (
            str(raw_models["embedding"]).strip()
            if "embedding" in raw_models
            else str(existing_models.get("embedding") or "").strip()
        )

        if not solver_text_name or solver_text_name not in next_profiles:
            raise ValueError(f"纯文本解题模型 '{solver_text_name}' 不存在。")
        if next_profiles[solver_text_name].get("kind", "chat") != "chat":
            raise ValueError(f"纯文本解题模型 '{solver_text_name}' 必须为 chat 类型。")
        if vision_name:
            if vision_name not in next_profiles:
                raise ValueError(f"多模态模型 '{vision_name}' 不存在。")
            if next_profiles[vision_name].get("kind", "chat") != "chat":
                raise ValueError(f"多模态模型 '{vision_name}' 必须为 chat 类型。")
        if embedding_name:
            if embedding_name not in next_profiles:
                raise ValueError(f"Embedding 模型 '{embedding_name}' 不存在。")
            if next_profiles[embedding_name].get("kind") != "embedding":
                raise ValueError(f"Embedding 模型 '{embedding_name}' 必须为 embedding 类型。")

        return {
            "solver_text": solver_text_name,
            "vision": vision_name,
            "embedding": embedding_name,
            "profiles": next_profiles,
        }

    @staticmethod
    def _validate_ocr(raw_ocr: Any, current_backend: str) -> tuple[dict[str, Any], str]:
        if not isinstance(raw_ocr, dict):
            raise ValueError("ocr 配置必须为对象。")
        ocr_patch: dict[str, Any] = {}
        next_backend = current_backend
        if "default_backend" in raw_ocr:
            b = str(raw_ocr["default_backend"] or "").strip().lower()
            if b not in ("cpu", "vlm"):
                raise ValueError(f"不支持的 OCR 后端: {b!r}")
            ocr_patch["default_backend"] = b
            next_backend = b
        if "max_image_side" in raw_ocr:
            ms = int(raw_ocr["max_image_side"])
            if ms < 512 or ms > 8192:
                raise ValueError("ocr.max_image_side 必须在 512 到 8192 之间。")
            ocr_patch["max_image_side"] = ms
        return ocr_patch, next_backend

    @staticmethod
    def _validate_exam(raw_exam: Any, current_exam_cfg: Any) -> tuple[dict[str, Any], Any, bool]:
        if not isinstance(raw_exam, dict):
            raise ValueError("exam 配置必须为对象。")
        next_exam_cfg = copy.deepcopy(current_exam_cfg)
        exam_patch: dict[str, Any] = {}
        restart_server = False
        if "host" in raw_exam:
            h = str(raw_exam["host"] or "").strip() or "127.0.0.1"
            if h != current_exam_cfg.host:
                restart_server = True
            exam_patch["host"] = h
            next_exam_cfg.host = h
        if "port" in raw_exam:
            p = int(raw_exam["port"])
            if p < 1 or p > 65535:
                raise ValueError("exam.port 必须在 1 到 65535 之间。")
            if p != current_exam_cfg.port:
                restart_server = True
            exam_patch["port"] = p
            next_exam_cfg.port = p
        if "auto_switch_after_ocr" in raw_exam:
            auto_sw = bool(raw_exam["auto_switch_after_ocr"])
            exam_patch["auto_switch_after_ocr"] = auto_sw
            next_exam_cfg.auto_switch_after_ocr = auto_sw
        if "concurrency" in raw_exam:
            conc = max(1, int(raw_exam["concurrency"]))
            exam_patch["concurrency"] = conc
            next_exam_cfg.concurrency = conc
        return exam_patch, next_exam_cfg, restart_server

    @staticmethod
    def _validate_tools(raw_tools: Any) -> dict[str, Any]:
        if not isinstance(raw_tools, dict):
            raise ValueError("tools 配置必须为对象。")
        tools_patch: dict[str, Any] = {}
        if isinstance(raw_tools.get("search_knowledge"), dict):
            sk = raw_tools["search_knowledge"]
            sk_patch: dict[str, Any] = {}
            if "enabled" in sk:
                sk_patch["enabled"] = bool(sk["enabled"])
            if "default_top_k" in sk:
                dtk = int(sk["default_top_k"])
                if dtk < 1 or dtk > 50:
                    raise ValueError("search_knowledge.default_top_k 必须在 1 到 50 之间。")
                sk_patch["default_top_k"] = dtk
            if "max_top_k" in sk:
                mtk = int(sk["max_top_k"])
                if mtk < 1 or mtk > 50:
                    raise ValueError("search_knowledge.max_top_k 必须在 1 到 50 之间。")
                sk_patch["max_top_k"] = mtk
            if "default_top_k" in sk_patch and "max_top_k" in sk_patch:
                if sk_patch["max_top_k"] < sk_patch["default_top_k"]:
                    raise ValueError("search_knowledge.max_top_k 不能小于 default_top_k。")
            if sk_patch:
                tools_patch["search_knowledge"] = sk_patch
        if isinstance(raw_tools.get("calculator"), dict):
            calc = raw_tools["calculator"]
            calc_patch: dict[str, Any] = {}
            if "enabled" in calc:
                mode = normalize_tool_mode(calc["enabled"])
                calc_patch["enabled"] = "auto" if mode == "auto" else (mode == "always")
            if "max_calls" in calc:
                mc = int(calc["max_calls"])
                if mc < 1 or mc > 20:
                    raise ValueError("calculator.max_calls 必须在 1 到 20 之间。")
                calc_patch["max_calls"] = mc
            if "max_steps" in calc:
                ms = int(calc["max_steps"])
                if ms < 1 or ms > 200:
                    raise ValueError("calculator.max_steps 必须在 1 到 200 之间。")
                calc_patch["max_steps"] = ms
            if "gate_extra_keywords" in calc:
                kws = calc["gate_extra_keywords"]
                if isinstance(kws, str):
                    kw_list = [x.strip() for x in re.split(r"[,，\n]+", kws) if x.strip()]
                elif isinstance(kws, list):
                    kw_list = [str(x).strip() for x in kws if str(x).strip()]
                else:
                    raise ValueError("calculator.gate_extra_keywords 必须为列表或逗号分隔字符串。")
                calc_patch["gate_extra_keywords"] = kw_list
            if calc_patch:
                tools_patch["calculator"] = calc_patch
        return tools_patch

    @staticmethod
    def _validate_agent(raw_agent: Any) -> dict[str, Any]:
        if not isinstance(raw_agent, dict):
            raise ValueError("agent 配置必须为对象。")
        agent_patch: dict[str, Any] = {}
        if "max_tool_rounds" in raw_agent:
            mtr = int(raw_agent["max_tool_rounds"])
            if mtr < 0 or mtr > 20:
                raise ValueError("agent.max_tool_rounds 必须在 0 到 20 之间。")
            agent_patch["max_tool_rounds"] = mtr
        if "time_budget_sec" in raw_agent:
            tb = float(raw_agent["time_budget_sec"])
            if tb < 0:
                raise ValueError("agent.time_budget_sec 不能小于 0。")
            agent_patch["time_budget_sec"] = tb
        if "wrapup_reserve_sec" in raw_agent:
            wr = float(raw_agent["wrapup_reserve_sec"])
            if wr < 0:
                raise ValueError("agent.wrapup_reserve_sec 不能小于 0。")
            agent_patch["wrapup_reserve_sec"] = wr
        if "choice_system_prompt" in raw_agent:
            agent_patch["choice_system_prompt"] = str(raw_agent["choice_system_prompt"] or "")
        if "open_system_prompt" in raw_agent:
            agent_patch["open_system_prompt"] = str(raw_agent["open_system_prompt"] or "")
        return agent_patch

    @staticmethod
    def _validate_retrieval(raw_ret: Any) -> dict[str, Any]:
        if not isinstance(raw_ret, dict):
            raise ValueError("retrieval 配置必须为对象。")
        ret_patch: dict[str, Any] = {}
        for bk in ("prefetch_enabled", "per_option_prefetch"):
            if bk in raw_ret:
                ret_patch[bk] = bool(raw_ret[bk])
        for ik, lo in (
            ("prefetch_top_k", 1),
            ("prefetch_char_budget", 200),
            ("tool_char_budget", 200),
            ("per_snippet_chars", 100),
            ("rrf_k", 1),
        ):
            if ik in raw_ret:
                iv = int(raw_ret[ik])
                if iv < lo:
                    raise ValueError(f"retrieval.{ik} 不能小于 {lo}。")
                ret_patch[ik] = iv
        for fk in ("dense_weight", "lexical_weight"):
            if fk in raw_ret:
                fv = float(raw_ret[fk])
                if fv < 0:
                    raise ValueError(f"retrieval.{fk} 不能小于 0。")
                ret_patch[fk] = fv
        return ret_patch

    # ------------------------------------------------------------------
    # Update settings & hot-reload
    # ------------------------------------------------------------------

    def update_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate, atomically persist to YAML, and hot-apply settings to the live ExamSession."""
        if not isinstance(payload, dict):
            raise ValueError("设置数据必须为 JSON 对象。")

        s = self._session
        global_updates: dict[str, Any] = {}
        replace_global_keys: set[str] = set()
        kb_updates: dict[str, Any] = {}

        need_solver_reload = False
        need_ocr_reload = False
        restart_server = False
        changed_active_services: list[str] = []
        messages: list[str] = []

        with s._lock:
            gcfg = s.global_cfg
            existing_models = copy.deepcopy(gcfg.models) if gcfg is not None else copy.deepcopy(DEFAULT_MODELS)

            # 1. Services (validate first so model profile service references can check against it)
            cleaned_services: dict[str, dict[str, Any]] | None = None
            effective_service_names = set(
                (gcfg.services.keys() if gcfg is not None else s.service_manager.specs.keys())
            )
            if "services" in payload:
                prev_svcs = (gcfg.services if gcfg is not None else {}) or {}
                cleaned_services = self._validate_services(payload["services"], prev_svcs)
                global_updates["services"] = cleaned_services
                replace_global_keys.add("services")
                effective_service_names = set(cleaned_services.keys())

            # 2. Models (unified 3-role bindings + profiles pool)
            next_models = copy.deepcopy(existing_models)
            if "models" in payload:
                next_models = self._validate_models(
                    payload["models"],
                    existing_models,
                    effective_service_names,
                )
                global_updates["models"] = next_models
                replace_global_keys.add("models")
                s._embedding_profile_override = None
                need_solver_reload = True
                need_ocr_reload = True

            # 3. OCR (general OCR preferences only)
            next_ocr_backend = s._ocr_backend_name
            if "ocr" in payload:
                ocr_patch, next_ocr_backend = self._validate_ocr(payload["ocr"], s._ocr_backend_name)
                if ocr_patch:
                    global_updates["ocr"] = ocr_patch
                    need_ocr_reload = True

            # 4. Exam (general workbench preferences)
            next_exam_cfg = copy.deepcopy(s.exam_cfg)
            if "exam" in payload:
                exam_patch, next_exam_cfg, restart_server = self._validate_exam(payload["exam"], s.exam_cfg)
                if exam_patch:
                    global_updates["exam"] = exam_patch

            # 5. Tools (per-KB profile.yaml)
            if "tools" in payload:
                tools_patch = self._validate_tools(payload["tools"])
                if tools_patch:
                    kb_updates["tools"] = tools_patch
                    need_solver_reload = True

            # 6. KB Agent & Retrieval
            if "agent" in payload:
                agent_patch = self._validate_agent(payload["agent"])
                if agent_patch:
                    kb_updates["agent"] = agent_patch
                    need_solver_reload = True

            if "retrieval" in payload:
                ret_patch = self._validate_retrieval(payload["retrieval"])
                if ret_patch:
                    kb_updates["retrieval"] = ret_patch
                    need_solver_reload = True

            # Validate service update against running managed services BEFORE writing files.
            if cleaned_services is not None:
                temp_gcfg = GlobalConfig(
                    root=gcfg.root if gcfg is not None else Path.cwd(),
                    config_path=gcfg.config_path if gcfg is not None else Path("config.yaml"),
                    models=next_models,
                    kb_root=gcfg.kb_root if gcfg is not None else Path("kb"),
                    runs_dir=gcfg.runs_dir if gcfg is not None else Path("runs"),
                    services=cleaned_services,
                )
                new_specs = resolve_service_specs(temp_gcfg)
                svc_diff = s.service_manager.update_specs(new_specs)
                changed_active_services = svc_diff.get("changed_active", [])

            # Persist YAML updates atomically.
            persisted_global = False
            if global_updates and gcfg is not None:
                update_yaml_sections(
                    gcfg.config_path,
                    global_updates,
                    replace_keys=replace_global_keys,
                )
                s.global_cfg = load_global_config(root=gcfg.root, config_file=gcfg.config_path)
                persisted_global = True

            persisted_kb = False
            if kb_updates:
                if "tools" in kb_updates:
                    for tname, tpatch in kb_updates["tools"].items():
                        cur_t = s.kb_profile.tools.get(tname)
                        if isinstance(cur_t, dict) and isinstance(tpatch, dict):
                            cur_t.update(tpatch)
                        else:
                            s.kb_profile.tools[tname] = copy.deepcopy(tpatch)
                if "agent" in kb_updates:
                    s.kb_profile.agent.update(kb_updates["agent"])
                if "retrieval" in kb_updates:
                    s.kb_profile.retrieval.update(kb_updates["retrieval"])
                if s.kb_profile.profile_path.parent.is_dir():
                    update_yaml_sections(s.kb_profile.profile_path, kb_updates)
                    persisted_kb = True

            # Apply live session settings.
            if "stream_solve" in payload:
                s._stream_solve = bool(payload["stream_solve"])

            s.exam_cfg = next_exam_cfg
            if next_ocr_backend != s._ocr_backend_name and s._phase != "ocr_running":
                s._ocr_backend_name = next_ocr_backend

            self._refresh_role_bindings_locked(next_models, payload)

            if need_ocr_reload:
                s._ocr_reload_pending = True
                s._vlm_crop_reload_pending = True

            solver_exists = s._solver is not None
            currently_solving = s._solving_item_id is not None
            if need_solver_reload and solver_exists:
                s._solver_reload_pending = True

            s._persist_locked()
            s._solver_cv.notify_all()

        # Hot-reload solver immediately if initialized and idle (outside main lock).
        solver_reloaded = False
        if need_solver_reload and solver_exists and not currently_solving:
            solver_reloaded = s._reload_solver_if_pending(non_blocking=True)

        if persisted_global or persisted_kb:
            messages.append("配置已保存到磁盘")
        if solver_reloaded:
            messages.append("解题引擎已热刷新")
        elif s._solver_reload_pending:
            messages.append("当前题求解完成后将自动应用新推理参数")
        if changed_active_services:
            messages.append(
                f"运行中服务 {', '.join(changed_active_services)} 的启动参数已更新，重启服务后生效"
            )
        if restart_server:
            messages.append("监听地址/端口修改将在下次启动 tome exam 时生效")
        if not messages:
            messages.append("设置已应用")

        s._emit_snapshot()
        return {
            "settings": self.get_settings(),
            "state": s.snapshot(probe_services=False),
            "effects": {
                "persisted_global": persisted_global,
                "persisted_kb": persisted_kb,
                "solver_reloaded": solver_reloaded,
                "solver_reload_pending": bool(s._solver_reload_pending),
                "restart_services": changed_active_services,
                "restart_server": restart_server,
                "messages": messages,
            },
        }

    def _refresh_role_bindings_locked(
        self,
        next_models: dict[str, Any],
        payload: dict[str, Any],
    ) -> None:
        s = self._session
        if s.global_cfg is not None and s.global_cfg.model_profiles:
            try:
                t_prof = resolve_llm_profile(s.global_cfg, role="solver_text")
                s.llm_profile_name = t_prof.name
                s.llm_model = t_prof.model
                s._solver_text_service = t_prof.service
            except ValueError:
                pass
            try:
                v_prof = resolve_llm_profile(s.global_cfg, role="vision")
                s._vision_service = v_prof.service
            except ValueError:
                s._vision_service = s._solver_text_service
        elif "models" in payload:
            profs = next_models.get("profiles") or {}
            t_name = str(next_models.get("solver_text") or "")
            v_name = str(next_models.get("vision") or "") or t_name
            if t_name in profs:
                s.llm_profile_name = t_name
                s.llm_model = str(profs[t_name].get("model") or "")
                s._solver_text_service = str(profs[t_name].get("service") or "")
            if v_name in profs:
                s._vision_service = str(profs[v_name].get("service") or "")

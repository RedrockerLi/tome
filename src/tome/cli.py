"""Unified CLI entrypoint (`tome`)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import yaml

from tome.agent import TomeSolver
from tome.benchmark import run_benchmark
from tome.config import (
    DEFAULT_CONFIG_EXAMPLE_PATH,
    DEFAULT_CONFIG_PATH,
    MODEL_ROLES,
    find_project_root,
    get_yaml_value,
    init_kb,
    load_global_config,
    load_kb_profile,
    parse_typed_value,
    resolve_embedding_profile,
    resolve_exam_config,
    resolve_llm_profile,
    resolve_service_specs,
    set_yaml_value,
)
from tome.doctor import print_doctor_report, run_doctor
from tome.embeddings import create_embedding_backend, download_embedding_model
from tome.kb import HybridRetriever, KnowledgeStore, build_kb
from tome.llm import OpenAICompatClient
from tome.ocr import ensure_cpu_ocr_installed
from tome.services import ServiceManager


def _split_csv(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return parts or None


def _cmd_init(args: argparse.Namespace) -> int:
    project_root = find_project_root()
    cfg_path = project_root / DEFAULT_CONFIG_PATH
    cfg_example = project_root / DEFAULT_CONFIG_EXAMPLE_PATH
    if not cfg_path.exists() and cfg_example.is_file():
        shutil.copy2(cfg_example, cfg_path)
        print(
            f"[init] Created {cfg_path} from {DEFAULT_CONFIG_EXAMPLE_PATH} "
            "(customize models/services for your machine)."
        )
    elif cfg_path.exists():
        print(f"[init] Existing {DEFAULT_CONFIG_PATH} preserved: {cfg_path}")

    gcfg = load_global_config(root=project_root)
    gcfg.kb_root.mkdir(parents=True, exist_ok=True)
    gcfg.runs_dir.mkdir(parents=True, exist_ok=True)
    (gcfg.root / "models" / "embeddings").mkdir(parents=True, exist_ok=True)

    env_path = gcfg.root / ".env"
    env_example = gcfg.root / ".env.example"
    if not env_path.exists() and env_example.is_file():
        shutil.copy2(env_example, env_path)
        print(f"[init] Created {env_path} from .env.example (fill in your API keys).")
    elif env_path.exists():
        print(f"[init] Existing .env preserved: {env_path}")

    resolved_llama = shutil.which("llama-server") or ""
    if resolved_llama:
        print(f"[init] llama-server found: {resolved_llama}")
    else:
        print("[init] WARNING: llama-server not found in PATH. Install llama.cpp if using local GGUF services.")

    if not args.skip_model:
        dest = download_embedding_model(
            gcfg,
            mirror_override=args.mirror,
            verify_sha256=not args.no_sha256,
            force=bool(args.force),
        )
        print(f"[init] Embedding model ready: {dest}")
    else:
        print("[init] Skipped embedding model download (--skip-model).")
    if not args.skip_ocr:
        ensure_cpu_ocr_installed(
            gcfg,
            force=bool(args.force),
            pip_index=args.pip_index,
        )
    else:
        print("[init] Skipped CPU OCR installation (--skip-ocr).")
    print("[init] Workspace initialization complete.")
    return 0


def _cmd_kb_init(args: argparse.Namespace) -> int:
    gcfg = load_global_config()
    profile = init_kb(args.name, domain=args.domain, global_cfg=gcfg)
    print(f"Initialized KB '{profile.name}' at {profile.kb_dir}")
    print(f"Edit {profile.profile_path} and place documents under {profile.sources_dir}")
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    gcfg = load_global_config()
    build_kb(
        args.kb,
        gcfg,
        full=bool(args.full),
        embedding_profile=args.embedding,
    )
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    gcfg = load_global_config()
    profile = load_kb_profile(args.kb, global_cfg=gcfg)
    store = KnowledgeStore(profile.index_dir)
    backend = None
    try:
        if not args.lexical_only:
            backend = create_embedding_backend(gcfg, profile_name=args.embedding)
        retriever = HybridRetriever(profile, store, backend)
        hits = retriever.retrieve(
            args.query,
            top_k=args.top_k,
            collection=args.collection,
        )
        if args.json:
            payload = [
                {
                    **h.to_source_dict(),
                    "body": h.chunk.body,
                    "neighbors": [n.chunk_id for n in h.neighbors],
                }
                for h in hits
            ]
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0
        if not hits:
            print("(no results)")
            return 0
        for idx, h in enumerate(hits, 1):
            print(
                f"[{idx}] ({h.via}, score={h.score:.4f}) "
                f"[{h.chunk.collection}] {h.chunk.title}  ({h.chunk.source})"
            )
            preview = " ".join(h.chunk.body.split())[:220]
            print(f"    {preview}")
            if h.neighbors:
                nb_names = ", ".join(n.title or str(n.seq) for n in h.neighbors)
                print(f"    neighbors: {nb_names}")
        return 0
    finally:
        if backend is not None:
            backend.close()
        store.close()


def _cmd_solve(args: argparse.Namespace) -> int:
    if args.file:
        q_text = Path(args.file).read_text(encoding="utf-8")
    elif args.question:
        q_text = args.question
    else:
        print("Error: provide a question string or --file <path>.", file=sys.stderr)
        return 2

    gcfg = load_global_config()
    profile = load_kb_profile(args.kb, global_cfg=gcfg)
    if args.time_budget is not None:
        profile.agent["time_budget_sec"] = args.time_budget
    if args.wrapup_reserve is not None:
        profile.agent["wrapup_reserve_sec"] = args.wrapup_reserve
    llm_prof = resolve_llm_profile(gcfg, args.llm)
    svc_manager = ServiceManager(resolve_service_specs(gcfg))
    store = KnowledgeStore(profile.index_dir)
    backend = create_embedding_backend(
        gcfg, profile_name=args.embedding, service_manager=svc_manager
    )
    client = OpenAICompatClient(
        llm_prof,
        on_retry=lambda attempt, max_retries, delay, exc: print(
            f"[llm retry {attempt}/{max_retries}] wait {round(delay, 1):g}s | {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        ),
        on_cooldown=lambda wait: print(
            f"[llm cooldown] wait {round(wait, 1):g}s | waiting for upstream recovery",
            file=sys.stderr,
            flush=True,
        ),
    )
    try:
        if llm_prof.service and svc_manager.has_service(llm_prof.service):
            svc_manager.ensure_started(llm_prof.service)
        retriever = HybridRetriever(profile, store, backend)
        solver = TomeSolver(profile, retriever, client, tools_cfg=profile.tools)

        def _on_event(ev: dict[str, Any]) -> None:
            kind = ev.get("event")
            if args.stream and kind == "delta" and ev.get("type") == "content":
                print(ev.get("text", ""), end="", flush=True)
            elif kind == "tool_call":
                print(
                    f"\n[tool r{ev['round']}] {ev['name']}({ev['arguments']}) -> ok={ev['ok']}",
                    file=sys.stderr,
                    flush=True,
                )
            elif kind == "budget_wrapup":
                print(
                    f"\n[budget] {ev['elapsed_sec']}s reached, requesting final wrap-up...",
                    file=sys.stderr,
                    flush=True,
                )

        res = solver.solve(
            q_text,
            stream=bool(args.stream),
            on_event=_on_event,
        )
        if args.stream:
            print()
        else:
            print(res.answer)

        wrapup_part = f" | wrapup={res.wrapup_reason}" if res.wrapup_reason else ""
        print(
            f"\n--- status={res.status} | pick={res.pick or '-'} | "
            f"tool_rounds={res.tool_rounds} | tool_calls={len(res.tool_calls)} | "
            f"tokens={res.usage.total_tokens} | elapsed={res.elapsed_sec}s{wrapup_part} ---",
            file=sys.stderr,
        )
        if res.warning:
            print(f"warning: {res.warning}", file=sys.stderr)
        srcs = res.all_sources()
        if srcs:
            print("sources:", file=sys.stderr)
            for s in srcs:
                print(f"  - [{s['collection']}] {s['title']} ({s['source']})", file=sys.stderr)
        return 0
    finally:
        client.close()
        backend.close()
        store.close()
        svc_manager.stop_all_managed()


def _cmd_bench(args: argparse.Namespace) -> int:
    gcfg = load_global_config()
    profile = load_kb_profile(args.kb, global_cfg=gcfg)
    if args.time_budget is not None:
        profile.agent["time_budget_sec"] = args.time_budget
    if args.wrapup_reserve is not None:
        profile.agent["wrapup_reserve_sec"] = args.wrapup_reserve
    llm_prof = resolve_llm_profile(gcfg, args.llm)
    dataset = Path(args.dataset)
    if not dataset.is_absolute():
        dataset = (Path.cwd() / dataset).resolve()

    store = KnowledgeStore(profile.index_dir)
    if args.dry_run:
        try:
            run_benchmark(
                kb_profile=profile,
                dataset_path=dataset,
                runs_dir=gcfg.runs_dir,
                llm_profile=llm_prof,
                embedding_model=str(store.manifest.get("embedding_model") or ""),
                collections=store.list_collections(),
                suites=_split_csv(args.suites),
                tags=_split_csv(args.tags),
                limit=args.limit,
                concurrency=args.concurrency,
                max_retries=args.max_retries,
                retry_backoff_sec=args.retry_backoff,
                dry_run=True,
                tools_cfg=profile.tools,
                stream=bool(args.stream),
            )
            return 0
        finally:
            store.close()

    svc_manager = ServiceManager(resolve_service_specs(gcfg))
    backend = create_embedding_backend(
        gcfg, profile_name=args.embedding, service_manager=svc_manager
    )
    client = OpenAICompatClient(
        llm_prof,
        on_retry=lambda attempt, max_retries, delay, exc: print(
            f"  [llm retry {attempt}/{max_retries}] wait {round(delay, 1):g}s | {type(exc).__name__}: {exc}",
            flush=True,
        ),
        on_cooldown=lambda wait: print(
            f"  [llm cooldown] wait {round(wait, 1):g}s | waiting for upstream recovery",
            flush=True,
        ),
    )
    try:
        if llm_prof.service and svc_manager.has_service(llm_prof.service):
            svc_manager.ensure_started(llm_prof.service)
        retriever = HybridRetriever(profile, store, backend)
        solver = TomeSolver(profile, retriever, client, tools_cfg=profile.tools)
        run_benchmark(
            kb_profile=profile,
            dataset_path=dataset,
            runs_dir=gcfg.runs_dir,
            solver=solver,
            llm_profile=llm_prof,
            embedding_model=str(store.manifest.get("embedding_model") or ""),
            collections=store.list_collections(),
            suites=_split_csv(args.suites),
            tags=_split_csv(args.tags),
            limit=args.limit,
            concurrency=args.concurrency,
            max_retries=args.max_retries,
            retry_backoff_sec=args.retry_backoff,
            resume_dir=Path(args.resume) if args.resume else None,
            dry_run=False,
            tools_cfg=profile.tools,
            stream=bool(args.stream),
        )
        return 0
    finally:
        client.close()
        backend.close()
        store.close()
        svc_manager.stop_all_managed()


def _cmd_exam(args: argparse.Namespace) -> int:
    gcfg = load_global_config()
    profile = load_kb_profile(args.kb, global_cfg=gcfg)
    if args.time_budget is not None:
        profile.agent["time_budget_sec"] = args.time_budget
    if args.wrapup_reserve is not None:
        profile.agent["wrapup_reserve_sec"] = args.wrapup_reserve

    exam_cfg = resolve_exam_config(gcfg)
    host = args.host or exam_cfg.host
    port = int(args.port if args.port is not None else exam_cfg.port)

    from tome.exam import ExamSession
    from tome.web import run_exam_server

    session = ExamSession.from_config(
        global_cfg=gcfg,
        kb_profile=profile,
        llm_profile_name=args.llm,
        ocr_backend_override=args.ocr,
        embedding_profile_override=args.embedding,
        resume_dir=Path(args.resume) if args.resume else None,
        stream_solve=bool(args.stream),
    )
    run_exam_server(
        session,
        host=host,
        port=port,
        open_browser=not bool(args.no_browser),
    )
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    report = run_doctor(
        kb_name=args.kb,
        web_port=args.web_port,
    )
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print_doctor_report(report)
    return 0 if report.ok else 1


def _cmd_config(args: argparse.Namespace) -> int:
    gcfg = load_global_config()
    action = args.config_action

    if action == "show":
        target_path = (
            load_kb_profile(args.kb, global_cfg=gcfg).profile_path
            if args.kb
            else gcfg.config_path
        )
        val = get_yaml_value(target_path, args.key)
        if isinstance(val, (dict, list)):
            print(yaml.safe_dump(val, allow_unicode=True, sort_keys=False).rstrip())
        else:
            print(val)
        return 0

    if action == "set":
        target_path = (
            load_kb_profile(args.kb, global_cfg=gcfg).profile_path
            if args.kb
            else gcfg.config_path
        )
        parsed_val = parse_typed_value(args.value)
        set_yaml_value(target_path, args.key, parsed_val)
        print(f"Updated {target_path}: {args.key} = {parsed_val!r}")
        return 0

    if action == "toggle-tool":
        state = args.state.strip().lower()
        if state not in ("on", "off", "true", "false", "auto"):
            print("Error: state must be on|off|true|false|auto", file=sys.stderr)
            return 2
        val: bool | str = "auto" if state == "auto" else (state in ("on", "true"))
        target_path = load_kb_profile(args.kb, global_cfg=gcfg).profile_path
        set_yaml_value(target_path, f"tools.{args.tool_name}.enabled", val)
        print(f"Set tool '{args.tool_name}' enabled={val!r} in {target_path}")
        return 0

    if action == "use-llm":
        if args.profile_name not in gcfg.model_profiles:
            avail = ", ".join(sorted(gcfg.model_profiles)) or "(none)"
            print(f"Error: unknown model profile '{args.profile_name}'. Available: {avail}", file=sys.stderr)
            return 2
        resolve_llm_profile(gcfg, args.profile_name)
        set_yaml_value(gcfg.config_path, "models.solver_text", args.profile_name)
        print(f"Set models.solver_text = {args.profile_name!r} in {gcfg.config_path}")
        return 0

    if action == "use-model":
        role = args.role
        pname = args.profile_name
        if role == "embedding":
            resolve_embedding_profile(gcfg, pname)
        else:
            resolve_llm_profile(gcfg, pname, role=role)
        set_yaml_value(gcfg.config_path, f"models.{role}", pname)
        print(f"Set models.{role} = {pname!r} in {gcfg.config_path}")
        return 0

    print(f"Unknown config action: {action}", file=sys.stderr)
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tome",
        description="Domain-agnostic LLM + RAG problem-solving harness.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sys_init = sub.add_parser("init", help="Initialize workspace directories, .env, local embedding model, and CPU OCR.")
    p_sys_init.add_argument("--skip-model", action="store_true", help="Skip downloading the local GGUF embedding model.")
    p_sys_init.add_argument("--skip-ocr", action="store_true", help="Skip installing the local CPU OCR package.")
    p_sys_init.add_argument("--mirror", default=None, help="Override primary download mirror URL.")
    p_sys_init.add_argument("--pip-index", default=None, help="Override pip index URL when installing CPU OCR.")
    p_sys_init.add_argument("--no-sha256", action="store_true", help="Skip SHA256 checksum verification.")
    p_sys_init.add_argument("--force", action="store_true", help="Force re-download/re-install even if already present.")
    p_sys_init.set_defaults(func=_cmd_init)

    p_init = sub.add_parser("kb-init", help="Initialize a new exam knowledge base directory.")
    p_init.add_argument("name", help="Knowledge base identifier (e.g. os_exam).")
    p_init.add_argument("--domain", default="", help="Subject/domain description.")
    p_init.set_defaults(func=_cmd_kb_init)

    p_build = sub.add_parser("build", help="Build or incrementally update a KB index.")
    p_build.add_argument("--kb", required=True, help="Knowledge base name.")
    p_build.add_argument("--full", action="store_true", help="Force full from-scratch rebuild.")
    p_build.add_argument("--embedding", default=None, help="Embedding model profile name from config.yaml.")
    p_build.set_defaults(func=_cmd_build)

    p_search = sub.add_parser("search", help="Run hybrid search against a built KB.")
    p_search.add_argument("--kb", required=True)
    p_search.add_argument("query")
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--collection", default="all")
    p_search.add_argument("--lexical-only", action="store_true")
    p_search.add_argument("--embedding", default=None, help="Embedding model profile name from config.yaml.")
    p_search.add_argument("--json", action="store_true")
    p_search.set_defaults(func=_cmd_search)

    p_solve = sub.add_parser("solve", help="Solve a single question using RAG + Tool Calling.")
    p_solve.add_argument("--kb", required=True)
    p_solve.add_argument("question", nargs="?", default="")
    p_solve.add_argument("--file", default="", help="Read question text from a file.")
    p_solve.add_argument("--llm", default=None, help="Chat model profile name from config.yaml.")
    p_solve.add_argument("--embedding", default=None, help="Embedding model profile name from config.yaml.")
    p_solve.add_argument(
        "--stream",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use SSE streaming for LLM responses (enabled by default; pass --no-stream to disable).",
    )
    p_solve.add_argument(
        "--time-budget",
        type=float,
        default=None,
        help="Override agent.time_budget_sec for Phase-1 soft budget (0 disables).",
    )
    p_solve.add_argument(
        "--wrapup-reserve",
        type=float,
        default=None,
        help="Override agent.wrapup_reserve_sec reserved from time budget before wrap-up.",
    )
    p_solve.set_defaults(func=_cmd_solve)

    p_bench = sub.add_parser("bench", help="Run concurrent batch benchmark evaluation.")
    p_bench.add_argument("--kb", required=True)
    p_bench.add_argument("--dataset", required=True, help="Path to generic JSONL benchmark dataset.")
    p_bench.add_argument("--llm", default=None)
    p_bench.add_argument("--embedding", default=None, help="Embedding model profile name from config.yaml.")
    p_bench.add_argument("--suites", default=None, help="Comma-separated suite filter.")
    p_bench.add_argument("--tags", default=None, help="Comma-separated tag filter.")
    p_bench.add_argument("--limit", type=int, default=None)
    p_bench.add_argument("--concurrency", type=int, default=1)
    p_bench.add_argument("--max-retries", type=int, default=2)
    p_bench.add_argument(
        "--retry-backoff",
        type=float,
        default=2.0,
        help="Base exponential backoff seconds before retrying retryable errors.",
    )
    p_bench.add_argument(
        "--resume",
        default=None,
        help="Resume an existing run directory, or create a new run in this directory if not present.",
    )
    p_bench.add_argument("--dry-run", action="store_true")
    p_bench.add_argument(
        "--stream",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use SSE streaming for LLM responses (enabled by default; pass --no-stream to disable).",
    )
    p_bench.add_argument(
        "--time-budget",
        type=float,
        default=None,
        help="Override agent.time_budget_sec for Phase-1 soft budget (0 disables).",
    )
    p_bench.add_argument(
        "--wrapup-reserve",
        type=float,
        default=None,
        help="Override agent.wrapup_reserve_sec reserved from time budget before wrap-up.",
    )
    p_bench.set_defaults(func=_cmd_bench)

    p_exam = sub.add_parser("exam", help="Launch local streaming exam workbench (OCR -> Review -> Solve).")
    p_exam.add_argument("--kb", required=True, help="Knowledge base name.")
    p_exam.add_argument("--llm", default=None, help="Chat model profile name from config.yaml.")
    p_exam.add_argument("--ocr", choices=["vlm", "cpu"], default=None, help="Initial OCR backend (vlm or cpu).")
    p_exam.add_argument("--embedding", default=None, help="Embedding model profile name from config.yaml.")
    p_exam.add_argument("--host", default=None, help="Bind host (default from config.yaml, 127.0.0.1).")
    p_exam.add_argument("--port", type=int, default=None, help="Bind port (default from config.yaml, 8765).")
    p_exam.add_argument(
        "--resume",
        default=None,
        help="Resume an existing session directory, or create a new session in this directory if not present.",
    )
    p_exam.add_argument("--no-browser", action="store_true", help="Do not auto-open browser on startup.")
    p_exam.add_argument(
        "--stream",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use SSE streaming for LLM responses (enabled by default; pass --no-stream to disable).",
    )
    p_exam.add_argument(
        "--time-budget",
        type=float,
        default=None,
        help="Override agent.time_budget_sec for Phase-1 soft budget (0 disables).",
    )
    p_exam.add_argument(
        "--wrapup-reserve",
        type=float,
        default=None,
        help="Override agent.wrapup_reserve_sec reserved from time budget before wrap-up.",
    )
    p_exam.set_defaults(func=_cmd_exam)

    p_doctor = sub.add_parser(
        "doctor",
        help="Run offline pre-exam readiness checks (config, binaries, models, ports, KB, OCR, URLs).",
    )
    p_doctor.add_argument(
        "--kb",
        default=None,
        help="Knowledge base name to verify profile and embedding alignment.",
    )
    p_doctor.add_argument(
        "--web-port",
        type=int,
        default=8765,
        help="Web workbench port to check (default: 8765).",
    )
    p_doctor.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON report.",
    )
    p_doctor.set_defaults(func=_cmd_doctor)

    p_cfg = sub.add_parser("config", help="Inspect or modify YAML configuration.")
    cfg_sub = p_cfg.add_subparsers(dest="config_action", required=True)

    p_show = cfg_sub.add_parser("show", help="Show global or KB config.")
    p_show.add_argument("--kb", default=None)
    p_show.add_argument("--key", default=None)
    p_show.set_defaults(func=_cmd_config)

    p_set = cfg_sub.add_parser("set", help="Set a dotted YAML config key.")
    p_set.add_argument("key")
    p_set.add_argument("value")
    p_set.add_argument("--kb", default=None)
    p_set.set_defaults(func=_cmd_config)

    p_tog = cfg_sub.add_parser("toggle-tool", help="Enable or disable a tool in a KB's profile.yaml.")
    p_tog.add_argument("--kb", required=True, help="Knowledge base name.")
    p_tog.add_argument("tool_name")
    p_tog.add_argument("state", choices=["on", "off", "true", "false", "auto"])
    p_tog.set_defaults(func=_cmd_config)

    p_use = cfg_sub.add_parser("use-llm", help="Switch models.solver_text in global config.yaml.")
    p_use.add_argument("profile_name")
    p_use.set_defaults(func=_cmd_config)

    p_use_model = cfg_sub.add_parser("use-model", help="Switch a role binding (solver_text | vision | embedding).")
    p_use_model.add_argument("role", choices=list(MODEL_ROLES))
    p_use_model.add_argument("profile_name")
    p_use_model.set_defaults(func=_cmd_config)

    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        parser = build_parser()
        args = parser.parse_args(argv)
        return int(args.func(args))
    except KeyboardInterrupt:
        print("tome: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

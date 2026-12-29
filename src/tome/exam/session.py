"""Thread-safe streaming exam pipeline coordinator (`ExamSession`)."""

from __future__ import annotations

import queue
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from tome.agent import TomeSolver
from tome.config import (
    ExamConfig,
    GlobalConfig,
    KBProfile,
    LLMProfileConfig,
    resolve_exam_config,
    resolve_llm_profile,
    resolve_ocr_config,
    resolve_service_specs,
)
from tome.embeddings import create_embedding_backend
from tome.kb import HybridRetriever, KnowledgeStore
from tome.llm import OpenAICompatClient
from tome.ocr import (
    OCRBackend,
    OcrError,
    PageDraft,
    create_ocr_backend,
    extract_context_scope,
    extract_numeric_label,
    validate_question_block,
)
from tome.ocr.splitter import _line_option_letters, extract_question_label
from tome.question import parse_question
from tome.services import ServiceError, ServiceManager, ServiceStatus

from .exporter import (
    compose_question_prompt,
    export_answers_markdown,
    export_answers_text,
    export_benchmark_jsonl,
)
from .models import (
    ContextBlock,
    ExamImage,
    ImageCrop,
    QuestionItem,
    QuestionResultRecord,
    StreamEntry,
)
from .store import ExamStore, create_session_dir

_UNSET: Any = object()
_NATURAL_NUM_RE = re.compile(r"(\d+)")


def _natural_sort_key(filename: str) -> list[Any]:
    parts = _NATURAL_NUM_RE.split((filename or "").lower())
    return [int(p) if p.isdigit() else p for p in parts]


def _merge_unique(dst: list[str], extra: list[str]) -> list[str]:
    out = list(dst)
    seen = set(out)
    for item in extra:
        if item and item not in seen:
            out.append(item)
            seen.add(item)
    return out


def _merge_unique_crops(dst: list[ImageCrop], extra: list[ImageCrop]) -> list[ImageCrop]:
    out = list(dst)
    seen = {c.id for c in out}
    for c in extra:
        if c.id not in seen:
            out.append(c)
            seen.add(c.id)
    return out


def _leading_option_letter(text: str) -> str:
    for ln in (text or "").splitlines():
        if ln.strip():
            letters = _line_option_letters(ln)
            return letters[0] if letters else ""
    return ""


def _trailing_option_letters(text: str) -> str:
    parsed = parse_question(text)
    if parsed.is_choice and parsed.labels:
        return parsed.labels
    # Check for a trailing single option A. at the bottom of a partial question.
    for ln in reversed((text or "").splitlines()):
        s = ln.strip()
        if not s:
            continue
        letters = _line_option_letters(s)
        if letters == ["A"]:
            return "A"
    return ""


class ExamSession:
    """Coordinates image upload, OCR batching, continuous stream review, service swap, and solving."""

    def __init__(
        self,
        *,
        kb_profile: KBProfile,
        store: ExamStore,
        exam_cfg: ExamConfig,
        ocr_backend_name: str = "vlm",
        ocr_factory: Callable[[str], OCRBackend],
        solver_factory: Callable[[], tuple[Any, Callable[[], None]]],
        service_manager: ServiceManager,
        llm_profile_name: str = "",
        llm_model: str = "",
        resumed: bool = False,
        stream_solve: bool = True,
    ) -> None:
        self.kb_profile = kb_profile
        self.store = store
        self.exam_cfg = exam_cfg
        self.llm_profile_name = llm_profile_name
        self.llm_model = llm_model
        self._stream_solve = bool(stream_solve)

        self._ocr_factory = ocr_factory
        self._solver_factory = solver_factory
        self.service_manager = service_manager

        self._lock = threading.RLock()
        self._inference_lock = threading.Lock()
        self._ocr_cv = threading.Condition(self._lock)
        self._solver_cv = threading.Condition(self._lock)
        self._stop_event = threading.Event()

        self._phase: str = "idle"
        self._phase_message: str = ""
        self._phase_error: str = ""
        self._ocr_backend_name: str = ocr_backend_name
        self._ocr_backend: OCRBackend | None = None
        self._ocr_backend_kind: str = ""
        self._vlm_crop_backend: OCRBackend | None = None
        self._solver: Any = None
        self._solver_close: Callable[[], None] | None = None
        self._solver_ready: bool = False
        self._solver_vision_mode: str = (
            exam_cfg.solver_vision_mode
            if exam_cfg.solver_vision_mode in ("auto", "always", "off")
            else "auto"
        )
        self._active_solver_service: str = ""

        self._images: dict[str, ExamImage] = {}
        self._image_order: list[str] = []
        self._contexts: dict[str, ContextBlock] = {}
        self._items: dict[str, QuestionItem] = {}
        self._stream_order: list[StreamEntry] = []
        self._active_context_id: str | None = None

        self._next_image_num = 1
        self._next_crop_num = 1
        self._next_context_num = 1
        self._next_item_num = 1
        self._next_queue_seq = 1
        self._priority_counter = 1

        self._solving_item_id: str | None = None
        self._live_stream_text: str = ""
        self._live_tool_calls: list[dict[str, Any]] = []

        self._subscribers: list[queue.Queue[dict[str, Any]]] = []
        self._sub_lock = threading.Lock()

        if resumed:
            self._load_persisted_state()
        else:
            self._persist_locked()

        self._ocr_thread = threading.Thread(
            target=self._ocr_worker_loop,
            name="tome-exam-ocr",
            daemon=True,
        )
        self._solver_thread = threading.Thread(
            target=self._solver_worker_loop,
            name="tome-exam-solver",
            daemon=True,
        )
        self._ocr_thread.start()
        self._solver_thread.start()

    @classmethod
    def from_config(
        cls,
        *,
        global_cfg: GlobalConfig,
        kb_profile: KBProfile,
        llm_profile_name: str | None = None,
        ocr_backend_override: str | None = None,
        embedding_backend_override: str | None = None,
        resume_dir: Path | None = None,
        stream_solve: bool = True,
    ) -> ExamSession:
        llm_prof: LLMProfileConfig = resolve_llm_profile(global_cfg, llm_profile_name)
        exam_cfg = resolve_exam_config(global_cfg)
        ocr_cfg = resolve_ocr_config(global_cfg, backend_override=ocr_backend_override)
        specs = resolve_service_specs(global_cfg)

        resumed = resume_dir is not None
        session_dir = (
            Path(resume_dir).resolve()
            if resume_dir is not None
            else create_session_dir(global_cfg.runs_dir, kb_profile.name)
        )
        if resumed and not (session_dir / "session.json").is_file():
            raise FileNotFoundError(f"未找到可恢复的考场会话状态: {session_dir / 'session.json'}")

        store = ExamStore(session_dir)
        session_ref: list[ExamSession] = []

        def _on_service_status(st: ServiceStatus) -> None:
            if session_ref:
                session_ref[0]._broadcast({"event": "service_status", "service": st.to_dict()})

        svc_manager = ServiceManager(
            specs,
            logs_dir=store.logs_dir,
            on_status=_on_service_status,
        )

        def _ocr_factory(kind: str) -> OCRBackend:
            return create_ocr_backend(global_cfg, kb_profile, backend_override=kind)

        def _solver_factory() -> tuple[TomeSolver, Callable[[], None]]:
            kb_store = KnowledgeStore(kb_profile.index_dir)
            emb_backend = create_embedding_backend(
                global_cfg, backend_override=embedding_backend_override
            )
            client = OpenAICompatClient(llm_prof)
            retriever = HybridRetriever(kb_profile, kb_store, emb_backend)
            solver = TomeSolver(
                kb_profile,
                retriever,
                client,
                tools_cfg=global_cfg.tools,
            )

            def _close() -> None:
                for obj in (client, emb_backend, kb_store):
                    try:
                        obj.close()
                    except Exception:
                        pass

            return solver, _close

        sess = cls(
            kb_profile=kb_profile,
            store=store,
            exam_cfg=exam_cfg,
            ocr_backend_name=ocr_cfg.backend,
            ocr_factory=_ocr_factory,
            solver_factory=_solver_factory,
            service_manager=svc_manager,
            llm_profile_name=llm_prof.name,
            llm_model=llm_prof.model,
            resumed=resumed,
            stream_solve=stream_solve,
        )
        session_ref.append(sess)
        return sess

    # ------------------------------------------------------------------
    # Persistence & event pub/sub
    # ------------------------------------------------------------------

    def subscribe(self) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=256)
        with self._sub_lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[dict[str, Any]]) -> None:
        with self._sub_lock:
            try:
                self._subscribers.remove(q)
            except ValueError:
                pass

    def _broadcast(self, payload: dict[str, Any]) -> None:
        with self._sub_lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(payload)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    pass

    def _serialize_state_locked(self) -> dict[str, Any]:
        return {
            "version": 2,
            "kb_name": self.kb_profile.name,
            "kb_domain": self.kb_profile.domain,
            "llm_profile": self.llm_profile_name,
            "llm_model": self.llm_model,
            "ocr_backend": self._ocr_backend_name,
            "solver_vision_mode": self._solver_vision_mode,
            "active_context_id": self._active_context_id,
            "counters": {
                "image": self._next_image_num,
                "crop": self._next_crop_num,
                "context": self._next_context_num,
                "item": self._next_item_num,
                "queue_seq": self._next_queue_seq,
                "priority": self._priority_counter,
            },
            "image_order": list(self._image_order),
            "images": {iid: img.to_dict() for iid, img in self._images.items()},
            "contexts": {cid: ctx.to_dict() for cid, ctx in self._contexts.items()},
            "items": {qid: it.to_dict(self._contexts) for qid, it in self._items.items()},
            "stream_order": [entry.to_dict() for entry in self._stream_order],
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    def _persist_locked(self) -> None:
        self.store.save_state(self._serialize_state_locked())

    def _load_persisted_state(self) -> None:
        data = self.store.load_state()
        if not data:
            return
        with self._lock:
            if data.get("ocr_backend") in ("vlm", "cpu"):
                self._ocr_backend_name = str(data["ocr_backend"])
            if data.get("solver_vision_mode") in ("auto", "always", "off"):
                self._solver_vision_mode = str(data["solver_vision_mode"])
            self._active_context_id = data.get("active_context_id") or None
            counters = data.get("counters") or {}
            self._next_image_num = max(1, int(counters.get("image", 1)))
            self._next_crop_num = max(1, int(counters.get("crop", 1)))
            self._next_context_num = max(1, int(counters.get("context", 1)))
            self._next_item_num = max(1, int(counters.get("item", 1)))
            self._next_queue_seq = max(1, int(counters.get("queue_seq", 1)))
            self._priority_counter = max(1, int(counters.get("priority", 1)))

            self._images = {
                str(iid): ExamImage.from_dict(raw)
                for iid, raw in (data.get("images") or {}).items()
                if isinstance(raw, dict)
            }
            self._image_order = [
                str(iid) for iid in (data.get("image_order") or []) if str(iid) in self._images
            ]
            for iid in self._images:
                if iid not in self._image_order:
                    self._image_order.append(iid)
            for img in self._images.values():
                if img.status == "ocr_running":
                    img.status = "queued_ocr"

            self._contexts = {
                str(cid): ContextBlock.from_dict(raw)
                for cid, raw in (data.get("contexts") or {}).items()
                if isinstance(raw, dict)
            }
            self._items = {
                str(qid): QuestionItem.from_dict(raw)
                for qid, raw in (data.get("items") or {}).items()
                if isinstance(raw, dict)
            }
            for it in self._items.values():
                if it.status == "solving":
                    it.status = "queued"

            self._stream_order = [
                StreamEntry.from_dict(e)
                for e in (data.get("stream_order") or [])
                if isinstance(e, dict)
            ]
            self._phase = "idle"
            self._phase_message = "已从历史会话恢复，可继续 OCR 或启动推理。"
            self._persist_locked()

    def snapshot(self, *, probe_services: bool = False) -> dict[str, Any]:
        with self._lock:
            images = [self._images[iid].to_dict() for iid in self._image_order if iid in self._images]
            contexts = {cid: ctx.to_dict() for cid, ctx in self._contexts.items()}
            items = {qid: it.to_dict(self._contexts) for qid, it in self._items.items()}
            stream = [entry.to_dict() for entry in self._stream_order]

            counts = {
                "images_total": len(images),
                "images_uploaded": sum(1 for x in images if x["status"] == "uploaded"),
                "images_pending_ocr": sum(
                    1 for x in images if x["status"] in ("queued_ocr", "ocr_running")
                ),
                "images_done": sum(1 for x in images if x["status"] == "done"),
                "images_error": sum(1 for x in images if x["status"] == "error"),
                "items_total": len(items),
                "items_draft": sum(1 for x in items.values() if x["status"] == "draft"),
                "items_queued": sum(1 for x in items.values() if x["status"] == "queued"),
                "items_solving": sum(1 for x in items.values() if x["status"] == "solving"),
                "items_done": sum(1 for x in items.values() if x["status"] == "done"),
                "items_stale": sum(1 for x in items.values() if x["stale"]),
                "items_error": sum(1 for x in items.values() if x["status"] == "error"),
            }
            payload = {
                "session_dir": str(self.store.root),
                "kb_name": self.kb_profile.name,
                "kb_domain": self.kb_profile.domain,
                "llm_profile": self.llm_profile_name,
                "llm_model": self.llm_model,
                "phase": self._phase,
                "phase_message": self._phase_message,
                "phase_error": self._phase_error,
                "solver_ready": self._solver_ready,
                "active_solver_service": self._active_solver_service,
                "solver_vision_mode": self._solver_vision_mode,
                "has_vision_service": bool(self._resolve_vision_service_name()),
                "ocr_backend": self._ocr_backend_name,
                "auto_switch_after_ocr": self.exam_cfg.auto_switch_after_ocr,
                "active_context_id": self._active_context_id,
                "solving_item_id": self._solving_item_id,
                "live_stream_text": self._live_stream_text,
                "live_tool_calls": list(self._live_tool_calls),
                "counts": counts,
                "images": images,
                "contexts": contexts,
                "items": items,
                "stream_order": stream,
            }
        payload["services"] = self.service_manager.all_statuses(probe=probe_services)
        return payload

    def _emit_snapshot(self, event_name: str = "state_updated") -> None:
        self._broadcast({"event": event_name, "state": self.snapshot(probe_services=False)})

    # ------------------------------------------------------------------
    # Image batch upload, ordering, OCR backend selection
    # ------------------------------------------------------------------

    def set_ocr_backend(self, backend_name: str) -> dict[str, Any]:
        name = str(backend_name or "").strip().lower()
        if name not in ("vlm", "cpu"):
            raise ValueError(f"不支持的 OCR 后端: {backend_name!r}")
        with self._lock:
            if self._phase == "ocr_running":
                raise RuntimeError("OCR 正在运行中，请等待本批结束后再切换引擎。")
            self._ocr_backend_name = name
            self._persist_locked()
        self._emit_snapshot()
        return self.snapshot()

    def set_solver_vision_mode(self, mode: str) -> dict[str, Any]:
        val = str(mode or "").strip().lower()
        if val not in ("auto", "always", "off"):
            raise ValueError(f"不支持的视觉求解模式: {mode!r}（可选 auto / always / off）")
        with self._lock:
            self._solver_vision_mode = val
            self._persist_locked()
            self._solver_cv.notify_all()
        self._emit_snapshot()
        return self.snapshot()

    def get_service_log_tail(self, name: str, *, lines: int = 80) -> str:
        if not self.service_manager.has_service(name):
            raise KeyError(f"未配置服务: {name}")
        log_path = self.store.logs_dir / f"service_{name}.log"
        if not log_path.is_file():
            return ""
        try:
            all_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return ""
        return "\n".join(all_lines[-max(1, int(lines)) :])

    def add_images(self, files: list[tuple[str, bytes]]) -> list[dict[str, Any]]:
        if not files:
            return []
        sorted_files = sorted(files, key=lambda pair: _natural_sort_key(pair[0]))
        added: list[dict[str, Any]] = []
        with self._lock:
            for filename, raw_bytes in sorted_files:
                if not raw_bytes:
                    continue
                image_id = f"img_{self._next_image_num:03d}"
                self._next_image_num += 1
                stored_path = self.store.save_image_bytes(image_id, filename, raw_bytes)
                img = ExamImage(
                    id=image_id,
                    filename=filename or f"{image_id}.png",
                    stored_path=stored_path,
                    order=len(self._image_order),
                    status="uploaded",
                )
                self._images[image_id] = img
                self._image_order.append(image_id)
                added.append(img.to_dict())
            self._resequence_images_locked()
            self._persist_locked()
        self._emit_snapshot()
        return added

    def reorder_images(self, ordered_ids: list[str]) -> list[dict[str, Any]]:
        with self._lock:
            valid = [iid for iid in ordered_ids if iid in self._images]
            seen = set(valid)
            for iid in self._image_order:
                if iid not in seen:
                    valid.append(iid)
            self._image_order = valid
            self._resequence_images_locked()
            self._persist_locked()
            out = [self._images[iid].to_dict() for iid in self._image_order]
        self._emit_snapshot()
        return out

    def remove_image(self, image_id: str) -> None:
        with self._lock:
            img = self._images.get(image_id)
            if img is None:
                raise KeyError(f"图片不存在: {image_id}")
            if img.status == "ocr_running":
                raise RuntimeError("该图片正在 OCR 中，无法删除。")
            del self._images[image_id]
            self._image_order = [iid for iid in self._image_order if iid != image_id]
            self._resequence_images_locked()
            self.store.delete_image_file(img.stored_path)
            self._persist_locked()
        self._emit_snapshot()

    def get_image_path(self, image_id: str) -> Path:
        with self._lock:
            img = self._images.get(image_id)
            if img is None:
                raise KeyError(f"图片不存在: {image_id}")
            return self.store.resolve_image_path(img.stored_path)

    def _resequence_images_locked(self) -> None:
        for idx, iid in enumerate(self._image_order):
            self._images[iid].order = idx

    def start_ocr_batch(self, *, image_ids: list[str] | None = None) -> dict[str, Any]:
        """Queue uploaded/errored images for OCR and enter OCR phase (or run CPU OCR alongside solving)."""
        with self._lock:
            targets = (
                [iid for iid in image_ids if iid in self._images]
                if image_ids is not None
                else [
                    iid
                    for iid in self._image_order
                    if self._images[iid].status in ("uploaded", "error")
                ]
            )
            if not targets:
                raise ValueError("没有待识别的图片。")

            if self._phase in ("switching_to_solver", "switching_to_ocr"):
                raise RuntimeError("后端正在切换中，请稍候。")

            # If currently solving and OCR backend requires exclusive GPU, require explicit switch_to_ocr.
            if self._phase == "solving" and self._ocr_backend_name == "vlm":
                ocr_backend = self._ensure_ocr_backend_object_locked()
                if ocr_backend.exclusive_gpu:
                    for iid in targets:
                        self._images[iid].status = "queued_ocr"
                        self._images[iid].error = ""
                    self._phase = "switching_to_ocr"
                    self._phase_message = "正在等待当前题目结束后切回 VLM OCR 补扫..."
                    self._phase_error = ""
                    self._persist_locked()
                    self._ocr_cv.notify_all()
                    self._solver_cv.notify_all()
                else:
                    for iid in targets:
                        self._images[iid].status = "queued_ocr"
                        self._images[iid].error = ""
                    self._persist_locked()
                    self._ocr_cv.notify_all()
            else:
                for iid in targets:
                    self._images[iid].status = "queued_ocr"
                    self._images[iid].error = ""
                if self._phase != "solving":
                    self._phase = "ocr_running"
                    self._phase_message = f"正在使用 {self._ocr_backend_name.upper()} 执行批量 OCR..."
                    self._phase_error = ""
                self._persist_locked()
                self._ocr_cv.notify_all()

        self._emit_snapshot()
        return self.snapshot()

    def trigger_switch_to_solver(self) -> dict[str, Any]:
        """Manually initiate transition to Solver phase (stops OCR GPU service, starts pure-text solver)."""
        with self._lock:
            if self._phase in ("solving", "switching_to_solver"):
                return self.snapshot()
            if self._phase == "ocr_running":
                has_active_ocr = any(
                    self._images[iid].status in ("queued_ocr", "ocr_running")
                    for iid in self._image_order
                )
                if has_active_ocr:
                    raise RuntimeError("仍有图片在 OCR 队列中，请等待本批 OCR 完成。")
            self._phase = "switching_to_solver"
            self._phase_message = "正在切换至纯文本推理后端并预热知识库..."
            self._phase_error = ""
            self._persist_locked()
        self._emit_snapshot()
        threading.Thread(
            target=self._run_transition_to_solver,
            name="tome-exam-switch-solver",
            daemon=True,
        ).start()
        return self.snapshot()

    def trigger_switch_to_ocr(self) -> dict[str, Any]:
        """Explicitly pause solving (after current question completes) to run queued VLM OCR."""
        with self._lock:
            pending = [
                iid
                for iid in self._image_order
                if self._images[iid].status in ("uploaded", "queued_ocr", "error")
            ]
            if not pending:
                raise ValueError("没有待补扫的图片。")
            for iid in pending:
                self._images[iid].status = "queued_ocr"
                self._images[iid].error = ""
            if self._phase == "solving":
                self._phase = "switching_to_ocr"
                self._phase_message = "等待当前题目完成后暂停推理并切回 OCR..."
            else:
                self._phase = "ocr_running"
                self._phase_message = f"正在使用 {self._ocr_backend_name.upper()} 执行 OCR..."
            self._phase_error = ""
            self._persist_locked()
            self._ocr_cv.notify_all()
            self._solver_cv.notify_all()
        self._emit_snapshot()
        return self.snapshot()

    # ------------------------------------------------------------------
    # Continuous review stream operations (Contexts + Questions)
    # ------------------------------------------------------------------

    def create_context(
        self,
        *,
        content: str = "",
        title: str = "",
        is_global: bool = False,
        after_entry: tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            cid = f"C{self._next_context_num}"
            self._next_context_num += 1
            ctx = ContextBlock(
                id=cid,
                title=(title or "").strip() or f"共享材料 {cid}",
                content=content or "",
                version=1,
                is_global=bool(is_global),
            )
            self._contexts[cid] = ctx
            self._insert_stream_entry_locked(StreamEntry("context", cid), after_entry)
            if not ctx.is_global:
                self._active_context_id = cid
            self._persist_locked()
            out = ctx.to_dict()
        self._emit_snapshot()
        return out

    def update_context(
        self,
        context_id: str,
        *,
        content: str | None = None,
        title: str | None = None,
        is_global: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            ctx = self._contexts.get(context_id)
            if ctx is None:
                raise KeyError(f"共享材料不存在: {context_id}")
            if title is not None and title.strip():
                ctx.title = title.strip()
            if content is not None and content != ctx.content:
                ctx.content = content
                ctx.version += 1
            if is_global is not None and bool(is_global) != ctx.is_global:
                ctx.is_global = bool(is_global)
                ctx.version += 1
                if ctx.is_global and self._active_context_id == context_id:
                    self._active_context_id = None
            self._persist_locked()
            out = ctx.to_dict()
        self._emit_snapshot()
        return out

    def delete_context(self, context_id: str) -> None:
        with self._lock:
            if context_id not in self._contexts:
                raise KeyError(f"共享材料不存在: {context_id}")
            del self._contexts[context_id]
            self._stream_order = [
                e for e in self._stream_order if not (e.kind == "context" and e.id == context_id)
            ]
            for it in self._items.values():
                if it.context_id == context_id:
                    it.context_id = None
            if self._active_context_id == context_id:
                self._active_context_id = None
            self._persist_locked()
        self._emit_snapshot()

    def rerun_context_items(self, context_id: str, *, only_stale: bool = True) -> list[str]:
        """Re-queue done/error items bound to `context_id` (by default only stale items)."""
        requeued: list[str] = []
        with self._lock:
            if context_id not in self._contexts:
                raise KeyError(f"共享材料不存在: {context_id}")
            for entry in self._stream_order:
                if entry.kind != "question" or entry.id not in self._items:
                    continue
                it = self._items[entry.id]
                if it.context_id != context_id:
                    continue
                if it.status in ("draft", "queued", "solving"):
                    continue
                if only_stale and not it.is_stale(self._contexts) and it.status != "error":
                    continue
                it.status = "queued"
                it.queue_seq = self._next_queue_seq
                self._next_queue_seq += 1
                requeued.append(it.id)
            if requeued:
                self._persist_locked()
                self._solver_cv.notify_all()
        if requeued:
            self._emit_snapshot()
        return requeued

    def create_item(
        self,
        *,
        text: str = "",
        context_id: str | None = None,
        label: str = "",
        after_entry: tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if context_id and context_id not in self._contexts:
                raise KeyError(f"共享材料不存在: {context_id}")
            qid = f"Q{self._next_item_num}"
            self._next_item_num += 1
            item = QuestionItem(
                id=qid,
                label=(label or "").strip() or extract_question_label(text),
                text=text or "",
                context_id=context_id or None,
                status="draft",
                parse_warnings=validate_question_block(text) if (text or "").strip() else [],
            )
            self._items[qid] = item
            self._insert_stream_entry_locked(StreamEntry("question", qid), after_entry)
            self._persist_locked()
            out = item.to_dict(self._contexts)
        self._emit_snapshot()
        return out

    def update_item(
        self,
        item_id: str,
        *,
        text: str | None = None,
        context_id: str | None = _UNSET,
        label: str | None = None,
        cascade_context: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            it = self._items.get(item_id)
            if it is None:
                raise KeyError(f"题目不存在: {item_id}")
            if it.status == "solving":
                raise RuntimeError("题目正在求解中，暂不可编辑。")
            if text is not None:
                it.text = text
                it.parse_warnings = validate_question_block(text) if text.strip() else []
            if label is not None:
                it.label = label.strip()
            if context_id is not _UNSET:
                self._apply_item_context_locked(
                    item_id,
                    context_id,
                    cascade=cascade_context,
                )
            self._persist_locked()
            out = it.to_dict(self._contexts)
        self._emit_snapshot()
        return out

    def set_item_context(
        self,
        item_id: str,
        context_id: str | None,
        *,
        cascade: bool = True,
    ) -> dict[str, Any]:
        """Rebind or unbind a question's shared context, optionally cascading to contiguous draft siblings."""
        with self._lock:
            it = self._items.get(item_id)
            if it is None:
                raise KeyError(f"题目不存在: {item_id}")
            if it.status == "solving":
                raise RuntimeError("题目正在求解中，暂不可调整材料绑定。")
            info = self._apply_item_context_locked(item_id, context_id, cascade=cascade)
            self._persist_locked()
            info["item"] = it.to_dict(self._contexts)
        self._emit_snapshot()
        return info

    def _apply_item_context_locked(
        self,
        item_id: str,
        context_id: str | None,
        *,
        cascade: bool,
    ) -> dict[str, Any]:
        it = self._items[item_id]
        new_ctx = str(context_id) if context_id else None
        if new_ctx and new_ctx not in self._contexts:
            raise KeyError(f"共享材料不存在: {new_ctx}")
        old_ctx = it.context_id
        prev_active = self._active_context_id

        it.context_id = new_ctx
        it.binding_source = "manual"

        cascaded_ids: list[str] = []
        if cascade and new_ctx != old_ctx:
            try:
                idx = self._find_stream_index_locked("question", item_id)
            except KeyError:
                idx = -1
            if idx >= 0:
                has_later_context = False
                for entry in self._stream_order[idx + 1 :]:
                    if entry.kind == "context":
                        has_later_context = True
                        break
                    nxt = self._items.get(entry.id)
                    if nxt is None:
                        continue
                    if nxt.status != "draft":
                        break
                    if nxt.binding_source == "manual":
                        break
                    if nxt.context_id != old_ctx:
                        break
                    nxt.context_id = new_ctx
                    nxt.binding_source = "auto"
                    cascaded_ids.append(nxt.id)

                # If this item is in the trailing group (no newer ContextBlock after it),
                # keep active_context_id aligned so ongoing background OCR pages respect the cut.
                if not has_later_context and self._active_context_id == old_ctx:
                    self._active_context_id = new_ctx

        return {
            "old_context_id": old_ctx,
            "new_context_id": new_ctx,
            "cascaded_ids": cascaded_ids,
            "previous_active_context_id": prev_active,
        }

    def delete_item(self, item_id: str) -> None:
        with self._lock:
            it = self._items.get(item_id)
            if it is None:
                raise KeyError(f"题目不存在: {item_id}")
            if it.status == "solving":
                raise RuntimeError("题目正在求解中，无法删除。")
            del self._items[item_id]
            self._stream_order = [
                e for e in self._stream_order if not (e.kind == "question" and e.id == item_id)
            ]
            self._persist_locked()
        self._emit_snapshot()

    # ------------------------------------------------------------------
    # Region cropping & on-demand VLM crop OCR
    # ------------------------------------------------------------------

    def _create_crop_object_locked(
        self,
        source_image_id: str,
        bbox: Sequence[float],
        *,
        label: str = "",
    ) -> ImageCrop:
        img = self._images.get(source_image_id)
        if img is None:
            raise KeyError(f"原图不存在: {source_image_id}")
        img_path = self.store.resolve_image_path(img.stored_path)
        crop_id = f"crop_{self._next_crop_num:03d}"
        self._next_crop_num += 1
        stored_path, norm_bbox, w, h = self.store.save_crop_from_image(crop_id, img_path, bbox)
        return ImageCrop(
            id=crop_id,
            source_image_id=source_image_id,
            stored_path=stored_path,
            bbox=norm_bbox,
            label=(label or "").strip(),
            width=w,
            height=h,
        )

    def get_crop_path(self, crop_id: str) -> Path:
        with self._lock:
            for ctx in self._contexts.values():
                for c in ctx.crops:
                    if c.id == crop_id:
                        return self.store.resolve_image_path(c.stored_path)
            for it in self._items.values():
                for c in it.crops:
                    if c.id == crop_id:
                        return self.store.resolve_image_path(c.stored_path)
        # Fallback: direct file in crops_dir if recently created for transient VLM crop OCR.
        cand = (self.store.crops_dir / f"{crop_id}.jpg").resolve()
        if self.store.crops_dir in cand.parents and cand.is_file():
            return cand
        raise KeyError(f"裁图不存在: {crop_id}")

    def attach_crop(
        self,
        source_image_id: str,
        bbox: Sequence[float],
        *,
        target_kind: str,
        target_id: str,
        label: str = "",
    ) -> dict[str, Any]:
        """Crop a region from an uploaded exam photo and attach it to a ContextBlock or QuestionItem."""
        kind = str(target_kind or "").strip().lower()
        with self._lock:
            if kind == "context":
                ctx = self._contexts.get(target_id)
                if ctx is None:
                    raise KeyError(f"共享材料不存在: {target_id}")
                crop = self._create_crop_object_locked(source_image_id, bbox, label=label)
                ctx.crops.append(crop)
                ctx.source_image_ids = _merge_unique(ctx.source_image_ids, [source_image_id])
                ctx.version += 1
            elif kind == "question":
                it = self._items.get(target_id)
                if it is None:
                    raise KeyError(f"题目不存在: {target_id}")
                if it.status == "solving":
                    raise RuntimeError("题目正在求解中，暂不可修改附图。")
                crop = self._create_crop_object_locked(source_image_id, bbox, label=label)
                it.crops.append(crop)
                it.source_image_ids = _merge_unique(it.source_image_ids, [source_image_id])
            else:
                raise ValueError(f"未知目标类型: {target_kind!r}")
            self._persist_locked()
            self._solver_cv.notify_all()
            out = crop.to_dict()
        self._emit_snapshot()
        return out

    def delete_crop(self, target_kind: str, target_id: str, crop_id: str) -> None:
        kind = str(target_kind or "").strip().lower()
        removed_path = ""
        with self._lock:
            if kind == "context":
                ctx = self._contexts.get(target_id)
                if ctx is None:
                    raise KeyError(f"共享材料不存在: {target_id}")
                kept: list[ImageCrop] = []
                for c in ctx.crops:
                    if c.id == crop_id:
                        removed_path = c.stored_path
                    else:
                        kept.append(c)
                if not removed_path:
                    raise KeyError(f"附图不存在: {crop_id}")
                ctx.crops = kept
                ctx.version += 1
            elif kind == "question":
                it = self._items.get(target_id)
                if it is None:
                    raise KeyError(f"题目不存在: {target_id}")
                if it.status == "solving":
                    raise RuntimeError("题目正在求解中，暂不可移除附图。")
                kept = []
                for c in it.crops:
                    if c.id == crop_id:
                        removed_path = c.stored_path
                    else:
                        kept.append(c)
                if not removed_path:
                    raise KeyError(f"附图不存在: {crop_id}")
                it.crops = kept
            else:
                raise ValueError(f"未知目标类型: {target_kind!r}")

            still_used = any(
                c.stored_path == removed_path
                for container in (*self._contexts.values(), *self._items.values())
                for c in container.crops
            )
            if not still_used:
                self.store.delete_image_file(removed_path)
            self._persist_locked()
        self._emit_snapshot()

    def create_context_from_crop(
        self,
        source_image_id: str,
        bbox: Sequence[float],
        *,
        title: str = "",
        content: str = "",
        after_entry: tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            crop = self._create_crop_object_locked(source_image_id, bbox, label=title)
            cid = f"C{self._next_context_num}"
            self._next_context_num += 1
            ctx = ContextBlock(
                id=cid,
                title=(title or "").strip() or f"图示材料 {cid}",
                content=content or "",
                version=1,
                source_image_ids=[source_image_id],
                has_figure=True,
                crops=[crop],
            )
            self._contexts[cid] = ctx
            self._insert_stream_entry_locked(StreamEntry("context", cid), after_entry)
            self._active_context_id = cid
            self._persist_locked()
            out = {"context": ctx.to_dict(), "crop": crop.to_dict()}
        self._emit_snapshot()
        return out

    def _ensure_vlm_crop_backend_locked(self) -> OCRBackend:
        if self._ocr_backend is not None and self._ocr_backend_kind == "vlm":
            return self._ocr_backend
        if self._vlm_crop_backend is None:
            self._vlm_crop_backend = self._ocr_factory("vlm")
        return self._vlm_crop_backend

    def ocr_crop_region(
        self,
        source_image_id: str,
        bbox: Sequence[float],
        *,
        target_kind: str = "",
        target_id: str = "",
        mode: str = "replace",
        attach_crop: bool = True,
        label: str = "",
        after_entry: tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        """Crop a region and run focused local VLM transcription, optionally attaching the crop."""
        mode_norm = str(mode or "replace").strip().lower()
        if mode_norm not in ("replace", "append", "new_context", "text_only"):
            mode_norm = "replace"
        kind = str(target_kind or "").strip().lower()

        with self._lock:
            if mode_norm in ("replace", "append"):
                if kind == "context" and target_id not in self._contexts:
                    raise KeyError(f"共享材料不存在: {target_id}")
                if kind == "question":
                    it = self._items.get(target_id)
                    if it is None:
                        raise KeyError(f"题目不存在: {target_id}")
                    if it.status == "solving":
                        raise RuntimeError("题目正在求解中，暂不可覆盖内容。")
            crop = self._create_crop_object_locked(source_image_id, bbox, label=label)
            crop_path = self.store.resolve_image_path(crop.stored_path)
            vlm_backend = self._ensure_vlm_crop_backend_locked()
            vision_svc = self._resolve_vision_service_name() or vlm_backend.service_name

        # Serialize with single-slot GPU solving so we never collide on llama-server -np 1.
        with self._inference_lock:
            if vision_svc and self.service_manager.has_service(vision_svc):
                self.service_manager.switch_to(vision_svc)
                with self._lock:
                    self._active_solver_service = vision_svc
                    if self._phase == "solving":
                        self._phase_message = f"正在使用 {vision_svc} 逐题推理..."

            recognize_crop_fn = getattr(vlm_backend, "recognize_crop", None)
            if callable(recognize_crop_fn):
                transcribed = str(recognize_crop_fn(crop_path, hint=label) or "").strip()
            else:
                draft = vlm_backend.recognize(crop_path, image_id=crop.id)
                transcribed = draft.raw_text.strip()

        applied: dict[str, Any] = {
            "text": transcribed,
            "crop": crop.to_dict(),
            "attached": False,
        }
        with self._lock:
            if mode_norm == "new_context":
                cid = f"C{self._next_context_num}"
                self._next_context_num += 1
                ctx = ContextBlock(
                    id=cid,
                    title=(label or "").strip() or f"共享材料 {cid}",
                    content=transcribed,
                    version=1,
                    source_image_ids=[source_image_id],
                    has_figure=bool(attach_crop),
                    crops=[crop] if attach_crop else [],
                )
                self._contexts[cid] = ctx
                self._insert_stream_entry_locked(StreamEntry("context", cid), after_entry)
                self._active_context_id = cid
                applied["attached"] = bool(attach_crop)
                applied["target"] = {"kind": "context", "id": cid}
            elif mode_norm in ("replace", "append") and kind == "context" and target_id in self._contexts:
                ctx = self._contexts[target_id]
                new_content = (
                    transcribed
                    if mode_norm == "replace"
                    else "\n\n".join(x for x in (ctx.content.rstrip(), transcribed) if x)
                )
                if new_content != ctx.content or attach_crop:
                    ctx.content = new_content
                    if attach_crop:
                        ctx.crops.append(crop)
                    ctx.source_image_ids = _merge_unique(ctx.source_image_ids, [source_image_id])
                    ctx.version += 1
                applied["attached"] = bool(attach_crop)
                applied["target"] = {"kind": "context", "id": target_id}
            elif mode_norm in ("replace", "append") and kind == "question" and target_id in self._items:
                it = self._items[target_id]
                if it.status != "solving":
                    it.text = (
                        transcribed
                        if mode_norm == "replace"
                        else "\n\n".join(x for x in (it.text.rstrip(), transcribed) if x)
                    )
                    it.parse_warnings = validate_question_block(it.text) if it.text.strip() else []
                    if not it.label:
                        it.label = extract_question_label(it.text)
                    if attach_crop:
                        it.crops.append(crop)
                    it.source_image_ids = _merge_unique(it.source_image_ids, [source_image_id])
                    applied["attached"] = bool(attach_crop)
                    applied["target"] = {"kind": "question", "id": target_id}

            if not applied["attached"]:
                self.store.delete_image_file(crop.stored_path)
            self._persist_locked()
        self._emit_snapshot()
        return applied

    def merge_with_previous(self, kind: str, target_id: str) -> dict[str, Any]:
        """Merge a card upward into the immediately preceding entry in the continuous stream."""
        with self._lock:
            idx = self._find_stream_index_locked(kind, target_id)
            if idx <= 0:
                raise ValueError("已是第一条卡片，无法继续向上合并。")
            prev = self._stream_order[idx - 1]
            cur = self._stream_order[idx]

            if cur.kind == "question" and prev.kind == "question":
                q_prev = self._items[prev.id]
                q_cur = self._items[cur.id]
                if q_prev.status == "solving" or q_cur.status == "solving":
                    raise RuntimeError("正在求解中的题目无法合并。")
                q_prev.text = "\n".join(x for x in (q_prev.text.rstrip(), q_cur.text.lstrip()) if x)
                q_prev.source_image_ids = _merge_unique(q_prev.source_image_ids, q_cur.source_image_ids)
                q_prev.crops = _merge_unique_crops(q_prev.crops, q_cur.crops)
                q_prev.has_figure = q_prev.has_figure or q_cur.has_figure
                q_prev.parse_warnings = validate_question_block(q_prev.text)
                del self._items[q_cur.id]
                del self._stream_order[idx]
                merged_ref = {"kind": "question", "id": q_prev.id}

            elif cur.kind == "context" and prev.kind == "context":
                c_prev = self._contexts[prev.id]
                c_cur = self._contexts[cur.id]
                c_prev.content = "\n".join(
                    x for x in (c_prev.content.rstrip(), c_cur.content.lstrip()) if x
                )
                c_prev.version += 1
                c_prev.source_image_ids = _merge_unique(c_prev.source_image_ids, c_cur.source_image_ids)
                c_prev.crops = _merge_unique_crops(c_prev.crops, c_cur.crops)
                c_prev.has_figure = c_prev.has_figure or c_cur.has_figure
                for it in self._items.values():
                    if it.context_id == c_cur.id:
                        it.context_id = c_prev.id
                if self._active_context_id == c_cur.id:
                    self._active_context_id = c_prev.id
                del self._contexts[c_cur.id]
                del self._stream_order[idx]
                merged_ref = {"kind": "context", "id": c_prev.id}

            elif cur.kind == "question" and prev.kind == "context":
                c_prev = self._contexts[prev.id]
                q_cur = self._items[cur.id]
                if q_cur.status == "solving":
                    raise RuntimeError("正在求解中的题目无法合并。")
                c_prev.content = "\n".join(
                    x for x in (c_prev.content.rstrip(), q_cur.text.lstrip()) if x
                )
                c_prev.version += 1
                c_prev.source_image_ids = _merge_unique(c_prev.source_image_ids, q_cur.source_image_ids)
                c_prev.crops = _merge_unique_crops(c_prev.crops, q_cur.crops)
                c_prev.has_figure = c_prev.has_figure or q_cur.has_figure
                del self._items[q_cur.id]
                del self._stream_order[idx]
                merged_ref = {"kind": "context", "id": c_prev.id}

            elif cur.kind == "context" and prev.kind == "question":
                q_prev = self._items[prev.id]
                c_cur = self._contexts[cur.id]
                if q_prev.status == "solving":
                    raise RuntimeError("正在求解中的题目无法合并。")
                q_prev.text = "\n".join(
                    x for x in (q_prev.text.rstrip(), c_cur.content.lstrip()) if x
                )
                q_prev.source_image_ids = _merge_unique(q_prev.source_image_ids, c_cur.source_image_ids)
                q_prev.crops = _merge_unique_crops(q_prev.crops, c_cur.crops)
                q_prev.has_figure = q_prev.has_figure or c_cur.has_figure
                q_prev.parse_warnings = validate_question_block(q_prev.text)
                for it in self._items.values():
                    if it.context_id == c_cur.id:
                        it.context_id = q_prev.context_id
                if self._active_context_id == c_cur.id:
                    self._active_context_id = q_prev.context_id
                del self._contexts[c_cur.id]
                del self._stream_order[idx]
                merged_ref = {"kind": "question", "id": q_prev.id}
            else:
                raise ValueError("不支持的合并类型。")

            self._persist_locked()
        self._emit_snapshot()
        return merged_ref

    def convert_entry_kind(self, kind: str, target_id: str) -> dict[str, Any]:
        """Convert a misclassified question card into a ContextBlock or vice versa in place."""
        with self._lock:
            idx = self._find_stream_index_locked(kind, target_id)
            if kind == "question":
                q = self._items[target_id]
                if q.status == "solving":
                    raise RuntimeError("正在求解中的题目无法转换类型。")
                cid = f"C{self._next_context_num}"
                self._next_context_num += 1
                ctx = ContextBlock(
                    id=cid,
                    title=f"共享材料 {cid}",
                    content=q.text,
                    version=1,
                    source_image_ids=list(q.source_image_ids),
                    has_figure=q.has_figure,
                    crops=list(q.crops),
                )
                del self._items[target_id]
                self._contexts[cid] = ctx
                self._stream_order[idx] = StreamEntry("context", cid)
                self._persist_locked()
                ref = {"kind": "context", "id": cid}
            elif kind == "context":
                ctx = self._contexts[target_id]
                qid = f"Q{self._next_item_num}"
                self._next_item_num += 1
                q = QuestionItem(
                    id=qid,
                    label=extract_question_label(ctx.content),
                    text=ctx.content,
                    context_id=None,
                    source_image_ids=list(ctx.source_image_ids),
                    status="draft",
                    parse_warnings=validate_question_block(ctx.content) if ctx.content.strip() else [],
                    has_figure=ctx.has_figure,
                    crops=list(ctx.crops),
                )
                del self._contexts[target_id]
                for it in self._items.values():
                    if it.context_id == target_id:
                        it.context_id = None
                if self._active_context_id == target_id:
                    self._active_context_id = None
                self._items[qid] = q
                self._stream_order[idx] = StreamEntry("question", qid)
                self._persist_locked()
                ref = {"kind": "question", "id": qid}
            else:
                raise ValueError(f"未知卡片类型: {kind!r}")
        self._emit_snapshot()
        return ref

    def split_item(self, item_id: str, split_offset: int) -> dict[str, Any]:
        """Split a QuestionItem into two consecutive items at character offset."""
        with self._lock:
            idx = self._find_stream_index_locked("question", item_id)
            it = self._items[item_id]
            if it.status == "solving":
                raise RuntimeError("正在求解中的题目无法拆分。")
            if split_offset <= 0 or split_offset >= len(it.text):
                raise ValueError("拆分位置必须在文本内部。")
            left = it.text[:split_offset].strip()
            right = it.text[split_offset:].strip()
            if not left or not right:
                raise ValueError("拆分后两端内容都不能为空。")

            it.text = left
            it.parse_warnings = validate_question_block(left)

            new_id = f"Q{self._next_item_num}"
            self._next_item_num += 1
            new_item = QuestionItem(
                id=new_id,
                label=extract_question_label(right),
                text=right,
                context_id=it.context_id,
                source_image_ids=list(it.source_image_ids),
                status="draft",
                parse_warnings=validate_question_block(right),
            )
            self._items[new_id] = new_item
            self._stream_order.insert(idx + 1, StreamEntry("question", new_id))
            self._persist_locked()
            out = new_item.to_dict(self._contexts)
        self._emit_snapshot()
        return out

    def confirm_item(self, item_id: str) -> dict[str, Any]:
        with self._lock:
            it = self._items.get(item_id)
            if it is None:
                raise KeyError(f"题目不存在: {item_id}")
            if not it.text.strip():
                raise ValueError("题目内容为空，无法送入答题队列。")
            if it.status in ("draft", "error"):
                it.status = "queued"
                it.queue_seq = self._next_queue_seq
                self._next_queue_seq += 1
                self._persist_locked()
                self._solver_cv.notify_all()
            out = it.to_dict(self._contexts)
        self._emit_snapshot()
        return out

    def confirm_batch(self, item_ids: list[str] | None = None) -> list[str]:
        confirmed: list[str] = []
        with self._lock:
            if item_ids is not None:
                candidates = [iid for iid in item_ids if iid in self._items]
            else:
                candidates = [
                    e.id
                    for e in self._stream_order
                    if e.kind == "question" and e.id in self._items
                ]
            for iid in candidates:
                it = self._items[iid]
                if it.status in ("draft", "error") and it.text.strip():
                    it.status = "queued"
                    it.queue_seq = self._next_queue_seq
                    self._next_queue_seq += 1
                    confirmed.append(iid)
            if confirmed:
                self._persist_locked()
                self._solver_cv.notify_all()
        if confirmed:
            self._emit_snapshot()
        return confirmed

    def rerun_item(self, item_id: str) -> dict[str, Any]:
        with self._lock:
            it = self._items.get(item_id)
            if it is None:
                raise KeyError(f"题目不存在: {item_id}")
            if it.status == "solving":
                raise RuntimeError("题目正在求解中。")
            if not it.text.strip():
                raise ValueError("题目内容为空，无法重算。")
            it.status = "queued"
            it.queue_seq = self._next_queue_seq
            self._next_queue_seq += 1
            self._persist_locked()
            self._solver_cv.notify_all()
            out = it.to_dict(self._contexts)
        self._emit_snapshot()
        return out

    def prioritize_item(self, item_id: str) -> dict[str, Any]:
        with self._lock:
            it = self._items.get(item_id)
            if it is None:
                raise KeyError(f"题目不存在: {item_id}")
            if it.status == "draft":
                if not it.text.strip():
                    raise ValueError("题目内容为空。")
                it.status = "queued"
                it.queue_seq = self._next_queue_seq
                self._next_queue_seq += 1
            if it.status == "queued":
                it.priority = self._priority_counter
                self._priority_counter += 1
                self._persist_locked()
                self._solver_cv.notify_all()
            out = it.to_dict(self._contexts)
        self._emit_snapshot()
        return out

    def bind_items_batch(
        self,
        item_ids: list[str],
        context_id: str | None,
        *,
        binding_source: str = "manual",
        restore_active_context_id: str | None = _UNSET,
    ) -> list[str]:
        updated: list[str] = []
        with self._lock:
            if context_id and context_id not in self._contexts:
                raise KeyError(f"共享材料不存在: {context_id}")
            for iid in item_ids:
                it = self._items.get(iid)
                if it is None or it.status == "solving":
                    continue
                it.context_id = context_id or None
                it.binding_source = binding_source
                updated.append(iid)
            if restore_active_context_id is not _UNSET:
                if not restore_active_context_id or restore_active_context_id in self._contexts:
                    self._active_context_id = restore_active_context_id or None
            if updated or restore_active_context_id is not _UNSET:
                self._persist_locked()
        if updated or restore_active_context_id is not _UNSET:
            self._emit_snapshot()
        return updated

    def _find_stream_index_locked(self, kind: str, target_id: str) -> int:
        for idx, entry in enumerate(self._stream_order):
            if entry.kind == kind and entry.id == target_id:
                return idx
        raise KeyError(f"流中未找到 {kind}:{target_id}")

    def _insert_stream_entry_locked(
        self,
        entry: StreamEntry,
        after_entry: tuple[str, str] | None,
    ) -> None:
        if after_entry is not None:
            try:
                idx = self._find_stream_index_locked(after_entry[0], after_entry[1])
                self._stream_order.insert(idx + 1, entry)
                return
            except KeyError:
                pass
        self._stream_order.append(entry)

    # ------------------------------------------------------------------
    # Exports
    # ------------------------------------------------------------------

    def export_answers(self, fmt: str = "md") -> str:
        with self._lock:
            if fmt == "txt":
                return export_answers_text(self._stream_order, self._items, self._contexts)
            return export_answers_markdown(
                self.kb_profile.name, self._stream_order, self._items, self._contexts
            )

    def export_benchmark(self) -> str:
        with self._lock:
            return export_benchmark_jsonl(self._stream_order, self._items, self._contexts)

    # ------------------------------------------------------------------
    # Background workers & phase transitions
    # ------------------------------------------------------------------

    def _ensure_ocr_backend_object_locked(self) -> OCRBackend:
        if self._ocr_backend is not None and self._ocr_backend_kind == self._ocr_backend_name:
            return self._ocr_backend
        if self._ocr_backend is not None:
            try:
                self._ocr_backend.close()
            except Exception:
                pass
        backend = self._ocr_factory(self._ocr_backend_name)
        self._ocr_backend = backend
        self._ocr_backend_kind = self._ocr_backend_name
        return backend

    def _ocr_worker_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._ocr_cv:
                while not self._stop_event.is_set():
                    next_img_id = self._pick_next_ocr_image_locked()
                    if next_img_id is not None:
                        if self._phase == "switching_to_ocr":
                            if self._solving_item_id is not None:
                                self._ocr_cv.wait(timeout=0.3)
                                continue
                            self._phase = "ocr_running"
                            self._phase_message = f"正在切回 {self._ocr_backend_name.upper()} 执行 OCR..."
                            break
                        if self._phase == "ocr_running":
                            break
                        if self._phase == "solving" and self._ocr_backend_name == "cpu":
                            break
                    self._ocr_cv.wait(timeout=0.5)

                if self._stop_event.is_set():
                    return

                img = self._images[next_img_id]
                img.status = "ocr_running"
                img.error = ""
                img_path = self.store.resolve_image_path(img.stored_path)
                backend = self._ensure_ocr_backend_object_locked()
                service_name = backend.service_name
                self._persist_locked()

            self._emit_snapshot()

            # Ensure OCR service is running if configured (outside lock).
            try:
                if service_name and self.service_manager.has_service(service_name):
                    self.service_manager.switch_to(service_name)
                draft = backend.recognize(img_path, image_id=next_img_id)
            except (ServiceError, OcrError, Exception) as exc:
                with self._lock:
                    if next_img_id in self._images:
                        self._images[next_img_id].status = "error"
                        self._images[next_img_id].error = str(exc)
                    if isinstance(exc, ServiceError):
                        self._phase = "error"
                        self._phase_error = str(exc)
                        self._phase_message = "OCR 服务启动失败"
                    elif self._phase == "ocr_running" and self._pick_next_ocr_image_locked() is None:
                        self._phase = "idle"
                        self._phase_error = str(exc)
                        self._phase_message = "OCR 队列已结束（含失败图片，可重试或手动启动推理）"
                    self._persist_locked()
                self._emit_snapshot()
                continue

            self.store.save_ocr_draft(draft)
            should_auto_switch = False
            with self._lock:
                if next_img_id in self._images:
                    cur_img = self._images[next_img_id]
                    cur_img.status = "done"
                    cur_img.warnings = list(draft.warnings)
                    cur_img.backend = draft.backend
                    cur_img.parser = draft.parser
                    self._ingest_page_draft_locked(draft)

                has_more_ocr = self._pick_next_ocr_image_locked() is not None
                if not has_more_ocr and self._phase == "ocr_running":
                    if self.exam_cfg.auto_switch_after_ocr:
                        self._phase = "switching_to_solver"
                        self._phase_message = "全部图片 OCR 完成，正在自动切换并预热纯文本推理后端..."
                        self._phase_error = ""
                        should_auto_switch = True
                    else:
                        self._phase = "idle"
                        self._phase_message = "全部图片 OCR 完成，可手动启动推理。"
                self._persist_locked()

            self._emit_snapshot()

            if should_auto_switch:
                self._run_transition_to_solver()

    def _pick_next_ocr_image_locked(self) -> str | None:
        for iid in self._image_order:
            if self._images[iid].status == "queued_ocr":
                return iid
        return None

    def _ingest_page_draft_locked(self, draft: PageDraft) -> None:
        for blk_idx, blk in enumerate(draft.blocks):
            if blk.kind == "context":
                cid = f"C{self._next_context_num}"
                self._next_context_num += 1
                title = blk.label.strip() if blk.label.strip() else (
                    "考生须知" if blk.is_global else f"共享材料 {cid}"
                )
                s_range = list(blk.scope_range) if blk.scope_range is not None else None
                s_cnt = blk.scope_count
                if s_range is None or s_cnt is None:
                    inf_range, inf_cnt = extract_context_scope(f"{title}\n{blk.text}")
                    if s_range is None and inf_range is not None:
                        s_range = list(inf_range)
                    if s_cnt is None and inf_cnt is not None:
                        s_cnt = inf_cnt
                ctx = ContextBlock(
                    id=cid,
                    title=title,
                    content=blk.text,
                    version=1,
                    source_image_ids=[draft.image_id],
                    scope_range=s_range,
                    scope_count=s_cnt,
                    is_global=bool(blk.is_global),
                    has_figure=bool(blk.has_figure),
                )
                self._contexts[cid] = ctx
                self._stream_order.append(StreamEntry("context", cid))
                if not ctx.is_global:
                    self._active_context_id = cid
            else:
                # Auto-stitch exact alphabetical cross-page option continuations (e.g. page N ends with A/B,
                # page N+1 starts with C/D) into the trailing draft question card.
                if blk_idx == 0 and not blk.label.strip() and self._stream_order:
                    lead_opt = _leading_option_letter(blk.text)
                    last_entry = self._stream_order[-1]
                    if lead_opt and lead_opt != "A" and last_entry.kind == "question":
                        prev_q = self._items.get(last_entry.id)
                        if prev_q is not None and prev_q.status == "draft":
                            prev_opts = _trailing_option_letters(prev_q.text)
                            expected_next = (
                                "ABCDEFGH"[len(prev_opts)]
                                if prev_opts and len(prev_opts) < 8
                                else ""
                            )
                            if expected_next and lead_opt == expected_next:
                                prev_q.text = "\n".join(
                                    x for x in (prev_q.text.rstrip(), blk.text.lstrip()) if x
                                )
                                prev_q.source_image_ids = _merge_unique(
                                    prev_q.source_image_ids, [draft.image_id]
                                )
                                prev_q.parse_warnings = validate_question_block(prev_q.text)
                                continue

                qid = f"Q{self._next_item_num}"
                self._next_item_num += 1
                label = blk.label.strip() or extract_question_label(blk.text)
                bound_ctx_id, binding_source = self._resolve_initial_binding_locked(
                    label=label,
                    uses_context=blk.uses_context,
                    breaks_context=blk.breaks_context,
                )
                item = QuestionItem(
                    id=qid,
                    label=label,
                    text=blk.text,
                    context_id=bound_ctx_id,
                    binding_source=binding_source,
                    source_image_ids=[draft.image_id],
                    status="draft",
                    parse_warnings=list(blk.warnings),
                    has_figure=bool(blk.has_figure),
                )
                self._items[qid] = item
                self._stream_order.append(StreamEntry("question", qid))

    def _resolve_initial_binding_locked(
        self,
        *,
        label: str,
        uses_context: str,
        breaks_context: bool,
    ) -> tuple[str | None, str]:
        """Determine pre-binding for an ingested question using section breaks, scope range/count, and VLM hints."""
        if breaks_context or uses_context == "none":
            self._active_context_id = None
            return None, ("vlm" if uses_context == "none" else "scope")

        active_id = self._active_context_id
        if not active_id or active_id not in self._contexts:
            return None, "auto"

        ctx = self._contexts[active_id]
        if ctx.scope_range and len(ctx.scope_range) == 2:
            start_num, end_num = ctx.scope_range
            q_num = extract_numeric_label(label)
            if q_num is not None:
                if q_num > end_num:
                    self._active_context_id = None
                    return None, "scope"
                if start_num <= q_num <= end_num:
                    return ctx.id, "scope"

        if ctx.scope_count is not None and ctx.scope_count >= 1:
            bound_already = sum(1 for it in self._items.values() if it.context_id == ctx.id)
            if bound_already >= ctx.scope_count:
                self._active_context_id = None
                return None, "scope"
            return ctx.id, "scope"

        if uses_context in ("current", "previous"):
            return ctx.id, "vlm"
        return ctx.id, "auto"

    def _resolve_vision_service_name(self) -> str:
        cand = self.exam_cfg.solver_vlm_service
        if cand and self.service_manager.has_service(cand):
            return cand
        with self._lock:
            if self._ocr_backend is not None and self._ocr_backend.service_name:
                if self.service_manager.has_service(self._ocr_backend.service_name):
                    return self._ocr_backend.service_name
        return ""

    def _session_has_any_crops_locked(self) -> bool:
        return any(ctx.crops for ctx in self._contexts.values()) or any(
            it.crops for it in self._items.values()
        )

    def _desired_solver_service_locked(self, *, needs_vision: bool) -> str:
        text_svc = self.exam_cfg.solver_service
        vision_svc = self._resolve_vision_service_name()
        mode = self._solver_vision_mode
        if mode == "always":
            return vision_svc or text_svc
        if mode == "off":
            return text_svc
        # auto mode
        if needs_vision and vision_svc:
            return vision_svc
        # Avoid needless restarts if vision service is already warm & active.
        if self._active_solver_service and self._active_solver_service == vision_svc:
            return vision_svc
        return text_svc or vision_svc

    def _run_transition_to_solver(self) -> None:
        """Stop conflicting GPU OCR service, start text or vision solver service, and warm up TomeSolver."""
        try:
            with self._lock:
                initial_needs_vision = self._session_has_any_crops_locked()
                target_svc = self._desired_solver_service_locked(needs_vision=initial_needs_vision)
                ocr_svc = self._ocr_backend.service_name if self._ocr_backend is not None else ""
                ocr_excl = self._ocr_backend.exclusive_gpu if self._ocr_backend is not None else False
            if ocr_svc and ocr_excl and ocr_svc != target_svc and self.service_manager.has_service(ocr_svc):
                self.service_manager.stop_service(ocr_svc)

            if target_svc and self.service_manager.has_service(target_svc):
                self.service_manager.switch_to(target_svc)
                with self._lock:
                    self._active_solver_service = target_svc

            # Warm up KB + Embedding + LLM client once so first confirmed question starts immediately.
            with self._lock:
                need_solver = self._solver is None
            if need_solver:
                solver, close_fn = self._solver_factory()
                with self._lock:
                    self._solver = solver
                    self._solver_close = close_fn
                    self._solver_ready = True

            with self._lock:
                self._solver_ready = True
                if self._phase == "switching_to_solver":
                    self._phase = "solving"
                    svc_label = (
                        f"（当前服务: {self._active_solver_service}）"
                        if self._active_solver_service
                        else ""
                    )
                    self._phase_message = f"推理后端与知识库已就绪{svc_label}，自动逐题消费已确认队列。"
                    self._phase_error = ""
                self._persist_locked()
                self._solver_cv.notify_all()
        except Exception as exc:
            with self._lock:
                self._phase = "error"
                self._phase_error = str(exc)
                self._phase_message = "切换推理后端失败，请检查配置或日志后重试。"
                self._persist_locked()
        self._emit_snapshot()

    def _pick_next_queued_item_locked(self) -> str | None:
        queued = [
            it
            for it in self._items.values()
            if it.status == "queued"
        ]
        if not queued:
            return None
        vision_svc = self._resolve_vision_service_name()
        vision_active = bool(vision_svc and self._active_solver_service == vision_svc)
        # Highest explicit user priority first; when vision service is already running,
        # batch vision items ahead of text items to minimize future swaps, otherwise pure FIFO.
        queued.sort(
            key=lambda it: (
                -it.priority,
                0 if (vision_active and it.needs_vision(self._contexts)) else 1,
                it.queue_seq,
            )
        )
        return queued[0].id

    def _solver_worker_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._solver_cv:
                while not self._stop_event.is_set():
                    if self._phase == "solving" and self._solver is not None:
                        next_qid = self._pick_next_queued_item_locked()
                        if next_qid is not None:
                            break
                    self._solver_cv.wait(timeout=0.5)

                if self._stop_event.is_set():
                    return

                item = self._items[next_qid]
                item.status = "solving"
                self._solving_item_id = next_qid
                self._live_stream_text = ""
                self._live_tool_calls = []

                ctx_id_snapshot = item.context_id
                ctx_ver_snapshot = (
                    self._contexts[ctx_id_snapshot].version
                    if (ctx_id_snapshot and ctx_id_snapshot in self._contexts)
                    else None
                )
                eff_crops = item.effective_crops(self._contexts)
                crop_ids_snapshot = [c.id for c in eff_crops]
                crop_paths: list[Path] = []
                for c in eff_crops:
                    try:
                        p = self.store.resolve_image_path(c.stored_path)
                        if p.is_file():
                            crop_paths.append(p)
                    except Exception:
                        pass
                item_needs_vision = bool(crop_paths)
                vision_mode = self._solver_vision_mode
                target_svc = self._desired_solver_service_locked(needs_vision=item_needs_vision)
                current_svc = self._active_solver_service
                composed_prompt = compose_question_prompt(item, self._contexts, self._stream_order)
                solver = self._solver
                stream_enabled = getattr(self, "_stream_solve", True)
                self._persist_locked()

            self._emit_snapshot()

            def _on_event(ev: dict[str, Any]) -> None:
                kind = ev.get("event")
                if kind == "delta" and ev.get("type") == "content":
                    chunk = str(ev.get("text") or "")
                    if chunk:
                        with self._lock:
                            self._live_stream_text += chunk
                        self._broadcast(
                            {
                                "event": "solve_delta",
                                "item_id": next_qid,
                                "type": "content",
                                "text": chunk,
                            }
                        )
                elif kind == "tool_call":
                    with self._lock:
                        self._live_tool_calls.append(dict(ev))
                    self._broadcast(
                        {
                            "event": "solve_tool_call",
                            "item_id": next_qid,
                            "tool": dict(ev),
                        }
                    )
                elif kind in ("stage", "budget_wrapup"):
                    self._broadcast({"event": "solve_stage", "item_id": next_qid, **ev})

            try:
                with self._inference_lock:
                    if target_svc and target_svc != current_svc and self.service_manager.has_service(target_svc):
                        with self._lock:
                            self._phase_message = (
                                f"题面含附图，正在自动切换至多模态服务 {target_svc}..."
                                if item_needs_vision
                                else f"正在切换至推理服务 {target_svc}..."
                            )
                        self._emit_snapshot()
                        self.service_manager.switch_to(target_svc)
                        with self._lock:
                            self._active_solver_service = target_svc
                            self._phase_message = f"正在使用 {target_svc} 逐题推理..."
                        self._emit_snapshot()

                    send_images = crop_paths if (item_needs_vision and vision_mode != "off") else []
                    solve_kwargs: dict[str, Any] = {
                        "stream": stream_enabled,
                        "on_event": _on_event,
                    }
                    if send_images:
                        solve_kwargs["images"] = send_images
                    res = solver.solve(composed_prompt, **solve_kwargs)

                warn_text = res.warning
                if item_needs_vision and vision_mode == "off":
                    note = "当前视觉求解模式为关闭（off），本题附图未发送给模型"
                    warn_text = f"{warn_text}；{note}" if warn_text else note
                record = QuestionResultRecord(
                    pick=res.pick,
                    answer=res.answer,
                    reasoning=res.reasoning,
                    warning=warn_text,
                    error=res.error,
                    elapsed_sec=res.elapsed_sec,
                    tool_rounds=res.tool_rounds,
                    tool_calls=[tc.to_dict() for tc in res.tool_calls],
                    sources=res.all_sources(),
                    usage=res.usage.to_dict(),
                    wrapup_reason=res.wrapup_reason,
                    calculator_exposed=res.calculator_exposed,
                    used_vision=bool(send_images),
                )
                status_after = "done"
            except Exception as exc:
                record = QuestionResultRecord(error=f"{type(exc).__name__}: {exc}")
                status_after = "error"

            with self._lock:
                cur_item = self._items.get(next_qid)
                if cur_item is not None:
                    cur_item.status = status_after
                    cur_item.result = record
                    if status_after == "done":
                        cur_item.solved_context_id = ctx_id_snapshot
                        cur_item.solved_context_version = ctx_ver_snapshot
                        cur_item.solved_crop_ids = crop_ids_snapshot
                self._solving_item_id = None
                self._live_stream_text = ""
                self._live_tool_calls = []
                self._persist_locked()
                self.store.append_result(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "item_id": next_qid,
                        "status": status_after,
                        "context_id": ctx_id_snapshot,
                        "context_version": ctx_ver_snapshot,
                        "crop_ids": crop_ids_snapshot,
                        "used_vision": record.used_vision,
                        "result": record.to_dict(),
                    }
                )
                # Wake OCR thread in case user requested switching back to VLM OCR.
                self._ocr_cv.notify_all()

            self._emit_snapshot()

    def close(self) -> None:
        self._stop_event.set()
        with self._lock:
            self._ocr_cv.notify_all()
            self._solver_cv.notify_all()
        self._ocr_thread.join(timeout=3.0)
        self._solver_thread.join(timeout=3.0)
        with self._lock:
            for b in (self._ocr_backend, self._vlm_crop_backend):
                if b is not None:
                    try:
                        b.close()
                    except Exception:
                        pass
            self._ocr_backend = None
            self._vlm_crop_backend = None
            if self._solver_close is not None:
                try:
                    self._solver_close()
                except Exception:
                    pass
                self._solver_close = None
                self._solver = None
                self._solver_ready = False
        self.service_manager.stop_all_managed()

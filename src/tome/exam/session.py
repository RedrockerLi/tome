"""Thread-safe streaming exam pipeline coordinator (`ExamSession`)."""

from __future__ import annotations

import queue
import threading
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
from tome.ocr import OCRBackend, PageDraft, create_ocr_backend
from tome.services import ServiceManager, ServiceStatus

from .exporter import (
    export_answers_markdown,
    export_answers_text,
    export_benchmark_jsonl,
)
from .models import ContextBlock, ExamImage, QuestionItem, StreamEntry
from .scheduler import ExamScheduler
from .settings_bridge import SettingsBridge
from .stitcher import UNSET as _UNSET
from .stitcher import StreamStitcher
from .store import ExamStore, create_session_dir


class ExamSession:
    """Coordinator/facade for image upload, OCR stitching, stream review, service swap, solving, and settings."""

    def __init__(
        self,
        *,
        kb_profile: KBProfile,
        store: ExamStore,
        exam_cfg: ExamConfig,
        ocr_backend_name: str = "vlm",
        ocr_factory: Callable[[str], OCRBackend],
        solver_factory: Callable[[], tuple[Any, ...]],
        service_manager: ServiceManager,
        llm_profile_name: str = "",
        llm_model: str = "",
        solver_text_service: str = "",
        vision_service: str = "",
        resumed: bool = False,
        stream_solve: bool = True,
        global_cfg: GlobalConfig | None = None,
        embedding_profile_override: str | None = None,
    ) -> None:
        self.kb_profile = kb_profile
        self.store = store
        self.exam_cfg = exam_cfg
        self.global_cfg = global_cfg
        self._embedding_profile_override = embedding_profile_override
        self.llm_profile_name = llm_profile_name
        self.llm_model = llm_model
        self._solver_text_service = str(solver_text_service or "").strip()
        self._vision_service = str(vision_service or "").strip()
        self._stream_solve = bool(stream_solve)

        self._ocr_factory = ocr_factory
        self._solver_factory = solver_factory
        self.service_manager = service_manager

        self._lock = threading.RLock()
        self._inference_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._closed = False
        self._ocr_cv = threading.Condition(self._lock)
        self._solver_cv = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._ocr_thread: threading.Thread | None = None
        self._solver_thread: threading.Thread | None = None
        self._transition_thread: threading.Thread | None = None

        self._phase: str = "idle"
        self._phase_message: str = ""
        self._phase_error: str = ""
        self._ocr_backend_name: str = ocr_backend_name
        self._ocr_backend: OCRBackend | None = None
        self._ocr_backend_kind: str = ""
        self._vlm_crop_backend: OCRBackend | None = None
        self._ocr_reload_pending: bool = False
        self._vlm_crop_reload_pending: bool = False
        self._solver: Any = None
        self._vision_solver: Any = None
        self._solver_close: Callable[[], None] | None = None
        self._solver_ready: bool = False
        self._solver_reload_pending: bool = False
        self._active_solver_service: str = ""

        self._images: dict[str, ExamImage] = {}
        self._image_order: list[str] = []
        self._contexts: dict[str, ContextBlock] = {}
        self._items: dict[str, QuestionItem] = {}
        self._stream_order: list[StreamEntry] = []
        self._active_context_id: str | None = None

        self._next_image_num = 1
        self._next_pdf_num = 1
        self._next_crop_num = 1
        self._next_context_num = 1
        self._next_item_num = 1
        self._next_queue_seq = 1
        self._priority_counter = 1

        self._solving_item_id: str | None = None
        self._live_stream_text: str = ""
        self._live_reasoning_text: str = ""
        self._live_tool_calls: list[dict[str, Any]] = []

        self._subscribers: list[queue.Queue[dict[str, Any]]] = []
        self._sub_lock = threading.Lock()

        self._stitcher = StreamStitcher(self)
        self._scheduler = ExamScheduler(self)
        self._settings_bridge = SettingsBridge(self)

        if resumed:
            self._load_persisted_state()
            self.store.append_event(
                "session_resumed",
                kb_name=self.kb_profile.name,
                ocr_backend=self._ocr_backend_name,
                images_count=len(self._images),
                items_count=len(self._items),
                contexts_count=len(self._contexts),
            )
        else:
            self._persist_locked()
            self.store.append_event(
                "session_started",
                kb_name=self.kb_profile.name,
                llm_profile=self.llm_profile_name,
                llm_model=self.llm_model,
                ocr_backend=self._ocr_backend_name,
            )

        self._scheduler.start_workers()

    @classmethod
    def from_config(
        cls,
        *,
        global_cfg: GlobalConfig,
        kb_profile: KBProfile,
        llm_profile_name: str | None = None,
        ocr_backend_override: str | None = None,
        embedding_profile_override: str | None = None,
        resume_dir: Path | None = None,
        stream_solve: bool = True,
    ) -> ExamSession:
        llm_prof: LLMProfileConfig = resolve_llm_profile(global_cfg, llm_profile_name, role="solver_text")
        vision_prof: LLMProfileConfig = resolve_llm_profile(global_cfg, role="vision")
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
            cur_gcfg = (
                session_ref[0].global_cfg
                if (session_ref and session_ref[0].global_cfg is not None)
                else global_cfg
            )
            cur_kb = session_ref[0].kb_profile if session_ref else kb_profile
            return create_ocr_backend(cur_gcfg, cur_kb, backend_override=kind)

        def _solver_factory() -> tuple[TomeSolver, TomeSolver, Callable[[], None]]:
            cur_gcfg = (
                session_ref[0].global_cfg
                if (session_ref and session_ref[0].global_cfg is not None)
                else global_cfg
            )
            cur_kb = session_ref[0].kb_profile if session_ref else kb_profile
            cur_llm_name = session_ref[0].llm_profile_name if session_ref else llm_prof.name
            cur_emb_override = (
                session_ref[0]._embedding_profile_override if session_ref else embedding_profile_override
            )
            cur_text_prof = resolve_llm_profile(cur_gcfg, cur_llm_name or None, role="solver_text")
            cur_vision_prof = resolve_llm_profile(cur_gcfg, role="vision")

            kb_store = KnowledgeStore(cur_kb.index_dir)
            emb_backend = create_embedding_backend(
                cur_gcfg,
                profile_name=cur_emb_override,
                service_manager=svc_manager,
            )
            text_client = OpenAICompatClient(cur_text_prof)
            retriever = HybridRetriever(cur_kb, kb_store, emb_backend)
            text_solver = TomeSolver(
                cur_kb,
                retriever,
                text_client,
                tools_cfg=cur_kb.tools,
            )

            close_objs: list[Any] = [text_client, emb_backend, kb_store]
            if cur_vision_prof.name != cur_text_prof.name:
                vision_client = OpenAICompatClient(cur_vision_prof)
                vision_solver = TomeSolver(
                    cur_kb,
                    retriever,
                    vision_client,
                    tools_cfg=cur_kb.tools,
                )
                close_objs.insert(0, vision_client)
            else:
                vision_solver = text_solver

            def _close() -> None:
                for obj in close_objs:
                    try:
                        obj.close()
                    except Exception:
                        pass

            return text_solver, vision_solver, _close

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
            solver_text_service=llm_prof.service,
            vision_service=vision_prof.service,
            resumed=resumed,
            stream_solve=stream_solve,
            global_cfg=global_cfg,
            embedding_profile_override=embedding_profile_override,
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
            "active_context_id": self._active_context_id,
            "counters": {
                "image": self._next_image_num,
                "pdf": self._next_pdf_num,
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
        self._stitcher.refresh_question_review_locked()
        self.store.save_state(self._serialize_state_locked())

    def _load_persisted_state(self) -> None:
        data = self.store.load_state()
        if not data:
            return
        with self._lock:
            if data.get("ocr_backend") in ("vlm", "cpu"):
                self._ocr_backend_name = str(data["ocr_backend"])
            self._active_context_id = data.get("active_context_id") or None
            counters = data.get("counters") or {}
            self._next_image_num = max(1, int(counters.get("image", 1)))
            self._next_pdf_num = max(1, int(counters.get("pdf", 1)))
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

            risk_summary = {
                "needs_review": sum(1 for x in items.values() if x.get("needs_review")),
                "high": sum(
                    1
                    for x in items.values()
                    if x.get("needs_review") and x.get("risk_level") == "high"
                ),
                "medium": sum(
                    1
                    for x in items.values()
                    if x.get("needs_review") and x.get("risk_level") == "medium"
                ),
            }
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
                "items_risk": risk_summary["needs_review"],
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
                "solver_reload_pending": self._solver_reload_pending,
                "stream_solve": self._stream_solve,
                "active_solver_service": self._active_solver_service,
                "has_vision_service": bool(self._scheduler.resolve_vision_service_name()),
                "ocr_backend": self._ocr_backend_name,
                "auto_switch_after_ocr": self.exam_cfg.auto_switch_after_ocr,
                "active_context_id": self._active_context_id,
                "solving_item_id": self._solving_item_id,
                "live_stream_text": self._live_stream_text,
                "live_reasoning_text": self._live_reasoning_text,
                "live_tool_calls": list(self._live_tool_calls),
                "counts": counts,
                "risk_summary": risk_summary,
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
    # Settings & service orchestration facade
    # ------------------------------------------------------------------

    def get_settings(self) -> dict[str, Any]:
        return self._settings_bridge.get_settings()

    def update_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._settings_bridge.update_settings(payload)

    def get_service_log_tail(self, name: str, *, lines: int = 80) -> str:
        return self._scheduler.get_service_log_tail(name, lines=lines)

    def get_event_log_tail(self, *, lines: int = 150) -> list[dict[str, Any]]:
        return self.store.read_events_tail(limit=lines)

    def control_service(self, service_name: str, action: str) -> dict[str, Any]:
        return self._scheduler.control_service(service_name, action)

    def _reload_solver_if_pending(self, *, non_blocking: bool = False) -> bool:
        return self._scheduler.reload_solver_if_pending(non_blocking=non_blocking)

    # ------------------------------------------------------------------
    # Image upload, ordering, OCR & phase transitions facade
    # ------------------------------------------------------------------

    def get_max_image_side(self) -> int:
        if self.global_cfg is not None:
            raw = (self.global_cfg.ocr or {}).get("max_image_side", 2048)
            try:
                return max(512, int(raw))
            except (TypeError, ValueError):
                return 2048
        return 2048

    def set_ocr_backend(self, backend_name: str) -> dict[str, Any]:
        return self._scheduler.set_ocr_backend(backend_name)

    def add_images(
        self,
        files: list[tuple[str, bytes]],
        *,
        pdf_password: str | None = None,
        pdf_passwords: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        return self._stitcher.add_images(
            files,
            pdf_password=pdf_password,
            pdf_passwords=pdf_passwords,
        )

    def reorder_images(self, ordered_ids: list[str]) -> list[dict[str, Any]]:
        return self._stitcher.reorder_images(ordered_ids)

    def remove_image(self, image_id: str) -> None:
        self._stitcher.remove_image(image_id)

    def rotate_image(self, image_id: str, angle: int) -> dict[str, Any]:
        return self._stitcher.rotate_image(image_id, angle)

    def reocr_image(self, image_id: str, *, backend: str | None = None) -> dict[str, Any]:
        return self._scheduler.reocr_image(image_id, backend=backend)

    def get_image_path(self, image_id: str) -> Path:
        return self._stitcher.get_image_path(image_id)

    def start_ocr_batch(self, *, image_ids: list[str] | None = None) -> dict[str, Any]:
        return self._scheduler.start_ocr_batch(image_ids=image_ids)

    def trigger_switch_to_solver(self) -> dict[str, Any]:
        return self._scheduler.trigger_switch_to_solver()

    def trigger_switch_to_ocr(self) -> dict[str, Any]:
        return self._scheduler.trigger_switch_to_ocr()

    # ------------------------------------------------------------------
    # Continuous review stream & crop editing facade
    # ------------------------------------------------------------------

    def create_context(
        self,
        *,
        content: str = "",
        title: str = "",
        is_global: bool = False,
        after_entry: tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        return self._stitcher.create_context(
            content=content,
            title=title,
            is_global=is_global,
            after_entry=after_entry,
        )

    def update_context(
        self,
        context_id: str,
        *,
        content: str | None = None,
        title: str | None = None,
        is_global: bool | None = None,
    ) -> dict[str, Any]:
        return self._stitcher.update_context(
            context_id,
            content=content,
            title=title,
            is_global=is_global,
        )

    def delete_context(self, context_id: str) -> None:
        self._stitcher.delete_context(context_id)

    def rerun_context_items(self, context_id: str, *, only_stale: bool = True) -> list[str]:
        return self._scheduler.rerun_context_items(context_id, only_stale=only_stale)

    def create_item(
        self,
        *,
        text: str = "",
        context_id: str | None = None,
        label: str = "",
        after_entry: tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        return self._stitcher.create_item(
            text=text,
            context_id=context_id,
            label=label,
            after_entry=after_entry,
        )

    def update_item(
        self,
        item_id: str,
        *,
        text: str | None = None,
        context_id: str | None = _UNSET,
        label: str | None = None,
        cascade_context: bool = False,
    ) -> dict[str, Any]:
        return self._stitcher.update_item(
            item_id,
            text=text,
            context_id=context_id,
            label=label,
            cascade_context=cascade_context,
        )

    def set_item_context(
        self,
        item_id: str,
        context_id: str | None,
        *,
        cascade: bool = True,
    ) -> dict[str, Any]:
        return self._stitcher.set_item_context(item_id, context_id, cascade=cascade)

    def bind_items_batch(
        self,
        item_ids: list[str],
        context_id: str | None,
        *,
        binding_source: str = "manual",
        restore_active_context_id: str | None = _UNSET,
    ) -> list[str]:
        return self._stitcher.bind_items_batch(
            item_ids,
            context_id,
            binding_source=binding_source,
            restore_active_context_id=restore_active_context_id,
        )

    def delete_item(self, item_id: str) -> None:
        self._stitcher.delete_item(item_id)

    def get_crop_path(self, crop_id: str) -> Path:
        return self._stitcher.get_crop_path(crop_id)

    def attach_crop(
        self,
        source_image_id: str,
        bbox: Sequence[float],
        *,
        target_kind: str,
        target_id: str,
        label: str = "",
    ) -> dict[str, Any]:
        return self._stitcher.attach_crop(
            source_image_id,
            bbox,
            target_kind=target_kind,
            target_id=target_id,
            label=label,
        )

    def delete_crop(self, target_kind: str, target_id: str, crop_id: str) -> None:
        self._stitcher.delete_crop(target_kind, target_id, crop_id)

    def create_context_from_crop(
        self,
        source_image_id: str,
        bbox: Sequence[float],
        *,
        title: str = "",
        content: str = "",
        after_entry: tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        return self._stitcher.create_context_from_crop(
            source_image_id,
            bbox,
            title=title,
            content=content,
            after_entry=after_entry,
        )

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
        return self._scheduler.ocr_crop_region(
            source_image_id,
            bbox,
            target_kind=target_kind,
            target_id=target_id,
            mode=mode,
            attach_crop=attach_crop,
            label=label,
            after_entry=after_entry,
        )

    def merge_with_previous(self, kind: str, target_id: str) -> dict[str, Any]:
        return self._stitcher.merge_with_previous(kind, target_id)

    def convert_entry_kind(self, kind: str, target_id: str) -> dict[str, Any]:
        return self._stitcher.convert_entry_kind(kind, target_id)

    def split_entry(self, kind: str, entry_id: str, split_offset: int) -> dict[str, Any]:
        return self._stitcher.split_entry(kind, entry_id, split_offset)

    def split_item(self, item_id: str, split_offset: int) -> dict[str, Any]:
        return self._stitcher.split_item(item_id, split_offset)

    def confirm_item(self, item_id: str) -> dict[str, Any]:
        return self._scheduler.confirm_item(item_id)

    def confirm_through(self, item_id: str) -> tuple[dict[str, Any], list[str]]:
        return self._scheduler.confirm_through(item_id)

    def confirm_batch(self, item_ids: list[str] | None = None) -> list[str]:
        return self._scheduler.confirm_batch(item_ids)

    def rerun_item(self, item_id: str) -> dict[str, Any]:
        return self._scheduler.rerun_item(item_id)

    def prioritize_item(self, item_id: str) -> dict[str, Any]:
        return self._scheduler.prioritize_item(item_id)

    def _ingest_page_draft_locked(self, draft: PageDraft) -> None:
        self._stitcher.ingest_page_draft_locked(draft)

    # ------------------------------------------------------------------
    # Exports & shutdown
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

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._scheduler.close()
            self._closed = True

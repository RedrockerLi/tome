"""Solve queue, priority scheduling, VLM/LLM mutual-exclusion service orchestration, and worker loops."""

from __future__ import annotations

import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

from tome.ocr import (
    OCRBackend,
    OcrError,
    PageDraft,
    extract_pdf_page_draft,
    split_pages_text,
)
from tome.services import ServiceError

_RULE_STREAM_PARSERS = frozenset({"pymupdf_rules", "rapidocr_rules", "vlm_fallback_rules"})
_WORKER_INITIAL_SHUTDOWN_SEC = 3.0
_WORKER_FINAL_SHUTDOWN_SEC = 3.0

from .exporter import compose_question_prompt
from .models import ExamImage, QuestionItem, QuestionResultRecord
from .risk import assess_question_risk, extract_solve_diagnostics

if TYPE_CHECKING:
    from .session import ExamSession


def _clear_item_risk_locked(item: QuestionItem) -> None:
    """Reset persisted risk telemetry before re-queuing or re-solving an item."""
    item.needs_review = False
    item.risk_level = "none"
    item.risk_score = 0
    item.risk_flags = []
    item.solve_diagnostics = None


class ExamScheduler:
    """Orchestrates OCR/solver workers, priority queueing, VLM/LLM GPU service swaps, and crop VLM OCR."""

    def __init__(self, session: ExamSession) -> None:
        self._session = session

    # ------------------------------------------------------------------
    # Worker thread lifecycle
    # ------------------------------------------------------------------

    def start_workers(self) -> None:
        s = self._session
        s._ocr_thread = threading.Thread(
            target=self.ocr_worker_loop,
            name="tome-exam-ocr",
            daemon=True,
        )
        s._solver_thread = threading.Thread(
            target=self.solver_worker_loop,
            name="tome-exam-solver",
            daemon=True,
        )
        try:
            s._ocr_thread.start()
            s._solver_thread.start()
        except Exception:
            try:
                self.close()
            except Exception:
                pass
            raise

    @staticmethod
    def _close_quietly(close_fn: Callable[[], None] | None) -> None:
        if close_fn is None:
            return
        try:
            close_fn()
        except Exception:
            pass

    def _tracked_threads(self) -> list[threading.Thread]:
        s = self._session
        threads: list[threading.Thread] = []
        for thread in (s._ocr_thread, s._solver_thread, s._transition_thread):
            if (
                thread is not None
                and thread.ident is not None
                and thread is not threading.current_thread()
                and thread not in threads
            ):
                threads.append(thread)
        return threads

    def _join_tracked_threads(self, deadline: float) -> bool:
        threads = self._tracked_threads()
        for thread in threads:
            if not thread.is_alive():
                continue
            remaining = deadline - time.monotonic()
            if remaining > 0:
                thread.join(timeout=remaining)
        return not any(thread.is_alive() for thread in threads)

    def close(self) -> None:
        s = self._session
        s._stop_event.set()
        if s._lock.acquire(timeout=0.5):
            try:
                s._ocr_cv.notify_all()
                s._solver_cv.notify_all()
            finally:
                s._lock.release()

        all_exited = self._join_tracked_threads(
            time.monotonic() + _WORKER_INITIAL_SHUTDOWN_SEC
        )
        s.service_manager.stop_all_managed()
        if not all_exited:
            all_exited = self._join_tracked_threads(
                time.monotonic() + _WORKER_FINAL_SHUTDOWN_SEC
            )

        if not all_exited:
            alive = [thread.name for thread in self._tracked_threads() if thread.is_alive()]
            print(
                "[exam] warning: shutdown timed out; leaving in-process resources "
                f"for active worker(s): {', '.join(alive)}",
                file=sys.stderr,
                flush=True,
            )
            return

        with s._lock:
            for backend in (s._ocr_backend, s._vlm_crop_backend):
                if backend is not None:
                    self._close_quietly(backend.close)
            s._ocr_backend = None
            s._vlm_crop_backend = None
            if s._solver_close is not None:
                self._close_quietly(s._solver_close)
                s._solver_close = None
                s._solver = None
                s._solver_ready = False

    # ------------------------------------------------------------------
    # OCR backend selection & phase switching
    # ------------------------------------------------------------------

    def set_ocr_backend(self, backend_name: str) -> dict[str, Any]:
        s = self._session
        name = str(backend_name or "").strip().lower()
        if name not in ("vlm", "cpu"):
            raise ValueError(f"不支持的 OCR 后端: {backend_name!r}")
        with s._lock:
            if s._phase == "ocr_running":
                raise RuntimeError("OCR 正在运行中，请等待本批结束后再切换引擎。")
            s._ocr_backend_name = name
            s._persist_locked()
        s._emit_snapshot()
        return s.snapshot()

    def _effective_ocr_backend_locked(self, img: ExamImage) -> str:
        s = self._session
        pending = (img.pending_ocr_backend or "").strip().lower()
        return pending if pending in ("cpu", "vlm") else s._ocr_backend_name

    def _needs_ocr_backend_locked(self, img: ExamImage) -> bool:
        if img.force_image_ocr:
            return True
        if (
            img.source_kind == "pdf_page"
            and bool(img.pdf_path)
            and img.pdf_page_index is not None
            and img.pdf_has_text is True
        ):
            return False
        return True

    def _queue_ocr_targets_locked(
        self,
        targets: list[str],
        *,
        force_switch_when_solving: bool,
        switch_message: str,
        ocr_only_message: str,
        notify_solver_on_ocr_start: bool = False,
    ) -> None:
        s = self._session
        targets_need_ocr = any(
            self._needs_ocr_backend_locked(s._images[iid]) for iid in targets
        )
        targets_have_direct_pdf = any(
            not self._needs_ocr_backend_locked(s._images[iid]) for iid in targets
        )
        targets_need_vlm = any(
            self._needs_ocr_backend_locked(s._images[iid])
            and self._effective_ocr_backend_locked(s._images[iid]) == "vlm"
            for iid in targets
        )
        for iid in targets:
            s._images[iid].status = "queued_ocr"
            s._images[iid].error = ""

        notify_solver = False
        prev_phase = s._phase
        if s._phase == "solving":
            should_switch = False
            if targets_need_ocr:
                if force_switch_when_solving:
                    should_switch = True
                elif targets_need_vlm:
                    should_switch = bool(
                        self.ensure_ocr_backend_object_locked(backend_override="vlm").exclusive_gpu
                    )
            if should_switch:
                s._phase = "switching_to_ocr"
                s._phase_message = switch_message
                s._phase_error = ""
                notify_solver = True
        else:
            s._phase = "ocr_running"
            if not targets_need_ocr:
                s._phase_message = "正在直接解析 PDF 文本页面..."
            elif targets_have_direct_pdf:
                s._phase_message = (
                    f"正在批量解析 PDF 与执行 {s._ocr_backend_name.upper()} OCR..."
                )
            else:
                s._phase_message = ocr_only_message
            s._phase_error = ""
            notify_solver = notify_solver_on_ocr_start

        if s._phase != prev_phase:
            s.store.append_event(
                "phase_changed",
                from_phase=prev_phase,
                to_phase=s._phase,
                message=s._phase_message,
            )
        s._persist_locked()
        s._ocr_cv.notify_all()
        if notify_solver:
            s._solver_cv.notify_all()

    def reocr_image(self, image_id: str, *, backend: str | None = None) -> dict[str, Any]:
        """Queue a single page for re-OCR and rebuild the saved OCR text stream on completion."""
        s = self._session
        chosen = (backend or "").strip().lower()
        if chosen and chosen not in ("cpu", "vlm"):
            raise ValueError(f"不支持的 OCR 后端: {backend!r}")
        with s._lock:
            img = s._images.get(image_id)
            if img is None:
                raise KeyError(f"图片不存在: {image_id}")
            if img.status == "ocr_running":
                raise RuntimeError("该图片正在 OCR 中，请稍候。")
            if s._phase in ("switching_to_solver", "switching_to_ocr"):
                raise RuntimeError("后端正在切换中，请稍候。")
            eff_backend = chosen or s._ocr_backend_name
            img.pending_ocr_backend = chosen
            img.force_image_ocr = True
            img.rebuild_stream_on_done = True
            s.store.append_event(
                "user_edit",
                action="reocr_image",
                target={"kind": "image", "id": image_id},
                backend=eff_backend,
            )
            self._queue_ocr_targets_locked(
                [image_id],
                force_switch_when_solving=False,
                switch_message=f"正在等待当前题目结束后切回 {eff_backend.upper()} 重扫本页...",
                ocr_only_message=f"正在使用 {eff_backend.upper()} 重扫页面 {image_id}...",
            )
        s._emit_snapshot()
        return s.snapshot()

    def start_ocr_batch(self, *, image_ids: list[str] | None = None) -> dict[str, Any]:
        """Queue uploaded/errored pages for direct PDF parsing or OCR and enter OCR phase when needed."""
        s = self._session
        with s._lock:
            targets = (
                [iid for iid in image_ids if iid in s._images]
                if image_ids is not None
                else [
                    iid
                    for iid in s._image_order
                    if s._images[iid].status in ("uploaded", "error")
                ]
            )
            if not targets:
                raise ValueError("没有待解析或待识别的文件页面。")

            if s._phase in ("switching_to_solver", "switching_to_ocr"):
                raise RuntimeError("后端正在切换中，请稍候。")

            self._queue_ocr_targets_locked(
                targets,
                force_switch_when_solving=False,
                switch_message="正在等待当前题目结束后切回 VLM OCR 补扫...",
                ocr_only_message=f"正在使用 {s._ocr_backend_name.upper()} 执行批量 OCR...",
            )

        s._emit_snapshot()
        return s.snapshot()

    def trigger_switch_to_solver(self) -> dict[str, Any]:
        """Manually initiate transition to Solver phase (stops OCR GPU service, starts pure-text solver)."""
        s = self._session
        with s._lock:
            if s._stop_event.is_set():
                return s.snapshot()
            if s._phase in ("solving", "switching_to_solver"):
                return s.snapshot()
            if s._phase == "ocr_running":
                has_active_ocr = any(
                    s._images[iid].status in ("queued_ocr", "ocr_running")
                    for iid in s._image_order
                )
                if has_active_ocr:
                    raise RuntimeError("仍有页面在解析 / OCR 队列中，请等待本批完成。")
            s._phase = "switching_to_solver"
            s._phase_message = "正在切换至纯文本推理后端并预热知识库..."
            s._phase_error = ""
            s._persist_locked()
            transition_thread = s._transition_thread
            if transition_thread is None or not transition_thread.is_alive():
                transition_thread = threading.Thread(
                    target=self.run_transition_to_solver,
                    name="tome-exam-switch-solver",
                    daemon=True,
                )
                s._transition_thread = transition_thread
                transition_thread.start()
        s._emit_snapshot()
        return s.snapshot()

    def trigger_switch_to_ocr(self) -> dict[str, Any]:
        """Explicitly pause solving (after current question completes) to run queued VLM OCR."""
        s = self._session
        with s._lock:
            if s._stop_event.is_set():
                return s.snapshot()
            pending = [
                iid
                for iid in s._image_order
                if s._images[iid].status in ("uploaded", "queued_ocr", "error")
            ]
            if not pending:
                raise ValueError("没有待解析或待识别的文件页面。")
            self._queue_ocr_targets_locked(
                pending,
                force_switch_when_solving=True,
                switch_message="等待当前题目完成后暂停推理并切回 OCR...",
                ocr_only_message=f"正在使用 {s._ocr_backend_name.upper()} 执行 OCR...",
                notify_solver_on_ocr_start=True,
            )
        s._emit_snapshot()
        return s.snapshot()

    # ------------------------------------------------------------------
    # Solve queue & priority scheduling actions
    # ------------------------------------------------------------------

    def _enqueue_item_locked(self, item: QuestionItem) -> None:
        s = self._session
        _clear_item_risk_locked(item)
        item.status = "queued"
        item.queue_seq = s._next_queue_seq
        s._next_queue_seq += 1

    def confirm_item(self, item_id: str) -> dict[str, Any]:
        s = self._session
        with s._lock:
            it = s._items.get(item_id)
            if it is None:
                raise KeyError(f"题目不存在: {item_id}")
            if not it.text.strip():
                raise ValueError("题目内容为空，无法送入答题队列。")
            if it.status in ("draft", "error"):
                self._enqueue_item_locked(it)
                s._persist_locked()
                s._solver_cv.notify_all()
            out = it.to_dict(s._contexts)
        s._emit_snapshot()
        return out

    def confirm_through(self, item_id: str) -> tuple[dict[str, Any], list[str]]:
        """Confirm `item_id` along with all preceding unsubmitted draft questions in stream order."""
        s = self._session
        confirmed: list[str] = []
        with s._lock:
            target = s._items.get(item_id)
            if target is None:
                raise KeyError(f"题目不存在: {item_id}")
            if not target.text.strip():
                raise ValueError("题目内容为空，无法送入答题队列。")

            target_idx = -1
            for idx, entry in enumerate(s._stream_order):
                if entry.kind == "question" and entry.id == item_id:
                    target_idx = idx
                    break

            candidates: list[str] = []
            if target_idx >= 0:
                for entry in s._stream_order[:target_idx]:
                    if entry.kind != "question":
                        continue
                    prev = s._items.get(entry.id)
                    if prev is not None and prev.status == "draft" and prev.text.strip():
                        candidates.append(prev.id)
            if target.status in ("draft", "error"):
                candidates.append(target.id)

            for qid in candidates:
                self._enqueue_item_locked(s._items[qid])
                confirmed.append(qid)

            if confirmed:
                s._persist_locked()
                s._solver_cv.notify_all()
            out = target.to_dict(s._contexts)
        if confirmed:
            s._emit_snapshot()
        return out, confirmed

    def confirm_batch(self, item_ids: list[str] | None = None) -> list[str]:
        s = self._session
        confirmed: list[str] = []
        with s._lock:
            if item_ids is not None:
                candidates = [iid for iid in item_ids if iid in s._items]
            else:
                candidates = [
                    e.id
                    for e in s._stream_order
                    if e.kind == "question" and e.id in s._items
                ]
            for iid in candidates:
                it = s._items[iid]
                if it.status in ("draft", "error") and it.text.strip():
                    self._enqueue_item_locked(it)
                    confirmed.append(iid)
            if confirmed:
                s._persist_locked()
                s._solver_cv.notify_all()
        if confirmed:
            s._emit_snapshot()
        return confirmed

    def rerun_item(self, item_id: str) -> dict[str, Any]:
        s = self._session
        with s._lock:
            it = s._items.get(item_id)
            if it is None:
                raise KeyError(f"题目不存在: {item_id}")
            if it.status == "solving":
                raise RuntimeError("题目正在求解中。")
            if not it.text.strip():
                raise ValueError("题目内容为空，无法重算。")
            self._enqueue_item_locked(it)
            s._persist_locked()
            s._solver_cv.notify_all()
            out = it.to_dict(s._contexts)
        s._emit_snapshot()
        return out

    def rerun_context_items(self, context_id: str, *, only_stale: bool = True) -> list[str]:
        """Re-queue done/error items bound to `context_id` (by default only stale items)."""
        s = self._session
        requeued: list[str] = []
        with s._lock:
            if context_id not in s._contexts:
                raise KeyError(f"共享材料不存在: {context_id}")
            for entry in s._stream_order:
                if entry.kind != "question" or entry.id not in s._items:
                    continue
                it = s._items[entry.id]
                if it.context_id != context_id:
                    continue
                if it.status in ("draft", "queued", "solving"):
                    continue
                if only_stale and not it.is_stale(s._contexts) and it.status != "error":
                    continue
                self._enqueue_item_locked(it)
                requeued.append(it.id)
            if requeued:
                s._persist_locked()
                s._solver_cv.notify_all()
        if requeued:
            s._emit_snapshot()
        return requeued

    def prioritize_item(self, item_id: str) -> dict[str, Any]:
        s = self._session
        with s._lock:
            it = s._items.get(item_id)
            if it is None:
                raise KeyError(f"题目不存在: {item_id}")
            if it.status == "draft":
                if not it.text.strip():
                    raise ValueError("题目内容为空。")
                self._enqueue_item_locked(it)
            if it.status == "queued":
                it.priority = s._priority_counter
                s._priority_counter += 1
                s._persist_locked()
                s._solver_cv.notify_all()
            out = it.to_dict(s._contexts)
        s._emit_snapshot()
        return out

    # ------------------------------------------------------------------
    # Local service control, logs & solver reload
    # ------------------------------------------------------------------

    def get_service_log_tail(self, name: str, *, lines: int = 80) -> str:
        s = self._session
        if not s.service_manager.has_service(name):
            raise KeyError(f"未配置服务: {name}")
        log_path = s.store.logs_dir / f"service_{name}.log"
        if not log_path.is_file():
            return ""
        try:
            all_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return ""
        return "\n".join(all_lines[-max(1, int(lines)) :])

    def control_service(self, service_name: str, action: str) -> dict[str, Any]:
        """Execute a manual service lifecycle action (probe | start | stop | restart)."""
        s = self._session
        act = str(action or "").strip().lower()
        if act not in ("probe", "start", "stop", "restart"):
            raise ValueError(f"不支持的服务操作: {action!r}（可选 probe / start / stop / restart）")
        if not s.service_manager.has_service(service_name):
            raise KeyError(f"未配置服务: {service_name}")

        if act == "probe":
            st = s.service_manager.status(service_name, probe=True)
            s._emit_snapshot()
            return {"service": st.to_dict(), "state": s.snapshot(probe_services=False)}

        if not s._inference_lock.acquire(blocking=False):
            raise RuntimeError("当前有推理或 VLM 识图任务正在执行，请等待本题完成后再操作模型服务。")
        try:
            if act == "start":
                st = s.service_manager.switch_to(service_name)
                with s._lock:
                    if service_name in (s._solver_text_service, self.resolve_vision_service_name()):
                        s._active_solver_service = service_name
            elif act == "stop":
                st = s.service_manager.stop_service(service_name)
                with s._lock:
                    if s._active_solver_service == service_name:
                        s._active_solver_service = ""
            else:  # restart
                st = s.service_manager.restart_service(service_name)
                with s._lock:
                    if service_name in (s._solver_text_service, self.resolve_vision_service_name()):
                        s._active_solver_service = service_name
        except ServiceError as exc:
            raise RuntimeError(str(exc)) from exc
        finally:
            s._inference_lock.release()

        s._emit_snapshot()
        return {"service": st.to_dict(), "state": s.snapshot(probe_services=False)}

    @staticmethod
    def unpack_solver_factory_result(raw: tuple[Any, ...]) -> tuple[Any, Any, Callable[[], None]]:
        if len(raw) == 3:
            return raw[0], raw[1], raw[2]
        if len(raw) == 2:
            return raw[0], raw[0], raw[1]
        raise RuntimeError(f"Unexpected solver_factory return tuple of length {len(raw)}")

    def reload_solver_if_pending(self, *, non_blocking: bool = False) -> bool:
        """Rebuild TomeSolver safely when settings changed."""
        s = self._session
        with s._lock:
            if not s._solver_reload_pending:
                return False
        if non_blocking:
            acquired = s._inference_lock.acquire(blocking=False)
            if not acquired:
                return False
        else:
            s._inference_lock.acquire()
        try:
            with s._lock:
                if s._stop_event.is_set() or not s._solver_reload_pending:
                    return False
                old_close = s._solver_close
                s._solver_close = None
            self._close_quietly(old_close)
            if s._stop_event.is_set():
                return False
            new_text_solver, new_vision_solver, new_close = self.unpack_solver_factory_result(
                s._solver_factory()
            )
            with s._lock:
                if s._stop_event.is_set():
                    self._close_quietly(new_close)
                    return False
                s._solver = new_text_solver
                s._vision_solver = new_vision_solver
                s._solver_close = new_close
                s._solver_ready = True
                s._solver_reload_pending = False
            return True
        except Exception as exc:
            if s._stop_event.is_set():
                return False
            with s._lock:
                s._solver = None
                s._vision_solver = None
                s._phase = "error"
                s._phase_error = f"重建解题引擎失败: {exc}"
                s._solver_ready = False
                s._solver_reload_pending = False
            s._emit_snapshot()
            return False
        finally:
            s._inference_lock.release()

    # ------------------------------------------------------------------
    # OCR / VLM backend resolution & on-demand VLM crop OCR
    # ------------------------------------------------------------------

    def ensure_ocr_backend_object_locked(
        self,
        *,
        backend_override: str | None = None,
    ) -> OCRBackend:
        s = self._session
        if s._stop_event.is_set():
            raise RuntimeError("会话正在关闭，无法创建 OCR 后端。")
        wanted = (backend_override or s._ocr_backend_name).strip().lower()
        if wanted not in ("cpu", "vlm"):
            wanted = s._ocr_backend_name
        if (
            not s._ocr_reload_pending
            and s._ocr_backend is not None
            and s._ocr_backend_kind == wanted
        ):
            return s._ocr_backend
        if s._ocr_backend is not None:
            self._close_quietly(s._ocr_backend.close)
        backend = s._ocr_factory(wanted)
        if s._stop_event.is_set():
            self._close_quietly(backend.close)
            raise RuntimeError("会话正在关闭，无法创建 OCR 后端。")
        s._ocr_backend = backend
        s._ocr_backend_kind = wanted
        s._ocr_reload_pending = False
        return backend

    def ensure_vlm_crop_backend_locked(self) -> OCRBackend:
        s = self._session
        if s._stop_event.is_set():
            raise RuntimeError("会话正在关闭，无法创建 OCR 后端。")
        if s._vlm_crop_reload_pending:
            if s._vlm_crop_backend is not None:
                self._close_quietly(s._vlm_crop_backend.close)
                s._vlm_crop_backend = None
            s._vlm_crop_reload_pending = False
        if not s._ocr_reload_pending and s._ocr_backend is not None and s._ocr_backend_kind == "vlm":
            return s._ocr_backend
        if s._vlm_crop_backend is None:
            backend = s._ocr_factory("vlm")
            if s._stop_event.is_set():
                self._close_quietly(backend.close)
                raise RuntimeError("会话正在关闭，无法创建 OCR 后端。")
            s._vlm_crop_backend = backend
        return s._vlm_crop_backend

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
        s = self._session
        mode_norm = str(mode or "replace").strip().lower()
        if mode_norm not in ("replace", "append", "new_context", "text_only"):
            mode_norm = "replace"
        kind = str(target_kind or "").strip().lower()

        with s._lock:
            s._stitcher.validate_crop_ocr_target_locked(mode_norm, kind, target_id)
            crop = s._stitcher.create_crop_object_locked(source_image_id, bbox, label=label)
            crop_path = s.store.resolve_image_path(crop.stored_path)
            vlm_backend = self.ensure_vlm_crop_backend_locked()
            vision_svc = self.resolve_vision_service_name() or vlm_backend.service_name

        # Serialize with single-slot GPU solving so we never collide on llama-server -np 1.
        with s._inference_lock:
            if vision_svc and s.service_manager.has_service(vision_svc):
                s.service_manager.switch_to(vision_svc)
                with s._lock:
                    s._active_solver_service = vision_svc
                    if s._phase == "solving":
                        s._phase_message = f"正在使用 {vision_svc} 逐题推理..."

            recognize_crop_fn = getattr(vlm_backend, "recognize_crop", None)
            if callable(recognize_crop_fn):
                transcribed = str(recognize_crop_fn(crop_path, hint=label) or "").strip()
            else:
                draft = vlm_backend.recognize(crop_path, image_id=crop.id)
                transcribed = draft.raw_text.strip()

        with s._lock:
            applied = s._stitcher.apply_crop_ocr_result_locked(
                source_image_id=source_image_id,
                crop=crop,
                transcribed=transcribed,
                mode_norm=mode_norm,
                kind=kind,
                target_id=target_id,
                attach_crop=attach_crop,
                label=label,
                after_entry=after_entry,
            )
        s._emit_snapshot()
        return applied

    # ------------------------------------------------------------------
    # VLM/LLM mutual-exclusion service resolution & transition
    # ------------------------------------------------------------------

    def resolve_vision_service_name(self) -> str:
        s = self._session
        cand = s._vision_service
        if cand and s.service_manager.has_service(cand):
            return cand
        with s._lock:
            if s._ocr_backend is not None and s._ocr_backend.service_name:
                if s.service_manager.has_service(s._ocr_backend.service_name):
                    return s._ocr_backend.service_name
        return ""

    def session_has_any_crops_locked(self) -> bool:
        s = self._session
        return any(ctx.crops for ctx in s._contexts.values()) or any(
            it.crops for it in s._items.values()
        )

    def desired_solver_service_locked(self, *, needs_vision: bool) -> str:
        s = self._session
        text_svc = s._solver_text_service
        vision_svc = self.resolve_vision_service_name()
        if needs_vision:
            return vision_svc or text_svc
        return text_svc or vision_svc

    def run_transition_to_solver(self) -> None:
        """Stop conflicting GPU OCR service, start text or vision solver service, and warm up TomeSolver."""
        s = self._session
        if s._stop_event.is_set():
            return
        try:
            with s._lock:
                if s._stop_event.is_set():
                    return
                queued = [it for it in s._items.values() if it.status == "queued"]
                if queued:
                    initial_needs_vision = all(it.needs_vision(s._contexts) for it in queued)
                else:
                    initial_needs_vision = self.session_has_any_crops_locked()
                target_svc = self.desired_solver_service_locked(needs_vision=initial_needs_vision)
                ocr_svc = s._ocr_backend.service_name if s._ocr_backend is not None else ""
                ocr_excl = s._ocr_backend.exclusive_gpu if s._ocr_backend is not None else False
            if ocr_svc and ocr_excl and ocr_svc != target_svc and s.service_manager.has_service(ocr_svc):
                s.service_manager.stop_service(ocr_svc)
            if s._stop_event.is_set():
                return

            if target_svc and s.service_manager.has_service(target_svc):
                s.service_manager.switch_to(target_svc)
                if s._stop_event.is_set():
                    return
                with s._lock:
                    s._active_solver_service = target_svc
                s.store.append_event("service_switched", service=target_svc, reason="transition_to_solver")

            # Warm up KB + Embedding + LLM client once so first confirmed question starts immediately.
            with s._lock:
                need_solver = s._solver is None
            if need_solver:
                if s._stop_event.is_set():
                    return
                text_solver, vision_solver, close_fn = self.unpack_solver_factory_result(
                    s._solver_factory()
                )
                with s._lock:
                    if s._stop_event.is_set():
                        self._close_quietly(close_fn)
                        return
                    s._solver = text_solver
                    s._vision_solver = vision_solver
                    s._solver_close = close_fn
                    s._solver_ready = True

            with s._lock:
                if s._stop_event.is_set():
                    return
                s._solver_ready = True
                if s._phase == "switching_to_solver":
                    s._phase = "solving"
                    svc_label = (
                        f"（当前服务: {s._active_solver_service}）"
                        if s._active_solver_service
                        else ""
                    )
                    s._phase_message = f"推理后端与知识库已就绪{svc_label}，自动逐题消费已确认队列。"
                    s._phase_error = ""
                    s.store.append_event(
                        "phase_changed",
                        from_phase="switching_to_solver",
                        to_phase="solving",
                        message=s._phase_message,
                    )
                s._persist_locked()
                s._solver_cv.notify_all()
        except Exception as exc:
            if s._stop_event.is_set():
                return
            with s._lock:
                s._phase = "error"
                s._phase_error = str(exc)
                s._phase_message = "切换推理后端失败，请检查配置或日志后重试。"
                s._persist_locked()
        if not s._stop_event.is_set():
            s._emit_snapshot()

    # ------------------------------------------------------------------
    # Background worker loops (OCR & Solver)
    # ------------------------------------------------------------------

    def pick_next_ocr_image_locked(self, *, direct_pdf_only: bool = False) -> str | None:
        s = self._session
        for iid in s._image_order:
            img = s._images[iid]
            if img.status != "queued_ocr":
                continue
            if direct_pdf_only:
                needs_ocr = self._needs_ocr_backend_locked(img)
                if needs_ocr and self._effective_ocr_backend_locked(img) != "cpu":
                    continue
            return iid
        return None

    def _build_stream_batches_from_drafts(
        self,
        ordered_drafts: list[PageDraft],
    ) -> list[tuple[list[Any], str]]:
        """Group contiguous rule-based pages into one continuous split_pages_text() stream."""
        s = self._session
        order_pos = {iid: idx for idx, iid in enumerate(s._image_order)}
        ordered = [d for d in ordered_drafts if d.image_id in order_pos]
        ordered.sort(key=lambda d: order_pos[d.image_id])

        batches: list[tuple[list[Any], str]] = []
        idx = 0
        while idx < len(ordered):
            draft = ordered[idx]
            if draft.parser in _RULE_STREAM_PARSERS:
                run: list[PageDraft] = [draft]
                prev_pos = order_pos[draft.image_id]
                idx += 1
                while idx < len(ordered):
                    nxt = ordered[idx]
                    nxt_pos = order_pos[nxt.image_id]
                    if nxt.parser in _RULE_STREAM_PARSERS and nxt_pos == prev_pos + 1:
                        run.append(nxt)
                        prev_pos = nxt_pos
                        idx += 1
                    else:
                        break
                blocks = split_pages_text([(d.image_id, d.raw_text) for d in run])
                batches.append((blocks, run[0].image_id))
            else:
                batches.append((list(draft.blocks), draft.image_id))
                idx += 1
        return batches

    def _flush_pending_drafts_locked(self, pending_drafts: list[PageDraft]) -> None:
        """Split contiguous rule-based pages as one continuous text stream and ingest into session."""
        if not pending_drafts:
            return
        s = self._session
        batch = list(pending_drafts)
        pending_drafts.clear()
        batches = self._build_stream_batches_from_drafts(batch)
        total_blocks = 0
        unlabeled_q = 0
        for blocks, default_iid in batches:
            if blocks:
                total_blocks += len(blocks)
                unlabeled_q += sum(1 for b in blocks if b.kind == "question" and not (b.label or "").strip())
                s._stitcher.ingest_blocks_locked(
                    blocks,
                    default_image_id=default_iid,
                )
        s.store.append_event(
            "stream_ingested",
            image_ids=[d.image_id for d in batch],
            block_count=total_blocks,
            unlabeled_questions=unlabeled_q,
        )

    def _flush_pending_drafts_for_shutdown_locked(self, pending_drafts: list[PageDraft]) -> None:
        s = self._session
        if pending_drafts:
            self._flush_pending_drafts_locked(pending_drafts)
        s._persist_locked()

    def ocr_worker_loop(self) -> None:
        s = self._session
        pending_drafts: list[PageDraft] = []
        while not s._stop_event.is_set():
            with s._ocr_cv:
                while not s._stop_event.is_set():
                    direct_only = s._phase == "solving" and s._ocr_backend_name != "cpu"
                    next_img_id = self.pick_next_ocr_image_locked(
                        direct_pdf_only=direct_only
                    )
                    if next_img_id is not None:
                        if s._phase == "switching_to_ocr":
                            if s._solving_item_id is not None:
                                s._ocr_cv.wait(timeout=0.3)
                                continue
                            s._phase = "ocr_running"
                            s._phase_message = f"正在切回 {s._ocr_backend_name.upper()} 执行 OCR..."
                            break
                        if s._phase == "ocr_running":
                            break
                        if s._phase == "solving":
                            break
                    if pending_drafts:
                        self._flush_pending_drafts_locked(pending_drafts)
                        s._persist_locked()
                        s._emit_snapshot()
                    s._ocr_cv.wait(timeout=0.5)

                if s._stop_event.is_set():
                    self._flush_pending_drafts_for_shutdown_locked(pending_drafts)
                    return

                img = s._images[next_img_id]
                img.status = "ocr_running"
                img.error = ""
                source_kind = img.source_kind
                pdf_path = img.pdf_path
                pdf_page_index = img.pdf_page_index
                force_image_ocr = bool(img.force_image_ocr)
                eff_backend_name = self._effective_ocr_backend_locked(img)
                rebuild_on_done = bool(img.rebuild_stream_on_done)
                img_path = s.store.resolve_image_path(img.stored_path)
                pdf_abs_path = (
                    s.store.resolve_image_path(pdf_path)
                    if (source_kind == "pdf_page" and pdf_path and not force_image_ocr)
                    else None
                )
                replacements = list(s.kb_profile.ocr_replacements)
                s._persist_locked()

            s._emit_snapshot()

            # Try direct PDF text parsing first (unless rotated/forced image OCR); fall back to OCR backend.
            draft: PageDraft | None = None
            requeued_for_switch = False
            ocr_t0 = time.monotonic()
            try:
                if (
                    source_kind == "pdf_page"
                    and not force_image_ocr
                    and pdf_abs_path is not None
                    and pdf_page_index is not None
                ):
                    draft = extract_pdf_page_draft(
                        pdf_abs_path,
                        page_index=pdf_page_index,
                        image_id=next_img_id,
                        replacements=replacements,
                    )

                if draft is None:
                    with s._lock:
                        if s._stop_event.is_set():
                            self._flush_pending_drafts_for_shutdown_locked(pending_drafts)
                            return
                        backend = self.ensure_ocr_backend_object_locked(
                            backend_override=eff_backend_name
                        )
                        service_name = backend.service_name
                        exclusive_gpu = backend.exclusive_gpu
                        if s._phase == "solving" and exclusive_gpu and service_name:
                            if pending_drafts:
                                self._flush_pending_drafts_locked(pending_drafts)
                            if next_img_id in s._images:
                                cur_img = s._images[next_img_id]
                                cur_img.status = "queued_ocr"
                                if cur_img.source_kind == "pdf_page":
                                    cur_img.pdf_has_text = False
                            s._phase = "switching_to_ocr"
                            s._phase_message = "PDF 页面需回退至 VLM OCR，正在等待当前题目完成后切换..."
                            s._phase_error = ""
                            s._persist_locked()
                            s._ocr_cv.notify_all()
                            s._solver_cv.notify_all()
                            requeued_for_switch = True

                    if requeued_for_switch:
                        s._emit_snapshot()
                        continue
                    if s._stop_event.is_set():
                        with s._lock:
                            self._flush_pending_drafts_for_shutdown_locked(pending_drafts)
                        return

                    if service_name and s.service_manager.has_service(service_name):
                        s.service_manager.switch_to(service_name)
                    if s._stop_event.is_set():
                        with s._lock:
                            self._flush_pending_drafts_for_shutdown_locked(pending_drafts)
                        return
                    draft = backend.recognize(img_path, image_id=next_img_id)
            except (ServiceError, OcrError, Exception) as exc:
                if s._stop_event.is_set():
                    with s._lock:
                        self._flush_pending_drafts_for_shutdown_locked(pending_drafts)
                    return
                ocr_elapsed_ms = int(round((time.monotonic() - ocr_t0) * 1000))
                s.store.append_event(
                    "ocr_page_error",
                    image_id=next_img_id,
                    backend=eff_backend_name,
                    elapsed_ms=ocr_elapsed_ms,
                    error=str(exc),
                )
                with s._lock:
                    if pending_drafts:
                        self._flush_pending_drafts_locked(pending_drafts)
                    if next_img_id in s._images:
                        cur_img = s._images[next_img_id]
                        cur_img.status = "error"
                        cur_img.error = str(exc)
                        cur_img.pending_ocr_backend = ""
                        cur_img.rebuild_stream_on_done = False
                    if isinstance(exc, ServiceError):
                        s._phase = "error"
                        s._phase_error = str(exc)
                        s._phase_message = "OCR 服务启动失败"
                    elif s._phase == "ocr_running" and self.pick_next_ocr_image_locked() is None:
                        s._phase = "idle"
                        s._phase_error = str(exc)
                        s._phase_message = "解析 / OCR 队列已结束（含失败页面，可重试或手动启动推理）"
                    s._persist_locked()
                s._emit_snapshot()
                continue

            ocr_elapsed_ms = int(round((time.monotonic() - ocr_t0) * 1000))
            s.store.save_ocr_draft(draft)
            draft_diag = getattr(draft, "_diagnostics", None)
            removed_chrome = getattr(draft, "_removed_chrome", None)
            s.store.append_event(
                "ocr_page_done",
                image_id=next_img_id,
                backend=draft.backend,
                parser=draft.parser,
                elapsed_ms=ocr_elapsed_ms,
                block_count=len(draft.blocks),
                unlabeled_questions=sum(
                    1 for b in draft.blocks if b.kind == "question" and not (b.label or "").strip()
                ),
                warnings=list(draft.warnings),
                dropped_margin_boxes=(draft_diag or {}).get("dropped_margin_boxes", []) if isinstance(draft_diag, dict) else [],
                removed_chrome=list(removed_chrome) if isinstance(removed_chrome, list) else [],
                reocr=rebuild_on_done,
            )
            should_auto_switch = False
            with s._lock:
                if next_img_id in s._images:
                    cur_img = s._images[next_img_id]
                    cur_img.status = "done"
                    cur_img.warnings = list(draft.warnings)
                    cur_img.backend = draft.backend
                    cur_img.parser = draft.parser
                    cur_img.pending_ocr_backend = ""
                    cur_img.rebuild_stream_on_done = False
                    if cur_img.source_kind == "pdf_page":
                        cur_img.pdf_has_text = draft.backend == "pdf_text"
                    if rebuild_on_done:
                        if pending_drafts:
                            self._flush_pending_drafts_locked(pending_drafts)
                        rebuild_info = s._stitcher.rebuild_stream_after_reocr_locked(
                            next_img_id,
                            draft,
                            self._build_stream_batches_from_drafts,
                        )
                        s.store.append_event(
                            "stream_rebuilt",
                            trigger_image_id=next_img_id,
                            **rebuild_info,
                        )
                    else:
                        pending_drafts.append(draft)

                direct_only_now = s._phase == "solving" and s._ocr_backend_name != "cpu"
                has_more_runnable = (
                    self.pick_next_ocr_image_locked(direct_pdf_only=direct_only_now)
                    is not None
                )
                if not has_more_runnable and pending_drafts:
                    self._flush_pending_drafts_locked(pending_drafts)

                has_more_ocr = self.pick_next_ocr_image_locked() is not None
                if not has_more_ocr and s._phase == "ocr_running":
                    if s.exam_cfg.auto_switch_after_ocr and not rebuild_on_done:
                        s._phase = "switching_to_solver"
                        s._phase_message = "全部页面解析 / OCR 完成，正在自动切换并预热纯文本推理后端..."
                        s._phase_error = ""
                        should_auto_switch = True
                    else:
                        s._phase = "idle"
                        s._phase_message = (
                            f"页面 {next_img_id} 重扫完成，已更新连续文字流并重跑切分。"
                            if rebuild_on_done
                            else "全部页面解析 / OCR 完成，可手动启动推理。"
                        )
                        s.store.append_event(
                            "phase_changed",
                            from_phase="ocr_running",
                            to_phase=s._phase,
                            message=s._phase_message,
                        )
                if s._stop_event.is_set():
                    self._flush_pending_drafts_for_shutdown_locked(pending_drafts)
                    return
                s._persist_locked()

            s._emit_snapshot()

            if should_auto_switch and not s._stop_event.is_set():
                self.run_transition_to_solver()

    def pick_next_queued_item_locked(self) -> str | None:
        s = self._session
        queued = [it for it in s._items.values() if it.status == "queued"]
        if not queued:
            return None
        text_svc = s._solver_text_service
        vision_svc = self.resolve_vision_service_name()
        distinct_engines = bool(text_svc and vision_svc and text_svc != vision_svc)
        active_svc = s._active_solver_service

        def _affinity_rank(it: QuestionItem) -> int:
            if not distinct_engines:
                return 0
            needs_v = it.needs_vision(s._contexts)
            if active_svc == vision_svc:
                return 0 if needs_v else 1
            if active_svc == text_svc or not active_svc:
                return 0 if not needs_v else 1
            return 0

        # Highest explicit user priority first; within equal priority, drain items
        # matching the currently active engine (text vs vision) before switching.
        queued.sort(key=lambda it: (-it.priority, _affinity_rank(it), it.queue_seq))
        return queued[0].id

    def _prepare_solve_turn_locked(self, next_qid: str) -> dict[str, Any] | None:
        """Transition a queued item to solving and snapshot its prompt, crops, and solver target."""
        s = self._session
        if next_qid not in s._items or s._items[next_qid].status != "queued" or s._solver is None:
            return None

        item = s._items[next_qid]
        _clear_item_risk_locked(item)
        item.status = "solving"
        s._solving_item_id = next_qid
        s._live_stream_text = ""
        s._live_reasoning_text = ""
        s._live_tool_calls = []

        ctx_id_snapshot = item.context_id
        ctx_ver_snapshot = (
            s._contexts[ctx_id_snapshot].version
            if (ctx_id_snapshot and ctx_id_snapshot in s._contexts)
            else None
        )
        eff_crops = item.effective_crops(s._contexts)
        crop_ids_snapshot = [c.id for c in eff_crops]
        crop_paths: list[Path] = []
        for c in eff_crops:
            try:
                p = s.store.resolve_image_path(c.stored_path)
                if p.is_file():
                    crop_paths.append(p)
            except Exception:
                pass
        item_needs_vision = bool(crop_paths)
        vision_svc = self.resolve_vision_service_name()
        target_svc = self.desired_solver_service_locked(needs_vision=item_needs_vision)
        use_vision_solver = item_needs_vision or (
            bool(vision_svc) and target_svc == vision_svc
        )
        turn = {
            "ctx_id_snapshot": ctx_id_snapshot,
            "ctx_ver_snapshot": ctx_ver_snapshot,
            "crop_ids_snapshot": crop_ids_snapshot,
            "crop_paths": crop_paths,
            "item_needs_vision": item_needs_vision,
            "target_svc": target_svc,
            "current_svc": s._active_solver_service,
            "composed_prompt": compose_question_prompt(item, s._contexts, s._stream_order),
            "solver": (s._vision_solver or s._solver) if use_vision_solver else s._solver,
            "stream_enabled": getattr(s, "_stream_solve", True),
        }
        s._persist_locked()
        return turn

    def _make_solve_event_handler(self, item_id: str) -> Callable[[dict[str, Any]], None]:
        s = self._session

        def _on_event(ev: dict[str, Any]) -> None:
            kind = ev.get("event")
            if kind == "delta":
                delta_type = ev.get("type")
                chunk = str(ev.get("text") or "")
                if not chunk:
                    return
                if delta_type == "reasoning":
                    with s._lock:
                        s._live_reasoning_text += chunk
                    s._broadcast(
                        {
                            "event": "solve_delta",
                            "item_id": item_id,
                            "type": "reasoning",
                            "text": chunk,
                        }
                    )
                elif delta_type == "content":
                    with s._lock:
                        s._live_stream_text += chunk
                    s._broadcast(
                        {
                            "event": "solve_delta",
                            "item_id": item_id,
                            "type": "content",
                            "text": chunk,
                        }
                    )
            elif kind == "tool_call":
                with s._lock:
                    s._live_tool_calls.append(dict(ev))
                    if s._live_reasoning_text and not s._live_reasoning_text.endswith("\n\n"):
                        s._live_reasoning_text += "\n\n"
                    s._live_stream_text = ""
                s.store.append_event(
                    "solve_tool_call",
                    item_id=item_id,
                    round=ev.get("round"),
                    name=ev.get("name"),
                    arguments=ev.get("arguments"),
                    ok=ev.get("ok"),
                    result_preview=ev.get("result_preview"),
                )
                s._broadcast(
                    {
                        "event": "solve_tool_call",
                        "item_id": item_id,
                        "tool": dict(ev),
                    }
                )
            elif kind in ("stage", "budget_wrapup"):
                if kind == "budget_wrapup":
                    with s._lock:
                        if s._live_reasoning_text and not s._live_reasoning_text.endswith("\n\n"):
                            s._live_reasoning_text += "\n\n"
                        s._live_stream_text = ""
                s._broadcast({**ev, "event": "solve_stage", "stage_event": kind, "item_id": item_id})

        return _on_event

    def _commit_solve_result_locked(
        self,
        next_qid: str,
        *,
        status_after: str,
        record: QuestionResultRecord,
        assessment: Any,
        diagnostics: Any,
        ctx_id_snapshot: str | None,
        ctx_ver_snapshot: int | None,
        crop_ids_snapshot: list[str],
    ) -> dict[str, Any] | None:
        """Persist a finished solve turn, append results.jsonl, clear live buffers, and wake OCR."""
        s = self._session
        item_snapshot: dict[str, Any] | None = None
        cur_item = s._items.get(next_qid)
        if cur_item is not None:
            cur_item.status = status_after
            cur_item.result = record
            cur_item.apply_risk_assessment(assessment, diagnostics=diagnostics)
            if status_after == "done":
                cur_item.solved_context_id = ctx_id_snapshot
                cur_item.solved_context_version = ctx_ver_snapshot
                cur_item.solved_crop_ids = crop_ids_snapshot
            item_snapshot = cur_item.to_dict(s._contexts)
        s._solving_item_id = None
        s._live_stream_text = ""
        s._live_reasoning_text = ""
        s._live_tool_calls = []
        s._persist_locked()
        s.store.append_result(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "item_id": next_qid,
                "status": status_after,
                "context_id": ctx_id_snapshot,
                "context_version": ctx_ver_snapshot,
                "crop_ids": crop_ids_snapshot,
                "used_vision": record.used_vision,
                "needs_review": record.needs_review,
                "risk_level": record.risk_level,
                "risk_score": record.risk_score,
                "risk_flags": list(record.risk_flags),
                "result": record.to_dict(),
            }
        )
        diag_dict = diagnostics if isinstance(diagnostics, dict) else {}
        s.store.append_event(
            "solve_finished",
            item_id=next_qid,
            status=status_after,
            pick=record.pick,
            warning=record.warning,
            error=record.error,
            answer_extraction_method=diag_dict.get("answer_extraction_method", ""),
            raw_trailing_json=diag_dict.get("raw_trailing_json"),
            tool_error_count=diag_dict.get("tool_error_count", 0),
            tool_retry_count=diag_dict.get("tool_retry_count", 0),
            tool_rounds=record.tool_rounds,
            risk_level=record.risk_level,
            risk_flags=[f.get("code") for f in record.risk_flags if isinstance(f, dict)],
            elapsed_sec=record.elapsed_sec,
            used_vision=record.used_vision,
        )
        # Wake OCR thread in case user requested switching back to VLM OCR.
        s._ocr_cv.notify_all()
        return item_snapshot

    def solver_worker_loop(self) -> None:
        s = self._session
        while not s._stop_event.is_set():
            with s._solver_cv:
                while not s._stop_event.is_set():
                    if s._phase == "solving" and s._solver is not None:
                        next_qid = self.pick_next_queued_item_locked()
                        if next_qid is not None:
                            break
                    s._solver_cv.wait(timeout=0.5)

                if s._stop_event.is_set():
                    return

                need_reload = s._solver_reload_pending

            if need_reload:
                self.reload_solver_if_pending(non_blocking=False)
                if s._stop_event.is_set():
                    return

            with s._solver_cv:
                if s._stop_event.is_set():
                    return
                turn = self._prepare_solve_turn_locked(next_qid)
                if turn is None:
                    continue

            s._emit_snapshot()

            item_needs_vision = turn["item_needs_vision"]
            target_svc = turn["target_svc"]
            current_svc = turn["current_svc"]
            crop_paths = turn["crop_paths"]

            try:
                with s._inference_lock:
                    if s._stop_event.is_set():
                        return
                    if target_svc and target_svc != current_svc and s.service_manager.has_service(target_svc):
                        with s._lock:
                            s._phase_message = (
                                f"题面含附图，正在自动切换至多模态服务 {target_svc}..."
                                if item_needs_vision
                                else f"队列中已无含图题，正在切换回纯文本服务 {target_svc}..."
                            )
                        s._emit_snapshot()
                        s.service_manager.switch_to(target_svc)
                        if s._stop_event.is_set():
                            return
                        with s._lock:
                            s._active_solver_service = target_svc
                            s._phase_message = f"正在使用 {target_svc} 逐题推理..."
                        s.store.append_event(
                            "service_switched",
                            service=target_svc,
                            reason="item_needs_vision" if item_needs_vision else "item_text_only",
                            item_id=next_qid,
                        )
                        s._emit_snapshot()
                    if s._stop_event.is_set():
                        return

                    send_images = crop_paths if item_needs_vision else []
                    s.store.append_event(
                        "solve_started",
                        item_id=next_qid,
                        service=target_svc or current_svc,
                        used_vision=bool(send_images),
                        context_id=turn["ctx_id_snapshot"],
                    )
                    solve_kwargs: dict[str, Any] = {
                        "stream": turn["stream_enabled"],
                        "on_event": self._make_solve_event_handler(next_qid),
                    }
                    if send_images:
                        solve_kwargs["images"] = send_images
                    res = turn["solver"].solve(turn["composed_prompt"], **solve_kwargs)

                diagnostics = extract_solve_diagnostics(res)
                assessment = assess_question_risk(res)
                record = QuestionResultRecord(
                    pick=res.pick,
                    answer=res.answer,
                    reasoning=res.reasoning,
                    warning=res.warning,
                    error=res.error,
                    elapsed_sec=res.elapsed_sec,
                    tool_rounds=res.tool_rounds,
                    tool_calls=[tc.to_dict() for tc in res.tool_calls],
                    sources=res.all_sources(),
                    usage=res.usage.to_dict(),
                    wrapup_reason=res.wrapup_reason,
                    python_calc_exposed=res.python_calc_exposed,
                    used_vision=bool(send_images),
                )
                record.apply_risk_assessment(assessment, diagnostics=diagnostics)
                status_after = "done"
            except Exception as exc:
                if s._stop_event.is_set():
                    return
                err_msg = f"{type(exc).__name__}: {exc}"
                err_payload = {"status": "error", "error": err_msg}
                diagnostics = extract_solve_diagnostics(err_payload)
                assessment = assess_question_risk(err_payload)
                record = QuestionResultRecord(error=err_msg)
                record.apply_risk_assessment(assessment, diagnostics=diagnostics)
                status_after = "error"

            with s._lock:
                item_snapshot = self._commit_solve_result_locked(
                    next_qid,
                    status_after=status_after,
                    record=record,
                    assessment=assessment,
                    diagnostics=diagnostics,
                    ctx_id_snapshot=turn["ctx_id_snapshot"],
                    ctx_ver_snapshot=turn["ctx_ver_snapshot"],
                    crop_ids_snapshot=turn["crop_ids_snapshot"],
                )

            if s._stop_event.is_set():
                return
            if item_snapshot is not None:
                s._broadcast(
                    {
                        "event": "question_solved" if status_after == "done" else "question_error",
                        "item_id": next_qid,
                        "item": item_snapshot,
                    }
                )
            s._emit_snapshot()

"""Thin FastAPI + SSE web adapter for the streaming exam pipeline."""

from __future__ import annotations

import asyncio
import json
import queue
import threading
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from tome.doctor import run_doctor
from tome.exam import ExamSession
from tome.ocr import PdfPasswordRequiredError

_STATIC_DIR = Path(__file__).resolve().parent / "static"


def _handle_session_error(exc: Exception) -> HTTPException:
    if isinstance(exc, PdfPasswordRequiredError):
        return HTTPException(
            status_code=422,
            detail={
                "code": "pdf_password_required",
                "message": str(exc),
                "filename": exc.filename,
                "wrong_password": exc.wrong_password,
            },
        )
    if isinstance(exc, KeyError):
        return HTTPException(status_code=404, detail=str(exc.args[0] if exc.args else exc))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, RuntimeError):
        return HTTPException(status_code=409, detail=str(exc))
    return HTTPException(status_code=500, detail=str(exc))


def create_exam_app(
    session: ExamSession,
    *,
    close_on_shutdown: bool = False,
    web_port: int | None = None,
) -> FastAPI:
    """Create a thin FastAPI application wrapping an ExamSession."""

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            if close_on_shutdown:
                session.close()

    app = FastAPI(title="tome exam", lifespan=_lifespan)
    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(_STATIC_DIR / "index.html")

    @app.get("/api/state")
    async def get_state(probe: bool = Query(default=False)) -> dict[str, Any]:
        return session.snapshot(probe_services=probe)

    @app.get("/api/doctor")
    async def get_doctor() -> dict[str, Any]:
        gcfg = getattr(session, "global_cfg", None)
        kb_profile = getattr(session, "kb_profile", None)
        kb_name = kb_profile.name if kb_profile is not None else None
        exam_cfg = getattr(session, "exam_cfg", None)
        active_port = (
            int(web_port)
            if web_port is not None
            else (int(exam_cfg.port) if exam_cfg is not None else 8765)
        )
        report = await asyncio.to_thread(
            run_doctor,
            root=gcfg.root if gcfg is not None else None,
            config_file=gcfg.config_path if gcfg is not None else None,
            kb_name=kb_name,
            web_port=active_port,
            exclude_ports={active_port},
            embedding_profile=getattr(session, "_embedding_profile_override", None),
        )
        return report.to_dict()

    @app.get("/api/events")
    async def stream_events() -> StreamingResponse:
        sub_q = session.subscribe()

        async def _gen():
            try:
                init_payload = {"event": "snapshot", "state": session.snapshot(probe_services=False)}
                yield f"data: {json.dumps(init_payload, ensure_ascii=False)}\n\n"
                idle_ticks = 0
                while True:
                    try:
                        ev = sub_q.get_nowait()
                        idle_ticks = 0
                        yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                    except queue.Empty:
                        idle_ticks += 1
                        if idle_ticks >= 200:  # ~10s heartbeat
                            idle_ticks = 0
                            yield ": keepalive\n\n"
                        await asyncio.sleep(0.05)
            finally:
                session.unsubscribe(sub_q)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/files/{file_id}")
    async def get_file(file_id: str) -> FileResponse:
        try:
            path = session.get_image_path(file_id)
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        if not path.is_file():
            raise HTTPException(status_code=404, detail="文件不存在")
        return FileResponse(path)

    @app.get("/api/crops/{crop_id}")
    async def get_crop(crop_id: str) -> FileResponse:
        try:
            path = session.get_crop_path(crop_id)
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        if not path.is_file():
            raise HTTPException(status_code=404, detail="裁图文件不存在")
        return FileResponse(path)

    @app.post("/api/crops")
    async def create_crop(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        bbox = payload.get("bbox")
        if not isinstance(bbox, list) or len(bbox) < 4:
            raise HTTPException(status_code=400, detail="bbox 必须为 4 元归一化数组 [x, y, w, h]")
        try:
            crop = session.attach_crop(
                str(payload.get("source_image_id") or ""),
                [float(v) for v in bbox[:4]],
                target_kind=str(payload.get("target_kind") or ""),
                target_id=str(payload.get("target_id") or ""),
                label=str(payload.get("label") or ""),
            )
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {"crop": crop, "state": session.snapshot()}

    @app.post("/api/crops/new-context")
    async def create_context_from_crop(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        bbox = payload.get("bbox")
        if not isinstance(bbox, list) or len(bbox) < 4:
            raise HTTPException(status_code=400, detail="bbox 必须为 4 元归一化数组 [x, y, w, h]")
        after = payload.get("after")
        after_entry = (
            (str(after["kind"]), str(after["id"]))
            if isinstance(after, dict) and after.get("kind") and after.get("id")
            else None
        )
        try:
            res = session.create_context_from_crop(
                str(payload.get("source_image_id") or ""),
                [float(v) for v in bbox[:4]],
                title=str(payload.get("title") or ""),
                content=str(payload.get("content") or ""),
                after_entry=after_entry,
            )
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {**res, "state": session.snapshot()}

    @app.post("/api/crops/ocr")
    async def ocr_crop_region(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        bbox = payload.get("bbox")
        if not isinstance(bbox, list) or len(bbox) < 4:
            raise HTTPException(status_code=400, detail="bbox 必须为 4 元归一化数组 [x, y, w, h]")
        after = payload.get("after")
        after_entry = (
            (str(after["kind"]), str(after["id"]))
            if isinstance(after, dict) and after.get("kind") and after.get("id")
            else None
        )
        try:
            res = await asyncio.to_thread(
                session.ocr_crop_region,
                str(payload.get("source_image_id") or ""),
                [float(v) for v in bbox[:4]],
                target_kind=str(payload.get("target_kind") or ""),
                target_id=str(payload.get("target_id") or ""),
                mode=str(payload.get("mode") or "replace"),
                attach_crop=bool(payload.get("attach_crop", True)),
                label=str(payload.get("label") or ""),
                after_entry=after_entry,
            )
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {**res, "state": session.snapshot()}

    @app.delete("/api/crops/{target_kind}/{target_id}/{crop_id}")
    async def delete_crop(target_kind: str, target_id: str, crop_id: str) -> dict[str, Any]:
        try:
            session.delete_crop(target_kind, target_id, crop_id)
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {"ok": True, "state": session.snapshot()}

    @app.get("/api/services/{service_name}/logs")
    async def get_service_logs(service_name: str, lines: int = Query(default=80, ge=1, le=500)) -> dict[str, Any]:
        try:
            log_text = session.get_service_log_tail(service_name, lines=lines)
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {"name": service_name, "log": log_text}

    @app.post("/api/services/{service_name}/{action}")
    async def control_service(service_name: str, action: str) -> dict[str, Any]:
        try:
            res = await asyncio.to_thread(session.control_service, service_name, action)
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return res

    @app.get("/api/settings")
    async def get_settings() -> dict[str, Any]:
        try:
            return session.get_settings()
        except Exception as exc:
            raise _handle_session_error(exc) from exc

    @app.put("/api/settings")
    async def update_settings(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(session.update_settings, payload)
        except Exception as exc:
            raise _handle_session_error(exc) from exc

    @app.post("/api/files")
    async def upload_files(
        files: list[UploadFile] = File(...),
        password: str | None = Form(default=None),
        passwords: str | None = Form(default=None),
    ) -> dict[str, Any]:
        loaded: list[tuple[str, bytes]] = []
        for uf in files:
            data = await uf.read()
            if data:
                loaded.append((uf.filename or "page.png", data))
        if not loaded:
            raise HTTPException(status_code=400, detail="未接收到有效文件")

        pw_map: dict[str, str] | None = None
        if passwords:
            try:
                parsed_pws = json.loads(passwords)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"passwords 字段必须为合法 JSON 对象: {exc}") from exc
            if not isinstance(parsed_pws, dict):
                raise HTTPException(status_code=400, detail="passwords 字段必须为 JSON 对象")
            pw_map = {str(k): str(v) for k, v in parsed_pws.items() if v is not None}

        try:
            added = await asyncio.to_thread(
                session.add_images,
                loaded,
                pdf_password=password,
                pdf_passwords=pw_map,
            )
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {"added": added, "state": session.snapshot()}

    @app.put("/api/files/order")
    async def reorder_files(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        ordered_ids = payload.get("ordered_ids")
        if not isinstance(ordered_ids, list):
            raise HTTPException(status_code=400, detail="ordered_ids 必须为数组")
        images = session.reorder_images([str(x) for x in ordered_ids])
        return {"images": images, "state": session.snapshot()}

    @app.delete("/api/files/{file_id}")
    async def delete_file(file_id: str) -> dict[str, Any]:
        try:
            session.remove_image(file_id)
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {"ok": True, "state": session.snapshot()}

    @app.post("/api/ocr/backend")
    async def set_ocr_backend(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            state = session.set_ocr_backend(str(payload.get("backend") or ""))
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {"state": state}

    @app.post("/api/ocr/start")
    async def start_ocr(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        raw_ids = (payload or {}).get("image_ids")
        image_ids = [str(x) for x in raw_ids] if isinstance(raw_ids, list) else None
        try:
            state = session.start_ocr_batch(image_ids=image_ids)
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {"state": state}

    @app.post("/api/phase/switch-solver")
    async def switch_solver() -> dict[str, Any]:
        try:
            state = session.trigger_switch_to_solver()
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {"state": state}

    @app.post("/api/phase/switch-ocr")
    async def switch_ocr() -> dict[str, Any]:
        try:
            state = session.trigger_switch_to_ocr()
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {"state": state}

    @app.post("/api/contexts")
    async def create_context(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        body = payload or {}
        after = body.get("after")
        after_entry = (
            (str(after["kind"]), str(after["id"]))
            if isinstance(after, dict) and after.get("kind") and after.get("id")
            else None
        )
        ctx = session.create_context(
            content=str(body.get("content") or ""),
            title=str(body.get("title") or ""),
            is_global=bool(body.get("is_global", False)),
            after_entry=after_entry,
        )
        return {"context": ctx, "state": session.snapshot()}

    @app.patch("/api/contexts/{context_id}")
    async def update_context(context_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            ctx = session.update_context(
                context_id,
                content=str(payload["content"]) if "content" in payload else None,
                title=str(payload["title"]) if "title" in payload else None,
                is_global=bool(payload["is_global"]) if "is_global" in payload else None,
            )
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {"context": ctx, "state": session.snapshot()}

    @app.delete("/api/contexts/{context_id}")
    async def delete_context(context_id: str) -> dict[str, Any]:
        try:
            session.delete_context(context_id)
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {"ok": True, "state": session.snapshot()}

    @app.post("/api/contexts/{context_id}/rerun-stale")
    async def rerun_context_stale(
        context_id: str,
        payload: dict[str, Any] | None = Body(default=None),
    ) -> dict[str, Any]:
        only_stale = bool((payload or {}).get("only_stale", True))
        try:
            requeued = session.rerun_context_items(context_id, only_stale=only_stale)
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {"requeued": requeued, "state": session.snapshot()}

    @app.post("/api/items")
    async def create_item(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        body = payload or {}
        after = body.get("after")
        after_entry = (
            (str(after["kind"]), str(after["id"]))
            if isinstance(after, dict) and after.get("kind") and after.get("id")
            else None
        )
        try:
            item = session.create_item(
                text=str(body.get("text") or ""),
                context_id=str(body["context_id"]) if body.get("context_id") else None,
                label=str(body.get("label") or ""),
                after_entry=after_entry,
            )
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {"item": item, "state": session.snapshot()}

    @app.patch("/api/items/{item_id}")
    async def update_item(item_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        cascade = bool(payload.get("cascade", False))
        has_text_or_label = ("text" in payload) or ("label" in payload)
        has_ctx = "context_id" in payload
        try:
            if has_text_or_label:
                kwargs: dict[str, Any] = {}
                if "text" in payload:
                    kwargs["text"] = str(payload["text"])
                if "label" in payload:
                    kwargs["label"] = str(payload["label"])
                if has_ctx and not cascade:
                    raw_cid = payload["context_id"]
                    kwargs["context_id"] = str(raw_cid) if raw_cid else None
                item = session.update_item(item_id, **kwargs)
                if has_ctx and cascade:
                    raw_cid = payload["context_id"]
                    info = session.set_item_context(
                        item_id,
                        str(raw_cid) if raw_cid else None,
                        cascade=True,
                    )
                    return {**info, "state": session.snapshot()}
                return {"item": item, "cascaded_ids": [], "state": session.snapshot()}

            if has_ctx:
                raw_cid = payload["context_id"]
                info = session.set_item_context(
                    item_id,
                    str(raw_cid) if raw_cid else None,
                    cascade=cascade,
                )
                return {**info, "state": session.snapshot()}

            item = session.update_item(item_id)
            return {"item": item, "cascaded_ids": [], "state": session.snapshot()}
        except Exception as exc:
            raise _handle_session_error(exc) from exc

    @app.delete("/api/items/{item_id}")
    async def delete_item(item_id: str) -> dict[str, Any]:
        try:
            session.delete_item(item_id)
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {"ok": True, "state": session.snapshot()}

    @app.post("/api/entries/merge-up")
    async def merge_entry_up(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            merged = session.merge_with_previous(
                str(payload.get("kind") or ""),
                str(payload.get("id") or ""),
            )
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {"merged": merged, "state": session.snapshot()}

    @app.post("/api/entries/convert")
    async def convert_entry(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            converted = session.convert_entry_kind(
                str(payload.get("kind") or ""),
                str(payload.get("id") or ""),
            )
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {"converted": converted, "state": session.snapshot()}

    @app.post("/api/items/{item_id}/split")
    async def split_item(item_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            offset = int(payload.get("offset", -1))
            created = session.split_item(item_id, offset)
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {"created": created, "state": session.snapshot()}

    @app.post("/api/items/{item_id}/confirm")
    async def confirm_item(
        item_id: str,
        payload: dict[str, Any] | None = Body(default=None),
    ) -> dict[str, Any]:
        include_preceding = bool((payload or {}).get("include_preceding", True))
        try:
            if include_preceding:
                item, confirmed = session.confirm_through(item_id)
            else:
                item = session.confirm_item(item_id)
                confirmed = [item_id] if item.get("status") == "queued" else []
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {"item": item, "confirmed": confirmed, "state": session.snapshot()}

    @app.post("/api/items/confirm-batch")
    async def confirm_batch(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        raw_ids = (payload or {}).get("item_ids")
        item_ids = [str(x) for x in raw_ids] if isinstance(raw_ids, list) else None
        confirmed = session.confirm_batch(item_ids)
        return {"confirmed": confirmed, "state": session.snapshot()}

    @app.post("/api/items/{item_id}/rerun")
    async def rerun_item(item_id: str) -> dict[str, Any]:
        try:
            item = session.rerun_item(item_id)
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {"item": item, "state": session.snapshot()}

    @app.post("/api/items/{item_id}/prioritize")
    async def prioritize_item(item_id: str) -> dict[str, Any]:
        try:
            item = session.prioritize_item(item_id)
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {"item": item, "state": session.snapshot()}

    @app.post("/api/items/bind-batch")
    async def bind_batch(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        raw_ids = payload.get("item_ids")
        if not isinstance(raw_ids, list):
            raise HTTPException(status_code=400, detail="item_ids 必须为数组")
        raw_cid = payload.get("context_id")
        binding_source = str(payload.get("binding_source") or "manual")
        kwargs: dict[str, Any] = {"binding_source": binding_source}
        if "restore_active_context_id" in payload:
            raw_active = payload.get("restore_active_context_id")
            kwargs["restore_active_context_id"] = str(raw_active) if raw_active else None
        try:
            updated = session.bind_items_batch(
                [str(x) for x in raw_ids],
                str(raw_cid) if raw_cid else None,
                **kwargs,
            )
        except Exception as exc:
            raise _handle_session_error(exc) from exc
        return {"updated": updated, "state": session.snapshot()}

    @app.get("/api/export/answers")
    async def export_answers(format: str = Query(default="md")) -> PlainTextResponse:
        fmt = "txt" if format.strip().lower() == "txt" else "md"
        content = session.export_answers(fmt=fmt)
        ext = "txt" if fmt == "txt" else "md"
        media = "text/plain; charset=utf-8" if fmt == "txt" else "text/markdown; charset=utf-8"
        return PlainTextResponse(
            content,
            media_type=media,
            headers={"Content-Disposition": f'attachment; filename="answers.{ext}"'},
        )

    @app.get("/api/export/benchmark")
    async def export_benchmark() -> PlainTextResponse:
        content = session.export_benchmark()
        return PlainTextResponse(
            content,
            media_type="application/x-ndjson; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="exam_benchmark.jsonl"'},
        )

    return app


def run_exam_server(
    session: ExamSession,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    """Start local uvicorn server for the exam workbench and clean up session on exit."""
    try:
        import uvicorn
    except ImportError as exc:
        raise RuntimeError(
            "缺少 uvicorn 依赖，请安装: pip install -e '.[exam]'"
        ) from exc

    app = create_exam_app(session, close_on_shutdown=True, web_port=port)
    url = f"http://{host}:{port}"
    print(f"[exam] Session directory: {session.store.root}")
    print(f"[exam] Workbench URL: {url}")

    if open_browser:
        def _open() -> None:
            try:
                webbrowser.open(url)
            except Exception:
                pass

        threading.Timer(0.8, _open).start()

    try:
        uvicorn.run(app, host=host, port=port, log_level="warning")
    finally:
        session.close()

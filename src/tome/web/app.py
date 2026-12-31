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

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from tome.doctor import run_doctor
from tome.exam import ExamSession
from tome.ocr import PdfPasswordRequiredError
from tome.tools.python_calc import list_module_symbols, probe_python_environment

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_NO_CACHE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate",
    "Pragma": "no-cache",
}


class NoCacheStaticFiles(StaticFiles):
    """StaticFiles mount that disables browser caching for local workbench assets."""

    async def get_response(self, path: str, scope: Any):  # type: ignore[override]
        response = await super().get_response(path, scope)
        for k, v in _NO_CACHE_HEADERS.items():
            response.headers[k] = v
        return response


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


def _parse_bbox(payload: dict[str, Any]) -> list[float]:
    bbox = payload.get("bbox")
    if not isinstance(bbox, list) or len(bbox) < 4:
        raise HTTPException(status_code=400, detail="bbox 必须为 4 元归一化数组 [x, y, w, h]")
    try:
        return [float(v) for v in bbox[:4]]
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"bbox 坐标非法: {exc}") from exc


def _parse_after_entry(payload: dict[str, Any]) -> tuple[str, str] | None:
    after = payload.get("after")
    if isinstance(after, dict) and after.get("kind") and after.get("id"):
        return (str(after["kind"]), str(after["id"]))
    return None


def _register_core_routes(
    app: FastAPI,
    session: ExamSession,
    *,
    web_port: int | None = None,
) -> None:
    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(_STATIC_DIR / "index.html", headers=_NO_CACHE_HEADERS)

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
        shutdown_event = app.state.shutdown_event

        async def _gen():
            try:
                init_payload = {"event": "snapshot", "state": session.snapshot(probe_services=False)}
                yield f"data: {json.dumps(init_payload, ensure_ascii=False)}\n\n"
                idle_ticks = 0
                while not shutdown_event.is_set():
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

    @app.get("/api/services/{service_name}/logs")
    async def get_service_logs(
        service_name: str,
        lines: int = Query(default=80, ge=1, le=500),
    ) -> dict[str, Any]:
        log_text = session.get_service_log_tail(service_name, lines=lines)
        return {"name": service_name, "log": log_text}

    @app.get("/api/logs/events")
    async def get_event_logs(
        lines: int = Query(default=150, ge=1, le=1000),
    ) -> dict[str, Any]:
        events = session.get_event_log_tail(lines=lines)
        formatted_lines = [
            f"{ev.get('timestamp', '')} [{ev.get('event', '')}] "
            + json.dumps(
                {k: v for k, v in ev.items() if k not in ("timestamp", "event")},
                ensure_ascii=False,
            )
            for ev in events
        ]
        return {"events": events, "log": "\n".join(formatted_lines)}

    @app.post("/api/services/{service_name}/{action}")
    async def control_service(service_name: str, action: str) -> dict[str, Any]:
        return await asyncio.to_thread(session.control_service, service_name, action)

    @app.get("/api/settings")
    async def get_settings() -> dict[str, Any]:
        return session.get_settings()

    @app.put("/api/settings")
    async def update_settings(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        return await asyncio.to_thread(session.update_settings, payload)

    @app.post("/api/tools/python-calc/probe")
    async def probe_python_calc(payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
        exe = str(payload.get("python_executable") or "").strip()
        raw_libs = payload.get("libraries")
        libs = [str(x).strip() for x in raw_libs if str(x).strip()] if isinstance(raw_libs, list) else []
        raw_custom = payload.get("custom_injections")
        custom = raw_custom if isinstance(raw_custom, list) else []
        return await asyncio.to_thread(
            probe_python_environment,
            python_executable=exe,
            libraries=libs,
            custom_injections=custom,
        )

    @app.post("/api/tools/python-calc/inspect-module")
    async def inspect_python_calc_module(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        exe = str(payload.get("python_executable") or "").strip()
        mod_name = str(payload.get("module") or "").strip()
        query = str(payload.get("query") or "").strip()
        raw_limit = payload.get("limit", 80)
        try:
            limit = int(raw_limit)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"limit 必须为整数: {exc}") from exc
        return await asyncio.to_thread(
            list_module_symbols,
            mod_name,
            python_executable=exe,
            query=query,
            limit=limit,
        )

    @app.post("/api/ocr/backend")
    async def set_ocr_backend(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        state = session.set_ocr_backend(str(payload.get("backend") or ""))
        return {"state": state}

    @app.post("/api/ocr/start")
    async def start_ocr(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        raw_ids = (payload or {}).get("image_ids")
        image_ids = [str(x) for x in raw_ids] if isinstance(raw_ids, list) else None
        state = session.start_ocr_batch(image_ids=image_ids)
        return {"state": state}

    @app.post("/api/phase/switch-solver")
    async def switch_solver() -> dict[str, Any]:
        return {"state": session.trigger_switch_to_solver()}

    @app.post("/api/phase/switch-ocr")
    async def switch_ocr() -> dict[str, Any]:
        return {"state": session.trigger_switch_to_ocr()}


def _register_file_and_crop_routes(app: FastAPI, session: ExamSession) -> None:
    @app.get("/api/files/{file_id}")
    async def get_file(file_id: str) -> FileResponse:
        path = session.get_image_path(file_id)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="文件不存在")
        return FileResponse(path)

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

        added = await asyncio.to_thread(
            session.add_images,
            loaded,
            pdf_password=password,
            pdf_passwords=pw_map,
        )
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
        session.remove_image(file_id)
        return {"ok": True, "state": session.snapshot()}

    @app.post("/api/files/{file_id}/rotate")
    async def rotate_file(file_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            angle = int(payload.get("angle", 0))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="angle 必须为整数（-90、90、180 或 270）") from exc
        image = await asyncio.to_thread(session.rotate_image, file_id, angle)
        return {"image": image, "state": session.snapshot()}

    @app.post("/api/files/{file_id}/reocr")
    async def reocr_file(
        file_id: str,
        payload: dict[str, Any] | None = Body(default=None),
    ) -> dict[str, Any]:
        raw_backend = (payload or {}).get("backend")
        backend = str(raw_backend).strip().lower() if raw_backend else None
        state = session.reocr_image(file_id, backend=backend)
        return {"state": state}

    @app.get("/api/crops/{crop_id}")
    async def get_crop(crop_id: str) -> FileResponse:
        path = session.get_crop_path(crop_id)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="裁图文件不存在")
        return FileResponse(path)

    @app.post("/api/crops")
    async def create_crop(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        bbox = _parse_bbox(payload)
        crop = session.attach_crop(
            str(payload.get("source_image_id") or ""),
            bbox,
            target_kind=str(payload.get("target_kind") or ""),
            target_id=str(payload.get("target_id") or ""),
            label=str(payload.get("label") or ""),
        )
        return {"crop": crop, "state": session.snapshot()}

    @app.post("/api/crops/new-context")
    async def create_context_from_crop(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        bbox = _parse_bbox(payload)
        res = session.create_context_from_crop(
            str(payload.get("source_image_id") or ""),
            bbox,
            title=str(payload.get("title") or ""),
            content=str(payload.get("content") or ""),
            after_entry=_parse_after_entry(payload),
        )
        return {**res, "state": session.snapshot()}

    @app.post("/api/crops/ocr")
    async def ocr_crop_region(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        bbox = _parse_bbox(payload)
        res = await asyncio.to_thread(
            session.ocr_crop_region,
            str(payload.get("source_image_id") or ""),
            bbox,
            target_kind=str(payload.get("target_kind") or ""),
            target_id=str(payload.get("target_id") or ""),
            mode=str(payload.get("mode") or "replace"),
            attach_crop=bool(payload.get("attach_crop", True)),
            label=str(payload.get("label") or ""),
            after_entry=_parse_after_entry(payload),
        )
        return {**res, "state": session.snapshot()}

    @app.delete("/api/crops/{target_kind}/{target_id}/{crop_id}")
    async def delete_crop(target_kind: str, target_id: str, crop_id: str) -> dict[str, Any]:
        session.delete_crop(target_kind, target_id, crop_id)
        return {"ok": True, "state": session.snapshot()}


def _register_stream_routes(app: FastAPI, session: ExamSession) -> None:
    @app.post("/api/contexts")
    async def create_context(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        body = payload or {}
        ctx = session.create_context(
            content=str(body.get("content") or ""),
            title=str(body.get("title") or ""),
            is_global=bool(body.get("is_global", False)),
            after_entry=_parse_after_entry(body),
        )
        return {"context": ctx, "state": session.snapshot()}

    @app.patch("/api/contexts/{context_id}")
    async def update_context(context_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        ctx = session.update_context(
            context_id,
            content=str(payload["content"]) if "content" in payload else None,
            title=str(payload["title"]) if "title" in payload else None,
            is_global=bool(payload["is_global"]) if "is_global" in payload else None,
        )
        return {"context": ctx, "state": session.snapshot()}

    @app.delete("/api/contexts/{context_id}")
    async def delete_context(context_id: str) -> dict[str, Any]:
        session.delete_context(context_id)
        return {"ok": True, "state": session.snapshot()}

    @app.post("/api/contexts/{context_id}/rerun-stale")
    async def rerun_context_stale(
        context_id: str,
        payload: dict[str, Any] | None = Body(default=None),
    ) -> dict[str, Any]:
        only_stale = bool((payload or {}).get("only_stale", True))
        requeued = session.rerun_context_items(context_id, only_stale=only_stale)
        return {"requeued": requeued, "state": session.snapshot()}

    @app.post("/api/items")
    async def create_item(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        body = payload or {}
        item = session.create_item(
            text=str(body.get("text") or ""),
            context_id=str(body["context_id"]) if body.get("context_id") else None,
            label=str(body.get("label") or ""),
            after_entry=_parse_after_entry(body),
        )
        return {"item": item, "state": session.snapshot()}

    @app.patch("/api/items/{item_id}")
    async def update_item(item_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        cascade = bool(payload.get("cascade", False))
        has_text_or_label = ("text" in payload) or ("label" in payload)
        has_ctx = "context_id" in payload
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

    @app.delete("/api/items/{item_id}")
    async def delete_item(item_id: str) -> dict[str, Any]:
        session.delete_item(item_id)
        return {"ok": True, "state": session.snapshot()}

    @app.post("/api/entries/merge-up")
    async def merge_entry_up(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        merged = session.merge_with_previous(
            str(payload.get("kind") or ""),
            str(payload.get("id") or ""),
        )
        return {"merged": merged, "state": session.snapshot()}

    @app.post("/api/entries/convert")
    async def convert_entry(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        converted = session.convert_entry_kind(
            str(payload.get("kind") or ""),
            str(payload.get("id") or ""),
        )
        return {"converted": converted, "state": session.snapshot()}

    @app.post("/api/entries/split")
    async def split_entry(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        offset = int(payload.get("offset", -1))
        result = session.split_entry(
            str(payload.get("kind") or ""),
            str(payload.get("id") or ""),
            offset,
        )
        return {**result, "state": session.snapshot()}

    @app.post("/api/items/{item_id}/split")
    async def split_item(item_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        offset = int(payload.get("offset", -1))
        created = session.split_item(item_id, offset)
        return {"created": created, "state": session.snapshot()}

    @app.post("/api/items/{item_id}/confirm")
    async def confirm_item(
        item_id: str,
        payload: dict[str, Any] | None = Body(default=None),
    ) -> dict[str, Any]:
        include_preceding = bool((payload or {}).get("include_preceding", True))
        if include_preceding:
            item, confirmed = session.confirm_through(item_id)
        else:
            item = session.confirm_item(item_id)
            confirmed = [item_id] if item.get("status") == "queued" else []
        return {"item": item, "confirmed": confirmed, "state": session.snapshot()}

    @app.post("/api/items/confirm-batch")
    async def confirm_batch(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
        raw_ids = (payload or {}).get("item_ids")
        item_ids = [str(x) for x in raw_ids] if isinstance(raw_ids, list) else None
        confirmed = session.confirm_batch(item_ids)
        return {"confirmed": confirmed, "state": session.snapshot()}

    @app.post("/api/items/{item_id}/rerun")
    async def rerun_item(item_id: str) -> dict[str, Any]:
        return {"item": session.rerun_item(item_id), "state": session.snapshot()}

    @app.post("/api/items/{item_id}/prioritize")
    async def prioritize_item(item_id: str) -> dict[str, Any]:
        return {"item": session.prioritize_item(item_id), "state": session.snapshot()}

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
        updated = session.bind_items_batch(
            [str(x) for x in raw_ids],
            str(raw_cid) if raw_cid else None,
            **kwargs,
        )
        return {"updated": updated, "state": session.snapshot()}


def _register_export_routes(app: FastAPI, session: ExamSession) -> None:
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
            _app.state.shutdown_event.set()
            browser_timer = getattr(_app.state, "browser_timer", None)
            if browser_timer is not None:
                browser_timer.cancel()
            if close_on_shutdown:
                session.close()

    app = FastAPI(title="tome exam", lifespan=_lifespan)
    app.state.shutdown_event = threading.Event()
    if _STATIC_DIR.is_dir():
        app.mount("/static", NoCacheStaticFiles(directory=str(_STATIC_DIR)), name="static")

    async def _session_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        http_exc = _handle_session_error(exc)
        return JSONResponse(status_code=http_exc.status_code, content={"detail": http_exc.detail})

    for exc_type in (PdfPasswordRequiredError, KeyError, ValueError, RuntimeError):
        app.add_exception_handler(exc_type, _session_exception_handler)

    _register_core_routes(app, session, web_port=web_port)
    _register_file_and_crop_routes(app, session)
    _register_stream_routes(app, session)
    _register_export_routes(app, session)
    return app


def run_exam_server(
    session: ExamSession,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    """Start local uvicorn server for the exam workbench and clean up session on exit."""
    app: FastAPI | None = None
    browser_timer: threading.Timer | None = None
    try:
        try:
            import uvicorn
        except ImportError as exc:
            raise RuntimeError(
                "缺少 uvicorn 依赖，请安装: pip install -e '.[exam]'"
            ) from exc

        app = create_exam_app(session, close_on_shutdown=True, web_port=port)
        shutdown_event = app.state.shutdown_event
        url = f"http://{host}:{port}"
        print(f"[exam] Session directory: {session.store.root}")
        print(f"[exam] Workbench URL: {url}")

        if open_browser:
            def _open() -> None:
                if shutdown_event.is_set():
                    return
                try:
                    webbrowser.open(url)
                except Exception:
                    pass

            browser_timer = threading.Timer(0.8, _open)
            browser_timer.daemon = True
            app.state.browser_timer = browser_timer
            browser_timer.start()

        class _ExamServer(uvicorn.Server):
            async def shutdown(self, sockets=None) -> None:
                shutdown_event.set()
                await super().shutdown(sockets=sockets)

        config = uvicorn.Config(
            app,
            host=host,
            port=port,
            log_level="warning",
            timeout_graceful_shutdown=5,
        )
        _ExamServer(config).run()
    finally:
        if app is not None:
            app.state.shutdown_event.set()
        if browser_timer is not None:
            browser_timer.cancel()
        session.close()

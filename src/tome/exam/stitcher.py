"""OCR page stitching, cross-page continuation, context binding/cascade, and stream/crop editing."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from tome.ocr import (
    DraftBlock,
    PageDraft,
    decrypt_and_render_pdf,
    extract_context_scope,
    extract_numeric_label,
    is_pdf_upload,
    is_supported_upload_file,
    reconcile_question_warnings,
    validate_question_block,
)
from tome.ocr.splitter import (
    _MATERIAL_HEADING_RE,
    _line_option_letters,
    extract_material_title,
    extract_question_label,
    has_figure_cue,
    has_math_matrix_cue,
)
from tome.question import parse_question

from .models import ContextBlock, ExamImage, ImageCrop, QuestionItem, StreamEntry

if TYPE_CHECKING:
    from .session import ExamSession

UNSET: Any = object()
_NATURAL_NUM_RE = re.compile(r"(\d+)")


def natural_sort_key(filename: str) -> list[Any]:
    parts = _NATURAL_NUM_RE.split((filename or "").lower())
    return [int(p) if p.isdigit() else p for p in parts]


def merge_unique(dst: list[str], extra: list[str]) -> list[str]:
    out = list(dst)
    seen = set(out)
    for item in extra:
        if item and item not in seen:
            out.append(item)
            seen.add(item)
    return out


def merge_unique_crops(dst: list[ImageCrop], extra: list[ImageCrop]) -> list[ImageCrop]:
    out = list(dst)
    seen = {c.id for c in out}
    for c in extra:
        if c.id not in seen:
            out.append(c)
            seen.add(c.id)
    return out


def _join_block_text(a: str, b: str) -> str:
    return "\n".join(x for x in (a.rstrip(), b.lstrip()) if x)


def _merge_media_into(
    dst: ContextBlock | QuestionItem,
    src_image_ids: list[str],
    src_crops: list[ImageCrop] | None = None,
    src_has_figure: bool = False,
) -> None:
    dst.source_image_ids = merge_unique(dst.source_image_ids, src_image_ids)
    if src_crops:
        dst.crops = merge_unique_crops(dst.crops, src_crops)
    dst.has_figure = dst.has_figure or bool(src_has_figure)


def _fill_context_scope(ctx: ContextBlock) -> None:
    if ctx.scope_range is None or ctx.scope_count is None:
        inf_range, inf_cnt = extract_context_scope(f"{ctx.title}\n{ctx.content}")
        if ctx.scope_range is None and inf_range is not None:
            ctx.scope_range = list(inf_range)
        if ctx.scope_count is None and inf_cnt is not None:
            ctx.scope_count = inf_cnt


def leading_option_letter(text: str) -> str:
    for ln in (text or "").splitlines():
        if ln.strip():
            letters = _line_option_letters(ln)
            return letters[0] if letters else ""
    return ""


def trailing_option_letters(text: str) -> str:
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


class StreamStitcher:
    """Manages uploaded images, OCR page stitching, context binding, stream edits, and crops."""

    def __init__(self, session: ExamSession) -> None:
        self._session = session

    @staticmethod
    def _sync_item_label_from_text_locked(
        item: QuestionItem,
        old_text: str,
        new_text: str,
        explicit_label: str | None,
    ) -> bool:
        """Auto-fill or refresh item.label from the leading question number without clobbering custom labels."""
        old_ext = extract_question_label(old_text)
        new_ext = extract_question_label(new_text)
        prev_label = item.label
        if explicit_label is None:
            if new_ext and (not prev_label or prev_label == old_ext):
                item.label = new_ext
                return item.label != prev_label
            return False

        cleaned = explicit_label.strip()
        if not cleaned:
            if not prev_label and new_ext:
                item.label = new_ext
                return True
            item.label = ""
            return False

        if cleaned == prev_label == old_ext and new_ext and new_ext != old_ext:
            item.label = new_ext
            return True

        item.label = cleaned
        return False

    def refresh_question_review_locked(self) -> None:
        """Refresh option warnings from the current question sequence."""
        s = self._session
        items: list[QuestionItem] = []
        seen: set[str] = set()
        for entry in s._stream_order:
            if entry.kind != "question" or entry.id in seen:
                continue
            item = s._items.get(entry.id)
            if item is not None:
                items.append(item)
                seen.add(entry.id)
        for qid, item in s._items.items():
            if qid not in seen:
                items.append(item)
                seen.add(qid)

        observed_choice = [
            bool(
                parse_question(item.text).is_choice
                or leading_option_letter(item.text)
                or trailing_option_letters(item.text)
            )
            for item in items
        ]
        expect_choice = list(observed_choice)
        start = 0
        while start < len(items):
            if observed_choice[start]:
                start += 1
                continue
            end = start + 1
            while end < len(items) and not observed_choice[end]:
                end += 1
            if start > 0 and end < len(items) and observed_choice[start - 1] and observed_choice[end]:
                expect_choice[start:end] = [True] * (end - start)
            start = end

        for item, expected in zip(items, expect_choice):
            item.parse_warnings = reconcile_question_warnings(
                item.text,
                item.parse_warnings,
                expect_choice=expected,
            )

    # ------------------------------------------------------------------
    # Image batch management
    # ------------------------------------------------------------------

    def add_images(
        self,
        files: list[tuple[str, bytes]],
        *,
        pdf_password: str | None = None,
        pdf_passwords: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        if not files:
            return []
        s = self._session
        sorted_files = sorted(files, key=lambda pair: natural_sort_key(pair[0]))
        max_side = s.get_max_image_side()
        pw_map = pdf_passwords or {}

        prepared: list[tuple[str, str, bytes, list[Any] | None]] = []
        for filename, raw_bytes in sorted_files:
            if not raw_bytes:
                continue
            if not is_supported_upload_file(filename, raw_bytes):
                raise ValueError(f"不支持的文件格式: {filename}（仅支持图片与 PDF 文件）")
            if is_pdf_upload(filename, raw_bytes):
                pw = pw_map.get(filename)
                if pw is None:
                    pw = pdf_password
                clean_pdf_bytes, rendered_pages = decrypt_and_render_pdf(
                    raw_bytes,
                    max_side=max_side,
                    password=pw,
                    filename=filename,
                )
                prepared.append(("pdf", filename, clean_pdf_bytes, rendered_pages))
            else:
                prepared.append(("image", filename, raw_bytes, None))

        if not prepared:
            return []

        added: list[dict[str, Any]] = []
        with s._lock:
            for kind, filename, raw_bytes, rendered_pages in prepared:
                if kind == "pdf":
                    pdf_id = f"pdf_{s._next_pdf_num:03d}"
                    s._next_pdf_num += 1
                    orig_name = filename or f"{pdf_id}.pdf"
                    stem = Path(orig_name).stem or pdf_id
                    stored_pdf_path = s.store.save_pdf_bytes(pdf_id, orig_name, raw_bytes)
                    for rp in rendered_pages or []:
                        image_id = f"img_{s._next_image_num:03d}"
                        s._next_image_num += 1
                        stored_path = s.store.save_image_bytes(
                            image_id,
                            f"{stem}_p{rp.page_index + 1:03d}.jpg",
                            rp.image_bytes,
                        )
                        img = ExamImage(
                            id=image_id,
                            filename=f"{orig_name} [P{rp.page_index + 1}]",
                            stored_path=stored_path,
                            order=len(s._image_order),
                            status="uploaded",
                            source_kind="pdf_page",
                            pdf_path=stored_pdf_path,
                            pdf_page_index=rp.page_index,
                            pdf_has_text=bool(rp.probe.extractable),
                        )
                        s._images[image_id] = img
                        s._image_order.append(image_id)
                        added.append(img.to_dict())
                else:
                    image_id = f"img_{s._next_image_num:03d}"
                    s._next_image_num += 1
                    stored_path = s.store.save_image_bytes(image_id, filename, raw_bytes)
                    img = ExamImage(
                        id=image_id,
                        filename=filename or f"{image_id}.png",
                        stored_path=stored_path,
                        order=len(s._image_order),
                        status="uploaded",
                        source_kind="image",
                    )
                    s._images[image_id] = img
                    s._image_order.append(image_id)
                    added.append(img.to_dict())
            self.resequence_images_locked()
            s._persist_locked()
        s._emit_snapshot()
        return added

    def reorder_images(self, ordered_ids: list[str]) -> list[dict[str, Any]]:
        s = self._session
        with s._lock:
            valid = [iid for iid in ordered_ids if iid in s._images]
            seen = set(valid)
            for iid in s._image_order:
                if iid not in seen:
                    valid.append(iid)
            s._image_order = valid
            self.resequence_images_locked()
            s._persist_locked()
            out = [s._images[iid].to_dict() for iid in s._image_order]
        s._emit_snapshot()
        return out

    def remove_image(self, image_id: str) -> None:
        s = self._session
        with s._lock:
            img = s._images.get(image_id)
            if img is None:
                raise KeyError(f"图片不存在: {image_id}")
            if img.status == "ocr_running":
                raise RuntimeError("该图片正在 OCR 中，无法删除。")
            del s._images[image_id]
            s._image_order = [iid for iid in s._image_order if iid != image_id]
            self.resequence_images_locked()
            s.store.delete_image_file(img.stored_path)
            if img.pdf_path and not any(
                other.pdf_path == img.pdf_path for other in s._images.values()
            ):
                s.store.delete_image_file(img.pdf_path)
            s._persist_locked()
        s._emit_snapshot()

    def rotate_image(self, image_id: str, angle: int) -> dict[str, Any]:
        """Rotate an uploaded image file in place, bump revision, and mark it for image OCR."""
        s = self._session
        with s._lock:
            img = s._images.get(image_id)
            if img is None:
                raise KeyError(f"图片不存在: {image_id}")
            if img.status == "ocr_running":
                raise RuntimeError("该图片正在 OCR 中，暂不可旋转。")
            width, height = s.store.rotate_image_file(img.stored_path, angle)
            img.revision += 1
            img.force_image_ocr = True
            if img.source_kind == "pdf_page":
                img.pdf_has_text = False
            s._persist_locked()
            s.store.append_event(
                "user_edit",
                action="rotate_image",
                target={"kind": "image", "id": image_id},
                angle=angle,
                revision=img.revision,
                width=width,
                height=height,
            )
            out = img.to_dict()
        s._emit_snapshot()
        return out

    def get_image_path(self, image_id: str) -> Path:
        s = self._session
        with s._lock:
            img = s._images.get(image_id)
            if img is None:
                raise KeyError(f"图片不存在: {image_id}")
            return s.store.resolve_image_path(img.stored_path)

    def resequence_images_locked(self) -> None:
        s = self._session
        for idx, iid in enumerate(s._image_order):
            s._images[iid].order = idx

    # ------------------------------------------------------------------
    # OCR page ingestion, cross-page continuation & initial binding
    # ------------------------------------------------------------------

    def ingest_page_draft_locked(self, draft: PageDraft) -> None:
        self.ingest_blocks_locked(draft.blocks, default_image_id=draft.image_id)

    def ingest_blocks_locked(
        self,
        blocks: Sequence[DraftBlock],
        *,
        default_image_id: str = "",
    ) -> None:
        s = self._session
        for blk_idx, blk in enumerate(blocks):
            src_ids = (
                list(blk.source_image_ids)
                if blk.source_image_ids
                else ([default_image_id] if default_image_id else [])
            )
            if blk.kind == "context":
                # Auto-stitch unheaded cross-page/cross-batch continuation into a trailing non-global context.
                if (
                    blk_idx == 0
                    and not blk.is_global
                    and not blk.label.strip()
                    and blk.scope_range is None
                    and blk.scope_count is None
                    and not _MATERIAL_HEADING_RE.match((blk.text or "").strip())
                    and s._stream_order
                    and s._stream_order[-1].kind == "context"
                ):
                    prev_ctx = s._contexts.get(s._stream_order[-1].id)
                    if prev_ctx is not None and not prev_ctx.is_global:
                        prev_ctx.content = _join_block_text(prev_ctx.content, blk.text)
                        prev_ctx.version += 1
                        _merge_media_into(prev_ctx, src_ids, src_has_figure=blk.has_figure)
                        _fill_context_scope(prev_ctx)
                        continue

                cid = f"C{s._next_context_num}"
                s._next_context_num += 1
                title = (
                    blk.label.strip()
                    if blk.label.strip()
                    else ("考生须知" if blk.is_global else f"共享材料 {cid}")
                )
                ctx = ContextBlock(
                    id=cid,
                    title=title,
                    content=blk.text,
                    version=1,
                    source_image_ids=src_ids,
                    scope_range=list(blk.scope_range) if blk.scope_range is not None else None,
                    scope_count=blk.scope_count,
                    is_global=bool(blk.is_global),
                    has_figure=bool(blk.has_figure),
                )
                _fill_context_scope(ctx)
                s._contexts[cid] = ctx
                s._stream_order.append(StreamEntry("context", cid))
                if not ctx.is_global:
                    s._active_context_id = cid
            else:
                # Auto-stitch cross-page/cross-batch continuations into the trailing draft question card:
                # 1. Trailing draft question has no options yet (mid-stem split or stem followed by A..D), OR
                # 2. Trailing draft question has partial options (A..k) and new block starts with exact next option.
                if blk_idx == 0 and not blk.label.strip() and s._stream_order:
                    last_entry = s._stream_order[-1]
                    if last_entry.kind == "question":
                        prev_q = s._items.get(last_entry.id)
                        if prev_q is not None and prev_q.status == "draft":
                            prev_opts = trailing_option_letters(prev_q.text)
                            lead_opt = leading_option_letter(blk.text)
                            should_stitch = False
                            if not prev_opts:
                                should_stitch = True
                            elif lead_opt and lead_opt != "A":
                                expected_next = (
                                    "ABCDEFGH"[len(prev_opts)]
                                    if len(prev_opts) < 8
                                    else ""
                                )
                                if expected_next and lead_opt == expected_next:
                                    should_stitch = True
                            if should_stitch:
                                prev_q.text = _join_block_text(prev_q.text, blk.text)
                                _merge_media_into(prev_q, src_ids, src_has_figure=blk.has_figure)
                                prev_q.parse_warnings = validate_question_block(prev_q.text)
                                continue

                qid = f"Q{s._next_item_num}"
                s._next_item_num += 1
                label = blk.label.strip() or extract_question_label(blk.text)
                bound_ctx_id, binding_source = self.resolve_initial_binding_locked(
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
                    source_image_ids=src_ids,
                    status="draft",
                    parse_warnings=list(blk.warnings),
                    has_figure=bool(blk.has_figure),
                )
                s._items[qid] = item
                s._stream_order.append(StreamEntry("question", qid))

    def rebuild_stream_after_reocr_locked(
        self,
        target_image_id: str,
        fresh_draft: PageDraft,
        build_batches_fn: Any,
    ) -> dict[str, Any]:
        """Replace a page's draft text in the saved OCR stream and rerun cross-page splitting."""
        s = self._session

        def _is_item_protected(it: QuestionItem) -> bool:
            return (
                it.status in ("queued", "solving", "done")
                or bool(it.crops)
                or bool(it.user_edited)
            )

        protected_item_ids = {
            qid for qid, it in s._items.items() if _is_item_protected(it)
        }
        protected_ctx_ids = {
            s._items[qid].context_id
            for qid in protected_item_ids
            if s._items[qid].context_id
        }
        for cid, ctx in s._contexts.items():
            if ctx.crops or ctx.user_edited:
                protected_ctx_ids.add(cid)

        def _draft_for(iid: str) -> PageDraft | None:
            if iid == target_image_id:
                return fresh_draft
            return s.store.load_ocr_draft(iid)

        def _entry_is_protected(entry: StreamEntry) -> bool:
            if entry.kind == "question":
                return entry.id in protected_item_ids
            return entry.id in protected_ctx_ids

        def _entry_sources(entry: StreamEntry) -> list[str]:
            if entry.kind == "question":
                obj_q = s._items.get(entry.id)
                return list(obj_q.source_image_ids) if obj_q is not None else []
            obj_c = s._contexts.get(entry.id)
            return list(obj_c.source_image_ids) if obj_c is not None else []

        # Fast path: no solved/queued/edited/cropped cards exist -> full clean stream rebuild.
        if not protected_item_ids and not protected_ctx_ids:
            ordered_drafts: list[PageDraft] = []
            window_pages: list[str] = []
            for iid in s._image_order:
                img = s._images.get(iid)
                if img is None:
                    continue
                if iid != target_image_id and img.status != "done":
                    continue
                d = _draft_for(iid)
                if d is not None:
                    ordered_drafts.append(d)
                    window_pages.append(iid)
            removed_count = len(s._stream_order)
            s._contexts.clear()
            s._items.clear()
            s._stream_order.clear()
            s._active_context_id = None
            s._next_context_num = 1
            s._next_item_num = 1
            for blocks, default_iid in build_batches_fn(ordered_drafts):
                if blocks:
                    self.ingest_blocks_locked(blocks, default_image_id=default_iid)
            return {
                "mode": "full_stream_rebuild",
                "window_pages": window_pages,
                "removed_count": removed_count,
                "added_count": len(s._stream_order),
            }

        # Protected window rebuild: expand contiguous unlocked done pages around target_image_id.
        if target_image_id not in s._image_order:
            return {
                "mode": "window_stream_rebuild",
                "window_pages": [],
                "removed_count": 0,
                "added_count": 0,
            }
        order_pos = {iid: i for i, iid in enumerate(s._image_order)}
        protected_pages: set[str] = set()
        for entry in s._stream_order:
            if _entry_is_protected(entry):
                for sid in _entry_sources(entry):
                    protected_pages.add(sid)

        target_pos = order_pos[target_image_id]
        left = target_pos
        while left > 0:
            prev_id = s._image_order[left - 1]
            prev_img = s._images.get(prev_id)
            if prev_img is not None and prev_img.status == "done" and prev_id not in protected_pages:
                left -= 1
            else:
                break
        right = target_pos
        while right + 1 < len(s._image_order):
            nxt_id = s._image_order[right + 1]
            nxt_img = s._images.get(nxt_id)
            if nxt_img is not None and nxt_img.status == "done" and nxt_id not in protected_pages:
                right += 1
            else:
                break

        window_pages = [
            iid
            for iid in s._image_order[left : right + 1]
            if iid == target_image_id
            or (s._images.get(iid) is not None and s._images[iid].status == "done")
        ]
        if target_image_id in protected_pages:
            # Target page itself owns protected cards; do not tear them down.
            return {
                "mode": "skipped_protected",
                "window_pages": [target_image_id],
                "removed_count": 0,
                "added_count": 0,
            }
        window_set = set(window_pages)

        remove_indices: list[int] = []
        for idx, entry in enumerate(s._stream_order):
            if _entry_is_protected(entry):
                continue
            srcs = _entry_sources(entry)
            if srcs and all(sid in window_set for sid in srcs):
                remove_indices.append(idx)

        if remove_indices:
            insert_idx = remove_indices[0]
        else:
            insert_idx = len(s._stream_order)
            for idx, entry in enumerate(s._stream_order):
                srcs = [order_pos[sid] for sid in _entry_sources(entry) if sid in order_pos]
                if srcs and min(srcs) > target_pos:
                    insert_idx = idx
                    break

        remove_set = set(remove_indices)
        removed_ctx_ids: set[str] = set()
        kept_entries: list[StreamEntry] = []
        shift_before = 0
        for idx, entry in enumerate(s._stream_order):
            if idx in remove_set:
                if idx < insert_idx:
                    shift_before += 1
                if entry.kind == "question":
                    s._items.pop(entry.id, None)
                else:
                    removed_ctx_ids.add(entry.id)
                    s._contexts.pop(entry.id, None)
            else:
                kept_entries.append(entry)

        if removed_ctx_ids:
            for it in s._items.values():
                if it.context_id in removed_ctx_ids:
                    it.context_id = None

        insert_pos = max(0, min(len(kept_entries), insert_idx - shift_before))
        head_entries = kept_entries[:insert_pos]
        tail_entries = kept_entries[insert_pos:]

        prev_active: str | None = None
        for entry in reversed(head_entries):
            if entry.kind == "context":
                ctx = s._contexts.get(entry.id)
                if ctx is not None and not ctx.is_global:
                    prev_active = ctx.id
                    break

        window_drafts: list[PageDraft] = []
        for iid in window_pages:
            d = _draft_for(iid)
            if d is not None:
                window_drafts.append(d)

        s._stream_order = head_entries
        s._active_context_id = prev_active
        before_len = len(s._stream_order)
        for blocks, default_iid in build_batches_fn(window_drafts):
            if blocks:
                self.ingest_blocks_locked(blocks, default_image_id=default_iid)
        added_count = len(s._stream_order) - before_len
        s._stream_order.extend(tail_entries)

        if tail_entries:
            final_active: str | None = None
            for entry in reversed(s._stream_order):
                if entry.kind == "context":
                    ctx = s._contexts.get(entry.id)
                    if ctx is not None and not ctx.is_global:
                        final_active = ctx.id
                        break
            s._active_context_id = final_active

        return {
            "mode": "window_stream_rebuild",
            "window_pages": window_pages,
            "removed_count": len(remove_indices),
            "added_count": added_count,
        }

    def resolve_initial_binding_locked(
        self,
        *,
        label: str,
        uses_context: str,
        breaks_context: bool,
    ) -> tuple[str | None, str]:
        """Determine pre-binding for an ingested question using section breaks, scope range/count, and VLM hints."""
        s = self._session
        if breaks_context or uses_context == "none":
            s._active_context_id = None
            return None, ("vlm" if uses_context == "none" else "scope")

        active_id = s._active_context_id
        if not active_id or active_id not in s._contexts:
            return None, "auto"

        ctx = s._contexts[active_id]
        if ctx.scope_range and len(ctx.scope_range) == 2:
            start_num, end_num = ctx.scope_range
            q_num = extract_numeric_label(label)
            if q_num is not None:
                if q_num > end_num:
                    s._active_context_id = None
                    return None, "scope"
                if start_num <= q_num <= end_num:
                    return ctx.id, "scope"

        if ctx.scope_count is not None and ctx.scope_count >= 1:
            bound_already = sum(1 for it in s._items.values() if it.context_id == ctx.id)
            if bound_already >= ctx.scope_count:
                s._active_context_id = None
                return None, "scope"
            return ctx.id, "scope"

        if uses_context in ("current", "previous"):
            return ctx.id, "vlm"
        return ctx.id, "auto"

    # ------------------------------------------------------------------
    # Shared context & question CRUD + binding / cascade-unbinding
    # ------------------------------------------------------------------

    def create_context(
        self,
        *,
        content: str = "",
        title: str = "",
        is_global: bool = False,
        after_entry: tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        s = self._session
        with s._lock:
            cid = f"C{s._next_context_num}"
            s._next_context_num += 1
            ctx = ContextBlock(
                id=cid,
                title=(title or "").strip() or f"共享材料 {cid}",
                content=content or "",
                version=1,
                is_global=bool(is_global),
            )
            s._contexts[cid] = ctx
            self.insert_stream_entry_locked(StreamEntry("context", cid), after_entry)
            if not ctx.is_global:
                s._active_context_id = cid
            s._persist_locked()
            out = ctx.to_dict()
        s._emit_snapshot()
        return out

    def update_context(
        self,
        context_id: str,
        *,
        content: str | None = None,
        title: str | None = None,
        is_global: bool | None = None,
    ) -> dict[str, Any]:
        s = self._session
        with s._lock:
            ctx = s._contexts.get(context_id)
            if ctx is None:
                raise KeyError(f"共享材料不存在: {context_id}")
            if title is not None and title.strip():
                ctx.title = title.strip()
                ctx.user_edited = True
            if content is not None and content != ctx.content:
                ctx.content = content
                ctx.version += 1
                ctx.user_edited = True
            if is_global is not None and bool(is_global) != ctx.is_global:
                ctx.is_global = bool(is_global)
                ctx.version += 1
                ctx.user_edited = True
                if ctx.is_global and s._active_context_id == context_id:
                    s._active_context_id = None
            s._persist_locked()
            s.store.append_event(
                "user_edit",
                action="update_context",
                target={"kind": "context", "id": context_id},
                version=ctx.version,
            )
            out = ctx.to_dict()
        s._emit_snapshot()
        return out

    def _rebind_context_refs_locked(self, old_cid: str, new_cid: str | None) -> None:
        s = self._session
        for it in s._items.values():
            if it.context_id == old_cid:
                it.context_id = new_cid
        if s._active_context_id == old_cid:
            s._active_context_id = new_cid

    def delete_context(self, context_id: str) -> None:
        s = self._session
        with s._lock:
            if context_id not in s._contexts:
                raise KeyError(f"共享材料不存在: {context_id}")
            del s._contexts[context_id]
            s._stream_order = [
                e for e in s._stream_order if not (e.kind == "context" and e.id == context_id)
            ]
            self._rebind_context_refs_locked(context_id, None)
            s._persist_locked()
            s.store.append_event(
                "user_edit",
                action="delete",
                target={"kind": "context", "id": context_id},
            )
        s._emit_snapshot()

    def create_item(
        self,
        *,
        text: str = "",
        context_id: str | None = None,
        label: str = "",
        after_entry: tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        s = self._session
        with s._lock:
            if context_id and context_id not in s._contexts:
                raise KeyError(f"共享材料不存在: {context_id}")
            qid = f"Q{s._next_item_num}"
            s._next_item_num += 1
            item = QuestionItem(
                id=qid,
                label=(label or "").strip() or extract_question_label(text),
                text=text or "",
                context_id=context_id or None,
                status="draft",
                parse_warnings=validate_question_block(text) if (text or "").strip() else [],
            )
            s._items[qid] = item
            self.insert_stream_entry_locked(StreamEntry("question", qid), after_entry)
            s._persist_locked()
            out = item.to_dict(s._contexts)
        s._emit_snapshot()
        return out

    def update_item(
        self,
        item_id: str,
        *,
        text: str | None = None,
        context_id: str | None = UNSET,
        label: str | None = None,
        cascade_context: bool = False,
    ) -> dict[str, Any]:
        s = self._session
        with s._lock:
            it = s._items.get(item_id)
            if it is None:
                raise KeyError(f"题目不存在: {item_id}")
            if it.status == "solving":
                raise RuntimeError("题目正在求解中，暂不可编辑。")
            old_text = it.text
            auto_label_applied = False
            if text is not None:
                it.text = text
                it.parse_warnings = validate_question_block(text) if text.strip() else []
                it.user_edited = True
                auto_label_applied = self._sync_item_label_from_text_locked(
                    it, old_text, text, label
                )
            elif label is not None:
                it.label = label.strip()
                it.user_edited = True
            if context_id is not UNSET:
                self.apply_item_context_locked(
                    item_id,
                    context_id,
                    cascade=cascade_context,
                )
            s._persist_locked()
            s.store.append_event(
                "user_edit",
                action="update_item",
                target={"kind": "question", "id": item_id},
                label=it.label,
                auto_label_applied=auto_label_applied,
            )
            out = it.to_dict(s._contexts)
        s._emit_snapshot()
        return out

    def set_item_context(
        self,
        item_id: str,
        context_id: str | None,
        *,
        cascade: bool = True,
    ) -> dict[str, Any]:
        """Rebind or unbind a question's shared context, optionally cascading to contiguous draft siblings."""
        s = self._session
        with s._lock:
            it = s._items.get(item_id)
            if it is None:
                raise KeyError(f"题目不存在: {item_id}")
            if it.status == "solving":
                raise RuntimeError("题目正在求解中，暂不可调整材料绑定。")
            info = self.apply_item_context_locked(item_id, context_id, cascade=cascade)
            s._persist_locked()
            info["item"] = it.to_dict(s._contexts)
        s._emit_snapshot()
        return info

    def apply_item_context_locked(
        self,
        item_id: str,
        context_id: str | None,
        *,
        cascade: bool,
    ) -> dict[str, Any]:
        s = self._session
        it = s._items[item_id]
        new_ctx = str(context_id) if context_id else None
        if new_ctx and new_ctx not in s._contexts:
            raise KeyError(f"共享材料不存在: {new_ctx}")
        old_ctx = it.context_id
        prev_active = s._active_context_id

        it.context_id = new_ctx
        it.binding_source = "manual"

        cascaded_ids: list[str] = []
        if cascade and new_ctx != old_ctx:
            try:
                idx = self.find_stream_index_locked("question", item_id)
            except KeyError:
                idx = -1
            if idx >= 0:
                has_later_context = False
                for entry in s._stream_order[idx + 1 :]:
                    if entry.kind == "context":
                        has_later_context = True
                        break
                    nxt = s._items.get(entry.id)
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
                if not has_later_context and s._active_context_id == old_ctx:
                    s._active_context_id = new_ctx

        return {
            "old_context_id": old_ctx,
            "new_context_id": new_ctx,
            "cascaded_ids": cascaded_ids,
            "previous_active_context_id": prev_active,
        }

    def bind_items_batch(
        self,
        item_ids: list[str],
        context_id: str | None,
        *,
        binding_source: str = "manual",
        restore_active_context_id: str | None = UNSET,
    ) -> list[str]:
        s = self._session
        updated: list[str] = []
        with s._lock:
            if context_id and context_id not in s._contexts:
                raise KeyError(f"共享材料不存在: {context_id}")
            for iid in item_ids:
                it = s._items.get(iid)
                if it is None or it.status == "solving":
                    continue
                it.context_id = context_id or None
                it.binding_source = binding_source
                updated.append(iid)
            if restore_active_context_id is not UNSET:
                if not restore_active_context_id or restore_active_context_id in s._contexts:
                    s._active_context_id = restore_active_context_id or None
            if updated or restore_active_context_id is not UNSET:
                s._persist_locked()
        if updated or restore_active_context_id is not UNSET:
            s._emit_snapshot()
        return updated

    def delete_item(self, item_id: str) -> None:
        s = self._session
        with s._lock:
            it = s._items.get(item_id)
            if it is None:
                raise KeyError(f"题目不存在: {item_id}")
            if it.status == "solving":
                raise RuntimeError("题目正在求解中，无法删除。")
            del s._items[item_id]
            s._stream_order = [
                e for e in s._stream_order if not (e.kind == "question" and e.id == item_id)
            ]
            s._persist_locked()
            s.store.append_event(
                "user_edit",
                action="delete",
                target={"kind": "question", "id": item_id},
            )
        s._emit_snapshot()

    # ------------------------------------------------------------------
    # Region cropping helpers
    # ------------------------------------------------------------------

    def create_crop_object_locked(
        self,
        source_image_id: str,
        bbox: Sequence[float],
        *,
        label: str = "",
    ) -> ImageCrop:
        s = self._session
        img = s._images.get(source_image_id)
        if img is None:
            raise KeyError(f"原图不存在: {source_image_id}")
        img_path = s.store.resolve_image_path(img.stored_path)
        crop_id = f"crop_{s._next_crop_num:03d}"
        s._next_crop_num += 1
        stored_path, norm_bbox, w, h = s.store.save_crop_from_image(crop_id, img_path, bbox)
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
        s = self._session
        with s._lock:
            for ctx in s._contexts.values():
                for c in ctx.crops:
                    if c.id == crop_id:
                        return s.store.resolve_image_path(c.stored_path)
            for it in s._items.values():
                for c in it.crops:
                    if c.id == crop_id:
                        return s.store.resolve_image_path(c.stored_path)
        # Fallback: direct file in crops_dir if recently created for transient VLM crop OCR.
        cand = (s.store.crops_dir / f"{crop_id}.jpg").resolve()
        if s.store.crops_dir in cand.parents and cand.is_file():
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
        s = self._session
        kind = str(target_kind or "").strip().lower()
        with s._lock:
            if kind == "context":
                ctx = s._contexts.get(target_id)
                if ctx is None:
                    raise KeyError(f"共享材料不存在: {target_id}")
                crop = self.create_crop_object_locked(source_image_id, bbox, label=label)
                ctx.crops.append(crop)
                ctx.source_image_ids = merge_unique(ctx.source_image_ids, [source_image_id])
                ctx.version += 1
                ctx.user_edited = True
            elif kind == "question":
                it = s._items.get(target_id)
                if it is None:
                    raise KeyError(f"题目不存在: {target_id}")
                if it.status == "solving":
                    raise RuntimeError("题目正在求解中，暂不可修改附图。")
                crop = self.create_crop_object_locked(source_image_id, bbox, label=label)
                it.crops.append(crop)
                it.source_image_ids = merge_unique(it.source_image_ids, [source_image_id])
                it.user_edited = True
            else:
                raise ValueError(f"未知目标类型: {target_kind!r}")
            s._persist_locked()
            s._solver_cv.notify_all()
            out = crop.to_dict()
        s._emit_snapshot()
        return out

    def delete_crop(self, target_kind: str, target_id: str, crop_id: str) -> None:
        s = self._session
        kind = str(target_kind or "").strip().lower()
        removed_path = ""
        with s._lock:
            if kind == "context":
                ctx = s._contexts.get(target_id)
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
                it = s._items.get(target_id)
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
                for container in (*s._contexts.values(), *s._items.values())
                for c in container.crops
            )
            if not still_used:
                s.store.delete_image_file(removed_path)
            s._persist_locked()
        s._emit_snapshot()

    def create_context_from_crop(
        self,
        source_image_id: str,
        bbox: Sequence[float],
        *,
        title: str = "",
        content: str = "",
        after_entry: tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        s = self._session
        with s._lock:
            crop = self.create_crop_object_locked(source_image_id, bbox, label=title)
            cid = f"C{s._next_context_num}"
            s._next_context_num += 1
            ctx = ContextBlock(
                id=cid,
                title=(title or "").strip() or f"图示材料 {cid}",
                content=content or "",
                version=1,
                source_image_ids=[source_image_id],
                has_figure=True,
                crops=[crop],
            )
            s._contexts[cid] = ctx
            self.insert_stream_entry_locked(StreamEntry("context", cid), after_entry)
            s._active_context_id = cid
            s._persist_locked()
            out = {"context": ctx.to_dict(), "crop": crop.to_dict()}
        s._emit_snapshot()
        return out

    def validate_crop_ocr_target_locked(self, mode_norm: str, kind: str, target_id: str) -> None:
        s = self._session
        if mode_norm in ("replace", "append"):
            if kind == "context" and target_id not in s._contexts:
                raise KeyError(f"共享材料不存在: {target_id}")
            if kind == "question":
                it = s._items.get(target_id)
                if it is None:
                    raise KeyError(f"题目不存在: {target_id}")
                if it.status == "solving":
                    raise RuntimeError("题目正在求解中，暂不可覆盖内容。")

    def apply_crop_ocr_result_locked(
        self,
        *,
        source_image_id: str,
        crop: ImageCrop,
        transcribed: str,
        mode_norm: str,
        kind: str,
        target_id: str,
        attach_crop: bool,
        label: str,
        after_entry: tuple[str, str] | None,
    ) -> dict[str, Any]:
        s = self._session
        applied: dict[str, Any] = {
            "text": transcribed,
            "crop": crop.to_dict(),
            "attached": False,
        }
        if mode_norm == "new_context":
            cid = f"C{s._next_context_num}"
            s._next_context_num += 1
            ctx = ContextBlock(
                id=cid,
                title=(label or "").strip() or f"共享材料 {cid}",
                content=transcribed,
                version=1,
                source_image_ids=[source_image_id],
                has_figure=bool(attach_crop),
                crops=[crop] if attach_crop else [],
            )
            s._contexts[cid] = ctx
            self.insert_stream_entry_locked(StreamEntry("context", cid), after_entry)
            s._active_context_id = cid
            applied["attached"] = bool(attach_crop)
            applied["target"] = {"kind": "context", "id": cid}
        elif mode_norm in ("replace", "append") and kind == "context" and target_id in s._contexts:
            ctx = s._contexts[target_id]
            new_content = (
                transcribed
                if mode_norm == "replace"
                else "\n\n".join(x for x in (ctx.content.rstrip(), transcribed) if x)
            )
            if new_content != ctx.content or attach_crop:
                ctx.content = new_content
                if attach_crop:
                    ctx.crops.append(crop)
                ctx.source_image_ids = merge_unique(ctx.source_image_ids, [source_image_id])
                ctx.version += 1
                ctx.user_edited = True
            applied["attached"] = bool(attach_crop)
            applied["target"] = {"kind": "context", "id": target_id}
        elif mode_norm in ("replace", "append") and kind == "question" and target_id in s._items:
            it = s._items[target_id]
            if it.status != "solving":
                old_text = it.text
                it.text = (
                    transcribed
                    if mode_norm == "replace"
                    else "\n\n".join(x for x in (it.text.rstrip(), transcribed) if x)
                )
                it.parse_warnings = validate_question_block(it.text) if it.text.strip() else []
                self._sync_item_label_from_text_locked(it, old_text, it.text, None)
                it.user_edited = True
                if attach_crop:
                    it.crops.append(crop)
                it.source_image_ids = merge_unique(it.source_image_ids, [source_image_id])
                applied["attached"] = bool(attach_crop)
                applied["target"] = {"kind": "question", "id": target_id}

        if not applied["attached"]:
            s.store.delete_image_file(crop.stored_path)
        s._persist_locked()
        return applied

    # ------------------------------------------------------------------
    # Stream structural edits: merge, convert, split
    # ------------------------------------------------------------------

    def merge_with_previous(self, kind: str, target_id: str) -> dict[str, Any]:
        """Merge a card upward into the immediately preceding entry in the continuous stream."""
        s = self._session
        with s._lock:
            idx = self.find_stream_index_locked(kind, target_id)
            if idx <= 0:
                raise ValueError("已是第一条卡片，无法继续向上合并。")
            prev = s._stream_order[idx - 1]
            cur = s._stream_order[idx]

            if cur.kind == "question" and prev.kind == "question":
                q_prev = s._items[prev.id]
                q_cur = s._items[cur.id]
                if q_prev.status == "solving" or q_cur.status == "solving":
                    raise RuntimeError("正在求解中的题目无法合并。")
                old_text = q_prev.text
                q_prev.text = _join_block_text(q_prev.text, q_cur.text)
                self._sync_item_label_from_text_locked(q_prev, old_text, q_prev.text, None)
                q_prev.user_edited = True
                _merge_media_into(q_prev, q_cur.source_image_ids, q_cur.crops, q_cur.has_figure)
                q_prev.parse_warnings = validate_question_block(q_prev.text)
                del s._items[q_cur.id]
                del s._stream_order[idx]
                merged_ref = {"kind": "question", "id": q_prev.id}

            elif cur.kind == "context" and prev.kind == "context":
                c_prev = s._contexts[prev.id]
                c_cur = s._contexts[cur.id]
                c_prev.content = _join_block_text(c_prev.content, c_cur.content)
                c_prev.version += 1
                c_prev.user_edited = True
                _merge_media_into(c_prev, c_cur.source_image_ids, c_cur.crops, c_cur.has_figure)
                self._rebind_context_refs_locked(c_cur.id, c_prev.id)
                del s._contexts[c_cur.id]
                del s._stream_order[idx]
                merged_ref = {"kind": "context", "id": c_prev.id}

            elif cur.kind == "question" and prev.kind == "context":
                c_prev = s._contexts[prev.id]
                q_cur = s._items[cur.id]
                if q_cur.status == "solving":
                    raise RuntimeError("正在求解中的题目无法合并。")
                c_prev.content = _join_block_text(c_prev.content, q_cur.text)
                c_prev.version += 1
                c_prev.user_edited = True
                _merge_media_into(c_prev, q_cur.source_image_ids, q_cur.crops, q_cur.has_figure)
                del s._items[q_cur.id]
                del s._stream_order[idx]
                merged_ref = {"kind": "context", "id": c_prev.id}

            elif cur.kind == "context" and prev.kind == "question":
                q_prev = s._items[prev.id]
                c_cur = s._contexts[cur.id]
                if q_prev.status == "solving":
                    raise RuntimeError("正在求解中的题目无法合并。")
                old_text = q_prev.text
                q_prev.text = _join_block_text(q_prev.text, c_cur.content)
                self._sync_item_label_from_text_locked(q_prev, old_text, q_prev.text, None)
                q_prev.user_edited = True
                _merge_media_into(q_prev, c_cur.source_image_ids, c_cur.crops, c_cur.has_figure)
                q_prev.parse_warnings = validate_question_block(q_prev.text)
                self._rebind_context_refs_locked(c_cur.id, q_prev.context_id)
                del s._contexts[c_cur.id]
                del s._stream_order[idx]
                merged_ref = {"kind": "question", "id": q_prev.id}
            else:
                raise ValueError("不支持的合并类型。")

            s._persist_locked()
            s.store.append_event(
                "user_edit",
                action="merge_up",
                target={"kind": kind, "id": target_id},
                merged_into=merged_ref,
            )
        s._emit_snapshot()
        return merged_ref

    def convert_entry_kind(self, kind: str, target_id: str) -> dict[str, Any]:
        """Convert a misclassified question card into a ContextBlock or vice versa in place."""
        s = self._session
        with s._lock:
            idx = self.find_stream_index_locked(kind, target_id)
            if kind == "question":
                q = s._items[target_id]
                if q.status == "solving":
                    raise RuntimeError("正在求解中的题目无法转换类型。")
                cid = f"C{s._next_context_num}"
                s._next_context_num += 1
                ctx = ContextBlock(
                    id=cid,
                    title=f"共享材料 {cid}",
                    content=q.text,
                    version=1,
                    source_image_ids=list(q.source_image_ids),
                    has_figure=q.has_figure,
                    crops=list(q.crops),
                    user_edited=True,
                )
                del s._items[target_id]
                s._contexts[cid] = ctx
                s._stream_order[idx] = StreamEntry("context", cid)
                s._persist_locked()
                ref = {"kind": "context", "id": cid}
            elif kind == "context":
                ctx = s._contexts[target_id]
                qid = f"Q{s._next_item_num}"
                s._next_item_num += 1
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
                    user_edited=True,
                )
                del s._contexts[target_id]
                self._rebind_context_refs_locked(target_id, None)
                s._items[qid] = q
                s._stream_order[idx] = StreamEntry("question", qid)
                s._persist_locked()
                ref = {"kind": "question", "id": qid}
            else:
                raise ValueError(f"未知卡片类型: {kind!r}")
            s.store.append_event(
                "user_edit",
                action="convert",
                target={"kind": kind, "id": target_id},
                converted_to=ref,
            )
        s._emit_snapshot()
        return ref

    def split_entry(self, kind: str, entry_id: str, split_offset: int) -> dict[str, Any]:
        """Split a QuestionItem or ContextBlock into two consecutive cards of the same kind."""
        s = self._session
        kind_norm = str(kind or "").strip().lower()
        with s._lock:
            if kind_norm == "question":
                idx = self.find_stream_index_locked("question", entry_id)
                it = s._items[entry_id]
                if it.status == "solving":
                    raise RuntimeError("正在求解中的题目无法拆分。")
                if split_offset <= 0 or split_offset >= len(it.text):
                    raise ValueError("拆分位置必须在文本内部。")
                old_text = it.text
                left = it.text[:split_offset].strip()
                right = it.text[split_offset:].strip()
                if not left or not right:
                    raise ValueError("拆分后两端内容都不能为空。")

                it.text = left
                it.parse_warnings = validate_question_block(left)
                it.user_edited = True
                self._sync_item_label_from_text_locked(it, old_text, left, None)

                new_id = f"Q{s._next_item_num}"
                s._next_item_num += 1
                new_item = QuestionItem(
                    id=new_id,
                    label=extract_question_label(right),
                    text=right,
                    context_id=it.context_id,
                    source_image_ids=list(it.source_image_ids),
                    status="draft",
                    parse_warnings=validate_question_block(right),
                    user_edited=True,
                )
                s._items[new_id] = new_item
                s._stream_order.insert(idx + 1, StreamEntry("question", new_id))
                s._persist_locked()
                s.store.append_event(
                    "user_edit",
                    action="split",
                    target={"kind": "question", "id": entry_id},
                    created={"kind": "question", "id": new_id},
                    offset=split_offset,
                )
                out = {"kind": "question", "entry": new_item.to_dict(s._contexts)}
            elif kind_norm == "context":
                idx = self.find_stream_index_locked("context", entry_id)
                ctx = s._contexts[entry_id]
                if split_offset <= 0 or split_offset >= len(ctx.content):
                    raise ValueError("拆分位置必须在文本内部。")
                left = ctx.content[:split_offset].strip()
                right = ctx.content[split_offset:].strip()
                if not left or not right:
                    raise ValueError("拆分后两端内容都不能为空。")

                ctx.content = left
                ctx.version += 1
                ctx.user_edited = True

                new_cid = f"C{s._next_context_num}"
                s._next_context_num += 1
                new_title = extract_material_title(right) or f"共享材料 {new_cid}"
                new_ctx = ContextBlock(
                    id=new_cid,
                    title=new_title,
                    content=right,
                    version=1,
                    source_image_ids=list(ctx.source_image_ids),
                    is_global=ctx.is_global,
                    has_figure=has_figure_cue(right) or has_math_matrix_cue(right),
                    user_edited=True,
                )
                _fill_context_scope(new_ctx)
                s._contexts[new_cid] = new_ctx
                s._stream_order.insert(idx + 1, StreamEntry("context", new_cid))
                s._persist_locked()
                s.store.append_event(
                    "user_edit",
                    action="split",
                    target={"kind": "context", "id": entry_id},
                    created={"kind": "context", "id": new_cid},
                    offset=split_offset,
                )
                out = {"kind": "context", "entry": new_ctx.to_dict()}
            else:
                raise ValueError(f"未知卡片类型: {kind!r}")
        s._emit_snapshot()
        return out

    def split_item(self, item_id: str, split_offset: int) -> dict[str, Any]:
        """Split a QuestionItem into two consecutive items at character offset."""
        return self.split_entry("question", item_id, split_offset)["entry"]

    def find_stream_index_locked(self, kind: str, target_id: str) -> int:
        for idx, entry in enumerate(self._session._stream_order):
            if entry.kind == kind and entry.id == target_id:
                return idx
        raise KeyError(f"流中未找到 {kind}:{target_id}")

    def insert_stream_entry_locked(
        self,
        entry: StreamEntry,
        after_entry: tuple[str, str] | None,
    ) -> None:
        if after_entry is not None:
            try:
                idx = self.find_stream_index_locked(after_entry[0], after_entry[1])
                self._session._stream_order.insert(idx + 1, entry)
                return
            except KeyError:
                pass
        self._session._stream_order.append(entry)

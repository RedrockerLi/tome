"""Atomic persistence layer for exam sessions (`runs/exam_<kb>_<timestamp>/`)."""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from tome.ocr import PageDraft

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dest)


def _atomic_write_text(dest: Path, text: str) -> None:
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, dest)


def create_session_dir(runs_dir: Path, kb_name: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = Path(runs_dir) / f"exam_{kb_name}_{stamp}"
    cand = base
    suffix = 1
    while cand.exists():
        cand = Path(runs_dir) / f"exam_{kb_name}_{stamp}_{suffix}"
        suffix += 1
    cand.mkdir(parents=True, exist_ok=True)
    return cand


class ExamStore:
    """Manages files inside one exam session directory with atomic JSON writes."""

    def __init__(self, session_dir: Path) -> None:
        self.root = Path(session_dir).resolve()
        self.images_dir = self.root / "images"
        self.pdfs_dir = self.root / "pdfs"
        self.crops_dir = self.root / "crops"
        self.ocr_dir = self.root / "ocr"
        self.logs_dir = self.root / "logs"
        self.state_path = self.root / "session.json"
        self.results_path = self.root / "results.jsonl"
        self.events_path = self.logs_dir / "events.jsonl"
        self._events_lock = threading.Lock()

        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.pdfs_dir.mkdir(parents=True, exist_ok=True)
        self.crops_dir.mkdir(parents=True, exist_ok=True)
        self.ocr_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def save_image_bytes(self, image_id: str, filename: str, raw_bytes: bytes) -> str:
        ext = Path(filename or "image.png").suffix.lower()
        if ext not in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            ext = ".png"
        stem = _SAFE_NAME_RE.sub("_", Path(filename or "image").stem).strip("_")[:48] or "page"
        dest_name = f"{image_id}_{stem}{ext}"
        _atomic_write_bytes(self.images_dir / dest_name, raw_bytes)
        return f"images/{dest_name}"

    def save_pdf_bytes(self, pdf_id: str, filename: str, raw_bytes: bytes) -> str:
        stem = (
            _SAFE_NAME_RE.sub("_", Path(filename or "document").stem).strip("_")[:48]
            or "document"
        )
        dest_name = f"{pdf_id}_{stem}.pdf"
        _atomic_write_bytes(self.pdfs_dir / dest_name, raw_bytes)
        return f"pdfs/{dest_name}"

    def resolve_image_path(self, stored_path: str) -> Path:
        p = (self.root / stored_path).resolve()
        if self.root not in p.parents:
            raise ValueError(f"Image path escapes session directory: {stored_path!r}")
        return p

    def delete_image_file(self, stored_path: str) -> None:
        try:
            p = self.resolve_image_path(stored_path)
            if p.is_file():
                p.unlink()
        except Exception:
            pass

    def save_crop_from_image(
        self,
        crop_id: str,
        source_image_path: Path,
        bbox: Sequence[float],
        *,
        max_side: int = 1800,
    ) -> tuple[str, list[float], int, int]:
        """Crop a normalized [x, y, w, h] region from source_image_path (after EXIF orientation)."""
        if len(bbox) < 4:
            raise ValueError("裁剪框 bbox 必须包含 4 个归一化坐标 [x, y, w, h]。")
        rx, ry, rw, rh = [float(v) for v in bbox[:4]]
        x0 = max(0.0, min(1.0, rx))
        y0 = max(0.0, min(1.0, ry))
        x1 = max(x0, min(1.0, rx + max(0.0, rw)))
        y1 = max(y0, min(1.0, ry + max(0.0, rh)))
        if (x1 - x0) < 0.01 or (y1 - y0) < 0.01:
            raise ValueError("框选区域过小，请重新拖拽框选更大区域。")

        try:
            from PIL import Image, ImageOps
        except ImportError as exc:
            raise RuntimeError("缺少 Pillow 依赖，无法裁剪图片。") from exc

        with Image.open(source_image_path) as src:
            img = ImageOps.exif_transpose(src)
            if "A" in img.getbands() or "transparency" in img.info:
                fg = img.convert("RGBA")
                bg = Image.new("RGBA", fg.size, (255, 255, 255, 255))
                img = Image.alpha_composite(bg, fg)
            img = img.convert("RGB")
            W, H = img.size
            px0 = max(0, min(W - 1, int(round(x0 * W))))
            py0 = max(0, min(H - 1, int(round(y0 * H))))
            px1 = max(px0 + 1, min(W, int(round(x1 * W))))
            py1 = max(py0 + 1, min(H, int(round(y1 * H))))
            if (px1 - px0) < 8 or (py1 - py0) < 8:
                raise ValueError("框选区域像素过小（需至少 8x8 px）。")
            cropped = img.crop((px0, py0, px1, py1))
            if max(cropped.size) > max_side:
                cropped.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

            dest_name = f"{crop_id}.jpg"
            dest = self.crops_dir / dest_name
            tmp = dest.with_suffix(".jpg.tmp")
            cropped.save(tmp, format="JPEG", quality=93, optimize=True)
            os.replace(tmp, dest)
            norm_bbox = [round(x0, 5), round(y0, 5), round(x1 - x0, 5), round(y1 - y0, 5)]
            return f"crops/{dest_name}", norm_bbox, cropped.width, cropped.height

    def rotate_image_file(self, stored_path: str, angle: int) -> tuple[int, int]:
        """Rotate an image file in place by a multiple of 90 degrees (positive = clockwise)."""
        if angle not in (-90, 90, 180, 270):
            raise ValueError("旋转角度仅支持 -90、90、180 或 270。")
        norm_cw = angle % 360
        if norm_cw == 0:
            raise ValueError("旋转角度不能为 0。")

        try:
            from PIL import Image, ImageOps
        except ImportError as exc:
            raise RuntimeError("缺少 Pillow 依赖，无法旋转图片。") from exc

        path = self.resolve_image_path(stored_path)
        if not path.is_file():
            raise FileNotFoundError(f"图片文件不存在: {stored_path}")

        transpose_map = {
            90: Image.Transpose.ROTATE_270,
            180: Image.Transpose.ROTATE_180,
            270: Image.Transpose.ROTATE_90,
        }
        with Image.open(path) as src:
            img = ImageOps.exif_transpose(src)
            rotated = img.transpose(transpose_map[norm_cw])
            ext = path.suffix.lower()
            tmp = path.with_suffix(path.suffix + ".tmp")
            if ext in (".jpg", ".jpeg"):
                if "A" in rotated.getbands() or "transparency" in rotated.info:
                    fg = rotated.convert("RGBA")
                    bg = Image.new("RGBA", fg.size, (255, 255, 255, 255))
                    rotated = Image.alpha_composite(bg, fg)
                rotated = rotated.convert("RGB")
                rotated.save(tmp, format="JPEG", quality=93, optimize=True)
            elif ext == ".webp":
                rotated.save(tmp, format="WEBP", quality=93)
            elif ext == ".bmp":
                rotated.convert("RGB").save(tmp, format="BMP")
            else:
                rotated.save(tmp, format="PNG")
            os.replace(tmp, path)
            return rotated.width, rotated.height

    def save_ocr_draft(self, draft: PageDraft) -> Path:
        dest = self.ocr_dir / f"{draft.image_id}.json"
        _atomic_write_text(dest, json.dumps(draft.to_dict(), ensure_ascii=False, indent=2))
        return dest

    def load_ocr_draft(self, image_id: str) -> PageDraft | None:
        safe_id = _SAFE_NAME_RE.sub("_", str(image_id or "")).strip("_")
        if not safe_id:
            return None
        dest = self.ocr_dir / f"{safe_id}.json"
        if not dest.is_file():
            return None
        try:
            raw = json.loads(dest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(raw, dict):
            return None
        return PageDraft.from_dict(raw)

    def append_event(self, event_type: str, **payload: Any) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": str(event_type),
            **payload,
        }
        line = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
        with self._events_lock:
            try:
                with open(self.events_path, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except OSError:
                pass

    def read_events_tail(self, limit: int = 200) -> list[dict[str, Any]]:
        if not self.events_path.is_file():
            return []
        try:
            lines = self.events_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return []
        out: list[dict[str, Any]] = []
        for raw_line in lines[-max(1, int(limit)) :]:
            if not raw_line.strip():
                continue
            try:
                obj = json.loads(raw_line)
                if isinstance(obj, dict):
                    out.append(obj)
            except ValueError:
                continue
        return out

    def save_state(self, state: dict[str, Any]) -> None:
        _atomic_write_text(self.state_path, json.dumps(state, ensure_ascii=False, indent=2))

    def load_state(self) -> dict[str, Any] | None:
        if not self.state_path.is_file():
            return None
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def append_result(self, entry: dict[str, Any]) -> None:
        line = json.dumps(entry, ensure_ascii=False)
        with open(self.results_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

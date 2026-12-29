"""Image normalization and resizing prior to OCR."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

from .base import OcrError

MAX_IMAGE_BYTES = 25 * 1024 * 1024
MAX_IMAGE_PIXELS = 48_000_000


@dataclass
class PreparedImage:
    data: bytes
    mime_type: str
    width: int
    height: int
    warnings: list[str] = field(default_factory=list)


def prepare_image(
    image_path: Path,
    *,
    max_side: int = 2048,
    prefer_jpeg: bool = True,
) -> PreparedImage:
    """Apply EXIF orientation, flatten alpha on white, and downscale long edge if needed."""
    try:
        from PIL import Image, ImageOps, UnidentifiedImageError
    except ImportError as exc:
        raise OcrError("缺少 Pillow 依赖，请安装: pip install pillow") from exc

    p = Path(image_path)
    if not p.is_file():
        raise OcrError(f"图片文件不存在: {p}")

    raw = p.read_bytes()
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise OcrError(f"图片大小无效或超过 {MAX_IMAGE_BYTES // (1024 * 1024)} MiB 限制。")

    warnings: list[str] = []
    try:
        with Image.open(io.BytesIO(raw)) as src:
            if src.width * src.height > MAX_IMAGE_PIXELS:
                raise OcrError("图片像素超过 4800 万上限，请先裁剪或降低分辨率。")
            img = ImageOps.exif_transpose(src)
            if "A" in img.getbands() or "transparency" in img.info:
                fg = img.convert("RGBA")
                bg = Image.new("RGBA", fg.size, (255, 255, 255, 255))
                img = Image.alpha_composite(bg, fg)
            img = img.convert("RGB")
            limit = max(512, int(max_side))
            if max(img.size) > limit:
                img.thumbnail((limit, limit), Image.Resampling.LANCZOS)
                warnings.append(f"原图已等比缩放至长边不超过 {limit}px。")

            buf = io.BytesIO()
            if prefer_jpeg:
                img.save(buf, format="JPEG", quality=92, optimize=True)
                mime_type = "image/jpeg"
            else:
                img.save(buf, format="PNG")
                mime_type = "image/png"
            return PreparedImage(
                data=buf.getvalue(),
                mime_type=mime_type,
                width=img.width,
                height=img.height,
                warnings=warnings,
            )
    except OcrError:
        raise
    except (OSError, SyntaxError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise OcrError(f"无法解析图片文件 {p.name}: {exc}") from exc

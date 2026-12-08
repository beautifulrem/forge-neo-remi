"""Everything PNG Info shows about an image: the generation parameters
(``images.read_info_from_image``: PNG text, EXIF UserComment, GIF comment,
stealth info, NovelAI), the parsed parameter line, the image's format and
size, its other text entries, every EXIF tag and the list of PNG chunks.

Values are strings for display; binary values become ``<N bytes>``. The
answer is bounded: at most :data:`MAX_INFO_ENTRIES` text entries of at most
:data:`MAX_VALUE_CHARS` each, and :data:`MAX_TOTAL_CHARS` in all (PIL alone
lets a PNG carry about 64 MB of text).
"""

from __future__ import annotations

import io
import math
import os
import re
import struct
from collections.abc import Iterator, Mapping
from typing import Any

MAX_VALUE_CHARS = 20_000
MAX_CHUNKS = 400
MAX_EXIF_TAGS = 400
MAX_INFO_ENTRIES = 200
MAX_TOTAL_CHARS = 1_000_000
MAX_INFOTEXT_CHARS = 200_000
MAX_IMAGE_PIXELS = 100_000_000

_SURROGATE = re.compile("[\ud800-\udfff]")


def utf8_text(value: Any) -> Any:
    """``value`` with every character UTF-8 cannot hold as U+FFFD, in its
    text, its keys and anything it holds. An image's or a model's own text
    can carry an unpaired surrogate (JSON escapes one: a NovelAI comment, a
    LoRA header written by another tool), and such text stops a write to
    SQLite or a JSON response half way."""

    if isinstance(value, str):
        return _SURROGATE.sub("\ufffd", value)
    if isinstance(value, dict):
        return {utf8_text(key): utf8_text(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [utf8_text(item) for item in value]
    return value


def clip_infotext(text: str, limit: int = MAX_INFOTEXT_CHARS) -> str:
    """``text`` cut to ``limit`` characters, keeping its last line when that
    fits: an infotext's parameters (``Steps: …``) come after the prompt,
    which is what makes one this long."""

    if len(text) <= limit:
        return text
    head, newline, last = text.rstrip().rpartition("\n")
    if newline and len(last) < limit:
        return head[: limit - len(last) - 1] + "\n" + last
    return text[:limit]


def _decode_bytes(value: bytes | bytearray | memoryview) -> tuple[str, bool]:
    """Decode printable UTF-8 bytes to ``(text, True)``, else ``('<N bytes>', False)``."""

    data = bytes(value)
    try:
        decoded = data.decode("utf-8")
    except UnicodeDecodeError:
        return f"<{len(data)} bytes>", False
    if decoded.isprintable() or all(char.isprintable() or char in "\n\r\t" for char in decoded):
        return decoded, True
    return f"<{len(data)} bytes>", False


def sanitize_pnginfo_scalar(value: Any) -> Any:
    """Coerce a PNGInfo scalar to a UTF-8-safe, JSON/Pydantic-serializable value."""

    if isinstance(value, (bytes, bytearray, memoryview)):
        text, _ = _decode_bytes(value)
        return text
    if isinstance(value, str):
        return _SURROGATE.sub("\ufffd", value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def sanitize_pnginfo_items(items: Mapping[Any, Any] | None) -> dict[str, Any]:
    """Ensure ``items`` from ``read_info_from_image`` holds only UTF-8-safe,
    JSON/Pydantic-serializable values (never raw non-UTF-8 ``bytes``)."""

    if not isinstance(items, Mapping):
        return {}

    def _sanitize_key(key: Any) -> str:
        clean = sanitize_pnginfo_scalar(key)
        return clean if isinstance(clean, str) else _SURROGATE.sub("\ufffd", str(clean))

    root: dict[str, Any] = {}
    pending: list[tuple[Any, Any]] = [(items, root)]

    def _child(value: Any) -> Any:
        if isinstance(value, Mapping):
            node: Any = {}
            pending.append((value, node))
            return node
        if isinstance(value, (list, tuple)):
            node = []
            pending.append((value, node))
            return node
        return sanitize_pnginfo_scalar(value)

    while pending:
        src, dst = pending.pop()
        if isinstance(src, Mapping):
            for k, v in src.items():
                dst[_sanitize_key(k)] = _child(v)
        else:
            for v in src:
                dst.append(_child(v))
    return root


def open_checked_image(source: Any, *, max_pixels: int | None = None) -> Any:
    """Open ``source`` with Pillow and enforce ``max_pixels`` before decoding
    pixels, regardless of Pillow's process-wide ``Image.MAX_IMAGE_PIXELS``."""

    from PIL import Image

    limit = MAX_IMAGE_PIXELS if max_pixels is None else max_pixels
    image = Image.open(source)
    if image.width * image.height > limit:
        image.close()
        raise Image.DecompressionBombError(f"Image size ({image.width * image.height} pixels) exceeds limit of {limit} pixels")
    return image


def load_checked_image(source: Any, *, max_pixels: int | None = None, copy: bool = False) -> Any:
    """Open and fully decode ``source`` under ``max_pixels``, closing the handle on error."""

    image = open_checked_image(source, max_pixels=max_pixels)
    try:
        image.load()
        if copy:
            copied = image.copy()
            image.close()
            return copied
    except BaseException:
        image.close()
        raise
    return image


def image_read_error(error: BaseException) -> str:
    from PIL import Image

    return "the image has too many pixels to read" if isinstance(error, Image.DecompressionBombError) else "cannot read the image"


_NATIVE_MODES = {
    "jpg": ("L", "RGB", "RGBA", "CMYK", "YCbCr", "I;16"),
    "jpeg": ("L", "RGB", "RGBA", "CMYK", "YCbCr", "I;16"),
    "gif": ("1", "L", "P", "RGB", "RGBA"),
    "png": ("1", "L", "LA", "P", "RGB", "RGBA", "I;16"),
}


def prepare_image_mode(image: Any, extension: str) -> tuple[Any, Any]:
    """Convert ``image`` when its mode is unsupported by ``extension``; returns ``(ready, converted_or_none)``."""

    ext = extension.lower().lstrip(".")
    if (ext in ("jpg", "jpeg") and max(image.size) > 65535) or (ext == "webp" and max(image.size) > 16383):
        ext = "png"
    if ext in ("webp", "avif", "jxl"):
        return image, None
    modes = _NATIVE_MODES.get(ext, _NATIVE_MODES["png"])
    if image.mode in modes:
        return image, None
    target_mode = "RGB" if ext in ("jpg", "jpeg") else ("RGBA" if image.has_transparency_data else "RGB")
    converted = image.convert(target_mode)
    return converted, converted


def encode_image_bytes(image: Any, fmt: str = "png", *, quality: int = 85, webp_lossless: bool = False, with_metadata: bool = True) -> bytes:
    """Encode a PIL image to PNG, JPEG, or WebP bytes (preserving PNG/EXIF metadata when requested)."""

    ext = fmt.lower().lstrip(".")
    if ext not in ("png", "jpg", "jpeg", "webp"):
        raise ValueError(f"Invalid image format: {fmt}")
    out = io.BytesIO()
    if ext == "png":
        ready, converted = prepare_image_mode(image, "png")
        try:
            pnginfo = None
            if with_metadata and (text_items := [(k, v) for k, v in (getattr(image, "info", None) or {}).items() if isinstance(k, str) and isinstance(v, str)]):
                from PIL import PngImagePlugin

                pnginfo = PngImagePlugin.PngInfo()
                for k, v in text_items:
                    pnginfo.add_text(k, v)
            ready.save(out, format="PNG", pnginfo=pnginfo, quality=quality)
        finally:
            if converted is not None:
                converted.close()
    else:
        converted = None
        if image.mode == "I;16":
            converted = image.point(lambda p: p * (255 / 65535)).convert("L")
            target = converted
        elif ext in ("jpg", "jpeg") and image.mode not in ("L", "RGB", "CMYK", "YCbCr"):
            converted = image.convert("RGB")
            target = converted
        elif ext == "webp" and image.mode not in ("L", "LA", "RGB", "RGBA"):
            converted = image.convert("RGBA" if image.has_transparency_data else "RGB")
            target = converted
        else:
            target = image
        try:
            kwargs: dict[str, Any] = {"quality": quality}
            if with_metadata:
                import piexif
                import piexif.helper

                params = (getattr(image, "info", None) or {}).get("parameters")
                kwargs["exif"] = piexif.dump({"Exif": {piexif.ExifIFD.UserComment: piexif.helper.UserComment.dump(params or "", encoding="unicode")}})
            if ext == "webp":
                target.save(out, format="WEBP", lossless=webp_lossless, **kwargs)
            else:
                target.save(out, format="JPEG", **kwargs)
        finally:
            if converted is not None:
                converted.close()
    return out.getvalue()


def _text(value: Any) -> tuple[str, str]:
    """``(display text, kind)``; kind ``text``, ``binary`` or ``number``."""

    if isinstance(value, (bytes, bytearray, memoryview)):
        decoded, is_text = _decode_bytes(value)
        return (decoded[:MAX_VALUE_CHARS], "text") if is_text else (decoded, "binary")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value), "number"
    if isinstance(value, tuple) and all(isinstance(item, (int, float)) for item in value):
        return " × ".join(f"{item:g}" if isinstance(item, float) else str(item) for item in value), "number"
    text = str(value)
    return text[:MAX_VALUE_CHARS], "text"


def png_chunks(path: str) -> list[dict[str, Any]]:
    """The chunks of a PNG file in order (consecutive ``IDAT`` chunks merged):
    ``{type, length, count, key?}``; text chunks carry their keyword."""

    chunks: list[dict[str, Any]] = []
    try:
        with open(path, "rb") as file:
            if file.read(8) != b"\x89PNG\r\n\x1a\n":
                return []
            for _ in range(100_000):
                header = file.read(8)
                if len(header) < 8:
                    break
                length, kind = struct.unpack(">I4s", header)
                name = kind.decode("latin-1")
                entry: dict[str, Any] = {"type": name, "length": length, "count": 1}
                if name in ("tEXt", "iTXt", "zTXt") and length:
                    head = file.read(min(length, 80))
                    entry["key"] = head.split(b"\x00", 1)[0].decode("latin-1")
                    file.seek(length - len(head) + 4, os.SEEK_CUR)
                else:
                    file.seek(length + 4, os.SEEK_CUR)
                last = chunks[-1] if chunks else None
                if last is not None and last["type"] == name and name in ("IDAT", "fdAT"):
                    last["length"] += length
                    last["count"] += 1
                else:
                    chunks.append(entry)
                if name == "IEND" or len(chunks) >= MAX_CHUNKS:
                    break
    except OSError:
        return chunks
    return chunks


def _exif_entries(image: Any) -> Iterator[dict[str, str]]:
    from PIL import ExifTags

    try:
        exif = image.getexif()
    except Exception:
        return
    seen = 0
    groups = [("", dict(exif))]
    for ifd, label in ((ExifTags.IFD.Exif, "Exif"), (ExifTags.IFD.GPSInfo, "GPS"), (ExifTags.IFD.Interop, "Interop")):
        try:
            nested = exif.get_ifd(ifd)
        except Exception:
            nested = {}
        if nested:
            groups.append((label, dict(nested)))
    for label, tags in groups:
        names = ExifTags.GPSTAGS if label == "GPS" else ExifTags.TAGS
        for tag, value in tags.items():
            if label == "" and tag in (ExifTags.IFD.Exif, ExifTags.IFD.GPSInfo, ExifTags.IFD.Interop):
                continue
            name = names.get(tag, f"0x{tag:04x}")
            if name == "UserComment" and isinstance(value, (bytes, bytearray)):
                value = _user_comment(bytes(value))
            text, kind = _text(value)
            yield {"group": f"EXIF {label}".strip(), "key": name, "value": text, "kind": kind}
            seen += 1
            if seen >= MAX_EXIF_TAGS:
                return


def _user_comment(data: bytes) -> str:
    prefix, body = data[:8], data[8:]
    if prefix.startswith(b"UNICODE"):
        # UCS-2 in the TIFF header's byte order (A1111 writes big-endian, Intel-order files little-endian):
        # mostly-ASCII text has its zero bytes second when little-endian. Both orders decode any even
        # length, so the order is chosen first (else little-endian text showed as CJK characters).
        little = body[1::2].count(0) > body[0::2].count(0)
        for encoding in ("utf-16-le", "utf-16-be") if little else ("utf-16-be", "utf-16-le"):
            try:
                text = body.decode(encoding)
            except UnicodeDecodeError:
                continue
            if (text and text.isprintable()) or "\n" in text:
                return text
    return body.decode("utf-8", errors="replace") if prefix.startswith((b"ASCII", b"\x00" * 8)) else data.decode("utf-8", errors="replace")


def read_metadata(path: str, name: str | None = None) -> dict[str, Any]:
    """PNG Info of the image file at ``path``."""

    from modules import images

    size = os.path.getsize(path)
    with open_checked_image(path) as image:
        infotext, items = images.read_info_from_image(image)
        info = dict(image.info or {})
        entries: list[dict[str, str]] = []
        basics = [
            ("Format", image.format or "?"),
            ("Mode", image.mode),
            ("Size", f"{image.width} × {image.height}"),
            ("File size", f"{size:,} bytes"),
        ]
        frames = getattr(image, "n_frames", 1)
        if frames and frames > 1:
            basics.append(("Frames", str(frames)))
        for key, value in basics:
            entries.append({"group": "Image", "key": key, "value": value, "kind": "text"})
        budget = MAX_TOTAL_CHARS
        own = [(key, value) for key, value in info.items() if key not in ("exif", "parameters")]
        derived = [(key, value) for key, value in items.items() if key not in info]  # stealth info and other derived entries
        for key, value in [*own, *derived]:
            if len(entries) - len(basics) >= MAX_INFO_ENTRIES or budget <= 0:
                break
            if key == "icc_profile":
                entries.append({"group": "Metadata", "key": "ICC profile", "value": f"<{len(value or b'')} bytes>", "kind": "binary"})
                continue
            text, kind = _text(value)
            text = text[:budget]
            budget -= len(text)
            entries.append({"group": "Metadata", "key": str(key)[:200], "value": text, "kind": kind})
        if isinstance(infotext, str):
            infotext = clip_infotext(infotext)
        entries.extend(_exif_entries(image))
        result = {
            "name": name or os.path.basename(path),
            "format": image.format,
            "mode": image.mode,
            "width": image.width,
            "height": image.height,
            "size": size,
            "infotext": infotext,
        }
    params: dict[str, str] = {}
    if infotext:
        from modules import infotext_utils

        try:
            parsed = infotext_utils.parse_generation_parameters(infotext, [])
        except Exception:
            parsed = {}
        params = {str(key): _text(value)[0] for key, value in parsed.items() if value is not None and not str(key).endswith(("-1", "-2"))}
    result["params"] = params
    result["entries"] = entries
    result["chunks"] = png_chunks(path) if (result["format"] or "").upper() == "PNG" else []
    return result

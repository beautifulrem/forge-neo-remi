"""PNG-info helpers for the JoyCaption bridge features.

Extracts the positive prompt from WebUI-style generation parameters
(PNG ``parameters`` text chunk, JPEG/WebP EXIF UserComment, GIF comment).
"""

from __future__ import annotations


def _extract_parameters_text(image) -> str:
    if image is None:
        return ""
    try:
        from modules import images as webui_images

        geninfo, _ = webui_images.read_info_from_image(image)
        if isinstance(geninfo, str) and geninfo:
            return geninfo
    except Exception:
        pass
    info = getattr(image, "info", None) or {}
    for key in ("parameters", "Description", "description", "comment", "Comment"):
        v = info.get(key)
        if v:
            return v if isinstance(v, str) else v.decode("utf-8", errors="ignore")
    return ""


def extract_positive_prompt_from_text(raw: str) -> str:
    """Extract the positive prompt portion of an AUTOMATIC1111-format
    parameters string."""
    if not raw:
        return ""
    positive_lines: list[str] = []
    for line in raw.strip().split("\n"):
        if line.strip().startswith("Negative prompt:"):
            break
        positive_lines.append(line)
    if len(positive_lines) > 1:
        last = positive_lines[-1].strip()
        if "Steps:" in last and "," in last:
            positive_lines = positive_lines[:-1]
    return "\n".join(positive_lines).strip()


def extract_positive_prompt(image) -> str:
    """Extract just the positive prompt from a WebUI-tagged image."""
    return extract_positive_prompt_from_text(_extract_parameters_text(image))

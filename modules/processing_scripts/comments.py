import re
from typing import TYPE_CHECKING

from modules import scripts, shared

if TYPE_CHECKING:
    from modules.processing import StableDiffusionProcessing


def _split_leading_json_object(text: str) -> tuple[str, str] | None:
    """Split a leading JSON object prompt (e.g. MOSS Layout JSON / Fibo VGL) from
    trailing extra text so `#HEX` palette colors and `https://` URLs inside JSON
    strings are never stripped as comments."""
    stripped = text.lstrip()
    if not stripped.startswith("{"):
        return None
    lead = len(text) - len(stripped)
    depth = 0
    in_str = False
    i = lead
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[: i + 1], text[i + 1 :]
        i += 1
    return text, ""


def strip_comments(text: str) -> str:
    if not shared.opts.enable_prompt_comments:
        return text

    if (json_parts := _split_leading_json_object(text)) is not None:
        json_head, tail = json_parts
        if not tail:
            return json_head
        tail = re.sub(r"\/\*.*?\*\/", "", tail, flags=re.DOTALL)
        tail = re.sub(r"[^\S\n]*(\#|\/\/).*", "", tail)
        return json_head + tail

    # multi line comment (/* */)
    text = re.sub(r"\/\*.*?\*\/", "", text, flags=re.DOTALL)
    # single line comment (# | //)
    text = re.sub(r"[^\S\n]*(\#|\/\/).*", "", text)

    return text


class ScriptComments(scripts.Script):
    def title(self):
        return "Comments"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def process(self, p: "StableDiffusionProcessing", *args):
        if not shared.opts.enable_prompt_comments:
            return

        if shared.opts.save_prompt_comments:
            p._all_prompts_c = p.all_prompts.copy()
            p._all_negative_prompts_c = p.all_negative_prompts.copy()

        p.all_prompts = [strip_comments(x) for x in p.all_prompts]
        p.all_negative_prompts = [strip_comments(x) for x in p.all_negative_prompts]

        p.main_prompt = strip_comments(p.main_prompt)
        p.main_negative_prompt = strip_comments(p.main_negative_prompt)

        if getattr(p, "enable_hr", False):
            p.all_hr_prompts = [strip_comments(x) for x in p.all_hr_prompts]
            p.all_hr_negative_prompts = [strip_comments(x) for x in p.all_hr_negative_prompts]

            p.hr_prompt = strip_comments(p.hr_prompt)
            p.hr_negative_prompt = strip_comments(p.hr_negative_prompt)


shared.options_templates.update(
    shared.options_section(
        ("ui_comments", "Comments", "ui"),
        {
            "enable_prompt_comments": shared.OptionInfo(True, "Remove Comments from Prompts").info("comment syntax: # ... ; // ... ; /* ... */"),
            "save_prompt_comments": shared.OptionInfo(False, "Save Raw Comments").info("include the comments in Infotext"),
        },
    )
)

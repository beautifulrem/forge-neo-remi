"""Settings of the prompt tools (``shared.opts``): tag autocompletion keeps
the ``tac_*`` keys of the tag autocomplete extension (saved values carry
over; its dotted keys, which settings names cannot have, are renamed with
``_`` and their values moved), the other tools use ``prompt_tools_*``. The extensions register them
(:func:`register_tag_options`, :func:`register_tool_options`); everything
else reads them through :func:`option` with these defaults.

The old extension's settings that have no ``tac_*`` key here are listed,
each with the reason, in the "Settings of the old extension" table of
``extensions-builtin/sd-webui-tagcomplete-neo/README.md`` (checked by
tests/test_remi_prompt_tools.py)."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

TAG_SECTION = ("tac", "Tag Autocomplete", "ui")
TOOLS_SECTION = ("prompt_tools", "Prompt Tools", "ui")

FREQUENCY_FUNCTIONS = ("Logarithmic (weak)", "Logarithmic (strong)", "Usage first")
WILDCARD_MODES = ("To next folder level", "To first difference", "Always fully")
KEYWORD_LOCATIONS = ("Start of prompt", "End of prompt", "Before LORA/LyCO", "After LORA/LyCO")
TRANSLATION_PROVIDERS = (("None", "none"), ("Offline dictionary", "dictionary"), ("LibreTranslate", "libretranslate"), ("OpenAI-compatible API", "openai"), ("DeepL", "deepl"))
TRANSLATION_PROVIDER_IDS = tuple(value for _, value in TRANSLATION_PROVIDERS)
TOOLBAR_SCOPES = ("All prompt fields", "Main prompts only")
"""``prompt_tools_toolbar``: where the prompt tools bar is shown"""
TRANSLATION_LANGUAGES = (("Simplified Chinese", "zh_CN"), ("Traditional Chinese", "zh_TW"), ("Japanese", "ja"), ("Korean", "ko"), ("Russian", "ru"), ("German", "de"), ("French", "fr"), ("Spanish", "es"))
TAG_GROUPS_TRANSLATION = "Tag groups"
"""a translation file choice: the labels of the quick tag groups"""
UNDERSCORE_EXCLUSIONS = "0_0,(o)_(o),+_+,+_-,._.,<o>_<o>,<|>_<|>,=_=,>_<,3_3,6_9,>_o,@_@,^_^,o_o,u_u,x_x,|_|,||_||"

DEFAULTS: dict[str, Any] = {
    "tac_active": True,
    "tac_activeIn_txt2img": True,
    "tac_activeIn_img2img": True,
    "tac_activeIn_negativePrompts": True,
    "tac_activeIn_thirdParty": True,
    "tac_activeIn_modelList": "",
    "tac_activeIn_modelListMode": "Blacklist",
    "tac_tagFile": "danbooru.csv",
    "tac_extra_extraFile": "extra-quality-tags.csv",
    "tac_extra_addMode": "Insert before",
    "tac_translation_translationFile": "None",
    "tac_translation_searchByTranslation": True,
    "tac_alias_searchByAlias": True,
    "tac_alias_onlyShowAlias": False,
    "tac_maxResults": 12,
    "tac_delayTime": 40,
    "tac_useWildcards": True,
    "tac_sortWildcardResults": True,
    "tac_wildcardExclusionList": "",
    "tac_wildcardCompletionMode": "To next folder level",
    "tac_useEmbeddings": True,
    "tac_includeEmbeddingsInNormalResults": False,
    "tac_useLoras": True,
    "tac_chantFile": "demo-chants.json",
    "tac_showExtraNetworkPreviews": True,
    "tac_showWikiLinks": False,
    "tac_frequencySort": True,
    "tac_frequencyFunction": "Logarithmic (weak)",
    "tac_frequencyMinCount": 3,
    "tac_frequencyMaxAge": 30,
    "tac_frequencyRecommendCap": 10,
    "tac_frequencyIncludeAlias": False,
    "tac_replaceUnderscores": True,
    "tac_undersocreReplacementExclusionList": UNDERSCORE_EXCLUSIONS,
    "tac_escapeParentheses": True,
    "tac_appendComma": True,
    "tac_appendSpace": True,
    "tac_alwaysSpaceAtEnd": True,
    "tac_modelKeywordCompletion": "Never",
    "tac_modelKeywordLocation": "Start of prompt",
    "tac_animaArtistPrefix": "Off",
    "prompt_tools_history": True,
    "prompt_tools_history_limit": 1000,
    "prompt_tools_translation_provider": "none",
    "prompt_tools_toolbar": "All prompt fields",
    "prompt_tools_translation_url": "",
    "prompt_tools_translation_model": "",
    "prompt_tools_translation_language": "zh_CN",
    "prompt_tools_generate_instructions": "",
}


def option(name: str, default: Any = None) -> Any:
    """A setting's value (its default here when unset or unregistered)."""

    from remi.setting_values import setting

    fallback = DEFAULTS.get(name, default)
    try:
        # a value of another kind (an /sdapi/v1/options write): the default; a number within its slider
        # (1e303 history entries overflowed SQLite's LIMIT)
        return setting(name, fallback)
    except Exception:  # outside the WebUI
        return fallback


def _files(directory: Callable[[], str | None], suffix: str) -> list[str]:
    root = directory()
    if not root or not os.path.isdir(root):
        return []
    return sorted(name for name in os.listdir(root) if name.lower().endswith(suffix) and os.path.isfile(os.path.join(root, name)))


def _build_section(section: tuple[str, str, str], specs: list[tuple[Any, ...]]) -> dict[str, Any]:
    from modules.options import OptionInfo, options_section

    items: dict[str, Any] = {}
    for key, label, *rest in specs:
        component = rest[0] if len(rest) > 0 else None
        component_args = rest[1] if len(rest) > 1 else None
        info_text = rest[2] if len(rest) > 2 else None
        refresh = rest[3] if len(rest) > 3 else None
        entry = OptionInfo(DEFAULTS[key], label, component, component_args, refresh=refresh)
        if info_text:
            entry = entry.info(info_text)
        items[key] = entry
    return options_section(section, items)


def tag_options(tag_dir: Callable[[], str | None], refresh: Callable[[], None]) -> dict[str, Any]:
    from remi import ui

    csvs = lambda: ["None", *_files(tag_dir, ".csv")]  # noqa: E731
    translation_files = lambda: ["None", TAG_GROUPS_TRANSLATION, *_files(tag_dir, ".csv")]  # noqa: E731
    jsons = lambda: ["None", *_files(tag_dir, ".json")]  # noqa: E731
    return _build_section(
        TAG_SECTION,
        [
            ("tac_active", "Enable tag autocompletion", None, None, "in every prompt field; Tab or Enter accepts, ↑/↓ choose, Esc closes"),
            ("tac_activeIn_txt2img", "Complete in txt2img"),
            ("tac_activeIn_img2img", "Complete in img2img"),
            ("tac_activeIn_negativePrompts", "Complete in negative prompts"),
            ("tac_activeIn_thirdParty", "Complete in the prompt fields of extensions", None, None, "ADetailer, MultiDiffusion, Prompt Workshop and the other prompt fields of extensions, besides the main prompts"),
            ("tac_activeIn_modelList", "Checkpoint list", None, None, "checkpoint names (with or without the file extension) or hashes, separated by commas; empty: every checkpoint"),
            ("tac_activeIn_modelListMode", "The checkpoint list is", ui.Choice, {"choices": (("Without completion", "Blacklist"), ("The only ones with completion", "Whitelist")), "style": "radio"}),
            ("tac_tagFile", "Tag list", ui.Choice, lambda: {"choices": csvs()}, "CSV files in the tags folder of the tag autocomplete extension", refresh),
            ("tac_extra_extraFile", "Extra tags", ui.Choice, lambda: {"choices": csvs()}, "a small list of custom tags", refresh),
            ("tac_extra_addMode", "Extra tags are listed", ui.Choice, {"choices": ("Insert before", "Insert after"), "style": "radio"}),
            ("tac_translation_translationFile", "Tag translations", ui.Choice, lambda: {"choices": translation_files()}, 'shown next to the tags; "Tag groups" uses the labels of the quick tag groups', refresh),
            ("tac_translation_searchByTranslation", "Search by translation"),
            ("tac_alias_searchByAlias", "Search by alias"),
            ("tac_alias_onlyShowAlias", "Show only the alias that matched", None, None, "instead of the alias and the tag; the tag is still what gets inserted"),
            ("tac_maxResults", "Suggestions shown", ui.Slider, {"minimum": 3, "maximum": 50, "step": 1}),
            ("tac_delayTime", "Wait before asking for suggestions", ui.Slider, {"minimum": 0, "maximum": 500, "step": 10}, "milliseconds after a keystroke; suggestions seen before show at once"),
            ("tac_useLoras", 'Complete LoRA names after "<"'),
            ("tac_useEmbeddings", 'Complete embeddings after "<e:"'),
            ("tac_includeEmbeddingsInNormalResults", "Also suggest embeddings among tags"),
            ("tac_showExtraNetworkPreviews", "Show LoRA preview images"),
            ("tac_chantFile", "Chants", ui.Choice, lambda: {"choices": jsons()}, 'prompt presets completed after "<c:"', refresh),
            ("tac_useWildcards", 'Complete wildcards after "__"'),
            ("tac_sortWildcardResults", "Sort wildcard values alphabetically", None, None, "off: keep the order of the file"),
            ("tac_wildcardExclusionList", "Skip wildcard folders", None, None, "folder names, separated by commas"),
            ("tac_wildcardCompletionMode", "Tab completes nested wildcards", ui.Choice, {"choices": WILDCARD_MODES}, "Enter always inserts the whole name"),
            ("tac_frequencySort", "Prefer the tags you use often", None, None, "usage is recorded on this machine"),
            ("tac_frequencyFunction", "Usage ranking", ui.Choice, {"choices": FREQUENCY_FUNCTIONS}),
            ("tac_frequencyMinCount", "Uses before a tag counts as frequent", ui.Slider, {"minimum": 1, "maximum": 20, "step": 1}),
            ("tac_frequencyMaxAge", "Forget uses older than", ui.Slider, {"minimum": 0, "maximum": 365, "step": 1}, "days; 0 keeps them forever"),
            ("tac_frequencyRecommendCap", "Most frequent tags promoted", ui.Slider, {"minimum": 0, "maximum": 50, "step": 1}, "0: no limit"),
            ("tac_frequencyIncludeAlias", "Promote frequent tags found by an alias too", None, None, "off: only tags whose own name matches what you type move up"),
            ("tac_replaceUnderscores", "Insert spaces instead of underscores"),
            ("tac_undersocreReplacementExclusionList", "Keep underscores in", None, None, "tags separated by commas (emoticons such as ^_^)"),
            ("tac_escapeParentheses", "Escape parentheses in inserted tags"),
            ("tac_appendComma", "Append a comma after a tag"),
            ("tac_appendSpace", "Append a space after a tag"),
            ("tac_alwaysSpaceAtEnd", "Always append a space at the end of the prompt"),
            ("tac_modelKeywordCompletion", "Insert LoRA activation text", ui.Choice, {"choices": ("Never", "Always"), "style": "radio"}, "from the LoRA's user metadata"),
            ("tac_modelKeywordLocation", "Activation text goes to", ui.Choice, {"choices": KEYWORD_LOCATIONS}),
            ("tac_animaArtistPrefix", 'Prefix artist tags with "@"', ui.Choice, {"choices": ("Off", "Auto", "Always"), "style": "radio"}, "Auto: with Anima checkpoints (their artist tag convention)"),
            ("tac_showWikiLinks", "Link tags to their wiki page", None, None, "opens danbooru or e621 in a new tab"),
        ],
    )


def tool_options() -> dict[str, Any]:
    from remi import ui

    return _build_section(
        TOOLS_SECTION,
        [
            ("prompt_tools_history", "Keep a prompt history", None, None, "the prompts of every queued generation"),
            ("prompt_tools_history_limit", "Prompt history size", ui.Slider, {"minimum": 100, "maximum": 10000, "step": 100}, "named entries are always kept"),
            ("prompt_tools_toolbar", "Show the prompt tools bar under", ui.Choice, {"choices": TOOLBAR_SCOPES, "style": "radio"}, "main prompts: the prompt and negative prompt of txt2img and img2img"),
            ("prompt_tools_translation_provider", "Translation", ui.Choice, {"choices": TRANSLATION_PROVIDERS}, "nothing is translated until a provider is chosen; the offline dictionary never leaves this machine; an API key is entered in the translate menu of the prompt tools bar (stored on the server, never shown again)"),
            ("prompt_tools_translation_language", "Show translations in", ui.Choice, {"choices": TRANSLATION_LANGUAGES}),
            ("prompt_tools_translation_url", "Translation service URL", None, None, "LibreTranslate: the server, e.g. http://127.0.0.1:5000; OpenAI-compatible: the API base, e.g. http://127.0.0.1:11434/v1; DeepL: optional"),
            ("prompt_tools_translation_model", "Translation model", None, None, "OpenAI-compatible APIs only"),
            ("prompt_tools_generate_instructions", "Instructions for writing prompts", ui.Text, {"lines": 3}, 'what the OpenAI-compatible model is told before your description (the prompt tools bar\'s "Write a prompt"); empty: the built-in instructions'),
        ],
    )


def _add(options: dict[str, Any]) -> None:
    from modules import shared

    for key, info in options.items():
        if key not in shared.opts.data_labels:
            shared.opts.add_option(key, info)


RENAMED = {
    old: old.replace(".", "_")
    for old in (
        "tac_activeIn.txt2img",
        "tac_activeIn.img2img",
        "tac_activeIn.negativePrompts",
        "tac_activeIn.thirdParty",
        "tac_activeIn.modelList",
        "tac_activeIn.modelListMode",
        "tac_extra.extraFile",
        "tac_extra.addMode",
        "tac_translation.translationFile",
        "tac_translation.searchByTranslation",
        "tac_alias.searchByAlias",
        "tac_alias.onlyShowAlias",
    )
}


def migrate_values(data: dict[str, Any]) -> list[str]:
    """Moves saved values of the old dotted keys to their new names (in place);
    returns the moved keys."""

    moved = []
    for old, new in RENAMED.items():
        if old in data:
            value = data.pop(old)
            if new not in data:
                data[new] = value
                moved.append(new)
    return moved


def register_tag_options(tag_dir: Callable[[], str | None], refresh: Callable[[], None]) -> None:
    from modules import shared

    migrate_values(shared.opts.data)
    _add(tag_options(tag_dir, refresh))


LEGACY_TRANSLATION_KEY = "prompt_tools_translation_key"
"""where an earlier version kept the translation API key (plain text in the settings)"""


def take_legacy_translation_key() -> str | None:
    """Removes the API key an earlier version saved in the settings and
    returns it (None when there is none); the settings file is rewritten
    without it."""

    try:
        from modules import shared
    except Exception:
        return None
    data = getattr(shared.opts, "data", None)
    if not isinstance(data, dict) or LEGACY_TRANSLATION_KEY not in data:
        return None
    value = data.pop(LEGACY_TRANSLATION_KEY)
    try:
        shared.opts.save(shared.config_filename)
    except Exception:
        # read-only settings: the key stays in the file but is no longer served
        pass
    return value.strip() if isinstance(value, str) and value.strip() else None


def register_tool_options() -> None:
    _add(tool_options())

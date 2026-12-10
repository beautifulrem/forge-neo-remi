import glob
import os
from collections import OrderedDict
from functools import lru_cache

from modules import shared
from modules_forge.shared import controlnet_dir, supported_preprocessors  # noqa: F401 - controlnet_dir: upstream module attribute other extensions may import

CNET_MODEL_EXTS = {".pt", ".pth", ".ckpt", ".safetensors", ".bin"}

controlnet_filename_dict: dict[str, str] = {"None": None}
controlnet_names: list[str] = ["None"]


def traverse_all_files(path: str) -> list[str]:
    files = glob.glob(os.path.join(path, "**", "*"), recursive=True)
    return [file for file in files if os.path.splitext(file)[1] in CNET_MODEL_EXTS]


def get_all_models(path: str, sort_by: str, filter_by: None | str = None) -> dict:
    result = OrderedDict()
    models = traverse_all_files(path)

    if filter_by:
        filter_by = filter_by.strip().lower()
        models = [m for m in models if filter_by in os.path.basename(m).lower()]

    assert sort_by == "name"
    models = sorted(models, key=lambda m: os.path.basename(m))

    for filename in models:
        name = os.path.splitext(os.path.basename(filename))[0]
        result[name] = filename

    result.pop("None", None)
    return result


def _scan_controlnet_filenames() -> dict[str, str | None]:
    found_all: dict[str, str | None] = {"None": None}

    ui_models_path = (
        None
        if getattr(shared.cmd_opts, "hide_ui_dir_config", False)
        else getattr(shared.opts, "control_net_models_path", None)
    )
    ext_dirs = (
        ui_models_path,
        getattr(shared.cmd_opts, "controlnet_dir", None),
        *getattr(shared.cmd_opts, "controlnet_dirs", []),
    )
    extra_paths = (extra_path for extra_path in ext_dirs if os.path.isdir(str(extra_path)))

    for path in set(extra_paths):
        found = get_all_models(path, "name")
        found_all.update(found)
    return found_all


def _use(found: dict[str, str | None]) -> None:
    global controlnet_filename_dict, controlnet_names
    controlnet_filename_dict = found
    controlnet_names = sorted(found.keys(), key=lambda mdl: mdl)


def update_controlnet_filenames():
    _use(_scan_controlnet_filenames())


def get_all_controlnet_names() -> list[str]:
    return controlnet_names


def has_controlnet(controlnet_name: str) -> bool:
    """Whether the model list has ``controlnet_name``; a name it lacks makes a
    rescan (a file added to the folder since the last scan), taken when it
    lists the name."""

    if controlnet_name in controlnet_filename_dict:
        return True
    found = _scan_controlnet_filenames()
    if controlnet_name not in found:
        return False
    _use(found)
    return True


class ControlModelNotFound(ValueError):
    """A unit names a control model the model folders do not have."""


def get_controlnet_filename(controlnet_name: str) -> str:
    """The file of ``controlnet_name``; :class:`ControlModelNotFound` (its message
    a ``remi.ui.Sentence``) when no model folder has it, also after a rescan.
    Upstream raised a bare ``KeyError``, which ControlNet's ``process()`` swallowed."""

    if not has_controlnet(controlnet_name):
        from remi.ui import Sentence

        raise ControlModelNotFound(Sentence("ControlNet model {{model}} was not found (refresh the model list)", model=repr(controlnet_name)))
    return controlnet_filename_dict[controlnet_name]


_FAMILY_CACHE: dict[tuple, str] = {}


def control_model_family(filename: str | None) -> str:
    """"anima" for the control models that go on the Anima DiT
    (ControlNet-LLLite for Anima, Anima control-LoRA, reference control-LoRA), "unet" for the rest
    (SD / SDXL / Flux ControlNets, T2I adapters, SD LLLite): read from the
    tensor names of a .safetensors file, cached per file version."""

    if not filename or os.path.splitext(filename)[1].lower() != ".safetensors":
        return "unet"
    try:
        stat = os.stat(filename)
    except OSError:
        return "unet"
    key = (filename, stat.st_mtime_ns, stat.st_size)
    if (family := _FAMILY_CACHE.get(key)) is None:
        try:
            from safetensors import safe_open

            with safe_open(filename, framework="pt", device="cpu") as f:
                keys = list(f.keys())
                metadata = f.metadata() or {}
        except Exception:
            keys, metadata = [], {}
        from backend.nn.dit_control_patch import detect_dit_control_family, is_anima_reference_control_lora
        from backend.nn.moss_control import is_moss_reference_control_lora

        # an Anima / MOSS reference control-LoRA has ordinary LoRA tensor names: metadata/filename tells it apart
        family = (
            detect_dit_control_family(keys)
            or ("anima" if is_anima_reference_control_lora(keys, metadata) else None)
            or ("moss" if is_moss_reference_control_lora(keys, metadata, filename) else "unet")
        )
        _FAMILY_CACHE[key] = family
    return family


def model_is_anima() -> bool:
    from backend.args import dynamic_args

    return bool(getattr(dynamic_args, "anima", False))


def get_filtered_controlnet_names(tag: str) -> list[str]:
    filename_filters = ["union", "promax", "unicontrol", tag.lower()]

    filtered_preprocessors = get_filtered_preprocessors(tag)
    for p in filtered_preprocessors.values():
        filename_filters.extend(p.model_filename_filters)

    names = [cnet for cnet in controlnet_names if cnet == "None" or any(f.lower() in cnet.lower() for f in filename_filters)]
    # Only the control models the loaded checkpoint can take: filter by active DiT family
    # (anima / qwen21 / zimage) or standard UNet.
    from backend.nn.dit_control_patch import active_control_family

    wanted = "anima" if model_is_anima() else active_control_family()
    return [cnet for cnet in names if cnet == "None" or control_model_family(controlnet_filename_dict.get(cnet)) == wanted]


def get_all_preprocessor_tags() -> list[str]:
    tags = []
    for p in supported_preprocessors.values():
        tags.extend(p.tags)
    tags = sorted(list(set(tags)))
    return ["All"] + tags + ["Region"]


class PreprocessorNotFound(KeyError):
    """A unit names a preprocessor this install does not have (A1111's ``normal_bae``: upstream
    removed it). Still a ``KeyError`` for the callers that catch one; its message a
    ``remi.ui.Sentence``, so a skipped unit's job warning says which preprocessor, not ``'normal_bae'``."""


def get_preprocessor(name: str):
    try:
        return supported_preprocessors[name]
    except KeyError:
        from remi.ui import Sentence

        raise PreprocessorNotFound(Sentence("Unknown preprocessor {{name}}", name=repr(name))) from None


def get_default_preprocessor(tag: str) -> str:
    ps = get_filtered_preprocessor_names(tag)
    assert len(ps) > 0
    return ps[0] if len(ps) == 1 else ps[1]


@lru_cache(maxsize=1, typed=False)
def get_sorted_preprocessors() -> dict:
    results = OrderedDict({"None": supported_preprocessors["None"]})
    preprocessors = [p for (k, p) in supported_preprocessors.items() if k != "None"]
    preprocessors = sorted(preprocessors, key=lambda mdl: mdl.name)
    for p in preprocessors:
        results[p.name] = p
    return results


def get_all_preprocessor_names() -> list[str]:
    return list(get_sorted_preprocessors().keys())


def get_filtered_preprocessor_names(tag: str) -> list[str]:
    return list(get_filtered_preprocessors(tag).keys())


def get_filtered_preprocessors(tag: str) -> dict:
    if tag == "All":
        return supported_preprocessors
    return {k: v for (k, v) in get_sorted_preprocessors().items() if tag in v.tags or k == "None"}


def select_control_type(control_type: str) -> tuple[list[str], list[str], str, str]:
    global controlnet_names

    pattern = control_type.lower()
    all_models = list(controlnet_names)

    if pattern == "all":
        preprocessors = get_sorted_preprocessors().values()
        return [[p.name for p in preprocessors], all_models, "None", "None"]

    filtered_model_list = get_filtered_controlnet_names(control_type)

    if pattern == "none":
        filtered_model_list.append("None")

    assert len(filtered_model_list) > 0
    if len(filtered_model_list) == 1:
        default_model = "None"

    else:
        default_model = filtered_model_list[1]
        for x in filtered_model_list:
            if "11" in x.split("[")[0]:
                default_model = x
                break

    return (get_filtered_preprocessor_names(control_type), filtered_model_list, get_default_preprocessor(control_type), default_model)

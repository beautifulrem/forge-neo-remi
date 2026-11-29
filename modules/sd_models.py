import gc
import math
import os.path
import re
import sys
from typing import OrderedDict

import torch

from backend import memory_management
from backend.args import dynamic_args
from backend.loader import forge_loader
from modules import cache, errors, extra_networks, hashes, modelloader, paths, processing, script_callbacks, sd_unet, sd_vae, shared  # noqa
from modules.prompt_parser import DictWithShape, SdConditioning  # noqa
from modules.shared import cmd_opts, opts
from modules.timer import Timer

model_dir = "Stable-diffusion"
model_path = os.path.abspath(os.path.join(paths.models_path, model_dir))

checkpoints_list: OrderedDict[str, "CheckpointInfo"] = OrderedDict()
checkpoint_aliases: OrderedDict[str, "CheckpointInfo"] = OrderedDict()


def replace_key(d, key, new_key, value):
    keys = list(d.keys())

    d[new_key] = value

    if key not in keys:
        return d

    index = keys.index(key)
    keys[index] = new_key

    new_d = {k: d[k] for k in keys}

    d.clear()
    d.update(new_d)
    return d


class CheckpointInfo:
    def __init__(self, filename):
        self.filename = filename
        abspath: str = os.path.abspath(filename)
        abs_ckpt_dirs: list[str] = [os.path.abspath(_dir) for _dir in (*cmd_opts.ckpt_dirs, model_path)]

        self.is_diffusers_dir = os.path.isdir(filename)
        primary_file = filename
        diffusers_arch = None
        if self.is_diffusers_dir:
            from backend.nn.dit_registry import diffusers_checkpoint_info

            diffusers_arch, found_primary = diffusers_checkpoint_info(filename)
            primary_file = found_primary or filename

        self._hash_file = primary_file
        self.is_safetensors = os.path.splitext(primary_file)[1].lower() == ".safetensors"

        # Initial fallback to prevent UnboundLocalError if no directory matches
        name: str = os.path.basename(filename)
        for _dir in abs_ckpt_dirs:
            # Ensure both paths are absolute for consistent string comparison, fixing issues with relative paths like ../
            if abspath.startswith(_dir):
                name = abspath.replace(_dir, "")
                break

        name = name.strip("/").strip("\\")

        def read_metadata():
            metadata = read_metadata_from_safetensors(primary_file)
            metadata.pop("modelspec.thumbnail", None)
            if self.is_diffusers_dir and diffusers_arch and "modelspec.architecture" not in metadata:
                metadata["modelspec.architecture"] = diffusers_arch
            return metadata

        self.metadata = {}
        if self.is_safetensors and os.path.isfile(primary_file):
            try:
                self.metadata = cache.cached_data_for_file("safetensors-metadata", "checkpoint/" + name, primary_file, read_metadata)
            except Exception as e:
                errors.display(e, f"reading metadata for {filename}")
        elif self.is_diffusers_dir and diffusers_arch:
            self.metadata = {"modelspec.architecture": diffusers_arch}

        self.name = name
        self.name_for_extra = os.path.basename(filename) if self.is_diffusers_dir else os.path.splitext(os.path.basename(filename))[0]
        self.model_name = name.replace("/", "_").replace("\\", "_") if self.is_diffusers_dir else os.path.splitext(name.replace("/", "_").replace("\\", "_"))[0]
        self.hash = model_hash(primary_file) if os.path.isfile(primary_file) else "DIR"

        self.sha256 = hashes.sha256_from_cache(primary_file, f"checkpoint/{name}") if os.path.isfile(primary_file) else None
        self.shorthash = self.sha256[0:10] if self.sha256 else None

        self.title = name if self.shorthash is None else f"{name} [{self.shorthash}]"
        self.short_title = self.name_for_extra if self.shorthash is None else f"{self.name_for_extra} [{self.shorthash}]"

        self.ids = [self.hash, self.model_name, self.title, name, self.name_for_extra, f"{name} [{self.hash}]"]
        if self.shorthash:
            self.ids += [self.shorthash, self.sha256, f"{self.name} [{self.shorthash}]", f"{self.name_for_extra} [{self.shorthash}]"]

    def register(self):
        checkpoints_list[self.title] = self
        for id in self.ids:
            other = checkpoint_aliases.get(id)
            if other is not None and other is not self and id in (other.title, other.name):
                continue  # a Diffusers folder `X` beside `X.safetensors`: `X` stays the folder's own name
            checkpoint_aliases[id] = self

    def calculate_shorthash(self):
        hash_target = getattr(self, "_hash_file", self.filename)
        if not os.path.isfile(hash_target):
            return None
        self.sha256 = hashes.sha256(hash_target, f"checkpoint/{self.name}")
        if self.sha256 is None:
            return

        shorthash = self.sha256[0:10]
        if self.shorthash == self.sha256[0:10]:
            return self.shorthash

        self.shorthash = shorthash

        if self.shorthash not in self.ids:
            self.ids += [self.shorthash, self.sha256, f"{self.name} [{self.shorthash}]", f"{self.name_for_extra} [{self.shorthash}]"]

        old_title = self.title
        self.title = f"{self.name} [{self.shorthash}]"
        self.short_title = f"{self.name_for_extra} [{self.shorthash}]"

        replace_key(checkpoints_list, old_title, self.title, self)
        self.register()

        return self.shorthash

    def __str__(self):
        return str(dict(filename=self.filename, hash=self.hash))

    def __repr__(self):
        return str(dict(filename=self.filename, hash=self.hash))


def setup_model():
    os.makedirs(model_path, exist_ok=True)


def checkpoint_tiles(use_short=False):
    return [x.short_title if use_short else x.name for x in checkpoints_list.values()]


def list_models():
    from backend.nn.dit_registry import is_diffusers_checkpoint_dir

    checkpoints_list.clear()
    checkpoint_aliases.clear()
    model_list: set[str] = set()
    diffusers_dirs: list[str] = []

    for _dir in (*cmd_opts.ckpt_dirs, model_path):
        if os.path.isdir(_dir):
            for current, dirs, _files in os.walk(_dir, followlinks=True):
                if current != _dir and is_diffusers_checkpoint_dir(current):
                    diffusers_dirs.append(os.path.abspath(current))
                    dirs[:] = []
        model_list.update(modelloader.load_models(model_path=_dir, ext_filter=[".ckpt", ".safetensors", ".gguf"], ext_blacklist=[".vae.ckpt", ".vae.safetensors"]))

    if diffusers_dirs:
        prefixes = tuple(d + os.sep for d in diffusers_dirs)
        model_list = {p for p in model_list if not os.path.abspath(p).startswith(prefixes)}
        model_list.update(diffusers_dirs)

    for filename in sorted(model_list, key=shared.natural_sort_key):
        try:
            checkpoint_info = CheckpointInfo(filename)
        except OSError as e:
            errors.display(e, f"reading checkpoint {filename}")
            continue
        checkpoint_info.register()


re_strip_checksum = re.compile(r"\s*\[[^]]+]\s*$")


def match_checkpoint_to_name(name):
    name = name.split(" [")[0]

    for ckptname in checkpoints_list.values():
        title = ckptname.title.split(" [")[0]
        if (name in title) or (title in name):
            return ckptname.short_title if shared.opts.sd_checkpoint_dropdown_use_short else ckptname.name.split(" [")[0]

    return name


def get_closet_checkpoint_match(search_string):
    if not search_string:
        return None

    checkpoint_info = checkpoint_aliases.get(search_string, None)
    if checkpoint_info is not None:
        return checkpoint_info

    found = sorted([info for info in checkpoints_list.values() if search_string in info.title], key=lambda x: len(x.title))
    if found:
        return found[0]

    search_string_without_checksum = re.sub(re_strip_checksum, "", search_string)
    found = sorted([info for info in checkpoints_list.values() if search_string_without_checksum in info.title], key=lambda x: len(x.title))
    if found:
        return found[0]

    return None


def model_hash(filename):
    """old hash that only looks at a small part of the file and is prone to collisions"""

    try:
        with open(filename, "rb") as file:
            import hashlib

            m = hashlib.sha256()

            file.seek(0x100000)
            m.update(file.read(0x10000))
            return m.hexdigest()[0:8]
    except FileNotFoundError:
        return "NOFILE"


def select_checkpoint():
    """Raises `FileNotFoundError` if no checkpoints are found."""
    model_checkpoint = shared.opts.sd_model_checkpoint

    checkpoint_info = checkpoint_aliases.get(model_checkpoint, None)
    if checkpoint_info is not None:
        return checkpoint_info

    if len(checkpoints_list) == 0:
        return None

    checkpoint_info = next(iter(checkpoints_list.values()))
    if model_checkpoint is not None:
        print(f"Checkpoint {model_checkpoint} not found; loading fallback {checkpoint_info.title}", file=sys.stderr)

    return checkpoint_info


def read_metadata_from_safetensors(filename):
    import json

    with open(filename, mode="rb") as file:
        metadata_len = file.read(8)
        metadata_len = int.from_bytes(metadata_len, "little")
        json_start = file.read(2)

        assert metadata_len > 2 and json_start in (b'{"', b"{'"), f"{filename} is not a safetensors file"

        res = {}

        try:
            json_data = json_start + file.read(metadata_len - 2)
            json_obj = json.loads(json_data)
            for k, v in json_obj.get("__metadata__", {}).items():
                res[k] = v
                if isinstance(v, str) and v[0:1] == "{":
                    try:
                        res[k] = json.loads(v)
                    except Exception:
                        pass
        except Exception:
            errors.report(f"Error reading metadata from file: {filename}", exc_info=True)

        return res


class FakeInitialModel:
    """a dummy class for compatibility when no model is loaded yet"""

    @property
    def first_stage_model(self):
        return None

    @property
    def cond_stage_model(self):
        return None

    def get_prompt_lengths_on_ui(self, prompt: str) -> tuple[int, int]:
        r = len(prompt.strip("!?,. ").replace(" ", ",").replace(".", ",").replace("!", ",").replace("?", ",").split(","))
        return r, math.ceil(max(r, 1) / 75) * 75


class SdModelData:
    def __init__(self):
        self.sd_model = FakeInitialModel()
        self.forge_loading_parameters = {}
        self.forge_hash = ""

    def get_sd_model(self):
        return self.sd_model

    def set_sd_model(self, v):
        self.sd_model = v


model_data = SdModelData()


def unload_model_weights(*args, **kwargs):
    memory_management.unload_all_models()

    del model_data.sd_model

    model_data.sd_model = FakeInitialModel()
    model_data.forge_hash = ""

    memory_management.soft_empty_cache()
    gc.collect()


def apply_token_merging(sd_model, token_merging_ratio):
    if token_merging_ratio > 0.0:
        from backend.misc.tomesd import TomePatcher

        sd_model.forge_objects.unet = TomePatcher.patch(model=sd_model.forge_objects.unet, ratio=token_merging_ratio)
        print(f"token_merging_ratio = {token_merging_ratio}")

    if opts.scaling_factor > 1.0 and sd_model.model_config.model_type.name == "EPS":
        from backend.misc.eps import EpsilonScaling

        sd_model.forge_objects.unet = EpsilonScaling.patch(model=sd_model.forge_objects.unet, scaling_factor=opts.scaling_factor)
        print(f"eps_scaling_factor = {opts.scaling_factor}")


@torch.inference_mode()
def forge_model_reload():
    current_hash = str(model_data.forge_loading_parameters)

    if model_data.forge_hash == current_hash:
        return model_data.sd_model, False

    print("Loading Model: " + str(model_data.forge_loading_parameters))

    timer = Timer()

    _last_frame: torch.Tensor = None
    # maintain the end_image so that FirstLastFrame is not broken
    # when reloading Wan 2.2 models via Refiner

    if model_data.sd_model is not None:
        if getattr(model_data.sd_model, "end_image", None) is not None:
            _last_frame = model_data.sd_model.end_image.clone()

        model_data.sd_model = None
        model_data.forge_hash = ""
        memory_management.unload_all_models()
        memory_management.soft_empty_cache()
        gc.collect()

    timer.record("unload existing model")

    try:
        checkpoint_info = model_data.forge_loading_parameters["checkpoint_info"]
        assert checkpoint_info is not None
    except Exception:
        raise ValueError("Failed to find available model...") from None

    state_dict = checkpoint_info.filename
    additional_state_dicts = model_data.forge_loading_parameters.get("additional_modules", [])

    dynamic_args.forge_unet_storage_dtype = model_data.forge_loading_parameters.get("unet_storage_dtype", None)
    dynamic_args.anima_quant = model_data.forge_loading_parameters.get("anima_quant", None)
    dynamic_args.embedding_dir = cmd_opts.embeddings_dir

    try:
        sd_model = forge_loader(state_dict, additional_state_dicts=additional_state_dicts)
    except Exception:
        model_data.sd_model = FakeInitialModel()
        model_data.forge_hash = ""
        raise
    else:
        timer.record("forge model load")
    finally:
        memory_management.soft_empty_cache()

    sd_model.extra_generation_params = {}
    sd_model.comments = []
    sd_model.sd_checkpoint_info = checkpoint_info
    sd_model.filename = checkpoint_info.filename
    sd_model.sd_model_hash = checkpoint_info.calculate_shorthash()
    timer.record("calculate hash")

    if _last_frame is not None:
        setattr(sd_model, "end_image", _last_frame)

    shared.opts.data["sd_checkpoint_hash"] = checkpoint_info.sha256
    model_data.set_sd_model(sd_model)

    processing.opt_f = sd_model.forge_objects.vae.upscale_ratio if isinstance(sd_model.forge_objects.vae.upscale_ratio, int) else 8
    script_callbacks.model_loaded_callback(sd_model)
    timer.record("scripts callbacks")

    print(f"Model loaded in {timer.summary()}.")

    model_data.forge_hash = current_hash

    return sd_model, True

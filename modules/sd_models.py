import gc
import math
import os.path
import re
import sys
import threading
from typing import OrderedDict

import torch

from backend import memory_management
from backend.args import dynamic_args
from backend.loader import forge_loader
from modules import cache, errors, extra_networks, hashes, modelloader, paths, processing, script_callbacks, sd_unet, sd_vae, shared  # noqa
from modules.prompt_parser import DictWithShape, SdConditioning  # noqa
from modules.shared import cmd_opts, opts
from modules.timer import Timer
from modules.util import model_path_sort_key

model_dir = "Stable-diffusion"
model_path = os.path.abspath(os.path.join(paths.models_path, model_dir))

checkpoints_list: OrderedDict[str, "CheckpointInfo"] = OrderedDict()
checkpoint_aliases: OrderedDict[str, "CheckpointInfo"] = OrderedDict()

# Serialize refreshes and protect checkpoint registry updates and snapshots.
checkpoints_lock = threading.Lock()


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
    def __init__(self, filename, *, _diffusers_info: tuple[str | None, str | None] | None = None):
        self.filename = filename
        abspath: str = os.path.abspath(filename)
        abs_ckpt_dirs: list[str] = [os.path.abspath(_dir) for _dir in (*cmd_opts.ckpt_dirs, model_path)]

        self.is_diffusers_dir = os.path.isdir(filename)
        primary_file = filename
        diffusers_arch = None
        if self.is_diffusers_dir:
            if _diffusers_info is not None:
                diffusers_arch, found_primary = _diffusers_info
            else:
                from backend.nn.dit_registry import diffusers_checkpoint_info

                diffusers_arch, found_primary = diffusers_checkpoint_info(filename)
            primary_file = found_primary or filename

        self._hash_file = primary_file
        self.is_safetensors = os.path.splitext(primary_file)[1].lower() == ".safetensors"

        # Initial fallback to prevent UnboundLocalError if no directory matches
        name: str = os.path.basename(filename)
        for _dir in abs_ckpt_dirs:
            # Ensure path-boundary match so `/models/SD-extra` does not match `/models/SD`
            dir_prefix = _dir.rstrip(os.sep) + os.sep
            if abspath == _dir or abspath.startswith(dir_prefix):
                name = os.path.relpath(abspath, _dir)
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
        sha256 = hashes.sha256(hash_target, f"checkpoint/{self.name}")
        with checkpoints_lock:
            self.sha256 = sha256
            if sha256 is None:
                return

            shorthash = sha256[:10]
            if self.shorthash == shorthash:
                return shorthash

            old_title = self.title
            self.shorthash = shorthash
            self.title = f"{self.name} [{shorthash}]"
            self.short_title = f"{self.name_for_extra} [{shorthash}]"
            if shorthash not in self.ids:
                self.ids += [shorthash, sha256, self.title, self.short_title]

            # A refresh can replace or remove this entry while the file is being hashed.
            if checkpoints_list.get(old_title) is self:
                replace_key(checkpoints_list, old_title, self.title, self)
                self.register()

            return shorthash

    def __str__(self):
        return str(dict(filename=self.filename, hash=self.hash))

    def __repr__(self):
        return str(dict(filename=self.filename, hash=self.hash))


def setup_model():
    os.makedirs(model_path, exist_ok=True)


def checkpoint_tiles(use_short=False):
    checkpoints = sorted(checkpoints_list.values(), key=lambda info: model_path_sort_key(info.filename))
    return [info.short_title if use_short else info.name for info in checkpoints]


_MODEL_EXTS = frozenset((".ckpt", ".safetensors", ".gguf"))
_MODEL_BLACKLIST = (".vae.ckpt", ".vae.safetensors")


def list_models():
    with checkpoints_lock:
        _list_models()


def _list_models():
    from backend.nn.dit_registry import diffusers_checkpoint_info, is_rejected_diffusers_dir

    model_list: set[str] = set()
    diffusers_info: dict[str, tuple[str | None, str | None]] = {}

    for _dir in (*cmd_opts.ckpt_dirs, model_path):
        if not os.path.isdir(_dir):
            continue
        seen_dirs: set[tuple[int, int]] = set()
        for current, dirs, files in os.walk(_dir, followlinks=True):
            try:
                st = os.stat(current)
            except OSError:
                dirs[:] = []
                continue
            dir_id = (st.st_dev, st.st_ino)
            if dir_id in seen_dirs:
                dirs[:] = []
                continue
            seen_dirs.add(dir_id)

            if not shared.opts.list_hidden_files and ("/." in current or "\\." in current):
                dirs[:] = []
                continue

            if current != _dir:
                arch, primary = diffusers_checkpoint_info(current)
                if arch is not None:
                    abs_current = os.path.abspath(current)
                    diffusers_info[abs_current] = (arch, primary)
                    model_list.add(abs_current)
                    dirs[:] = []
                    continue
                if is_rejected_diffusers_dir(current):
                    dirs[:] = []
                    continue

            for fname in files:
                if os.path.splitext(fname)[1].lower() not in _MODEL_EXTS or fname.endswith(_MODEL_BLACKLIST):
                    continue
                full_path = os.path.join(current, fname)
                if os.path.islink(full_path) and not os.path.exists(full_path):
                    continue
                model_list.add(full_path)

    if diffusers_info:
        prefixes = tuple(d + os.sep for d in diffusers_info)
        model_list = {p for p in model_list if not os.path.abspath(p).startswith(prefixes)}

    checkpoints_list.clear()
    checkpoint_aliases.clear()

    for filename in sorted(model_list, key=shared.natural_sort_key):
        try:
            checkpoint_info = CheckpointInfo(filename, _diffusers_info=diffusers_info.get(filename))
        except OSError as e:
            errors.display(e, f"reading checkpoint {filename}")
            continue
        checkpoint_info.register()


re_strip_checksum = re.compile(r"\s*\[[^]]+]\s*$")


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


_MAX_SAFETENSORS_HEADER = 64 * 1024 * 1024


def read_metadata_from_safetensors(filename):
    import json

    with open(filename, mode="rb") as file:
        metadata_len = file.read(8)
        metadata_len = int.from_bytes(metadata_len, "little")
        json_start = file.read(2)

        assert 2 < metadata_len < _MAX_SAFETENSORS_HEADER and json_start in (b'{"', b"{'"), f"{filename} is not a safetensors file"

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

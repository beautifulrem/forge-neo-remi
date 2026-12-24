"""Runtime fixes absorbed from Forge Neo ``5998fb39..8b582a82`` that no other suite covers."""

import datetime
import sys
from types import SimpleNamespace

import pytest
import torch

from backend import memory_management


@pytest.fixture(scope="module", autouse=True)
def webui():
    from remi.testing import webui_state

    with webui_state():
        yield


def test_the_text_encoder_keeps_bf16_weights_where_bf16_runs(monkeypatch):
    for flag in ("fp8_e4m3fn_text_enc", "fp8_e5m2_text_enc", "fp16_text_enc", "bf16_text_enc", "fp32_text_enc"):
        monkeypatch.setattr(memory_management.args, flag, False)
    monkeypatch.setattr(memory_management, "should_use_bf16", lambda device: device.type != "cpu")
    dtype = memory_management.text_encoder_dtype
    assert dtype(torch.device("cuda"), torch.bfloat16) is torch.bfloat16
    assert dtype(torch.device("cpu"), torch.bfloat16) is torch.float16
    assert dtype(torch.device("cuda"), torch.float32) is dtype(torch.device("cuda")) is torch.float16
    monkeypatch.setattr(memory_management.args, "fp16_text_enc", True)
    assert dtype(torch.device("cuda"), torch.bfloat16) is torch.float16


@pytest.mark.parametrize(("exclude", "expected"), [(False, torch.float16), (True, torch.bfloat16)])
def test_fast_fp16_can_leave_bf16_models_alone(monkeypatch, exclude, expected):
    for flag in ("unet_in_bf16", "unet_in_fp16", "unet_in_fp32", "unet_in_fp64", "unet_in_fp8_e4m3fn", "unet_in_fp8_e5m2"):
        if hasattr(memory_management.args, flag):
            monkeypatch.setattr(memory_management.args, flag, False)
    monkeypatch.setattr(memory_management, "PRIORITIZE_FP16", True)
    monkeypatch.setattr(memory_management.args, "fast_fp16_excl_bf16", exclude)
    monkeypatch.setattr(memory_management, "should_use_fp16", lambda **kwargs: True)
    monkeypatch.setattr(memory_management, "should_use_bf16", lambda *args, **kwargs: True)
    monkeypatch.setattr(memory_management, "maximum_vram_for_weights", lambda device: 2**40)
    assert memory_management.unet_dtype(torch.device("cuda"), 1, [torch.bfloat16, torch.float16], torch.bfloat16) is expected


def test_taesd_previews_tile_when_the_full_decode_does_not_fit(monkeypatch):
    from modules import sd_samplers_common, sd_vae_taesd

    class Decoder(sd_vae_taesd.TAESDDecoder):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.latent_channels = 4
            self.sizes = []

        def forward(self, x):
            self.sizes.append(tuple(x.shape[-2:]))
            return torch.nn.functional.interpolate(x[:, :3], scale_factor=8)

    sample = torch.rand(1, 4, 96, 160)
    full = 3 * 64 * 96 * 160 * 64 * 4
    decoder = Decoder()
    monkeypatch.setattr(sd_samplers_common.memory_management, "get_free_memory", lambda device: full * 2)
    whole = sd_samplers_common.taesd_decode(decoder, sample)
    assert decoder.sizes == [(96, 160)]

    decoder.sizes.clear()
    monkeypatch.setattr(sd_samplers_common.memory_management, "get_free_memory", lambda device: full // 2)
    assert torch.equal(sd_samplers_common.taesd_decode(decoder, sample), whole)
    assert len(decoder.sizes) > 1 and all(3 * 64 * h * w * 64 * 4 < full // 2 for h, w in decoder.sizes)

    monkeypatch.setattr(sd_samplers_common.memory_management, "get_free_memory", lambda device: 0)
    assert sd_samplers_common.taesd_decode(decoder, sample) is None  # the caller falls back to the RGB preview
    monkeypatch.setattr(sd_vae_taesd, "decoder_model", lambda: decoder)
    monkeypatch.setattr(sd_samplers_common.devices, "device", torch.device("cpu"))
    monkeypatch.setattr(sd_samplers_common.devices, "dtype", torch.float32)
    monkeypatch.setattr(sd_samplers_common.shared, "state", SimpleNamespace(interrupted=False))
    final = sd_samplers_common.samples_to_images_tensor(sample, approximation=3, model=object())
    assert torch.equal(final, whole)  # a final image keeps its size


@pytest.mark.parametrize(("percent", "previewed"), [(0.25, [5, 10, 15]), (1.0, [])])
def test_live_previews_by_percentage(monkeypatch, percent, previewed):
    from modules import shared
    from modules.shared_state import State

    for key, value in {"live_previews_enable": True, "use_live_previews_percent": True, "show_progress_every_n_percent": percent}.items():
        monkeypatch.setitem(shared.opts.data, key, value)
    state = State()
    state.sampling_steps = 20
    seen = []

    def preview():
        seen.append(state.sampling_step)
        state.current_image_sampling_step = state.sampling_step

    monkeypatch.setattr(state, "do_set_current_image", preview)
    for state.sampling_step in range(20):
        state.set_current_image()
    assert seen == previewed


def test_a_refresh_while_hashing_does_not_bring_back_the_old_entry(monkeypatch):
    from collections import OrderedDict

    from modules import sd_models

    old, new = (object.__new__(sd_models.CheckpointInfo) for _ in range(2))
    for info in (old, new):
        info.__dict__.update(filename=__file__, name="a.safetensors", name_for_extra="a", title="a.safetensors", short_title="a", shorthash=None, sha256=None, ids=["a"])
    monkeypatch.setattr(sd_models, "checkpoints_list", OrderedDict({old.title: old}))
    monkeypatch.setattr(sd_models, "checkpoint_aliases", {"a": old})

    def refresh_meanwhile(*args):
        sd_models.checkpoints_list[new.title] = sd_models.checkpoint_aliases["a"] = new
        return "0123456789abcdef"

    monkeypatch.setattr(sd_models.hashes, "sha256", refresh_meanwhile)
    assert old.calculate_shorthash() == "0123456789"
    assert list(sd_models.checkpoints_list.items()) == [("a.safetensors", new)] and sd_models.checkpoint_aliases == {"a": new}


def test_model_lists_sort_folders_before_names_naturally(tmp_path):
    from modules.util import model_path_sort_key

    names = ["b/a2.safetensors", "b/a10.safetensors", "a/z.safetensors", "c.safetensors"]
    ordered = sorted((str(tmp_path / name) for name in names), key=model_path_sort_key)
    assert [path.removeprefix(f"{tmp_path}").lstrip("/\\").replace("\\", "/") for path in ordered] == ["c.safetensors", "a/z.safetensors", "b/a2.safetensors", "b/a10.safetensors"]


def test_comfy_yaml_reads_block_lists_and_entries_without_a_base(tmp_path, monkeypatch):
    from modules import launch_utils

    for folder in ("models/checkpoints", "models/more", "beside"):
        (tmp_path / folder).mkdir(parents=True)
    config = tmp_path / "extra.yaml"
    config.write_text(f"comfy:\n  base_path: {tmp_path.as_posix()}\n  checkpoints: |\n    models/checkpoints\n    models/more\n\nother:\n  checkpoints: beside\nempty:\n")
    monkeypatch.setattr(sys, "argv", ["launch.py"])
    launch_utils.configure_comfy_yaml(config)
    assert sys.argv == ["launch.py", "--ckpt-dirs", str(tmp_path / "models/checkpoints"), "--ckpt-dirs", str(tmp_path / "models/more"), "--ckpt-dirs", str(tmp_path / "beside")]
    config.write_text("")
    launch_utils.configure_comfy_yaml(config)  # an empty file is no error


def test_the_epoch_filename_format_works_on_every_platform(monkeypatch):
    from modules import images

    class Clock(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromtimestamp(1_700_000_000, tz)

    monkeypatch.setattr(images.datetime, "datetime", Clock)
    generator = images.FilenameGenerator(SimpleNamespace(), 1, "", None)
    assert generator.datetime("%s-%%s") == "1700000000-%s"


@pytest.mark.parametrize("preset", ["..", "../../escaped", "/escaped"])
def test_the_architecture_filename_pattern_cannot_leave_the_output_folder(monkeypatch, tmp_path, preset):
    from modules import images

    monkeypatch.setattr(images, "opts", SimpleNamespace(forge_preset=preset))
    folder = tmp_path / images.FilenameGenerator.replacements["model_architecture"](None)
    assert folder.resolve().is_relative_to(tmp_path.resolve())

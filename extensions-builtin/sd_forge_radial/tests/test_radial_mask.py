"""The radial mask as the block-sparse kernel (spas_sage_attn) reads it, with a stand-in kernel:
unpadded sequences, a mask of one entry per kernel tile pair, and what the panel logs and writes."""

import logging
from pathlib import Path

import pytest
import remi_port_harness as harness
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "forge_radial.py"


@pytest.fixture(scope="module")
def radial():
    from remi.testing import webui_state

    with webui_state():
        yield harness.load_script(SCRIPT, "radial_mask_under_test")


@pytest.fixture
def kernel(radial, monkeypatch):
    """block_sparse_sage2_attn_cuda as the kernel checks its inputs: (b, h, tokens, d) and a mask of
    ceil(tokens / tile_q) x ceil(tokens / tile_k) tiles; it returns the values."""
    from lib_radial import attn_mask

    calls = []

    def block_sparse(q, k, v, mask_id=None, tensor_layout="HND", **kwargs):
        assert tensor_layout == "HND" and q.shape == k.shape == v.shape
        tokens = q.shape[2]
        tile_q, tile_k = attn_mask.kernel_tiles(arch[0])
        assert tuple(mask_id.shape) == (q.shape[0], q.shape[1], -(-tokens // tile_q), -(-tokens // tile_k))
        calls.append((tokens, tuple(mask_id.shape[2:])))
        return v

    arch = ["sm89"]
    monkeypatch.setattr(attn_mask, "block_sparse_sage2_attn_cuda", block_sparse)
    monkeypatch.setattr(attn_mask, "_cuda_archs", arch)
    attn_mask.query_log_mask.cache_clear()
    return attn_mask, calls, arch


@pytest.mark.parametrize("arch", ["sm89", "sm90"])
@pytest.mark.parametrize("block_size", [64, 128])
@pytest.mark.parametrize(("frames", "frame_tokens"), [(1, 192), (3, 72), (2, 100), (1, 128)])
def test_the_kernel_gets_the_unpadded_video_and_its_tile_mask(kernel, arch, block_size, frames, frame_tokens):
    """No zero tokens reach the kernel (it masks the keys past the sequence; zero keys it would
    attend to, at logit 0). 192 tokens at block 64 were 3 blocks, which the 64 -> 128 conversion
    (pairs of rows) could not halve: a crash; the mask now spans the tokens rounded up to 128."""
    attn_mask, calls, current = kernel
    current[0] = arch
    tokens = frames * frame_tokens
    q = torch.randn(tokens, 2, 8)
    out = attn_mask.RadialAttention(q, q.clone(), q.clone(), mask_map=attn_mask.MaskMap(tokens, frames), block_size=block_size, decay_factor=0.2, model_type="wan")
    assert calls[-1][0] == tokens
    assert out.shape == (tokens, 2, 8) and torch.equal(out, q)


def test_the_mask_frames_follow_the_real_frame_size(kernel):
    """The frame boundaries come from the video's own tokens: 3 frames of 100 tokens are not 3 of
    the 128 // 3 = 42 the padded count (384) gave, which cut the frame diagonal at the wrong token."""
    attn_mask = kernel[0]
    real = attn_mask.gen_log_mask_shrinked((384,), "cpu", 300, 3, block_size=64, sparse_type="radial", decay_factor=0.2, model_type="wan")
    got = attn_mask.query_log_mask(300, 3, (attn_mask.mask_grid(300),), "cpu", "radial", block_size=64, decay_factor=0.2, model_type="wan")
    assert torch.equal(got, real)
    padded = attn_mask.gen_log_mask_shrinked((384,), "cpu", 384, 3, block_size=64, sparse_type="radial", decay_factor=0.2, model_type="wan")
    assert not torch.equal(padded, real)


def test_mask_density_falls_with_more_frames(kernel):
    attn_mask = kernel[0]
    few = attn_mask.mask_density(4 * 1560, 4, 128, 0.2, "cpu")
    many = attn_mask.mask_density(21 * 1560, 21, 128, 0.2, "cpu")
    assert 0.0 < many < few <= 1.0


@pytest.mark.parametrize(("frames", "block_size", "blocks", "kept"), [(9, 128, 110, 6384), (21, 128, 256, 22534), (9, 64, 220, 23040)])
def test_the_mask_is_the_reference_implementations(kernel, frames, block_size, blocks, kept):
    """The block counts mit-han-lab/radial-attention 72788d4's ``gen_log_mask_shrinked`` gives at
    Wan 832x480 (1560 tokens a latent frame), decay 0.2. The port halved the window to a
    neighbouring frame (upstream attends it whole since 72788d4) and forced two corner blocks of
    every frame pair on (upstream's ``block_mask[0:0] = True`` is an empty slice): it kept 49.1% /
    32.6% of the blocks at 9 / 21 frames where the reference keeps 52.8% / 34.4%."""
    attn_mask = kernel[0]
    tokens = frames * 1560
    mask = attn_mask.query_log_mask(tokens, frames, (attn_mask.mask_grid(tokens),), "cpu", "radial", block_size=block_size, decay_factor=0.2, model_type="wan")
    assert tuple(mask.shape) == (blocks, blocks) and int(mask.sum()) == kept


def test_a_neighbouring_frame_is_attended_whole(kernel):
    attn_mask = kernel[0]
    assert attn_mask.get_window_width(4, 5, 1560, "radial", decay_factor=0.2, model_type="wan") == 1560
    assert not attn_mask.shrink_mask_strict(torch.zeros(256, 256, dtype=torch.bool), block_size=128).any()


class WanModel:
    patch_size = (1, 2, 2)


class _Other:
    patch_size = (1, 2, 2)


class _Unet:
    def __init__(self, model):
        self.model = model
        self.model_options = {"transformer_options": {}}
        self.wrapper = None

    def clone(self):
        c = _Unet(self.model)
        c.model_options = {"transformer_options": dict(self.model_options["transformer_options"])}
        return c

    def get_model_object(self, name):
        return self.model

    def set_model_unet_function_wrapper(self, wrapper):
        self.wrapper = wrapper


def _processing(unet):
    p = type("P", (), {})()
    p.sd_model = type("M", (), {})()
    p.sd_model.forge_objects = type("F", (), {"unet": unet})()
    p.extra_generation_params = {}
    p.comments = {}
    p.comment = lambda text: p.comments.__setitem__(text, 1)
    return p


def test_wan_run_writes_the_infotext_and_logs_the_mask(radial, caplog):
    unet = _Unet(WanModel())
    p = _processing(unet)
    script = radial.RadialAttentionForForge()
    # enable, dense_block, dense_timestep, last_dense_timestep, block_size, decay_factor, allow_compile
    script.process_before_every_sampling(p, True, 1, 2, 2, 128, 0.2, False)
    patched = p.sd_model.forge_objects.unet
    assert patched is not unet
    assert p.extra_generation_params[radial.INFOTEXT_KEY] == "dense block 1, dense steps 2+2, block 128, decay 0.2"

    sigmas = torch.linspace(1, 0, 21)
    options = patched.model_options["transformer_options"]["radial_attn"]
    with caplog.at_level(logging.INFO, logger="RadialAttn"):
        for step in (5, 6):  # radial steps: logged once
            patched.wrapper(lambda x, t, **c: x, {"input": torch.zeros(1, 16, 9, 60, 104), "timestep": sigmas[step : step + 1], "c": {"transformer_options": {"sampling_sigmas": sigmas, "radial_attn": options}}})
    lines = [r.getMessage() for r in caplog.records if r.name == "RadialAttn" and r.levelno == logging.INFO]
    assert len(lines) == 1, lines
    assert "9 latent frames x 1560 tokens (14040)" in lines[0] and "steps 3-18 of 20" in lines[0] and "% of the attention" in lines[0]
    assert radial.wan.attention is radial.ORIG_ATTENTION


def _run_radial_steps(radial, p, latent_frames, height, width):
    """The panel on (defaults), then two radial steps of a Wan latent of that shape."""
    radial.RadialAttentionForForge().process_before_every_sampling(p, True, 1, 1, 1, 128, 0.2, False)
    patched = p.sd_model.forge_objects.unet
    sigmas = torch.linspace(1, 0, 21)
    options = patched.model_options["transformer_options"]["radial_attn"]
    for step in (5, 6):
        patched.wrapper(lambda x, t, **c: x, {"input": torch.zeros(1, 16, latent_frames, height, width), "timestep": sigmas[step : step + 1], "c": {"transformer_options": {"sampling_sigmas": sigmas, "radial_attn": options}}})


# (latent frames, latent height, width): Wan 2.1 at 832x480 is 60x104 latents, 1560 tokens a frame;
# 1280x720 is 90x160, 3600. On an A100 (1.3B, panel defaults) 33 frames at 768x512 ran 1.06x the dense
# speed, 17 at 1280x720 1.03x, 49 at 768x512 1.10x (MIN_SKIPPED_TOKENS)
@pytest.mark.parametrize(
    ("latent_frames", "height", "width", "frames", "short"),
    [(9, 60, 104, 33, True), (5, 90, 160, 17, True), (13, 60, 104, 49, False)],
)
def test_a_clip_too_short_to_speed_up_says_so_in_the_job_and_infotext(radial, caplog, latent_frames, height, width, frames, short):
    p = _processing(_Unet(WanModel()))
    with caplog.at_level(logging.WARNING, logger="RadialAttn"):
        _run_radial_steps(radial, p, latent_frames, height, width)
    warnings = [r.getMessage() for r in caplog.records if r.name == "RadialAttn" and r.levelno == logging.WARNING]
    # Radial still runs (as the reference does at any length): only the job says it buys nothing
    assert p.extra_generation_params[radial.INFOTEXT_KEY].startswith("dense block 1")
    if not short:
        assert not warnings and not p.comments and radial.SHORT_KEY not in p.extra_generation_params
        return
    assert len(warnings) == 1 and "too short to be faster than dense" in warnings[0]
    (comment,) = p.comments
    assert comment.template.startswith("RadialAttention is no faster than dense on {{frames}} frames") and comment.params["frames"] == str(frames)
    assert p.extra_generation_params[radial.SHORT_KEY].startswith(f"too short to speed up ({latent_frames} latent frames x {height * width // 4} tokens")


def test_a_model_other_than_wan_is_skipped_not_crashed(radial, caplog):
    """The panel shows for every model: enabling it on SDXL failed the job on an assert."""
    unet = _Unet(_Other())
    p = _processing(unet)
    with caplog.at_level(logging.WARNING, logger="RadialAttn"):
        radial.RadialAttentionForForge().process_before_every_sampling(p, True, 1, 1, 1, 128, 0.2, False)
    assert p.sd_model.forge_objects.unet is unet
    assert radial.INFOTEXT_KEY not in p.extra_generation_params
    assert any("only applies to Wan" in r.getMessage() for r in caplog.records)


def test_a_sequence_other_than_the_video_runs_dense(radial, monkeypatch, caplog):
    """A self-attention longer or shorter than frames x frame tokens (extra frames concatenated in
    time) is not the video the mask is for: dense attention, said once (it was cut or padded)."""
    used = []
    monkeypatch.setattr(radial.wan, "attention", radial.wan.attention)
    monkeypatch.setattr(radial, "ORIG_ATTENTION", lambda *a, **kw: used.append("dense"))
    monkeypatch.setattr(radial, "get_radial_attn_func", lambda *args: (lambda *a, **kw: used.append("radial")))
    monkeypatch.setattr(radial, "log_engaged", lambda *a, **kw: 1.0)
    patched = radial.PatchRadialAttn.patch_radial_attn(_Unet(WanModel()), dense_block=0, dense_timestep=0, last_dense_timestep=0, block_size=128, decay_factor=0.2, allow_compile=True)
    options = patched.model_options["transformer_options"]["radial_attn"]
    sigmas = torch.tensor([1.0, 0.5, 0.0])

    def model(x, t, **c):
        for tokens in (3 * 72, 4 * 72):
            q = torch.zeros(1, tokens, 8)
            radial.wan.attention(q, q, q, heads=2, transformer_options={"block_index": 3})

    with caplog.at_level(logging.WARNING, logger="RadialAttn"):
        patched.wrapper(model, {"input": torch.zeros(1, 16, 3, 17, 15), "timestep": torch.tensor([0.5]), "c": {"transformer_options": {"sampling_sigmas": sigmas, "radial_attn": options}}})
    assert used == ["radial", "dense"]
    assert sum("dense attention instead" in r.getMessage() for r in caplog.records) == 1

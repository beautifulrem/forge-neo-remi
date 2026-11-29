"""Tile ControlNet's colorfix preprocessors: the control image's latent follows the call's rows."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "preprocessor_tile.py"


@pytest.fixture(scope="module")
def tile(ext_kit):
    from remi.testing import webui_state

    with webui_state():
        # imported first: it registers None and Canny into the global registry at import,
        # through the name it binds then (a patched add_supported_preprocessor would swallow them)
        import modules_forge.supported_preprocessor  # noqa: F401
        from modules_forge import shared

        saved = dict(shared.supported_preprocessors)
        try:
            yield ext_kit.load_script(SCRIPT, "preprocessor_tile_under_test")
        finally:  # the registry as it was: the tile preprocessors this script added go
            shared.supported_preprocessors.clear()
            shared.supported_preprocessors.update(saved)


def _block_proc(tile, name, images):
    """The block modifier the preprocessor adds, for a control image whose image ``i`` encodes
    to a latent of value ``i``."""
    modifiers = []
    unet = SimpleNamespace(model=SimpleNamespace(predictor=SimpleNamespace(sigma_data=1.0)), add_block_modifier=modifiers.append)
    unet.clone = lambda: unet
    vae = SimpleNamespace(
        encode=lambda pixels: torch.arange(pixels.shape[0], dtype=torch.float32)[:, None, None, None].expand(-1, 4, 8, 8).clone(),
        first_stage_model=SimpleNamespace(process_in=lambda latent: latent),
    )
    process = SimpleNamespace(sd_model=SimpleNamespace(forge_objects=SimpleNamespace(vae=vae, unet=unet)), is_hr_pass=False)
    preprocessor = getattr(tile, name)()
    preprocessor.process_before_every_sampling(process, torch.zeros(images, 3, 64, 64), None, unit=SimpleNamespace(threshold_a=3, threshold_b=0.0))
    (modifier,) = modifiers
    return modifier


def _run(block_proc, cond_or_uncond, images, batch_indices=None):
    from backend.sampling.sampling_function import compute_cond_mark

    sigmas = torch.full((images,), 2.0)
    options = {"cond_or_uncond": cond_or_uncond, "batch_indices": batch_indices, "sigmas": sigmas, "cond_mark": compute_cond_mark(cond_or_uncond, sigmas)}
    h = torch.zeros(len(cond_or_uncond) * images, 4, 8, 8)
    block_proc(h, "before", {**options, "block": ("input", 0)})
    # x and eps of 0: the result is minus the image's latent over sigma
    return block_proc(h, "after", {**options, "block": ("last", 0)})


@pytest.mark.parametrize("name", ["PreprocessorTileColorFix", "PreprocessorTileColorFixSharp"])
def test_cond_and_uncond_batched_get_their_images_latents(tile, name):
    """Batch 2 with cond and uncond in one call (CUDA): 4 rows, cond's 2 images then uncond's,
    against a latent of 2 images (the shapes did not broadcast)."""
    eps = _run(_block_proc(tile, name, 2), [0, 1], 2)
    assert eps.shape == (4, 4, 8, 8)
    assert eps[:, 0, 0, 0].tolist() == [-0.0, -0.5, -0.0, -0.5]


def test_a_call_over_some_images_gets_their_latents(tile):
    """A call over a subset of the batch (``batch_indices``: rows of different conditioning
    shapes run apart) gets those images' latents, not the first ones."""
    eps = _run(_block_proc(tile, "PreprocessorTileColorFix", 2), [0, 1], 1, batch_indices=[1])
    assert eps[:, 0, 0, 0].tolist() == [-0.5, -0.5]


def test_one_control_image_serves_every_row(tile):
    eps = _run(_block_proc(tile, "PreprocessorTileColorFix", 1), [0, 1], 2)
    assert eps.shape == (4, 4, 8, 8) and eps[:, 0, 0, 0].tolist() == [-0.0] * 4
